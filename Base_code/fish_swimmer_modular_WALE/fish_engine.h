/*
 * fish_engine.h — Force/torque extraction and 6-DOF integrator.
 *
 * Force: Wen (2014) momentum exchange at the solid-fluid interface.
 * Pose:  Velocity-Verlet integration with added mass, quaternion rotation (RK4).
 *
 * Requires: fish_geometry.h (Pose, AABB, aabbToBlockRange, scale3, etc.)
 */
#pragma once

// ============================================================================
// Force/torque accumulator
// ============================================================================
struct FTVol {
  std::array<T,3> F = {0,0,0}, Torque = {0,0,0};
  std::array<T,3> Uavg = {0,0,0}, UavgSkel = {0,0,0};
  T vol = 0, m = 0;
};

// ============================================================================
// 3×3 symmetric positive-definite inverse (for MOI tensor)
// ============================================================================
struct Sym3x3Inv {
  T c11, c12, c13, c22, c23, c33;
  bool valid;

  Sym3x3Inv(const Matrix<T,3,3>& M) {
    const T a11=M[0][0], a12=M[0][1], a13=M[0][2];
    const T a22=M[1][1], a23=M[1][2], a33=M[2][2];
    const T det = a11*(a22*a33-a23*a23) - a12*(a12*a33-a23*a13) + a13*(a12*a23-a22*a13);
    valid = (std::abs(det) > T(1e-30));
    if (!valid) { c11=c12=c13=c22=c23=c33=T(0); return; }
    const T inv = T(1) / det;
    c11 = (a22*a33-a23*a23)*inv;  c12 = (a13*a23-a12*a33)*inv;
    c13 = (a12*a23-a13*a22)*inv;  c22 = (a11*a33-a13*a13)*inv;
    c23 = (a12*a13-a11*a23)*inv;  c33 = (a11*a22-a12*a12)*inv;
  }

  std::array<T,3> solve(const std::array<T,3>& b) const {
    if (!valid) return {T(0),T(0),T(0)};
    return { c11*b[0]+c12*b[1]+c13*b[2],
             c12*b[0]+c22*b[1]+c23*b[2],
             c13*b[0]+c23*b[1]+c33*b[2] };
  }
};

// ============================================================================
// Force/torque extraction using Wen (2014) momentum exchange method.
//
// Adapted from OpenLB's momentumExchangeAtSurfaceLocation
// (src/particles/resolved/momentumExchangeForce.h).
//
// For each cell with nonzero solid fraction, we loop over lattice directions
// (iPop = 1..Q-1).  For each direction, the neighbor cell is checked:
//   - if NOT both cells are deep interior (sf ≈ 1), compute momentum exchange
//   - f1 = f[neighbor][iPop]            (population arriving from neighbor)
//   - f2 = f[inner][opposite(iPop)]     (population leaving toward neighbor)
//   - Wen formula (3D): F_d -= physForce( f1*(c_d - pVel_d) + f2*(c_d + pVel_d) )
//
// This captures both pressure and viscous contributions at the solid-fluid
// interface, unlike the PSM volume method which only measures the penalty
// force from the collision blending.
// ============================================================================
static FTVol computeForceTorque(
    SuperLattice<T,DESCRIPTOR>& sL, UnitConverter<T,DESCRIPTOR> const& conv,
    SuperGeometry<T,3>& sg, const std::array<T,3>& Xref,
    const AABB& bb, T physTime,
    bool collectDiag = true)
{
  const T dx  = conv.getPhysDeltaX();
  const T f2p = conv.getConversionFactorForce();  // lattice force → physical [N]
  const T dV  = collectDiag ? dx*dx*dx : T(0);    // only needed for diagnostics

  // Threshold: cells with sf above this are considered part of the solid body
  constexpr T sfThreshSolid = T(1e-5);
  // Both-interior threshold: skip population pair if BOTH cells are deep interior
  constexpr T sfDeepInterior = T(1) - T(1e-3);

  Vector<T,3> Ff{0,0,0}, Tf{0,0,0}, sU{0,0,0}, sUs{0,0,0};
  T Vs = 0;

  auto& lb = sL.getLoadBalancer();
  for (int iC = 0; iC < lb.size(); ++iC) {
    int ixL,ixH,iyL,iyH,izL,izH;
    if (!aabbToBlockRange(sg, iC, bb, ixL,ixH,iyL,iyH,izL,izH)) continue;
    auto& blk = sL.getBlock(iC);
    auto& bg  = sg.getBlockGeometry(iC);
    const int bnx = blk.getNx(), bny = blk.getNy(), bnz = blk.getNz();
    Vector<T,3> orig;  bg.getPhysR(orig, {0,0,0});
    const T ox = orig[0], oy = orig[1], oz = orig[2];

    for (int iX=ixL; iX<ixH; ++iX)
    for (int iY=iyL; iY<iyH; ++iY)
    for (int iZ=izL; iZ<izH; ++iZ) {
      if (bg.getMaterial(iX,iY,iZ) != 1) continue;
      auto cell = blk.get(iX,iY,iZ);
      const T phi_inner = cell.template getField<POROSITY>();
      const T sf_inner  = T(1) - phi_inner;
      if (sf_inner <= sfThreshSolid) continue;

      // Solid (particle) velocity at this cell (lattice units)
      const Vector<T,3> uS = cell.template getField<VELOCITY_SOLID>();

      // --- Wen momentum exchange over all population directions ---
      T dFx = T(0), dFy = T(0), dFz = T(0);

      for (int iPop = 1; iPop < DESCRIPTOR::q; ++iPop) {
        const int cx = descriptors::c<DESCRIPTOR>(iPop, 0);
        const int cy = descriptors::c<DESCRIPTOR>(iPop, 1);
        const int cz = descriptors::c<DESCRIPTOR>(iPop, 2);

        // Neighbor cell in direction iPop
        const int nX = iX + cx;
        const int nY = iY + cy;
        const int nZ = iZ + cz;

        // Bounds check (overlap region should cover this, but be safe)
        if (nX < 0 || nX >= bnx || nY < 0 || nY >= bny || nZ < 0 || nZ >= bnz) continue;

        // Check neighbor solid fraction
        auto cellN = blk.get(nX, nY, nZ);
        const T phi_outer = cellN.template getField<POROSITY>();
        const T sf_outer  = T(1) - phi_outer;

        // Skip if both cells are deep interior (no interface here)
        if (sf_inner > sfDeepInterior && sf_outer > sfDeepInterior) continue;

        // Wen (2014) momentum exchange for 3D:
        //   F_d -= f1*(c_d - pVel_d) + f2*(c_d + pVel_d)
        // where f1 = population at neighbor pointing toward inner
        //       f2 = population at inner pointing toward neighbor
        const int iPopOpp = descriptors::opposite<DESCRIPTOR>(iPop);
        const T f1 = cellN[iPop];        // arriving from neighbor
        const T f2 = cell[iPopOpp];      // leaving inner toward neighbor

        dFx -= f1 * (T(cx) - uS[0]) + f2 * (T(cx) + uS[0]);
        dFy -= f1 * (T(cy) - uS[1]) + f2 * (T(cy) + uS[1]);
        dFz -= f1 * (T(cz) - uS[2]) + f2 * (T(cz) + uS[2]);
      }

      // Convert to physical force and accumulate
      dFx *= f2p;  dFy *= f2p;  dFz *= f2p;
      Ff[0] += dFx;  Ff[1] += dFy;  Ff[2] += dFz;

      // Torque about body center
      const T rx = ox + iX*dx - Xref[0];
      const T ry = oy + iY*dx - Xref[1];
      const T rz = oz + iZ*dx - Xref[2];
      Tf[0] += ry*dFz - rz*dFy;
      Tf[1] += rz*dFx - rx*dFz;
      Tf[2] += rx*dFy - ry*dFx;

      // Diagnostic accumulators (only when needed — computeRhoU is expensive)
      if (collectDiag) {
        T rho_loc{};  T u_f[DESCRIPTOR::d] = {};
        lbm<DESCRIPTOR>::computeRhoU(cell, rho_loc, u_f);
        sU[0]  += u_f[0]*sf_inner*dV;  sU[1]  += u_f[1]*sf_inner*dV;  sU[2]  += u_f[2]*sf_inner*dV;
        sUs[0] += uS[0]*sf_inner*dV;   sUs[1] += uS[1]*sf_inner*dV;   sUs[2] += uS[2]*sf_inner*dV;
        Vs += sf_inner * dV;
      }
    }
  }

  // MPI reduction — force/torque always, diagnostics only when requested
  for (int d = 0; d < 3; ++d) {
    singleton::mpi().reduceAndBcast(Ff[d],  MPI_SUM);
    singleton::mpi().reduceAndBcast(Tf[d],  MPI_SUM);
  }
  if (collectDiag) {
    for (int d = 0; d < 3; ++d) {
      singleton::mpi().reduceAndBcast(sU[d],  MPI_SUM);
      singleton::mpi().reduceAndBcast(sUs[d], MPI_SUM);
    }
    singleton::mpi().reduceAndBcast(Vs, MPI_SUM);
  }

  // Wen method already gives force ON the body (the -= sign handles Newton's 3rd law)
  FTVol res;
  res.F      = {Ff[0], Ff[1], Ff[2]};
  res.Torque = {Tf[0], Tf[1], Tf[2]};
  res.vol = Vs;
  res.m   = bodyDensity * Vs;

  if (Vs > T(0)) {
    const T inv = T(1) / Vs;
    const T l2p = dx / conv.getPhysDeltaT();  // lattice → physical velocity
    for (int d = 0; d < 3; ++d) {
      res.Uavg[d]     = sU[d]  * inv * l2p;
      res.UavgSkel[d] = sUs[d] * inv * l2p;
    }
  }

  // NaN/Inf check
  auto ok3 = [](const std::array<T,3>& v) {
    return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
  };
  if (!ok3(res.F) || !ok3(res.Torque))
    if (singleton::mpi().isMainProcessor())
      std::cerr << "[ERROR] NaN/Inf in force/torque at t=" << physTime << " s\n";

  return res;
}

// ============================================================================
// 6-DOF pose update (Velocity-Verlet, quaternion rotation via RK4)
//
// Follows OpenLB's standard Velocity-Verlet integration
// (see src/particles/functions/particleMotionFunctions.h):
//   X(n+1) = X(n) + U(n)*dt + 0.5*a(n)*dt²
//   U(n+1) = U(n) + 0.5*(a(n) + a(n+1))*dt
//
// No separate force ramp here — the skeleton velocity in paintShell is
// already ramped, so the PSM momentum exchange naturally produces a ramped
// force.  Mass and MOI use constant geometric values (not PSM volume).
// ============================================================================
static void updatePose6DOF(
    Pose& P,
    const FTVol& ftv,
    T tPhys, T dt_phys, T dx,
    std::array<T,3>& a_prev_trans,
    std::array<T,3>& al_prev_rot,
    T mofi_xx, T mofi_yy, T mofi_zz, T Ravg2,
    T geoVol)
{
  // --- Translational ---
  // Use constant geometric mass (not PSM volume which varies with ramp)
  const T m_body     = bodyDensity * geoVol;
  const T m_fluid    = physDensity * geoVol;
  const T m_eff_xy   = m_body + addedMassCoefTransverse * m_fluid;
  const T m_eff_z    = m_body + addedMassCoefAxial      * m_fluid;

  // No sRamp on force — deformation velocity is already ramped in paintShell
  std::array<T,3> a_curr = {
    m_eff_xy > T(0) ? ftv.F[0]/m_eff_xy : T(0),
    m_eff_xy > T(0) ? ftv.F[1]/m_eff_xy : T(0),
    m_eff_z  > T(0) ? ftv.F[2]/m_eff_z  : T(0)
  };

  // Velocity-Verlet position: X(n+1) = X(n) + U(n)*dt + 0.5*a(n)*dt²
  const T halfDtSq = T(0.5) * dt_phys * dt_phys;
  P.X = {
    P.X[0] + P.U[0]*dt_phys + a_prev_trans[0]*halfDtSq,
    P.X[1] + P.U[1]*dt_phys + a_prev_trans[1]*halfDtSq,
    P.X[2] + P.U[2]*dt_phys + a_prev_trans[2]*halfDtSq
  };

  // Velocity-Verlet velocity: U(n+1) = U(n) + 0.5*(a(n) + a(n+1))*dt
  P.U = {
    P.U[0] + T(0.5)*(a_prev_trans[0]+a_curr[0])*dt_phys,
    P.U[1] + T(0.5)*(a_prev_trans[1]+a_curr[1])*dt_phys,
    P.U[2] + T(0.5)*(a_prev_trans[2]+a_curr[2])*dt_phys
  };

  // Cap velocity (displacement ≤ 0.5*dx per step)
  const T uCap = T(0.5) * dx / dt_phys;
  const T uMag = std::sqrt(P.U[0]*P.U[0] + P.U[1]*P.U[1] + P.U[2]*P.U[2]);
  if (uMag > uCap) {
    const T fc = uCap / (uMag + T(1e-30));
    P.U = scale3(P.U, fc);
  }

  a_prev_trans = a_curr;

  // --- Rotational ---
  // Use constant geometric volume for added-mass inertia
  Vector<T,3> mofi_p{mofi_xx, mofi_yy, mofi_zz};
  Matrix<T,3,3> I_w = util::rotateMofi(mofi_p, P.rotMat);
  I_w[0][0] += addedMassCoefRotTransverse * physDensity * geoVol * Ravg2;
  I_w[1][1] += addedMassCoefRotTransverse * physDensity * geoVol * Ravg2;
  I_w[2][2] += addedMassCoefRotAxial      * physDensity * geoVol * Ravg2;

  Sym3x3Inv Iinv(I_w);
  // No sRamp on torque — already naturally ramped via skeleton velocity
  auto al_curr = Iinv.solve(ftv.Torque);

  // Quaternion integration (RK4) — advance orientation with omega(n)
  // (position-level update, before velocity update, mirroring translational VV)
  Vector<T,3> omega_vec{P.omega[0], P.omega[1], P.omega[2]};
  eler::quaternionRotateRungeKutta(P.quat, dt_phys, omega_vec);
  eler::qnormalize(P.quat);
  updatePoseRotation(P);

  // Verlet angular velocity update — omega(n+1) = omega(n) + 0.5*(al(n)+al(n+1))*dt
  for (int d = 0; d < 3; ++d)
    P.omega[d] += T(0.5)*(al_prev_rot[d]+al_curr[d])*dt_phys;

  al_prev_rot = al_curr;
}
