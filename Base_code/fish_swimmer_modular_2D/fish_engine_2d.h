/*
 * fish_engine_2d.h — 2D Force/torque extraction and 3-DOF integrator.
 *
 * Force: Wen (2014) momentum exchange at the solid-fluid interface (D2Q9).
 * Pose:  Velocity-Verlet integration with added mass.
 *
 * Requires: fish_geometry_2d.h (Pose, AABB, aabbToBlockRange, scale2, etc.)
 */
#pragma once

// ============================================================================
// Force/torque accumulator (2D variant)
// ============================================================================
struct FTVol {
  std::array<T,2> F = {0,0};      // force [N]
  T Torque = 0;                   // torque about Z-axis [Nm]
  std::array<T,2> Uavg = {0,0};   // average fluid velocity
  std::array<T,2> UavgSkel = {0,0}; // average skeleton velocity
  T vol = 0, m = 0;
};

// ============================================================================
// Force/torque extraction using Wen (2014) momentum exchange method (2D).
//
// Adapted from OpenLB's momentumExchangeAtSurfaceLocation
// (src/particles/resolved/momentumExchangeForce.h), D2Q9 variant.
//
// For each cell with nonzero solid fraction, we loop over lattice directions
// (iPop = 1..Q-1).  For each direction, the neighbor cell is checked:
//   - if NOT both cells are deep interior (sf ≈ 1), compute momentum exchange
//   - f1 = f[neighbor][iPop]            (population arriving from neighbor)
//   - f2 = f[inner][opposite(iPop)]     (population leaving toward neighbor)
//   - Wen formula (2D): F_d -= physForce( f1*(c_d - pVel_d) + f2*(c_d + pVel_d) )
//
// Torque (scalar, Z-component):
//   T = rx*Fy - ry*Fx
// ============================================================================
static FTVol computeForceTorque(
    SuperLattice<T,DESCRIPTOR>& sL, UnitConverter<T,DESCRIPTOR> const& conv,
    SuperGeometry<T,2>& sg, const std::array<T,2>& Xref,
    const AABB& bb, T physTime,
    bool collectDiag = true)
{
  const T dx  = conv.getPhysDeltaX();
  // In 2D, the Wen momentum exchange requires an extra 1/dx factor compared to
  // 3D (see OpenLB's population_momentum_exchange<T,2,false>::calculate).
  // This is because 2D LBM populations have different dimensional scaling.
  const T f2p = conv.getConversionFactorForce() / dx;  // lattice → physical [N/m] (2D force)
  const T dA  = collectDiag ? dx*dx : T(0);       // area element

  // Threshold: cells with sf above this are considered part of the solid body
  constexpr T sfThreshSolid = T(1e-5);
  // Both-interior threshold: skip population pair if BOTH cells are deep interior
  constexpr T sfDeepInterior = T(1) - T(1e-3);

  Vector<T,2> Ff{0,0};
  T Tf = 0, sUx = 0, sUy = 0, sUsx = 0, sUsy = 0;
  T Vs = 0;

  auto& lb = sL.getLoadBalancer();
  for (int iC = 0; iC < lb.size(); ++iC) {
    int ixL,ixH,iyL,iyH;
    if (!aabbToBlockRange(sg, iC, bb, ixL,ixH,iyL,iyH)) continue;
    auto& blk = sL.getBlock(iC);
    auto& bg  = sg.getBlockGeometry(iC);
    const int bnx = blk.getNx(), bny = blk.getNy();
    Vector<T,2> orig;  bg.getPhysR(orig, {0,0});
    const T ox = orig[0], oy = orig[1];

    for (int iX=ixL; iX<ixH; ++iX)
    for (int iY=iyL; iY<iyH; ++iY) {
      if (bg.getMaterial(iX,iY) != 1) continue;
      auto cell = blk.get(iX,iY);
      const T phi_inner = cell.template getField<POROSITY>();
      const T sf_inner  = T(1) - phi_inner;
      if (sf_inner <= sfThreshSolid) continue;

      // Solid (particle) velocity at this cell (lattice units)
      const Vector<T,2> uS = cell.template getField<VELOCITY_SOLID>();

      // --- Wen momentum exchange over all population directions (D2Q9) ---
      T dFx = T(0), dFy = T(0);

      for (int iPop = 1; iPop < DESCRIPTOR::q; ++iPop) {
        const int cx = descriptors::c<DESCRIPTOR>(iPop, 0);
        const int cy = descriptors::c<DESCRIPTOR>(iPop, 1);

        // Neighbor cell in direction iPop
        const int nX = iX + cx;
        const int nY = iY + cy;

        // Bounds check
        if (nX < 0 || nX >= bnx || nY < 0 || nY >= bny) continue;

        // Check neighbor solid fraction
        auto cellN = blk.get(nX, nY);
        const T phi_outer = cellN.template getField<POROSITY>();
        const T sf_outer  = T(1) - phi_outer;

        // Skip if both cells are deep interior (no interface here)
        if (sf_inner > sfDeepInterior && sf_outer > sfDeepInterior) continue;

        // Wen (2014) momentum exchange for 2D:
        //   F_d -= f1*(c_d - pVel_d) + f2*(c_d + pVel_d)
        const int iPopOpp = descriptors::opposite<DESCRIPTOR>(iPop);
        const T f1 = cellN[iPop];        // arriving from neighbor
        const T f2 = cell[iPopOpp];      // leaving inner toward neighbor

        dFx -= f1 * (T(cx) - uS[0]) + f2 * (T(cx) + uS[0]);
        dFy -= f1 * (T(cy) - uS[1]) + f2 * (T(cy) + uS[1]);
      }

      // Convert to physical force and accumulate
      dFx *= f2p;  dFy *= f2p;
      Ff[0] += dFx;  Ff[1] += dFy;

      // Torque about body center (scalar Z-component)
      const T rx = ox + iX*dx - Xref[0];
      const T ry = oy + iY*dx - Xref[1];
      Tf += rx*dFy - ry*dFx;

      // Diagnostic accumulators (only when needed — computeRhoU is expensive)
      if (collectDiag) {
        T rho_loc{};  T u_f[DESCRIPTOR::d] = {};
        lbm<DESCRIPTOR>::computeRhoU(cell, rho_loc, u_f);
        sUx  += u_f[0]*sf_inner*dA;  sUy  += u_f[1]*sf_inner*dA;
        sUsx += uS[0]*sf_inner*dA;   sUsy += uS[1]*sf_inner*dA;
        Vs += sf_inner * dA;
      }
    }
  }

  // MPI reduction — force/torque always, diagnostics only when requested
  singleton::mpi().reduceAndBcast(Ff[0], MPI_SUM);
  singleton::mpi().reduceAndBcast(Ff[1], MPI_SUM);
  singleton::mpi().reduceAndBcast(Tf,    MPI_SUM);
  if (collectDiag) {
    singleton::mpi().reduceAndBcast(sUx,  MPI_SUM);
    singleton::mpi().reduceAndBcast(sUy,  MPI_SUM);
    singleton::mpi().reduceAndBcast(sUsx, MPI_SUM);
    singleton::mpi().reduceAndBcast(sUsy, MPI_SUM);
    singleton::mpi().reduceAndBcast(Vs,   MPI_SUM);
  }

  // Wen method already gives force ON the body
  FTVol res;
  res.F = {Ff[0], Ff[1]};
  res.Torque = Tf;
  res.vol = Vs;
  res.m   = bodyDensity * Vs;

  if (Vs > T(0)) {
    const T inv = T(1) / Vs;
    const T l2p = dx / conv.getPhysDeltaT();  // lattice → physical velocity
    res.Uavg[0]     = sUx  * inv * l2p;
    res.Uavg[1]     = sUy  * inv * l2p;
    res.UavgSkel[0] = sUsx * inv * l2p;
    res.UavgSkel[1] = sUsy * inv * l2p;
  }

  // NaN/Inf check
  if (!std::isfinite(res.F[0]) || !std::isfinite(res.F[1]) || !std::isfinite(res.Torque))
    if (singleton::mpi().isMainProcessor())
      std::cerr << "[ERROR] NaN/Inf in force/torque at t=" << physTime << " s\n";

  return res;
}

// ============================================================================
// 3-DOF pose update (Velocity-Verlet, 2D translation + Z rotation)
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
static void updatePose3DOF(
    Pose& P,
    const FTVol& ftv,
    T tPhys, T dt_phys, T dx,
    std::array<T,2>& a_prev_trans,
    T& al_prev_rot,
    T I_zz, T Ravg2, T geoArea,
    T Rmax = T(0))
{
  // --- Translational (2D) ---
  const T m_body     = bodyDensity * geoArea;
  const T m_fluid    = physDensity * geoArea;
  const T m_eff_x    = m_body + addedMassCoefTransverse * m_fluid;  // lateral
  const T m_eff_y    = m_body + addedMassCoefAxial      * m_fluid;  // axial

  std::array<T,2> a_curr = {
    m_eff_x > T(0) ? ftv.F[0]/m_eff_x : T(0),
    m_eff_y > T(0) ? ftv.F[1]/m_eff_y : T(0)
  };

  // Velocity-Verlet position: X(n+1) = X(n) + U(n)*dt + 0.5*a(n)*dt²
  const T halfDtSq = T(0.5) * dt_phys * dt_phys;
  P.X = {
    P.X[0] + P.U[0]*dt_phys + a_prev_trans[0]*halfDtSq,
    P.X[1] + P.U[1]*dt_phys + a_prev_trans[1]*halfDtSq
  };

  // Velocity-Verlet velocity: U(n+1) = U(n) + 0.5*(a(n) + a(n+1))*dt
  P.U = {
    P.U[0] + T(0.5)*(a_prev_trans[0]+a_curr[0])*dt_phys,
    P.U[1] + T(0.5)*(a_prev_trans[1]+a_curr[1])*dt_phys
  };

  // Cap velocity (displacement ≤ 0.5*dx per step)
  const T uCap = T(0.5) * dx / dt_phys;
  const T uMag = std::sqrt(P.U[0]*P.U[0] + P.U[1]*P.U[1]);
  if (uMag > uCap) {
    const T fc = uCap / (uMag + T(1e-30));
    P.U = scale2(P.U, fc);
  }

  a_prev_trans = a_curr;

  // --- Rotational (scalar about Z-axis) ---
  // I_zz effective includes fluid added-mass inertia
  const T I_zz_eff = I_zz + addedMassCoefRot * physDensity * geoArea * Ravg2;

  T al_curr = T(0);
  if (I_zz_eff > T(0)) {
    al_curr = ftv.Torque / I_zz_eff;
  }

  // Velocity-Verlet position-level update for angle:
  //   angle(n+1) = angle(n) + omega(n)*dt + 0.5*alpha(n)*dt²
  P.angle += P.omega * dt_phys + T(0.5) * al_prev_rot * dt_phys * dt_phys;
  // Wrap angle to [-π, π]
  P.angle = std::fmod(P.angle + PI_, TWOPI);
  if (P.angle < T(0)) P.angle += TWOPI;
  P.angle -= PI_;

  // Update rotation matrix
  updatePoseRotation(P);

  // Verlet angular velocity update — omega(n+1) = omega(n) + 0.5*(al(n)+al(n+1))*dt
  P.omega += T(0.5)*(al_prev_rot + al_curr)*dt_phys;

  // Cap angular velocity so that the skeleton velocity (omega × Rmax)
  // at the farthest body point stays within the lattice velocity limit.
  if (Rmax > T(0)) {
    const T omegaCap = uCap / Rmax;
    if (std::abs(P.omega) > omegaCap) {
      P.omega = (P.omega > T(0)) ? omegaCap : -omegaCap;
    }
  }

  al_prev_rot = al_curr;
}
