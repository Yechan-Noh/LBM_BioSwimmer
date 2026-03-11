/*
 * fish_engine.h — Core LBM engine.
 *
 * Force/torque extraction from porous fields,
 * 3x3 symmetric matrix inversion for MOI tensor,
 * 6-DOF velocity-Verlet integrator with added mass and under-relaxation.
 *
 * IMPORTANT: This header assumes fish_geometry.h has already been included
 * (for Pose, AABB, aabbToBlockRange, smoothRamp, add3, scale3, etc.)
 */
#pragma once

// ============================================================================
// Force/torque result
// ============================================================================
struct FTVol {
  std::array<T,3> F = {0,0,0}, Torque = {0,0,0};
  std::array<T,3> Uavg = {0,0,0}, UavgSkel = {0,0,0};
  T vol = 0, m = 0;
};

// ============================================================================
// 3x3 symmetric positive-definite inverse (for MOI tensor)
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
// Force / torque extraction from porous fields
// ============================================================================
static FTVol computeForceTorque(
    SuperLattice<T,DESCRIPTOR>& sL, UnitConverter<T,DESCRIPTOR> const& conv,
    SuperGeometry<T,3>& sg, const std::array<T,3>& Xref,
    const AABB& bb, bool doPrint, T physTime)
{
  const T dx = conv.getPhysDeltaX(), dt = conv.getPhysDeltaT();
  const T rhoP = conv.getPhysDensity();
  const T a2f  = rhoP * (dx / (dt*dt));   // lattice accel → phys force density
  const T dV   = dx*dx*dx;

  Vector<T,3> Ff{0,0,0}, Tf{0,0,0}, sU{0,0,0}, sUs{0,0,0};
  T Vs = 0;

  auto& lb = sL.getLoadBalancer();
  for (int iC = 0; iC < lb.size(); ++iC) {
    int ixL,ixH,iyL,iyH,izL,izH;
    if (!aabbToBlockRange(sg, iC, bb, ixL,ixH,iyL,iyH,izL,izH)) continue;
    auto& blk = sL.getBlock(iC);
    auto& bg  = sg.getBlockGeometry(iC);
    Vector<T,3> orig;  bg.getPhysR(orig, {0,0,0});
    const T ox = orig[0], oy = orig[1], oz = orig[2];

    for (int iX=ixL; iX<ixH; ++iX)
    for (int iY=iyL; iY<iyH; ++iY)
    for (int iZ=izL; iZ<izH; ++iZ) {
      if (bg.getMaterial(iX,iY,iZ) != 1) continue;
      auto cell = blk.get(iX,iY,iZ);
      const T den = cell.template getField<VELOCITY_DENOMINATOR>();
      if (den <= T(0)) continue;
      const T phi = cell.template getField<POROSITY>();
      const T sf  = T(1) - phi;  if (sf <= T(1e-12)) continue;

      const Vector<T,3> num = cell.template getField<VELOCITY_NUMERATOR>();
      const Vector<T,3> uS{num[0]/den, num[1]/den, num[2]/den};

      // Raw fluid velocity from populations
      T rho_loc{};  T uA[3] = {0,0,0};
      lbm<DESCRIPTOR>::computeRhoU(cell, rho_loc, uA);

      // Force on fluid = rho * (dx/dt^2) * (1-phi) * (u_s - u) * dV
      const T dFx = a2f * sf * (uS[0]-uA[0]) * dV;
      const T dFy = a2f * sf * (uS[1]-uA[1]) * dV;
      const T dFz = a2f * sf * (uS[2]-uA[2]) * dV;
      Ff[0] += dFx;  Ff[1] += dFy;  Ff[2] += dFz;

      const T rx = ox + iX*dx - Xref[0];
      const T ry = oy + iY*dx - Xref[1];
      const T rz = oz + iZ*dx - Xref[2];
      Tf[0] += ry*dFz - rz*dFy;
      Tf[1] += rz*dFx - rx*dFz;
      Tf[2] += rx*dFy - ry*dFx;

      sU[0]  += uA[0]*sf*dV;  sU[1]  += uA[1]*sf*dV;  sU[2]  += uA[2]*sf*dV;
      sUs[0] += uS[0]*sf*dV;  sUs[1] += uS[1]*sf*dV;  sUs[2] += uS[2]*sf*dV;
      Vs += sf * dV;
    }
  }

  // MPI reduction
  for (int d = 0; d < 3; ++d) {
    singleton::mpi().reduceAndBcast(Ff[d],  MPI_SUM);
    singleton::mpi().reduceAndBcast(Tf[d],  MPI_SUM);
    singleton::mpi().reduceAndBcast(sU[d],  MPI_SUM);
    singleton::mpi().reduceAndBcast(sUs[d], MPI_SUM);
  }
  singleton::mpi().reduceAndBcast(Vs, MPI_SUM);

  // Force on body = -(force on fluid)
  FTVol res;
  res.F      = {-Ff[0], -Ff[1], -Ff[2]};
  res.Torque = {-Tf[0], -Tf[1], -Tf[2]};
  res.vol = Vs;
  res.m   = physDensity * Vs;

  if (Vs > T(0)) {
    const T inv = T(1) / Vs;
    const T l2p = dx / conv.getPhysDeltaT();  // lattice vel → phys vel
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
// 6-DOF pose update (velocity-Verlet + under-relaxation)
// ============================================================================
static void updatePose6DOF(
    Pose& P,
    const FTVol& ftv,
    T tPhys, T dt_phys, T dx,
    std::array<T,3>& F_prev, std::array<T,3>& T_prev,
    T mofi_xx, T mofi_yy, T mofi_zz, T Ravg2,
    T poseRelax)
{
  const T sRamp = smoothRamp(tPhys, motionStartTime, rampDuration);

  // --- Translational ---
  const T m_body     = bodyDensity * ftv.vol;
  const T m_fluid    = physDensity * ftv.vol;
  const T m_eff_xy   = m_body + addedMassCoefTransverse * m_fluid;
  const T m_eff_z    = m_body + addedMassCoefAxial      * m_fluid;

  std::array<T,3> F_ramp = {sRamp*ftv.F[0], sRamp*ftv.F[1], sRamp*ftv.F[2]};

  std::array<T,3> a_curr = {
    m_eff_xy > T(0) ? F_ramp[0]/m_eff_xy : T(0),
    m_eff_xy > T(0) ? F_ramp[1]/m_eff_xy : T(0),
    m_eff_z  > T(0) ? F_ramp[2]/m_eff_z  : T(0)
  };
  std::array<T,3> a_prev = {
    m_eff_xy > T(0) ? F_prev[0]/m_eff_xy : T(0),
    m_eff_xy > T(0) ? F_prev[1]/m_eff_xy : T(0),
    m_eff_z  > T(0) ? F_prev[2]/m_eff_z  : T(0)
  };

  // Position update (Verlet step 1)
  std::array<T,3> dX = {
    P.U[0]*dt_phys + T(0.5)*a_curr[0]*dt_phys*dt_phys,
    P.U[1]*dt_phys + T(0.5)*a_curr[1]*dt_phys*dt_phys,
    P.U[2]*dt_phys + T(0.5)*a_curr[2]*dt_phys*dt_phys
  };
  const T dxCap = (T)0.5 * dx;
  const T dXm   = std::sqrt(dX[0]*dX[0] + dX[1]*dX[1] + dX[2]*dX[2]);
  if (dXm > dxCap) { const T fc = dxCap/(dXm+T(1e-30)); dX = scale3(dX, fc); }
  P.X = add3(P.X, dX);

  // Velocity update (Verlet step 2 + under-relaxation)
  std::array<T,3> U_raw = {
    P.U[0] + T(0.5)*(a_prev[0]+a_curr[0])*dt_phys,
    P.U[1] + T(0.5)*(a_prev[1]+a_curr[1])*dt_phys,
    P.U[2] + T(0.5)*(a_prev[2]+a_curr[2])*dt_phys
  };
  P.U = {
    poseRelax*U_raw[0] + (T(1)-poseRelax)*P.U[0],
    poseRelax*U_raw[1] + (T(1)-poseRelax)*P.U[1],
    poseRelax*U_raw[2] + (T(1)-poseRelax)*P.U[2]
  };
  if (dXm > dxCap) P.U = scale3(dX, T(1)/dt_phys);

  F_prev = F_ramp;

  // --- Rotational ---
  Vector<T,3> mofi_p{mofi_xx, mofi_yy, mofi_zz};
  Matrix<T,3,3> I_w = util::rotateMofi(mofi_p, P.rotMat);
  I_w[0][0] += addedMassCoefRotTransverse * physDensity * ftv.vol * Ravg2;
  I_w[1][1] += addedMassCoefRotTransverse * physDensity * ftv.vol * Ravg2;
  I_w[2][2] += addedMassCoefRotAxial      * physDensity * ftv.vol * Ravg2;

  Sym3x3Inv Iinv(I_w);
  std::array<T,3> T_ramp = {sRamp*ftv.Torque[0], sRamp*ftv.Torque[1], sRamp*ftv.Torque[2]};
  auto al_curr = Iinv.solve(T_ramp);
  auto al_prev = Iinv.solve(T_prev);

  // Angle update (Verlet step 1)
  for (int d = 0; d < 3; ++d)
    P.angle[d] += P.omega[d]*dt_phys + T(0.5)*al_curr[d]*dt_phys*dt_phys;

  // Wrap to [-pi, pi]
  for (int d = 0; d < 3; ++d) {
    P.angle[d] = std::fmod(P.angle[d] + PI_, TWOPI);
    if (P.angle[d] < T(0)) P.angle[d] += TWOPI;
    P.angle[d] -= PI_;
  }

  // Omega update (Verlet step 2 + under-relaxation)
  for (int d = 0; d < 3; ++d) {
    T w_raw = P.omega[d] + T(0.5)*(al_prev[d]+al_curr[d])*dt_phys;
    P.omega[d] = poseRelax*w_raw + (T(1)-poseRelax)*P.omega[d];
  }

  updatePoseRotation(P);
  T_prev = T_ramp;
}
