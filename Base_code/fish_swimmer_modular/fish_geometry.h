/*
 * fish_geometry.h — Body shape, kinematics, domain setup, and porous painting.
 *
 * Requires: olb.h, T, DESCRIPTOR, and global parameters defined in the
 *           main .cpp before this header is included.
 */
#pragma once

// ============================================================================
// 6-DOF Pose
// ============================================================================
struct Pose {
  std::array<T,3> X;          // center-of-mass position [m]
  std::array<T,3> U;          // translational velocity [m/s]
  std::array<T,3> angle;      // Euler angles [rad] (derived from quat)
  std::array<T,3> omega;      // angular velocity [rad/s]
  Vector<T,4>     quat;       // orientation quaternion [x,y,z,w]
  Vector<T,9>     rotMat;     // body → world rotation matrix
  Vector<T,9>     invRotMat;  // world → body rotation matrix
};

/// Update rotation matrices from quaternion; extract Euler angles (ZYX).
inline void updatePoseRotation(Pose& P) {
  eler::qnormalize(P.quat);
  P.rotMat    = eler::computeTransformMatrixFromEulQuat(P.quat);
  P.invRotMat = util::inverseRotation(P.rotMat);

  // Euler angles from rotation matrix (ZYX convention)
  P.angle[1] = std::asin(std::clamp(-P.rotMat[6], T(-1), T(1)));  // pitch
  P.angle[0] = std::atan2(P.rotMat[7], P.rotMat[8]);              // roll
  P.angle[2] = std::atan2(P.rotMat[3], P.rotMat[0]);              // yaw
}

// ============================================================================
// Array helpers
// ============================================================================
inline std::array<T,3> add3(const std::array<T,3>& a, const std::array<T,3>& b) {
  return {a[0]+b[0], a[1]+b[1], a[2]+b[2]};
}
inline std::array<T,3> scale3(const std::array<T,3>& a, T s) {
  return {a[0]*s, a[1]*s, a[2]*s};
}
inline std::array<T,3> scale3(T s, const std::array<T,3>& a) { return scale3(a,s); }

// ============================================================================
// Smooth ramp & step functions
// ============================================================================
inline T smoothRamp(T t, T t0, T tr) {
  if (t <= t0)    return T(0);
  if (tr <= T(0)) return T(1);
  if (t >= t0+tr) return T(1);
  return T(0.5) - T(0.5) * std::cos(PI_ * (t - t0) / tr);
}

inline T smoothStep01(T s, T delta) {
  if (s <= T(0))   return T(0);
  if (s >= delta)  return T(1);
  return T(0.5) - T(0.5) * std::cos(PI_ * s / delta);
}

// ============================================================================
// AABB bounding box
// ============================================================================
struct AABB { T xLo, yLo, zLo, xHi, yHi, zHi; };

inline AABB shellBoundingBox(const Pose& P, T Ro_max, T lenZ, T dx) {
  const T margin = T(3) * dx;
  const T R_circ = std::sqrt(Ro_max*Ro_max + T(0.25)*lenZ*lenZ) + margin;
  return { P.X[0]-R_circ, P.X[1]-R_circ, P.X[2]-R_circ,
           P.X[0]+R_circ, P.X[1]+R_circ, P.X[2]+R_circ };
}

inline AABB aabbUnion(const AABB& a, const AABB& b) {
  return { std::min(a.xLo,b.xLo), std::min(a.yLo,b.yLo), std::min(a.zLo,b.zLo),
           std::max(a.xHi,b.xHi), std::max(a.yHi,b.yHi), std::max(a.zHi,b.zHi) };
}

/// Map AABB to block-local index range; returns false if no overlap.
inline bool aabbToBlockRange(const SuperGeometry<T,3>& sg, int iC, const AABB& bb,
                             int& ixL, int& ixH, int& iyL, int& iyH, int& izL, int& izH)
{
  auto& bg = sg.getBlockGeometry(iC);
  Vector<T,3> o;  bg.getPhysR(o, {0,0,0});
  const T inv = T(1) / bg.getDeltaR();
  ixL = std::max(0, (int)std::floor((bb.xLo-o[0])*inv));
  iyL = std::max(0, (int)std::floor((bb.yLo-o[1])*inv));
  izL = std::max(0, (int)std::floor((bb.zLo-o[2])*inv));
  ixH = std::min(bg.getNx(), (int)std::ceil((bb.xHi-o[0])*inv) + 1);
  iyH = std::min(bg.getNy(), (int)std::ceil((bb.yHi-o[1])*inv) + 1);
  izH = std::min(bg.getNz(), (int)std::ceil((bb.zHi-o[2])*inv) + 1);
  return (ixL < ixH && iyL < iyH && izL < izH);
}

// ============================================================================
// NACA 00xx half-thickness (body-of-revolution radius at axial station xi)
// ============================================================================
inline T nacaHalfThickness(T xi, T Lz, T tc) {
  if (xi <= T(0) || xi >= T(1)) return T(0);
  const T sqx = std::sqrt(xi);
  return Lz * (tc / T(0.2)) * (T(0.2969)*sqx - T(0.1260)*xi
                               - T(0.3516)*xi*xi + T(0.2843)*xi*xi*xi
                               - T(0.1015)*xi*xi*xi*xi);
}

/// Planform half-width (lateral extent at axial station xi).
inline T planformHalfWidth(T xi, T Lz, T ptc) {
  if (xi <= T(0) || xi >= T(1)) return T(0);
  const T sqx = std::sqrt(xi);
  return Lz * (ptc / T(0.2)) * (T(0.2969)*sqx - T(0.1260)*xi
                                 - T(0.3516)*xi*xi + T(0.2843)*xi*xi*xi
                                 - T(0.1015)*xi*xi*xi*xi);
}

// ============================================================================
// Undulatory kinematics
//
// Carangiform gait from Maertens, Gao & Triantafyllou (2017), JFM 823.
//   h(x,t) = a0 * A(x) * sin(2*pi*(x/lambda - f*t))
//   A(xi)  = 1 + c1*(xi-1) + c2*(xi^2-1),  xi = z_from_nose / L
// ============================================================================
struct FishKinematics {

  static inline T ampEnvelope(T xi, T c1, T c2) {
    return T(1) + c1 * (xi - T(1)) + c2 * (xi*xi - T(1));
  }

  /// Evaluate centerline displacement yc, time derivative dydt, and spatial derivative dydz.
  static inline void eval(T z_from_nose, T tPhys,
                           T Lz, T A0, T f, T lam, int dir,
                           T c1, T c2,
                           T& yc, T& dydt, T& dydz)
  {
    const T xi  = z_from_nose / Lz;
    const T Axi = ampEnvelope(xi, c1, c2);
    const T dAdz = (c1 + T(2)*c2*xi) / Lz;

    const T phase = TWOPI * (dir * z_from_nose / lam - f * tPhys);
    const T sinP  = std::sin(phase);
    const T cosP  = std::cos(phase);

    yc   = Axi * A0 * sinP;
    dydt = Axi * A0 * (-TWOPI * f) * cosP;
    dydz = (dAdz * sinP + Axi * (dir * TWOPI / lam) * cosP) * A0;
  }
};

// ============================================================================
// Reset porous fields
// ============================================================================

/// Reset porous fields within an AABB (used for incremental repaint).
static void resetPorousBB(SuperLattice<T,DESCRIPTOR>& sL,
                          SuperGeometry<T,3>& sg, const AABB& bb)
{
  auto& lb = sL.getLoadBalancer();
  for (int iC = 0; iC < lb.size(); ++iC) {
    int ixL,ixH,iyL,iyH,izL,izH;
    if (!aabbToBlockRange(sg, iC, bb, ixL,ixH,iyL,iyH,izL,izH)) continue;
    auto& blk = sL.getBlock(iC);
    auto& bg  = sg.getBlockGeometry(iC);
    for (int iX=ixL; iX<ixH; ++iX)
    for (int iY=iyL; iY<iyH; ++iY)
    for (int iZ=izL; iZ<izH; ++iZ) {
      if (bg.getMaterial(iX,iY,iZ) != 1) continue;
      auto c = blk.get(iX,iY,iZ);
      c.template setField<POROSITY>(T(1));
      c.template setField<VELOCITY_DENOMINATOR>(T(0));
      c.template setField<VELOCITY_NUMERATOR>(Vector<T,3>{T(0),T(0),T(0)});
    }
  }
}

/// Reset porous fields on the entire fluid domain (first time step).
static void resetPorousFull(SuperLattice<T,DESCRIPTOR>& sL, SuperGeometry<T,3>& sg) {
  AnalyticalConst3D<T,T> one(1.), zero(0.);
  sL.defineField<POROSITY>(sg, 1, one);
  sL.defineField<VELOCITY_DENOMINATOR>(sg, 1, zero);
  auto& lb = sL.getLoadBalancer();
  for (int iC = 0; iC < lb.size(); ++iC) {
    auto& blk = sL.getBlock(iC);
    auto& bg  = sg.getBlockGeometry(iC);
    int nx = blk.getNx(), ny = blk.getNy(), nz = blk.getNz();
    for (int iX=0; iX<nx; ++iX)
    for (int iY=0; iY<ny; ++iY)
    for (int iZ=0; iZ<nz; ++iZ) {
      if (bg.getMaterial(iX,iY,iZ) != 1) continue;
      blk.get(iX,iY,iZ).template setField<VELOCITY_NUMERATOR>(Vector<T,3>{T(0),T(0),T(0)});
    }
  }
}

// ============================================================================
// Painter: set porosity and skeleton velocity on lattice nodes
// ============================================================================
static AABB  g_prevBB = {0,0,0,0,0,0};
static bool  g_prevBB_valid = false;

static void paintShell(
    SuperLattice<T,DESCRIPTOR>& sL,
    UnitConverter<T,DESCRIPTOR> const& conv,
    SuperGeometry<T,3>& sg,
    const Pose& P, T tPhys,
    T lenZ, T tc, T A0, T fHz, T lam, int dir,
    T c1, T c2,
    T ptc,
    T phiS, T alpha)
{
  const T dx = conv.getPhysDeltaX();
  const T deltaZ = T(2)*dx, deltaR = T(2)*dx;
  const T zL = -lenZ * T(0.5), zR = +lenZ * T(0.5);

  // Maximum lateral extent (for bounding box)
  const T maxNacaHalf    = nacaHalfThickness(T(0.3), lenZ, tc);
  const T maxPlanfHalf   = planformHalfWidth(T(0.3), lenZ, ptc);
  const T maxCrossExtent = std::max(maxNacaHalf, maxPlanfHalf);
  T Amax = T(0);
  for (int i = 0; i <= 100; ++i) {
    T xi = T(i) / T(100);
    Amax = std::max(Amax, std::abs(FishKinematics::ampEnvelope(xi, c1, c2)));
  }
  const T Ro_max = maxCrossExtent + Amax * A0;

  // Reset porous fields in the union of previous and current bounding boxes
  AABB curBB = shellBoundingBox(P, Ro_max, lenZ, dx);
  if (g_prevBB_valid)
    resetPorousBB(sL, sg, aabbUnion(g_prevBB, curBB));
  else
    resetPorousFull(sL, sg);
  g_prevBB = curBB;  g_prevBB_valid = true;

  const T sRamp    = smoothRamp(tPhys, motionStartTime, rampDuration);
  const T eps_reg  = std::max<T>(T(1e-12),
      T(0.25) * (A0*fHz / (T(2)*lam)) * (A0*fHz / (T(2)*lam)));
  const T phys2lat = conv.getPhysDeltaT() / dx;
  const T Ro_outer2 = (Ro_max + deltaR) * (Ro_max + deltaR);
  const T capSq     = uMaxLatticeCap * uMaxLatticeCap;
  static bool warnedCap = false;

  const auto& iR = P.invRotMat;  // world → body
  const auto& fR = P.rotMat;     // body → world

  auto& lb = sL.getLoadBalancer();
  for (int iC = 0; iC < lb.size(); ++iC) {
    int ixL,ixH,iyL,iyH,izL,izH;
    if (!aabbToBlockRange(sg, iC, curBB, ixL,ixH,iyL,iyH,izL,izH)) continue;

    auto& blk = sL.getBlock(iC);
    auto& bg  = sg.getBlockGeometry(iC);
    Vector<T,3> orig;  bg.getPhysR(orig, {0,0,0});
    const T ox = orig[0], oy = orig[1], oz = orig[2];

    for (int iX = ixL; iX < ixH; ++iX)
    for (int iY = iyL; iY < iyH; ++iY)
    for (int iZ = izL; iZ < izH; ++iZ) {
      if (bg.getMaterial(iX,iY,iZ) != 1) continue;

      // World-frame displacement from body center
      const T dwx = ox + iX*dx - P.X[0];
      const T dwy = oy + iY*dx - P.X[1];
      const T dwz = oz + iZ*dx - P.X[2];

      // Transform to body frame
      const T bx = iR[0]*dwx + iR[1]*dwy + iR[2]*dwz;
      const T by = iR[3]*dwx + iR[4]*dwy + iR[5]*dwz;
      const T bz = iR[6]*dwx + iR[7]*dwy + iR[8]*dwz;

      const T z_from_nose = bz + T(0.5)*lenZ;
      const T xi = z_from_nose / lenZ;

      const T hHalf = nacaHalfThickness(xi, lenZ, tc);

      // Centerline displacement
      T yc, dydt, dydz;
      FishKinematics::eval(z_from_nose, tPhys, lenZ, A0, fHz, lam, dir,
                           c1, c2, yc, dydt, dydz);

      // Elliptical cross-section distance from deformed centerline
      const T dy_from_cl = by - yc;
      const T wHalf = planformHalfWidth(xi, lenZ, ptc);
      const T ar_local = (hHalf > T(1e-14)) ? (wHalf / hHalf) : T(1);
      const T bx_scaled = (ar_local > T(1e-14)) ? (bx / ar_local) : bx;
      const T r2 = bx_scaled*bx_scaled + dy_from_cl*dy_from_cl;
      if (r2 > Ro_outer2) continue;
      const T r = std::sqrt(r2);

      // Porosity profile (smooth transition at body surface)
      const T wOut  = smoothStep01((hHalf + deltaR) - r, deltaR);
      if (wOut <= T(0)) continue;
      const T wZ    = std::min(smoothStep01(bz - zL, deltaZ),
                               smoothStep01(zR - bz, deltaZ));
      const T wBody = wOut * wZ;

      const T phi       = (T(1) - wBody) + wBody * phiS;
      const T solidFrac = std::max<T>(T(0), T(1) - phi);

      // Deformation velocity in body frame
      const T dRdt = T(0);
      T nxb = T(0), nyb = T(0);
      if (r > T(1e-12)) { nxb = bx_scaled/r; nyb = dy_from_cl/r; }

      const T uz_tan  = tangentialGain * (-(dydt * dydz) / (dydz*dydz + eps_reg));
      const T uDb_x   = sRamp * (dRdt * nxb);
      const T uDb_y   = sRamp * (dydt + dRdt * nyb);
      const T uDb_z   = sRamp * uz_tan;

      // Rotate deformation velocity to world frame
      const T uDw_x = fR[0]*uDb_x + fR[1]*uDb_y + fR[2]*uDb_z;
      const T uDw_y = fR[3]*uDb_x + fR[4]*uDb_y + fR[5]*uDb_z;
      const T uDw_z = fR[6]*uDb_x + fR[7]*uDb_y + fR[8]*uDb_z;

      // Rigid-body rotation: omega × r
      const T oxr_x = P.omega[1]*dwz - P.omega[2]*dwy;
      const T oxr_y = P.omega[2]*dwx - P.omega[0]*dwz;
      const T oxr_z = P.omega[0]*dwy - P.omega[1]*dwx;

      // Total skeleton velocity (lattice units)
      T uSx = (P.U[0] + uDw_x + oxr_x) * phys2lat;
      T uSy = (P.U[1] + uDw_y + oxr_y) * phys2lat;
      T uSz = (P.U[2] + uDw_z + oxr_z) * phys2lat;

      // Cap lattice velocity for stability
      const T m2 = uSx*uSx + uSy*uSy + uSz*uSz;
      if (m2 > capSq) {
        const T f = uMaxLatticeCap / std::sqrt(m2);
        uSx *= f;  uSy *= f;  uSz *= f;
        if (!warnedCap && singleton::mpi().isMainProcessor()) {
          std::cout << "[WARN] skeleton velocity capped at uMax="
                    << uMaxLatticeCap << " (lattice)\n";
          warnedCap = true;
        }
      }

      // Write porous fields
      auto cell = blk.get(iX,iY,iZ);
      cell.template setField<POROSITY>(phi);
      const T den = alpha * solidFrac;
      cell.template setField<VELOCITY_DENOMINATOR>(den);
      cell.template setField<VELOCITY_NUMERATOR>(Vector<T,3>{den*uSx, den*uSy, den*uSz});
    }
  }
  sL.getCommunicator(stage::PreCollide()).communicate();
}

// ============================================================================
// Geometry and lattice setup
// ============================================================================
static void prepareGeometry(UnitConverter<T,DESCRIPTOR> const& converter,
                            SuperGeometry<T,3>& sg)
{
  OstreamManager clout(std::cout, "prepareGeometry");
  const T dx = converter.getPhysDeltaX();
  sg.rename(0, 1);

  // Bounce-back walls on X and Y faces
  IndicatorCuboid3D<T> wX0({dx, lengthY, lengthZ}, {0., 0., 0.});
  IndicatorCuboid3D<T> wXL({dx, lengthY, lengthZ}, {lengthX-dx, 0., 0.});
  IndicatorCuboid3D<T> wY0({lengthX, dx, lengthZ}, {0., 0., 0.});
  IndicatorCuboid3D<T> wYL({lengthX, dx, lengthZ}, {0., lengthY-dx, 0.});
  sg.rename(1, 2, wX0);  sg.rename(1, 2, wXL);
  sg.rename(1, 2, wY0);  sg.rename(1, 2, wYL);

  // Inlet/outlet on Z faces (if not periodic)
  if (!PERIODIC_Z) {
    IndicatorCuboid3D<T> inlet ({lengthX, lengthY, dx}, {0., 0., 0.});
    IndicatorCuboid3D<T> outlet({lengthX, lengthY, dx}, {0., 0., lengthZ-dx});
    sg.rename(1, 3, inlet);
    sg.rename(1, 4, outlet);
  }

  sg.clean();  sg.innerClean();  sg.checkForErrors();
  sg.getStatistics().print();
  clout << "OK\n";
}

static void prepareLattice(SuperLattice<T,DESCRIPTOR>& sL,
                           UnitConverter<T,DESCRIPTOR> const& conv,
                           SuperGeometry<T,3>& sg)
{
  OstreamManager clout(std::cout, "prepareLattice");
  sL.defineDynamics<SmagPorousParticleBGKdynamics>(sg, 1);
  boundary::set<boundary::BounceBack>(sL, sg, 2);
  if (!PERIODIC_Z) {
    boundary::set<boundary::LocalPressure>(sL, sg, 3);
    boundary::set<boundary::LocalPressure>(sL, sg, 4);
  }
  sL.setParameter<descriptors::OMEGA>(conv.getLatticeRelaxationFrequency());
  sL.setParameter<collision::LES::SMAGORINSKY>(smagoConst);

  auto& comm = sL.getCommunicator(stage::PreCollide());
  comm.requestFields<POROSITY, VELOCITY_NUMERATOR, VELOCITY_DENOMINATOR>();
  comm.requestOverlap(sL.getOverlap());
  comm.exchangeRequests();
  clout << "OK\n";
}

static void setBoundaryValues(SuperLattice<T,DESCRIPTOR>& sL,
                              SuperGeometry<T,3>& sg)
{
  AnalyticalConst3D<T,T> one(1.), rho0(1.0), ux(0.), uy(0.), uz(0.);
  AnalyticalComposed3D<T,T> u0(ux, uy, uz);
  auto all = PERIODIC_Z ? sg.getMaterialIndicator({0,1,2})
                         : sg.getMaterialIndicator({0,1,2,3,4});
  sL.defineField<POROSITY>(all, one);
  sL.defineRhoU(sg, 1, rho0, u0);
  sL.iniEquilibrium(sg, 1, rho0, u0);
  if (!PERIODIC_Z) {
    sL.defineRho(sg, 3, rho0);  sL.iniEquilibrium(sg, 3, rho0, u0);
    sL.defineRho(sg, 4, rho0);  sL.iniEquilibrium(sg, 4, rho0, u0);
  }
  sL.initialize();
}

// ============================================================================
// Placement helpers
// ============================================================================
static std::array<T,3> chooseInitialCenter() {
  if (INIT_POS_MODE == 0) return INIT_POS_M;
  auto clamp01 = [](T v) { return std::min<T>(1, std::max<T>(0, v)); };
  return { clamp01(INIT_POS_FRAC[0]) * lengthX,
           clamp01(INIT_POS_FRAC[1]) * lengthY,
           clamp01(INIT_POS_FRAC[2]) * lengthZ };
}

static void sanityCheckPlacement(const std::array<T,3>& C, T Ro, T lenZ) {
  if (!PERIODIC_Z) {
    T zL = C[2] - 0.5*lenZ, zR = C[2] + 0.5*lenZ;
    if (zL < 0 || zR > lengthZ)
      std::cerr << "[WARN] Body z-extent [" << zL << "," << zR
                << "] exceeds [0," << lengthZ << "].\n";
  }
  if (C[0]-Ro < 0 || C[0]+Ro > lengthX) std::cerr << "[WARN] Approaches X walls.\n";
  if (C[1]-Ro < 0 || C[1]+Ro > lengthY) std::cerr << "[WARN] Approaches Y walls.\n";
}
