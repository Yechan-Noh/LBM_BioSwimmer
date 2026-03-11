/*
 * fish_geometry_2d.h — 2D body shape, kinematics, domain setup, and porous painting.
 *
 * Requires: olb.h, T, DESCRIPTOR, and global parameters defined in the
 *           main .cpp before this header is included.
 */
#pragma once

// ============================================================================
// 3-DOF Pose (2D translation + rotation about Z)
// ============================================================================
struct Pose {
  std::array<T,2> X;          // center-of-mass position [m] (X, Y)
  std::array<T,2> U;          // translational velocity [m/s]
  T angle;                    // rotation angle about Z-axis [rad]
  T omega;                    // angular velocity about Z [rad/s]
  T cosA, sinA;               // cos(angle), sin(angle) for rotation matrix
};

/// Update rotation (2×2 matrix stored as cosA, sinA)
inline void updatePoseRotation(Pose& P) {
  P.cosA = std::cos(P.angle);
  P.sinA = std::sin(P.angle);
}

// ============================================================================
// Array helpers
// ============================================================================
inline std::array<T,2> scale2(const std::array<T,2>& a, T s) {
  return {a[0]*s, a[1]*s};
}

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
// AABB bounding box (2D)
// ============================================================================
struct AABB { T xLo, yLo, xHi, yHi; };

inline AABB shellBoundingBox(const Pose& P, T Ro_max, T lenY, T dx) {
  const T margin = T(5) * dx;  // must exceed deltaR (4*dx) to cover full transition
  const T R_circ = std::sqrt(Ro_max*Ro_max + T(0.25)*lenY*lenY) + margin;
  return { P.X[0]-R_circ, P.X[1]-R_circ,
           P.X[0]+R_circ, P.X[1]+R_circ };
}

inline AABB aabbUnion(const AABB& a, const AABB& b) {
  return { std::min(a.xLo,b.xLo), std::min(a.yLo,b.yLo),
           std::max(a.xHi,b.xHi), std::max(a.yHi,b.yHi) };
}

/// Map AABB to block-local index range; returns false if no overlap.
inline bool aabbToBlockRange(const SuperGeometry<T,2>& sg, int iC, const AABB& bb,
                             int& ixL, int& ixH, int& iyL, int& iyH)
{
  auto& bg = sg.getBlockGeometry(iC);
  Vector<T,2> o;  bg.getPhysR(o, {0,0});
  const T inv = T(1) / bg.getDeltaR();
  ixL = std::max(0, (int)std::floor((bb.xLo-o[0])*inv));
  iyL = std::max(0, (int)std::floor((bb.yLo-o[1])*inv));
  ixH = std::min(bg.getNx(), (int)std::ceil((bb.xHi-o[0])*inv) + 1);
  iyH = std::min(bg.getNy(), (int)std::ceil((bb.yHi-o[1])*inv) + 1);
  return (ixL < ixH && iyL < iyH);
}

// ============================================================================
// NACA 00xx half-thickness (half-width at axial station xi)
// ============================================================================
inline T nacaHalfThickness(T xi, T Ly, T tc) {
  if (xi <= T(0) || xi >= T(1)) return T(0);
  const T sqx = std::sqrt(xi);
  return Ly * (tc / T(0.2)) * (T(0.2969)*sqx - T(0.1260)*xi
                               - T(0.3516)*xi*xi + T(0.2843)*xi*xi*xi
                               - T(0.1015)*xi*xi*xi*xi);
}

// ============================================================================
// NACA 00xx cross-section properties by numerical integration
// ============================================================================

/// Compute the cross-sectional area of the NACA profile (2D: area = 2 * ∫ h(xi) dy).
/// Uses composite Simpson's rule with nSeg intervals.
inline T nacaCrossSectionArea(T Ly, T tc, int nSeg = 200) {
  // Area = 2 * ∫₀ᴸ h_half(y) dy  =  2 * Ly * ∫₀¹ h_half(xi) dxi
  // But nacaHalfThickness already multiplies by Ly, so:
  //   Area = 2 * ∫₀¹ nacaHalfThickness(xi, Ly, tc) * Ly * dxi
  // Wait — nacaHalfThickness returns h in [m], and y = xi*Ly, dy = Ly*dxi
  // => Area = 2 * ∫₀¹ nacaHalfThickness(xi, Ly, tc) * Ly * dxi
  // No: dy = Ly * dxi, and h(xi) is already in [m].
  // Area = 2 * ∫₀ᴸ h(y) dy = 2 * ∫₀¹ h(xi) * Ly dxi
  if (nSeg % 2 != 0) ++nSeg;
  const T dxi = T(1) / T(nSeg);
  T sum = T(0);
  for (int i = 0; i <= nSeg; ++i) {
    const T xi = T(i) * dxi;
    const T h  = nacaHalfThickness(xi, Ly, tc);
    T w = (i == 0 || i == nSeg) ? T(1) : ((i % 2 == 0) ? T(2) : T(4));
    sum += w * h;
  }
  return T(2) * sum * dxi / T(3) * Ly;
}

/// Compute the second moment of area ∫ x² dA for rotation about the body axis.
/// For a symmetric NACA profile: I_xx = 2 * ∫₀ᴸ ∫₀^h x² dx dy = (2/3) * ∫₀ᴸ h³ dy
/// and I_yy = 2 * ∫₀ᴸ h(y) * y² dy  (where y is measured from center).
/// Returns {I_xx, I_yy} in [m⁴].
inline std::array<T,2> nacaSecondMoments(T Ly, T tc, int nSeg = 200) {
  if (nSeg % 2 != 0) ++nSeg;
  const T dxi = T(1) / T(nSeg);
  T sumIxx = T(0), sumIyy = T(0);
  for (int i = 0; i <= nSeg; ++i) {
    const T xi = T(i) * dxi;
    const T h  = nacaHalfThickness(xi, Ly, tc);
    const T y  = (xi - T(0.5)) * Ly;  // distance from body center
    T w = (i == 0 || i == nSeg) ? T(1) : ((i % 2 == 0) ? T(2) : T(4));
    sumIxx += w * h * h * h;          // ∫ h³ dy for I_xx
    sumIyy += w * h * y * y;          // ∫ h * y² dy for I_yy
  }
  T Ixx = T(2) / T(3) * sumIxx * dxi / T(3) * Ly;
  T Iyy = T(2) * sumIyy * dxi / T(3) * Ly;
  return {Ixx, Iyy};
}

// ============================================================================
// Undulatory kinematics (2D variant)
//
// Carangiform gait from Maertens, Gao & Triantafyllou (2017), JFM 823.
//   h(y,t) = a0 * A(y) * sin(2*pi*(y/lambda - f*t))
//   A(xi)  = 1 + c1*(xi-1) + c2*(xi^2-1),  xi = y_from_nose / L
//
// In 2D: h is lateral displacement (X), body extends along Y.
// ============================================================================
struct FishKinematics {

  static inline T ampEnvelope(T xi, T c1, T c2) {
    return T(1) + c1 * (xi - T(1)) + c2 * (xi*xi - T(1));
  }

  /// Low-level: evaluate centerline displacement xc, ∂x/∂t, and ∂x/∂y.
  static inline void eval(T y_from_nose, T tPhys,
                           T Ly, T A0, T f, T lam, int dir,
                           T c1, T c2,
                           T& xc, T& dxdt, T& dxdy)
  {
    const T xi  = y_from_nose / Ly;
    const T Axi = ampEnvelope(xi, c1, c2);
    const T dAdy = (c1 + T(2)*c2*xi) / Ly;

    const T phase = TWOPI * (dir * y_from_nose / lam - f * tPhys);
    const T sinP  = std::sin(phase);
    const T cosP  = std::cos(phase);

    xc   = Axi * A0 * sinP;
    dxdt = Axi * A0 * (-TWOPI * f) * cosP;
    dxdy = (dAdy * sinP + Axi * (dir * TWOPI / lam) * cosP) * A0;
  }

  /// 2D deformation result: centerline displacement + body-frame velocities.
  struct Result2D {
    T xc;       // centerline lateral displacement (body-X) — for distance calc
    T uDb_x;    // body-frame deformation velocity, lateral (dominant)
    T uDb_y;    // body-frame deformation velocity, axial (tangential correction)
  };

  /// Evaluate deformation kinematics in the body frame (2D).
  ///
  /// Returns centerline displacement xc (needed for distance-from-surface
  /// calculation) plus body-frame velocity components.
  /// In 2D:
  ///   uDb_x = dxdt    (lateral wave velocity — dominant mode)
  ///   uDb_y = uy_tan  (tangential/axial correction from area conservation)
  static inline Result2D evalDeformation(
      T y_from_nose, T tPhys,
      T Ly, T A0, T f, T lam, int dir,
      T c1, T c2,
      T tangentialGain_, T eps_reg_)
  {
    T xc, dxdt, dxdy;
    eval(y_from_nose, tPhys, Ly, A0, f, lam, dir, c1, c2, xc, dxdt, dxdy);

    // Tangential (axial) velocity from area-conservation argument:
    //   uy_tan = -tangentialGain * (dxdt * dxdy) / (dxdy² + eps_reg)
    const T uy_tan = tangentialGain_ * (-(dxdt * dxdy) / (dxdy*dxdy + eps_reg_));

    return { xc, dxdt, uy_tan };
  }
};

// ============================================================================
// Reset porous fields
// ============================================================================

/// Reset porous fields within an AABB (used for incremental repaint).
static void resetPorousBB(SuperLattice<T,DESCRIPTOR>& sL,
                          SuperGeometry<T,2>& sg, const AABB& bb)
{
  auto& lb = sL.getLoadBalancer();
  for (int iC = 0; iC < lb.size(); ++iC) {
    int ixL,ixH,iyL,iyH;
    if (!aabbToBlockRange(sg, iC, bb, ixL,ixH,iyL,iyH)) continue;
    auto& blk = sL.getBlock(iC);
    auto& bg  = sg.getBlockGeometry(iC);
    for (int iX=ixL; iX<ixH; ++iX)
    for (int iY=iyL; iY<iyH; ++iY) {
      if (bg.getMaterial(iX,iY) != 1) continue;
      auto c = blk.get(iX,iY);
      c.template setField<POROSITY>(T(1));
      c.template setField<VELOCITY_SOLID>(Vector<T,2>{T(0),T(0)});
    }
  }
}

/// Reset porous fields on the entire fluid domain (first time step).
static void resetPorousFull(SuperLattice<T,DESCRIPTOR>& sL, SuperGeometry<T,2>& sg) {
  AnalyticalConst2D<T,T> one(1.);
  sL.defineField<POROSITY>(sg, 1, one);
  auto& lb = sL.getLoadBalancer();
  for (int iC = 0; iC < lb.size(); ++iC) {
    auto& blk = sL.getBlock(iC);
    auto& bg  = sg.getBlockGeometry(iC);
    int nx = blk.getNx(), ny = blk.getNy();
    for (int iX=0; iX<nx; ++iX)
    for (int iY=0; iY<ny; ++iY) {
      if (bg.getMaterial(iX,iY) != 1) continue;
      blk.get(iX,iY).template setField<VELOCITY_SOLID>(Vector<T,2>{T(0),T(0)});
    }
  }
}

// ============================================================================
// Painter: set porosity and skeleton velocity on lattice nodes
// ============================================================================
static AABB  g_prevBB = {0,0,0,0};
static bool  g_prevBB_valid = false;

static void paintShell(
    SuperLattice<T,DESCRIPTOR>& sL,
    UnitConverter<T,DESCRIPTOR> const& conv,
    SuperGeometry<T,2>& sg,
    const Pose& P, T tPhys,
    T lenY, T tc, T A0, T fHz, T lam, int dir,
    T c1, T c2,
    T phiS,
    T Ro_max)
{
  const T dx = conv.getPhysDeltaX();
  // Radial transition width: controls how many cells span the solid→fluid
  // porosity gradient. 4*dx spreads the transition over ~4 cells.
  const T deltaY = T(2)*dx, deltaR = T(4)*dx;
  const T yL = -lenY * T(0.5), yR = +lenY * T(0.5);

  // Reset porous fields in the union of previous and current bounding boxes
  AABB curBB = shellBoundingBox(P, Ro_max, lenY, dx);
  if (g_prevBB_valid)
    resetPorousBB(sL, sg, aabbUnion(g_prevBB, curBB));
  else
    resetPorousFull(sL, sg);
  g_prevBB = curBB;  g_prevBB_valid = true;

  const T sRamp    = smoothRamp(tPhys, motionStartTime, rampDuration);
  // Regularizer for tangential velocity denominator (dxdy^2 + eps_reg).
  const T maxSlope = TWOPI * A0 / lam;
  const T eps_reg  = std::max<T>(T(1e-12), T(0.01) * maxSlope * maxSlope);
  const T phys2lat = conv.getPhysDeltaT() / dx;
  const T Ro_outer2 = (Ro_max + deltaR) * (Ro_max + deltaR);
  const T capSq     = uMaxLatticeCap * uMaxLatticeCap;
  static bool warnedCap = false;

  // 2D rotation: body → world
  // Body frame (bx, by) from world frame (dx, dy):
  //   bx =  cosA*dx + sinA*dy
  //   by = -sinA*dx + cosA*dy
  // Rotation of vector v_body to world: v_w = R @ v_b
  //   vx_w =  cosA*vx_b - sinA*vy_b
  //   vy_w =  sinA*vx_b + cosA*vy_b

  auto& lb = sL.getLoadBalancer();
  for (int iC = 0; iC < lb.size(); ++iC) {
    int ixL,ixH,iyL,iyH;
    if (!aabbToBlockRange(sg, iC, curBB, ixL,ixH,iyL,iyH)) continue;

    auto& blk = sL.getBlock(iC);
    auto& bg  = sg.getBlockGeometry(iC);
    Vector<T,2> orig;  bg.getPhysR(orig, {0,0});
    const T ox = orig[0], oy = orig[1];

    for (int iX = ixL; iX < ixH; ++iX) {
      const T dwx = ox + iX*dx - P.X[0];

    for (int iY = iyL; iY < iyH; ++iY) {
      if (bg.getMaterial(iX,iY) != 1) continue;

      // World-frame displacement from body center
      const T dwy = oy + iY*dx - P.X[1];

      // Transform to body frame (2D rotation inverse)
      const T bx =  P.cosA*dwx + P.sinA*dwy;
      const T by = -P.sinA*dwx + P.cosA*dwy;

      const T y_from_nose = by + T(0.5)*lenY;
      const T xi = y_from_nose / lenY;

      const T hHalf = nacaHalfThickness(xi, lenY, tc);

      // Deformation kinematics: centerline displacement + body-frame velocity
      auto def = FishKinematics::evalDeformation(
          y_from_nose, tPhys, lenY, A0, fHz, lam, dir,
          c1, c2, tangentialGain, eps_reg);

      // Distance from deformed centerline (1D distance in 2D)
      // In body frame, the undulating centerline is displaced to x = xc(y,t)
      const T dx_from_cl = bx - def.xc;
      const T r = std::abs(dx_from_cl);

      if (r*r > Ro_outer2) continue;

      // Porosity profile (smooth transition at body surface)
      const T wOut  = smoothStep01((hHalf + deltaR) - r, deltaR);
      if (wOut <= T(0)) continue;
      const T wY    = std::min(smoothStep01(by - yL, deltaY),
                               smoothStep01(yR - by, deltaY));
      const T wBody = wOut * wY;

      const T phi = (T(1) - wBody) + wBody * phiS;

      // Apply motion ramp to deformation velocity
      const T uDb_x_r = sRamp * def.uDb_x;
      const T uDb_y_r = sRamp * def.uDb_y;

      // Rotate deformation velocity body→world (2×2 rotation)
      const T uDw_x = P.cosA*uDb_x_r - P.sinA*uDb_y_r;
      const T uDw_y = P.sinA*uDb_x_r + P.cosA*uDb_y_r;

      // Rigid-body rotation: omega × r (in 2D: only Z-component of omega)
      // r_world = [dwx, dwy]
      // omega = [0, 0, omega_z]
      // omega × r = [-omega_z * dwy, omega_z * dwx, 0] → (2D projection)
      const T oxr_x = -P.omega * dwy;
      const T oxr_y =  P.omega * dwx;

      // Total skeleton velocity (lattice units)
      T uSx = (P.U[0] + uDw_x + oxr_x) * phys2lat;
      T uSy = (P.U[1] + uDw_y + oxr_y) * phys2lat;

      // Cap lattice velocity for stability
      const T m2 = uSx*uSx + uSy*uSy;
      if (m2 > capSq) {
        const T f = uMaxLatticeCap / std::sqrt(m2);
        uSx *= f;  uSy *= f;
        if (!warnedCap && singleton::mpi().isMainProcessor()) {
          std::cout << "[WARN] skeleton velocity capped at uMax="
                    << uMaxLatticeCap << " (lattice)\n";
          warnedCap = true;
        }
      }

      // Write PSM fields: porosity and solid velocity (lattice units)
      auto cell = blk.get(iX,iY);
      cell.template setField<POROSITY>(phi);
      cell.template setField<VELOCITY_SOLID>(Vector<T,2>{uSx, uSy});
    }
    }
  }
  sL.getCommunicator(stage::PreCollide()).communicate();
}

// ============================================================================
// Geometry and lattice setup
// ============================================================================

// Face indicators: extents and origins for the 4 boundary faces (2D)
static void makeFaceIndicator(int face, T dx,
                              Vector<T,2>& ext, Vector<T,2>& org) {
  switch (face) {
    case 0: ext={dx, lengthY}; org={0., 0.};            break; // X−
    case 1: ext={dx, lengthY}; org={lengthX-dx, 0.};    break; // X+
    case 2: ext={lengthX, dx}; org={0., 0.};            break; // Y−
    case 3: ext={lengthX, dx}; org={0., lengthY-dx};    break; // Y+
  }
}

// Material number for edge cells that need BounceBack
static constexpr int MAT_BB_CORNER = 6;

static void prepareGeometry(UnitConverter<T,DESCRIPTOR> const& converter,
                            SuperGeometry<T,2>& sg)
{
  OstreamManager clout(std::cout, "prepareGeometry");
  const T dx = converter.getPhysDeltaX();

  // Sanity check: paired faces must agree on periodicity.
  // Axis pairs: (0,1)=X, (2,3)=Y.
  for (int ax = 0; ax < 2; ++ax) {
    int fLo = 2*ax, fHi = 2*ax + 1;
    bool pLo = (bcFace[fLo] == BC::PERIODIC);
    bool pHi = (bcFace[fHi] == BC::PERIODIC);
    if (pLo != pHi) {
      if (singleton::mpi().isMainProcessor())
        std::cerr << "[ERROR] Axis " << ax
                  << ": bcFace[" << fLo << "]=" << (pLo ? "PERIODIC" : "non-PERIODIC")
                  << " but bcFace[" << fHi << "]=" << (pHi ? "PERIODIC" : "non-PERIODIC")
                  << ". Both faces of an axis must match. Forcing both to PERIODIC.\n";
      bcFace[fLo] = BC::PERIODIC;
      bcFace[fHi] = BC::PERIODIC;
    }
  }

  sg.rename(0, 1);

  // Step 1: Assign material 2..5 to each non-periodic face
  std::vector<int> activeFaces;
  for (int f = 0; f < 4; ++f) {
    if (bcFace[f] == BC::PERIODIC) continue;
    Vector<T,2> ext, org;
    makeFaceIndicator(f, dx, ext, org);
    IndicatorCuboid2D<T> faceInd(ext, org);
    sg.rename(1, f + 2, faceInd);
    activeFaces.push_back(f);
  }

  // Step 2: Detect edge cells and reassign to BounceBack material.
  bool hasNormalSensitiveBC = false;
  for (int f : activeFaces) {
    if (bcFace[f] == BC::PRESSURE || bcFace[f] == BC::VELOCITY) {
      hasNormalSensitiveBC = true;
      break;
    }
  }

  if (hasNormalSensitiveBC && activeFaces.size() >= 2) {
    for (size_t i = 0; i < activeFaces.size(); ++i) {
      for (size_t j = i + 1; j < activeFaces.size(); ++j) {
        int fi = activeFaces[i], fj = activeFaces[j];
        Vector<T,2> extI, orgI, extJ, orgJ;
        makeFaceIndicator(fi, dx, extI, orgI);
        makeFaceIndicator(fj, dx, extJ, orgJ);
        // Intersection bounds
        Vector<T,2> lo, hi;
        for (int d = 0; d < 2; ++d) {
          lo[d] = std::max(orgI[d], orgJ[d]);
          hi[d] = std::min(orgI[d] + extI[d], orgJ[d] + extJ[d]);
        }
        if (lo[0] < hi[0] && lo[1] < hi[1]) {
          Vector<T,2> isectExt = hi - lo;
          IndicatorCuboid2D<T> isect(isectExt, lo);
          sg.rename(fi + 2, MAT_BB_CORNER, isect);
          sg.rename(fj + 2, MAT_BB_CORNER, isect);
        }
      }
    }
  }

  sg.clean();  sg.innerClean();  sg.checkForErrors();
  sg.getStatistics().print();
  clout << "OK\n";
}

static void prepareLattice(SuperLattice<T,DESCRIPTOR>& sL,
                           UnitConverter<T,DESCRIPTOR> const& conv,
                           SuperGeometry<T,2>& sg)
{
  OstreamManager clout(std::cout, "prepareLattice");
  if (collisionChoice == 2) {
    sL.defineDynamics<SmagoPSMMRTdynamics>(sg, 1);
  } else if (collisionChoice == 1) {
    sL.defineDynamics<SmagoPSMRLBdynamics>(sg, 1);
  } else {
    sL.defineDynamics<SmagoPSMBGKdynamics>(sg, 1);
  }

  // Per-face boundary dynamics
  for (int f = 0; f < 4; ++f) {
    int mat = f + 2;
    switch (bcFace[f]) {
      case BC::WALL:
        boundary::set<boundary::BounceBack>(sL, sg, mat);
        break;
      case BC::PRESSURE:
        boundary::set<boundary::LocalPressure>(sL, sg, mat);
        break;
      case BC::VELOCITY:
        boundary::set<boundary::LocalVelocity>(sL, sg, mat);
        break;
      case BC::PERIODIC:
        break;  // handled by setPeriodicity
    }
  }

  // Edge cells: BounceBack
  {
    bool hasNormalSensitive = false;
    int  nActive = 0;
    for (int f = 0; f < 4; ++f) {
      if (bcFace[f] != BC::PERIODIC) {
        ++nActive;
        if (bcFace[f] == BC::PRESSURE || bcFace[f] == BC::VELOCITY)
          hasNormalSensitive = true;
      }
    }
    if (hasNormalSensitive && nActive >= 2)
      boundary::set<boundary::BounceBack>(sL, sg, MAT_BB_CORNER);
  }

  sL.setParameter<descriptors::OMEGA>(conv.getLatticeRelaxationFrequency());
  sL.setParameter<collision::LES::SMAGORINSKY>(smagoConst);

  auto& comm = sL.getCommunicator(stage::PreCollide());
  comm.requestFields<POROSITY, VELOCITY_SOLID>();
  comm.requestOverlap(sL.getOverlap());
  comm.exchangeRequests();
  clout << "OK\n";
}

static void setBoundaryValues(SuperLattice<T,DESCRIPTOR>& sL,
                              SuperGeometry<T,2>& sg)
{
  AnalyticalConst2D<T,T> one(1.), rho0(1.0), ux(0.), uy(0.);
  AnalyticalComposed2D<T,T> u0(ux, uy);

  // Collect all active material numbers
  std::vector<int> allMats = {0, 1};
  bool hasCornerMat = false;
  for (int f = 0; f < 4; ++f) {
    if (bcFace[f] != BC::PERIODIC) {
      allMats.push_back(f + 2);
      if (bcFace[f] == BC::PRESSURE || bcFace[f] == BC::VELOCITY)
        hasCornerMat = true;
    }
  }
  if (hasCornerMat) allMats.push_back(MAT_BB_CORNER);

  auto all = sg.getMaterialIndicator(std::move(allMats));
  sL.defineField<POROSITY>(all, one);
  sL.defineRhoU(sg, 1, rho0, u0);
  sL.iniEquilibrium(sg, 1, rho0, u0);

  // Per-face initial/boundary values
  for (int f = 0; f < 4; ++f) {
    int mat = f + 2;
    switch (bcFace[f]) {
      case BC::PRESSURE:
        sL.defineRho(sg, mat, rho0);
        sL.iniEquilibrium(sg, mat, rho0, u0);
        break;
      case BC::VELOCITY: {
        AnalyticalConst2D<T,T> uvx(bcVelocity[f][0]),
                               uvy(bcVelocity[f][1]);
        AnalyticalComposed2D<T,T> uBC(uvx, uvy);
        sL.defineU(sg, mat, uBC);
        sL.iniEquilibrium(sg, mat, rho0, uBC);
        break;
      }
      case BC::WALL:
        sL.iniEquilibrium(sg, mat, rho0, u0);
        break;
      case BC::PERIODIC:
        break;
    }
  }

  // Edge cells (BounceBack): initialize equilibrium
  if (hasCornerMat)
    sL.iniEquilibrium(sg, MAT_BB_CORNER, rho0, u0);

  sL.initialize();
}

// ============================================================================
// Placement helpers
// ============================================================================
static std::array<T,2> chooseInitialCenter() {
  if (INIT_POS_MODE == 0) return INIT_POS_M;
  auto clamp01 = [](T v) { return std::min<T>(1, std::max<T>(0, v)); };
  return { clamp01(INIT_POS_FRAC[0]) * lengthX,
           clamp01(INIT_POS_FRAC[1]) * lengthY };
}

static void sanityCheckPlacement(const std::array<T,2>& C, T Ro, T lenY) {
  if (!singleton::mpi().isMainProcessor()) return;
  bool perioY = (bcFace[2]==BC::PERIODIC || bcFace[3]==BC::PERIODIC);
  bool perioX = (bcFace[0]==BC::PERIODIC || bcFace[1]==BC::PERIODIC);
  if (!perioY) {
    T yL = C[1] - 0.5*lenY, yR = C[1] + 0.5*lenY;
    if (yL < 0 || yR > lengthY)
      std::cerr << "[WARN] Body y-extent [" << yL << "," << yR
                << "] exceeds [0," << lengthY << "].\n";
  }
  if (!perioX && (C[0]-Ro < 0 || C[0]+Ro > lengthX))
    std::cerr << "[WARN] Approaches X boundaries.\n";
}
