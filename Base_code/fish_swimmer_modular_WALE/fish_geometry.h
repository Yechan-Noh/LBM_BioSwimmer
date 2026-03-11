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
inline std::array<T,3> scale3(const std::array<T,3>& a, T s) {
  return {a[0]*s, a[1]*s, a[2]*s};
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
// AABB bounding box
// ============================================================================
struct AABB { T xLo, yLo, zLo, xHi, yHi, zHi; };

inline AABB shellBoundingBox(const Pose& P, T Ro_max, T lenZ, T dx) {
  const T margin = T(5) * dx;  // must exceed deltaR (4*dx) to cover full transition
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
/// Result of deformation velocity evaluation in the body frame.
/// All three body-frame velocity components are populated so that paintShell
/// can use a full 3×3 rotation to world frame.
struct DeformationResult {
  T yc;       // centerline lateral displacement (body-Y) — for porosity geometry
  T dydz;     // spatial slope dy/dz — needed for porosity geometry
  T uDb_x;    // body-frame deformation velocity, dorso-ventral / radial
  T uDb_y;    // body-frame deformation velocity, lateral (dominant)
  T uDb_z;    // body-frame deformation velocity, axial (tangential correction)
};

struct FishKinematics {

  static inline T ampEnvelope(T xi, T c1, T c2) {
    return T(1) + c1 * (xi - T(1)) + c2 * (xi*xi - T(1));
  }

  /// Low-level: evaluate centerline displacement yc, ∂y/∂t, and ∂y/∂z.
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

  /// Evaluate full 3-DOF deformation velocity in the body frame.
  ///
  /// Assembles all three body-frame velocity components from the undulatory
  /// kinematics.  Currently:
  ///   uDb_x = 0        (no dorso-ventral or radial deformation)
  ///   uDb_y = dydt      (lateral wave velocity — dominant mode)
  ///   uDb_z = uz_tan    (tangential/axial correction from area conservation)
  ///
  /// To add new deformation modes (dorso-ventral bending, radial pulsation,
  /// torsion, etc.), extend this function — paintShell does not need to change.
  static inline DeformationResult evalDeformation(
      T z_from_nose, T tPhys,
      T Lz, T A0, T f, T lam, int dir,
      T c1, T c2,
      T tangentialGain_, T eps_reg_)
  {
    T yc, dydt, dydz;
    eval(z_from_nose, tPhys, Lz, A0, f, lam, dir, c1, c2, yc, dydt, dydz);

    // Tangential (axial) velocity from area-conservation argument:
    //   uz_tan = -tangentialGain * (dydt * dydz) / (dydz² + eps_reg)
    const T uz_tan = tangentialGain_ * (-(dydt * dydz) / (dydz*dydz + eps_reg_));

    DeformationResult res;
    res.yc     = yc;
    res.dydz   = dydz;
    res.uDb_x  = T(0);      // placeholder: dorso-ventral / radial (extend here)
    res.uDb_y  = dydt;      // lateral wave velocity
    res.uDb_z  = uz_tan;    // tangential correction
    return res;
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
      c.template setField<VELOCITY_SOLID>(Vector<T,3>{T(0),T(0),T(0)});
    }
  }
}

/// Reset porous fields on the entire fluid domain (first time step).
static void resetPorousFull(SuperLattice<T,DESCRIPTOR>& sL, SuperGeometry<T,3>& sg) {
  AnalyticalConst3D<T,T> one(1.);
  sL.defineField<POROSITY>(sg, 1, one);
  auto& lb = sL.getLoadBalancer();
  for (int iC = 0; iC < lb.size(); ++iC) {
    auto& blk = sL.getBlock(iC);
    auto& bg  = sg.getBlockGeometry(iC);
    int nx = blk.getNx(), ny = blk.getNy(), nz = blk.getNz();
    for (int iX=0; iX<nx; ++iX)
    for (int iY=0; iY<ny; ++iY)
    for (int iZ=0; iZ<nz; ++iZ) {
      if (bg.getMaterial(iX,iY,iZ) != 1) continue;
      blk.get(iX,iY,iZ).template setField<VELOCITY_SOLID>(Vector<T,3>{T(0),T(0),T(0)});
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
    T phiS,
    T Ro_max)
{
  const T dx = conv.getPhysDeltaX();
  // Radial transition width: controls how many cells span the solid→fluid
  // porosity gradient.  2*dx gives only ~2 cells across the transition,
  // producing visible staircase/jaggedness in vorticity at the body surface.
  // 4*dx spreads the transition over ~4 cells, giving a much smoother
  // porosity gradient and eliminating the jagged artifacts.
  const T deltaZ = T(2)*dx, deltaR = T(4)*dx;
  const T zL = -lenZ * T(0.5), zR = +lenZ * T(0.5);

  // Reset porous fields in the union of previous and current bounding boxes
  AABB curBB = shellBoundingBox(P, Ro_max, lenZ, dx);
  if (g_prevBB_valid)
    resetPorousBB(sL, sg, aabbUnion(g_prevBB, curBB));
  else
    resetPorousFull(sL, sg);
  g_prevBB = curBB;  g_prevBB_valid = true;

  const T sRamp    = smoothRamp(tPhys, motionStartTime, rampDuration);
  // Regularizer for tangential velocity denominator (dydz^2 + eps_reg).
  // Based on the square of the maximum body slope (2*pi*A0/lambda), which is
  // dimensionless — matching dydz.  Factor of 0.01 keeps it small enough to
  // not bias the tangential velocity away from the thin-body limit.
  const T maxSlope = TWOPI * A0 / lam;
  const T eps_reg  = std::max<T>(T(1e-12), T(0.01) * maxSlope * maxSlope);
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

    for (int iX = ixL; iX < ixH; ++iX) {
      // Hoist X-dependent terms out of Y/Z loops
      const T dwx = ox + iX*dx - P.X[0];
      const T bx_part_0 = iR[0]*dwx;  // partial body-frame contributions
      const T by_part_0 = iR[3]*dwx;
      const T bz_part_0 = iR[6]*dwx;

    for (int iY = iyL; iY < iyH; ++iY) {
      // Hoist X+Y-dependent terms out of Z loop
      const T dwy = oy + iY*dx - P.X[1];
      const T bx_part_01 = bx_part_0 + iR[1]*dwy;
      const T by_part_01 = by_part_0 + iR[4]*dwy;
      const T bz_part_01 = bz_part_0 + iR[7]*dwy;

    for (int iZ = izL; iZ < izH; ++iZ) {
      if (bg.getMaterial(iX,iY,iZ) != 1) continue;

      // World-frame displacement from body center
      const T dwz = oz + iZ*dx - P.X[2];

      // Transform to body frame (complete partial sums)
      const T bx = bx_part_01 + iR[2]*dwz;
      const T by = by_part_01 + iR[5]*dwz;
      const T bz = bz_part_01 + iR[8]*dwz;

      const T z_from_nose = bz + T(0.5)*lenZ;
      const T xi = z_from_nose / lenZ;

      const T hHalf = nacaHalfThickness(xi, lenZ, tc);

      // Deformation kinematics: full 3-DOF body-frame velocity
      auto def = FishKinematics::evalDeformation(
          z_from_nose, tPhys, lenZ, A0, fHz, lam, dir,
          c1, c2, tangentialGain, eps_reg);

      // Elliptical cross-section distance from deformed centerline
      const T dy_from_cl = by - def.yc;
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

      // Apply motion ramp to deformation velocity
      const T uDb_x = sRamp * def.uDb_x;
      const T uDb_y = sRamp * def.uDb_y;
      const T uDb_z = sRamp * def.uDb_z;

      // Rotate deformation velocity body→world (full 3×3 rotation)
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

      // Write PSM fields: porosity and solid velocity (lattice units)
      auto cell = blk.get(iX,iY,iZ);
      cell.template setField<POROSITY>(phi);
      cell.template setField<VELOCITY_SOLID>(Vector<T,3>{uSx, uSy, uSz});
    }
    }
    }
  }
  sL.getCommunicator(stage::PreCollide()).communicate();
}

// ============================================================================
// Geometry and lattice setup
// ============================================================================

// Face indicators: extents and origins for the 6 boundary faces
static void makeFaceIndicator(int face, T dx,
                              Vector<T,3>& ext, Vector<T,3>& org) {
  switch (face) {
    case 0: ext={dx, lengthY, lengthZ}; org={0., 0., 0.};            break; // X−
    case 1: ext={dx, lengthY, lengthZ}; org={lengthX-dx, 0., 0.};    break; // X+
    case 2: ext={lengthX, dx, lengthZ}; org={0., 0., 0.};            break; // Y−
    case 3: ext={lengthX, dx, lengthZ}; org={0., lengthY-dx, 0.};    break; // Y+
    case 4: ext={lengthX, lengthY, dx}; org={0., 0., 0.};            break; // Z−
    case 5: ext={lengthX, lengthY, dx}; org={0., 0., lengthZ-dx};    break; // Z+
  }
}

// Material number for edge/corner cells that need BounceBack
// (Pressure and Velocity BCs require flat normals; corners/edges are ambiguous)
static constexpr int MAT_BB_CORNER = 8;

static void prepareGeometry(UnitConverter<T,DESCRIPTOR> const& converter,
                            SuperGeometry<T,3>& sg)
{
  OstreamManager clout(std::cout, "prepareGeometry");
  const T dx = converter.getPhysDeltaX();

  // Sanity check: paired faces must agree on periodicity.
  // Axis pairs: (0,1)=X, (2,3)=Y, (4,5)=Z.
  for (int ax = 0; ax < 3; ++ax) {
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

  // Step 1: Assign material 2..7 to each non-periodic face
  // Build face indicators so we can reuse them for overlap detection
  std::vector<int> activeFaces;
  for (int f = 0; f < 6; ++f) {
    if (bcFace[f] == BC::PERIODIC) continue;
    Vector<T,3> ext, org;
    makeFaceIndicator(f, dx, ext, org);
    IndicatorCuboid3D<T> faceInd(ext, org);
    sg.rename(1, f + 2, faceInd);
    activeFaces.push_back(f);
  }

  // Step 2: Detect edge/corner cells and reassign to BounceBack material.
  // A cell is at an edge/corner if it belongs to the intersection region of
  // two or more non-periodic face indicators.  These cells have ambiguous
  // discrete normals and cause LocalPressure / LocalVelocity to fail.
  // BounceBack needs no normal and works everywhere.
  //
  // We only need this for faces that use Pressure or Velocity BCs.
  // Wall (BounceBack) faces already handle corners natively.
  bool hasNormalSensitiveBC = false;
  for (int f : activeFaces) {
    if (bcFace[f] == BC::PRESSURE || bcFace[f] == BC::VELOCITY) {
      hasNormalSensitiveBC = true;
      break;
    }
  }

  if (hasNormalSensitiveBC && activeFaces.size() >= 2) {
    // For each pair of active non-periodic faces, rename the intersection
    // region to MAT_BB_CORNER.  The intersection of two 1-cell-thick slabs
    // is the edge (or corner if three meet).
    for (size_t i = 0; i < activeFaces.size(); ++i) {
      for (size_t j = i + 1; j < activeFaces.size(); ++j) {
        int fi = activeFaces[i], fj = activeFaces[j];
        // Build intersection indicator (the overlap of two face slabs)
        Vector<T,3> extI, orgI, extJ, orgJ;
        makeFaceIndicator(fi, dx, extI, orgI);
        makeFaceIndicator(fj, dx, extJ, orgJ);
        // Intersection bounds
        Vector<T,3> lo, hi;
        for (int d = 0; d < 3; ++d) {
          lo[d] = std::max(orgI[d], orgJ[d]);
          hi[d] = std::min(orgI[d] + extI[d], orgJ[d] + extJ[d]);
        }
        if (lo[0] < hi[0] && lo[1] < hi[1] && lo[2] < hi[2]) {
          Vector<T,3> isectExt = hi - lo;
          IndicatorCuboid3D<T> isect(isectExt, lo);
          // Rename from whichever face material ended up there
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
                           SuperGeometry<T,3>& sg)
{
  OstreamManager clout(std::cout, "prepareLattice");
  if (collisionChoice == 1) {
    sL.defineDynamics<WalePSMRLBdynamics>(sg, 1);
  } else {
    sL.defineDynamics<WalePSMBGKdynamics>(sg, 1);
  }

  // Per-face boundary dynamics
  for (int f = 0; f < 6; ++f) {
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

  // Edge/corner cells: BounceBack (no discrete normal needed)
  // Only set if corner cells were actually created in prepareGeometry
  {
    bool hasNormalSensitive = false;
    int  nActive = 0;
    for (int f = 0; f < 6; ++f) {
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
                              SuperGeometry<T,3>& sg)
{
  AnalyticalConst3D<T,T> one(1.), rho0(1.0), ux(0.), uy(0.), uz(0.);
  AnalyticalComposed3D<T,T> u0(ux, uy, uz);

  // Collect all active material numbers
  std::vector<int> allMats = {0, 1};
  bool hasCornerMat = false;
  for (int f = 0; f < 6; ++f) {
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
  for (int f = 0; f < 6; ++f) {
    int mat = f + 2;
    switch (bcFace[f]) {
      case BC::PRESSURE:
        sL.defineRho(sg, mat, rho0);
        sL.iniEquilibrium(sg, mat, rho0, u0);
        break;
      case BC::VELOCITY: {
        AnalyticalConst3D<T,T> uvx(bcVelocity[f][0]),
                               uvy(bcVelocity[f][1]),
                               uvz(bcVelocity[f][2]);
        AnalyticalComposed3D<T,T> uBC(uvx, uvy, uvz);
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

  // Edge/corner cells (BounceBack): initialize equilibrium
  if (hasCornerMat)
    sL.iniEquilibrium(sg, MAT_BB_CORNER, rho0, u0);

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
  if (!singleton::mpi().isMainProcessor()) return;
  bool perioZ = (bcFace[4]==BC::PERIODIC || bcFace[5]==BC::PERIODIC);
  bool perioX = (bcFace[0]==BC::PERIODIC || bcFace[1]==BC::PERIODIC);
  bool perioY = (bcFace[2]==BC::PERIODIC || bcFace[3]==BC::PERIODIC);
  if (!perioZ) {
    T zL = C[2] - 0.5*lenZ, zR = C[2] + 0.5*lenZ;
    if (zL < 0 || zR > lengthZ)
      std::cerr << "[WARN] Body z-extent [" << zL << "," << zR
                << "] exceeds [0," << lengthZ << "].\n";
  }
  if (!perioX && (C[0]-Ro < 0 || C[0]+Ro > lengthX))
    std::cerr << "[WARN] Approaches X boundaries.\n";
  if (!perioY && (C[1]-Ro < 0 || C[1]+Ro > lengthY))
    std::cerr << "[WARN] Approaches Y boundaries.\n";
}
