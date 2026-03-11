/*
 * fish_swimmer_2d.cpp — 2D undulatory fish swimmer (WALE variant).
 *
 * OpenLB 1.8, PSM collision (Smagorinsky-BGK/RLB/MRT), D2Q9.
 * Standard Smagorinsky subgrid model (SmagorinskyEffectiveOmega).
 * NOTE: WALE (StressWaleEffectiveOmega) is 3D-only in OpenLB 1.8.
 *       ConStrainSmagorinskyEffectiveOmega divides by piNeqNorm (NaN at init).
 * Wen (2014) momentum exchange for force/torque computation (2D variant).
 * NACA 0012 profile body with carangiform undulatory kinematics.
 * 3-DOF integrator (X,Y translation + Z-axis rotation).
 *
 * All user-settable parameters are defined below.
 *
 * Module headers (included in order):
 *   fish_geometry.h — Body shape, kinematics, painter, domain setup
 *   fish_engine.h   — Wen force/torque extraction, 3-DOF integrator
 *   fish_io.h       — VTK, CSV, console output
 *   fish_autoset.h  — Preset selection, parameter computation, CLI parsing
 */

// ============================================================================
//  Includes
// ============================================================================
#include <olb.h>
#include <cmath>
#include <algorithm>
#include <array>
#include <iostream>
#include <string>
#include <iomanip>
#include <fstream>
#include <sstream>

using namespace olb;
using namespace olb::descriptors;
using namespace olb::util;

using T = FLOATING_POINT_TYPE;

// Descriptor: PSM fields + MRT tag for moment-space collision support.
// tag::MRT enables the MRT transformation matrices (M, invM, s, shearIndexes)
// in the descriptor.  BGK and RLB collision operators ignore the tag, so all
// three collision choices (BGK, RLB, MRT) work with the same descriptor.
using DESCRIPTOR = D2Q9<tag::MRT, POROSITY, VELOCITY_SOLID>;

// ============================================================================
//  Dynamics: Smagorinsky + PSM (Partially Saturated Method)
// ============================================================================
// NOTE: OpenLB 1.8's StressWaleEffectiveOmega is 3D-only.  For 2D descriptors
// (TensorVal::n != 6), it returns molecular omega unchanged — no turbulent
// viscosity.
//
// We use SmagorinskyEffectiveOmega (standard Smagorinsky), which:
//   (a) IS 2D-compatible — computes eddy viscosity from |Pi_neq|, no
//       dimension-specific tensor decomposition;
//   (b) is ZERO-SAFE — when piNeqNorm = 0 (e.g. at equilibrium initialization),
//       tauTurb = 0.5*(sqrt(tauMol² + 0) - tauMol) = 0, so omega = omega_mol.
//       ConStrainSmagorinskyEffectiveOmega divides by piNeqNorm → NaN at init.
//
// Three collision variants:
//   PSM<BGK> — standard BGK collision inside PSM.  Fast, but acoustic modes
//              (parasitic pressure waves from body oscillation) propagate
//              undamped when tau ≈ 0.5.
//   PSM<RLB> — Regularized LBM collision inside PSM.  Filters non-hydrodynamic
//              ghost modes each timestep, suppressing parasitic acoustic waves.
//              ~5-10% slower than BGK but dramatically cleaner vorticity fields.
//   PSM<MRT> — Multiple Relaxation Time collision inside PSM.  Relaxes each
//              moment independently: shear moments at physical omega, ghost
//              modes (energy, energy-flux) at their own rates defined in the
//              D2Q9 MRT relaxation vector.  Best stability and cleanest wake
//              structures; ~10-15% slower than BGK.
//
// Select via --collision=bgk, --collision=rlb, or --collision=mrt (default: rlb).
template<typename T_, typename DESCRIPTOR_, typename MOMENTA_=momenta::BulkTuple>
using SmagoPSMBGKdynamics = dynamics::Tuple<
  T_, DESCRIPTOR_,
  MOMENTA_,
  equilibria::SecondOrder,
  collision::SmagorinskyEffectiveOmega<collision::PSM<collision::BGK>>
>;

template<typename T_, typename DESCRIPTOR_, typename MOMENTA_=momenta::BulkTuple>
using SmagoPSMRLBdynamics = dynamics::Tuple<
  T_, DESCRIPTOR_,
  MOMENTA_,
  equilibria::SecondOrder,
  collision::SmagorinskyEffectiveOmega<collision::PSM<collision::RLB>>
>;

template<typename T_, typename DESCRIPTOR_, typename MOMENTA_=momenta::BulkTuple>
using SmagoPSMMRTdynamics = dynamics::Tuple<
  T_, DESCRIPTOR_,
  MOMENTA_,
  equilibria::SecondOrder,
  collision::SmagorinskyEffectiveOmega<collision::PSM<collision::MRT>>
>;

// Collision choice: 0 = BGK, 1 = RLB, 2 = MRT (default: RLB)
int collisionChoice = 2;  // default MRT for best stability and cleanest wake

// ============================================================================
//  Simulation control — numerical knobs with sensible defaults
// ============================================================================

T     maxPhysT   = 5.0;        // [s] simulation duration (includes ramp-in time)
T     iTwrite    = 0.01;       // [s] output interval

// ============================================================================
//  User physics (SI) — define your physical problem here
// ============================================================================

// Domain (2D: X = lateral/undulation, Y = swimming direction)
T lengthX = 0.10, lengthY = 0.25;

// Fluid (water at 20 °C)
T physDensity   = 998.2;       // [kg/m³]
T physViscosity = 1.004e-6;    // [m²/s]

// Fish geometry (axis = Y, NACA profile)
T fishLenY = 0.05;            // [m] body length (along Y-axis)
T naca_tc  = 0.12;            // NACA thickness ratio (0.12 → NACA 0012)

// Undulatory kinematics — Maertens, Gao & Triantafyllou (2017), JFM 823.
//   h(y,t) = a0 * A(y/L) * sin(2*pi*(y/lambda - f*t))
//   A(xi)  = 1 + c1*(xi-1) + c2*(xi²-1)
T   fishAmp0   = 0.005;       // [m] tail amplitude
T   fishHz     = 2.0;         // [Hz] tail-beat frequency
T   fishLambda = 0.05;        // [m] wavelength (= 1.0*L)
int fishDirY   = +1;          // +1 = wave travels nose → tail

T envC1 = -0.825;             // amplitude envelope coefficients
T envC2 =  1.625;             // A(0)=0.2 (head), A(1)=1.0 (tail)

T tangentialGain = 1.0;       // tangential velocity factor

// Body and added mass
T bodyDensity             = 1050.;  // [kg/m³]
T addedMassCoefTransverse = 1.0;   // transverse (lateral to body axis)
T addedMassCoefAxial      = 0.15;  // axial (along body axis)
T addedMassCoefRot        = 1.0;   // rotational about Z-axis

// PSM solid porosity
T phiSolid   = 1e-6;          // porosity inside solid (0 = fully solid)

// Motion timing
T motionStartTime = 0.02;     // [s] body solidification ramp (0→solid over this time)
T rampDuration    = 0.05;     // [s] undulation ramp (starts after motionStartTime)

// Pose control (runtime: --pose-fixed=0/1)
bool        POSE_FIXED              = false;
constexpr T POSE_UPDATE_START_TIME  = 0.07;  // [s]

// Initial placement
constexpr int INIT_POS_MODE = 1;  // 0 = absolute [m], 1 = domain fractions
std::array<T,2> INIT_POS_M    = { 0.02, 0.135  };
std::array<T,2> INIT_POS_FRAC = { 0.50,  0.75  };

// Boundary conditions — per-face: 0=X−, 1=X+, 2=Y−, 3=Y+
enum class BC { WALL, PRESSURE, PERIODIC, VELOCITY };
BC bcFace[4] = { BC::WALL, BC::WALL,             // X− (lateral walls)
                 BC::PERIODIC, BC::PERIODIC };   // Y− Y+ (swimming direction periodic)
// Velocity BC values [m/s] — only used for faces set to VELOCITY
std::array<T,2> bcVelocity[4] = {
  {0,0}, {0,0}, {0,0}, {0,0}
};
#define WriteVTK

// ============================================================================
//  Auto-computed (populated by autoset — do not set manually)
// ============================================================================
T smagoConst = 0.1;           // Smagorinsky constant Cs (WALE is 3D-only in OpenLB 1.8)

// ============================================================================
//  Constants
// ============================================================================
constexpr T uMaxLatticeCap = (T)0.35;

const T PI_   = std::acos(T(-1));
const T TWOPI = T(2) * PI_;

// ============================================================================
//  Module headers (order matters)
// ============================================================================
#include "fish_geometry_2d.h"
#include "fish_engine_2d.h"
#include "fish_io_2d.h"
#include "fish_autoset_2d.h"

// ============================================================================
//  Main
// ============================================================================
int main(int argc, char* argv[])
{
  initialize(&argc, &argv);
  singleton::directories().setOutputDir("./tmp/");
  OstreamManager clout(std::cout, "main");

  applyCliOverrides(argc, argv, motionStartTime, rampDuration);

  // Autoset: preset selection + UnitConverter
  autoset::Result cfg;
  UnitConverterFromResolutionAndLatticeVelocity<T,DESCRIPTOR>* convPtr = nullptr;
  if (!runAutoSetup(argc, argv, cfg, convPtr)) return 0;
  auto& converter = *convPtr;

  const T dx      = converter.getPhysDeltaX();
  const T dt_phys = converter.getPhysDeltaT();

  // Build domain (2D)
  Vector<T,2> origin(0.);
  Vector<T,2> extent(lengthX, lengthY);
  IndicatorCuboid2D<T> box(extent, origin);

#ifdef PARALLEL_MODE_MPI
  CuboidDecomposition2D<T> cuboids(box, dx, singleton::mpi().getSize());
#else
  CuboidDecomposition2D<T> cuboids(box, dx, 1);
#endif
  const bool perioX = (bcFace[0]==BC::PERIODIC || bcFace[1]==BC::PERIODIC);
  const bool perioY = (bcFace[2]==BC::PERIODIC || bcFace[3]==BC::PERIODIC);
  if (perioX || perioY)
    cuboids.setPeriodicity(Vector<bool,2>{perioX, perioY});
  cuboids.print();

  HeuristicLoadBalancer<T> loadBal(cuboids);
  SuperGeometry<T,2> superGeometry(cuboids, loadBal, 2);

  prepareGeometry(converter, superGeometry);
  SuperLattice<T,DESCRIPTOR> sLattice(converter, superGeometry);
  prepareLattice(sLattice, converter, superGeometry);
  setBoundaryValues(sLattice, superGeometry);

  // Initialize pose (2D + rotation)
  Pose P;
  P.X     = chooseInitialCenter();
  P.U     = {T(0), T(0)};
  P.angle = T(0);
  P.omega = T(0);
  updatePoseRotation(P);

  // Bounding-box geometry
  const T maxNacaHalf = nacaHalfThickness(T(0.3), fishLenY, naca_tc);
  T Amax = T(0);
  for (int i = 0; i <= 100; ++i) {
    T xi = T(i) / T(100);
    Amax = std::max(Amax, std::abs(FishKinematics::ampEnvelope(xi, envC1, envC2)));
  }
  const T Ro_max = maxNacaHalf + Amax * fishAmp0;
  sanityCheckPlacement(P.X, Ro_max, fishLenY);

  // Body properties by numerical integration of the actual NACA profile.
  // (Replaces the ellipse approximation, which overestimated area by ~47%.)
  const T fishArea = nacaCrossSectionArea(fishLenY, naca_tc);

  // Second moments of area for moment of inertia:
  //   I_zz = rho * (I_xx + I_yy)  (perpendicular axis theorem in 2D)
  //   where I_xx = (2/3) ∫ h³ dy, I_yy = 2 ∫ h y² dy
  const auto nacaMoments = nacaSecondMoments(fishLenY, naca_tc);
  const T I_zz = bodyDensity * (nacaMoments[0] + nacaMoments[1]);

  // Characteristic R² for rotational added mass: I_zz / (rho * Area)
  const T Ravg2 = (fishArea > T(0)) ? (nacaMoments[0] + nacaMoments[1]) / fishArea : T(0);

  // Time loop
  const std::size_t maxIt      = converter.getLatticeTime(maxPhysT);
  const std::size_t stepsWrite = std::max<std::size_t>(1, converter.getLatticeTime(iTwrite));
  const std::size_t stepsDump  = std::max<std::size_t>(1, stepsWrite / 10);

  Timer<T> timer(maxIt, superGeometry.getStatistics().getNvoxel());
  timer.start();

  std::array<T,2> a_prev_trans = {T(0), T(0)};
  T al_prev_rot  = T(0);

  // -----------------------------------------------------------------------
  // Time loop — OpenLB standard PSM coupling order:
  //   1. computeForceTorque   (from PRE-collision populations)
  //   2. updatePose3DOF       (Velocity-Verlet integration)
  //   3. paintShell           (write porosity & solid velocity)
  //   4. output / diagnostics
  //   5. collideAndStream     (Smagorinsky+PSM — inline, no separate pass)
  // -----------------------------------------------------------------------
  for (std::size_t iT = 0; iT < maxIt; ++iT) {
    const T tPhys = converter.getPhysTime(iT);

    // Startup ramp: gradually fade in the solid body to avoid initial shock.
    // phiSolidEff transitions from 1.0 (fluid) to phiSolid (solid) over motionStartTime.
    const T bodyRamp = (motionStartTime > T(0))
        ? smoothRamp(tPhys, T(0), motionStartTime) : T(1);
    const T phiSolidEff = T(1) - bodyRamp * (T(1) - phiSolid);

    // --- Step 1: Compute forces from PRE-collision populations ---
    const bool doDump   = (iT % stepsDump == 0);
    const bool doPrint  = (iT % stepsWrite == 0);
    const bool needFT   = !POSE_FIXED || doDump || doPrint;
    const bool needDiag = doDump || doPrint;  // collect vol/Uavg for output
    FTVol ftv;
    if (needFT) {
      AABB ftBB = shellBoundingBox(P, Ro_max, fishLenY, dx);
      ftv = computeForceTorque(sLattice, converter, superGeometry, P.X, ftBB, tPhys, needDiag);
    }

    // --- Step 2: 3-DOF pose update (Velocity-Verlet) ---
    const bool doPoseUpdate = !POSE_FIXED && tPhys > POSE_UPDATE_START_TIME && fishArea > T(0);
    if (doPoseUpdate) {
      updatePose3DOF(P, ftv, tPhys, dt_phys, dx,
                     a_prev_trans, al_prev_rot,
                     I_zz, Ravg2, fishArea, Ro_max);
    } else {
      P.U     = {T(0), T(0)};
      P.omega = T(0);
      a_prev_trans = {T(0), T(0)};
      al_prev_rot  = T(0);
    }

    // --- Debug: print force and pose update status at early time ---
    if (singleton::mpi().isMainProcessor() && (iT < 5 || iT % stepsWrite == 0)) {
      std::cout << "[DBG] iT=" << iT << " t=" << tPhys
                << " bodyRamp=" << bodyRamp << " phiSolidEff=" << phiSolidEff
                << " F=(" << ftv.F[0] << "," << ftv.F[1] << ")"
                << " Tz=" << ftv.Torque
                << " vol=" << ftv.vol
                << " poseUpdate=" << doPoseUpdate
                << " pos=(" << P.X[0] << "," << P.X[1] << ")"
                << " U=(" << P.U[0] << "," << P.U[1] << ")\n";
    }

    // --- Step 3: Paint porosity and skeleton velocity ---
    paintShell(sLattice, converter, superGeometry, P, tPhys,
               fishLenY, naca_tc, fishAmp0, fishHz, fishLambda, fishDirY,
               envC1, envC2, phiSolidEff, Ro_max);

    // --- Debug: verify porosity is being painted (first step only) ---
    if (iT == 0 && singleton::mpi().isMainProcessor()) {
      int nSolid = 0, nTotal = 0;
      T minPhi = T(2), maxUs = T(0);
      auto& lb2 = sLattice.getLoadBalancer();
      for (int iC = 0; iC < lb2.size(); ++iC) {
        auto& blk2 = sLattice.getBlock(iC);
        auto& bg2 = superGeometry.getBlockGeometry(iC);
        for (int iX=0; iX<blk2.getNx(); ++iX)
        for (int iY=0; iY<blk2.getNy(); ++iY) {
          if (bg2.getMaterial(iX,iY) != 1) continue;
          ++nTotal;
          auto c2 = blk2.get(iX,iY);
          T phi = c2.template getField<POROSITY>();
          auto uSv = c2.template getField<VELOCITY_SOLID>();
          if (phi < T(0.999)) { ++nSolid; minPhi = std::min(minPhi, phi); }
          T umag = std::sqrt(uSv[0]*uSv[0] + uSv[1]*uSv[1]);
          maxUs = std::max(maxUs, umag);
        }
      }
      std::cout << "[DBG] After paintShell(iT=0): nSolid=" << nSolid
                << "/" << nTotal << " minPhi=" << minPhi
                << " maxUs(lattice)=" << maxUs << "\n";
    }

    // --- Step 4: Output ---
    // VTK + console output (at stepsWrite frequency)
    writeOutput(sLattice, converter, (int)iT, timer, P, superGeometry, ftv);

    // Data dump: force, torque, pose, flow stats (at 10× VTK frequency)
    if (doDump) {
      const T maxCFL = sLattice.getStatistics().getMaxU();
      const T avgRho = sLattice.getStatistics().getAverageRho();
      writeDumpTxt(ftv, P, tPhys, maxCFL, avgRho);
    }

    // --- Step 5: Collision and streaming (Smagorinsky+PSM — inline) ---
    sLattice.collideAndStream();

    // Instability detection
    if (iT % stepsWrite == 0) {
      const T maxU = sLattice.getStatistics().getMaxU();
      const T avgR = sLattice.getStatistics().getAverageRho();
      if (!std::isfinite(maxU) || !std::isfinite(avgR) || maxU > T(0.5)) {
        if (singleton::mpi().isMainProcessor()) {
          std::cerr << "\n[ABORT] Simulation unstable at step " << iT
                    << " (t=" << converter.getPhysTime(iT) << " s):"
                    << " maxU=" << maxU << ", avgRho=" << avgR << "\n"
                    << "  Try: increase nu (--nu), lower freq (--freq),"
                    << " or use a finer preset (BALANCED/ACCURATE)\n";
        }
        break;
      }
    }
  }

  timer.stop();
  timer.printSummary();

  delete convPtr;
  return 0;
}
