/*
 * fish_swimmer_6dof.cpp — 3D undulatory fish swimmer (WALE + PorousParticle).
 *
 * OpenLB 1.8, PorousParticle collision (WALE), D3Q19.
 * WALE (Wall-Adapting Local Eddy-viscosity) subgrid model replaces
 * standard Smagorinsky — automatically reduces near walls/body surface.
 * Volume penalty force for force/torque computation.
 * NACA 0012 body of revolution with carangiform undulatory kinematics.
 * 6-DOF Velocity-Verlet integrator with Euler angle rotation and under-relaxation.
 *
 * All user-settable parameters are defined below.
 *
 * Module headers (included in order):
 *   fish_geometry.h — Body shape, kinematics, painter, domain setup
 *   fish_engine.h   — Volume penalty force/torque extraction, 6-DOF integrator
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
// turbulentF3D.h no longer needed — StressWale computes gradients inline
#include <iomanip>
#include <fstream>
#include <sstream>

using namespace olb;
using namespace olb::descriptors;
using namespace olb::util;

using T = FLOATING_POINT_TYPE;

// Descriptor: PorousParticle fields (POROSITY, VELOCITY_NUMERATOR, VELOCITY_DENOMINATOR)
using DESCRIPTOR = PorousParticleD3Q19Descriptor;

// ============================================================================
//  Dynamics: WALE + PorousParticle (velocity penalty method)
// ============================================================================
// Stress-based WALE variant: computes eddy viscosity inline from the
// non-equilibrium stress tensor — no external VELO_GRAD field needed.
// Uses S^2 instead of full g^2 = S^2 + Omega^2 for S_d (omits vorticity
// contribution).  Near-body accuracy ~2-3%; see collisionLES.h for details.
// Performance: same as Smagorinsky (~5x faster than functor-based WALE).
//
// PorousParticle enforces the solid body by shifting the fluid velocity
// toward the solid velocity before collision, weighted by (1-phi)*alpha.
//
// Two collision variants:
//   PorousParticle<BGK> — standard BGK collision.  Fast, but acoustic modes
//              (parasitic pressure waves from body oscillation) propagate
//              undamped when tau ≈ 0.5.
//   PorousParticle<RLB> — Regularized LBM collision.  Filters non-hydrodynamic
//              ghost modes each timestep, suppressing parasitic acoustic waves.
//              ~5-10% slower than BGK but dramatically cleaner vorticity fields.
//
// Select via --collision=bgk or --collision=rlb (default: rlb).
template<typename T_, typename DESCRIPTOR_, typename MOMENTA_=momenta::BulkTuple>
using WalePPBGKdynamics = dynamics::Tuple<
  T_, DESCRIPTOR_,
  MOMENTA_,
  equilibria::SecondOrder,
  collision::StressWaleEffectiveOmega<collision::PorousParticle<collision::BGK>>,
  dynamics::ExposePorousParticleMomenta
>;

template<typename T_, typename DESCRIPTOR_, typename MOMENTA_=momenta::BulkTuple>
using WalePPRLBdynamics = dynamics::Tuple<
  T_, DESCRIPTOR_,
  MOMENTA_,
  equilibria::SecondOrder,
  collision::StressWaleEffectiveOmega<collision::PorousParticle<collision::RLB>>,
  dynamics::ExposePorousParticleMomenta
>;

// Collision choice: 0 = BGK, 1 = RLB (default)
int collisionChoice = 1;  // default RLB to suppress acoustic artifacts

// ============================================================================
//  Simulation control — numerical knobs with sensible defaults
// ============================================================================

T     maxPhysT   = 3.0;        // [s] simulation duration (includes ramp-in time)
T     iTwrite    = 0.01;       // [s] output interval

// ============================================================================
//  User physics (SI) — define your physical problem here
// ============================================================================

// Domain
T lengthX = 0.03, lengthY = 0.08, lengthZ = 0.15;

// Fluid (water at 20 °C)
T physDensity   = 998.2;       // [kg/m³]
T physViscosity = 1.004e-6;    // [m²/s]

// Fish geometry (axis = Z, elliptical cross-section)
T fishLenZ = 0.05;            // [m] body length
T naca_tc  = 0.12;            // NACA thickness ratio (0.12 → NACA 0012)
T planform_tc = 0.22;         // planform thickness ratio (wider than NACA for fish-like elliptical cross-section)

// Undulatory kinematics — Maertens, Gao & Triantafyllou (2017), JFM 823.
//   h(x,t) = a0 * A(x) * sin(2*pi*(x/lambda - f*t))
//   A(xi)  = 1 + c1*(xi-1) + c2*(xi²-1)
T   fishAmp0   = 0.005;       // [m] tail amplitude
T   fishHz     = 2.0;         // [Hz] tail-beat frequency
T   fishLambda = 0.05;        // [m] wavelength (= 1.0*L)
int fishDirZ   = +1;          // +1 = wave travels nose → tail

T envC1 = -0.825;             // amplitude envelope coefficients
T envC2 =  1.625;             // A(0)=0.2 (head), A(1)=1.0 (tail)

T tangentialGain = 1.0;       // tangential velocity factor

// Body and added mass
T bodyDensity             = 1050.;  // [kg/m³]
T addedMassCoefTransverse = 1.0;
T addedMassCoefAxial      = 0.15;
T addedMassCoefRotTransverse = 1.0;
T addedMassCoefRotAxial      = 0.0;

// Porous penalization
T phiSolid   = 1e-6;          // porosity inside solid (0 = fully solid)
T penalAlpha = 30;             // penalty strength — autoset may adjust

// Motion timing
T motionStartTime = 0.00;     // [s] body solidification ramp (0→solid over this time)
T rampDuration    = 0.25;     // [s] undulation ramp (starts after motionStartTime)

// Initial placement
constexpr int INIT_POS_MODE = 1;  // 0 = absolute [m], 1 = domain fractions
std::array<T,3> INIT_POS_M    = { 0.02, 0.04, 0.135  };
std::array<T,3> INIT_POS_FRAC = { 0.50,  0.50,  0.75  };

// Pose control (runtime: --pose-fixed=0/1)
bool        POSE_FIXED              = false;
constexpr T POSE_UPDATE_START_TIME  = 0.25;  // [s]

// Boundary conditions — per-face: 0=X−, 1=X+, 2=Y−, 3=Y+, 4=Z−, 5=Z+
enum class BC { WALL, PRESSURE, PERIODIC, VELOCITY };
BC bcFace[6] = { BC::WALL, BC::WALL,             // X−, X+
                 BC::WALL, BC::WALL,             // Y−, Y+
                 BC::PERIODIC, BC::PERIODIC };   // Z−, Z+
// Velocity BC values [m/s] — only used for faces set to VELOCITY
std::array<T,3> bcVelocity[6] = {
  {0,0,0}, {0,0,0}, {0,0,0}, {0,0,0}, {0,0,0}, {0,0,0}
};
#define WriteVTK

// ============================================================================
//  Auto-computed (populated by autoset — do not set manually)
// ============================================================================
T smagoConst = 0.325;         // WALE constant Cw (typical range 0.325–0.5)

// ============================================================================
//  Constants
// ============================================================================
constexpr T uMaxLatticeCap = (T)0.35;

const T PI_   = std::acos(T(-1));
const T TWOPI = T(2) * PI_;

// ============================================================================
//  Module headers (order matters)
// ============================================================================
#include "fish_geometry.h"
#include "fish_engine.h"
#include "fish_io.h"
#include "fish_autoset.h"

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

  // Build domain
  Vector<T,3> origin(0.);
  Vector<T,3> extent(lengthX, lengthY, lengthZ);
  IndicatorCuboid3D<T> box(extent, origin);

#ifdef PARALLEL_MODE_MPI
  CuboidDecomposition3D<T> cuboids(box, dx, singleton::mpi().getSize());
#else
  CuboidDecomposition3D<T> cuboids(box, dx, 1);
#endif
  const bool perioX = (bcFace[0]==BC::PERIODIC || bcFace[1]==BC::PERIODIC);
  const bool perioY = (bcFace[2]==BC::PERIODIC || bcFace[3]==BC::PERIODIC);
  const bool perioZ = (bcFace[4]==BC::PERIODIC || bcFace[5]==BC::PERIODIC);
  if (perioX || perioY || perioZ)
    cuboids.setPeriodicity(Vector<bool,3>{perioX, perioY, perioZ});
  cuboids.print();

  HeuristicLoadBalancer<T> loadBal(cuboids);
  SuperGeometry<T,3> superGeometry(cuboids, loadBal, 4);

  prepareGeometry(converter, superGeometry);
  SuperLattice<T,DESCRIPTOR> sLattice(converter, superGeometry);
  prepareLattice(sLattice, converter, superGeometry);
  setBoundaryValues(sLattice, superGeometry);

  // Initialize pose
  Pose P;
  P.X     = chooseInitialCenter();
  P.U     = {T(0), T(0), T(0)};
  P.angle = {T(0), T(0), T(0)};
  P.omega = {T(0), T(0), T(0)};
  updatePoseRotation(P);

  // Bounding-box geometry
  const T maxNacaHalf    = nacaHalfThickness(T(0.3), fishLenZ, naca_tc);
  const T maxPlanfHalf   = planformHalfWidth(T(0.3), fishLenZ, planform_tc);
  const T maxCrossExtent = std::max(maxNacaHalf, maxPlanfHalf);
  T Amax = T(0);
  for (int i = 0; i <= 100; ++i) {
    T xi = T(i) / T(100);
    Amax = std::max(Amax, std::abs(FishKinematics::ampEnvelope(xi, envC1, envC2)));
  }
  const T Ro_max = maxCrossExtent + Amax * fishAmp0;
  sanityCheckPlacement(P.X, Ro_max, fishLenZ);

  // Moments of inertia (solid triaxial ellipsoid)
  const T a_z   = fishLenZ * T(0.5);
  const T a_y   = maxNacaHalf;
  const T a_x   = maxPlanfHalf;
  const T fishVol  = T(4)/T(3) * PI_ * a_x * a_y * a_z;
  const T fishMass = bodyDensity * fishVol;
  const T Ravg2    = T(0.5) * (a_x*a_x + a_y*a_y);
  const T mofi_xx  = fishMass / T(5) * (a_y*a_y + a_z*a_z);
  const T mofi_yy  = fishMass / T(5) * (a_x*a_x + a_z*a_z);
  const T mofi_zz  = fishMass / T(5) * (a_x*a_x + a_y*a_y);

  // Time loop
  const std::size_t maxIt      = converter.getLatticeTime(maxPhysT);
  const std::size_t stepsWrite = std::max<std::size_t>(1, converter.getLatticeTime(iTwrite));
  const std::size_t stepsDump  = std::max<std::size_t>(1, stepsWrite / 10);

  Timer<T> timer(maxIt, superGeometry.getStatistics().getNvoxel());
  timer.start();

  std::array<T,3> F_prev = {T(0),T(0),T(0)};
  std::array<T,3> T_prev = {T(0),T(0),T(0)};
  const T poseRelax = (T)0.5;

  // -----------------------------------------------------------------------
  // Time loop — PorousParticle coupling order:
  //   1. paintShell           (write porosity & penalty velocity fields)
  //   2. computeForceTorque   (read penalty fields + populations)
  //   3. updatePose6DOF       (Velocity-Verlet integration)
  //   4. output / diagnostics
  //   5. collideAndStream     (StressWale+PorousParticle — inline)
  //
  // Note: PorousParticle force extraction reads VELOCITY_NUMERATOR/DENOMINATOR
  // that paintShell writes, so painting must precede force computation.
  // -----------------------------------------------------------------------
  for (std::size_t iT = 0; iT < maxIt; ++iT) {
    const T tPhys = converter.getPhysTime(iT);

    // --- Step 1: Paint porosity and penalty velocity fields ---
    paintShell(sLattice, converter, superGeometry, P, tPhys,
               fishLenZ, naca_tc, fishAmp0, fishHz, fishLambda, fishDirZ,
               envC1, envC2, planform_tc, phiSolid, penalAlpha);

    // --- Step 2: Compute forces from penalty fields + populations ---
    const bool doDump   = (iT % stepsDump == 0);
    const bool doPrint  = (iT % stepsWrite == 0);
    const bool needFT   = !POSE_FIXED || doDump || doPrint;
    FTVol ftv;
    if (needFT) {
      AABB ftBB = shellBoundingBox(P, Ro_max, fishLenZ, dx);
      ftv = computeForceTorque(sLattice, converter, superGeometry, P.X, ftBB, doPrint, tPhys);
    }

    // --- Step 3: 6-DOF pose update (Velocity-Verlet + under-relaxation) ---
    if (!POSE_FIXED && tPhys > POSE_UPDATE_START_TIME && ftv.vol > T(0)) {
      updatePose6DOF(P, ftv, tPhys, dt_phys, dx,
                     F_prev, T_prev,
                     mofi_xx, mofi_yy, mofi_zz, Ravg2,
                     poseRelax);
    } else {
      P.U     = {T(0),T(0),T(0)};
      P.omega = {T(0),T(0),T(0)};
      F_prev  = {T(0),T(0),T(0)};
      T_prev  = {T(0),T(0),T(0)};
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

    // --- Step 5: Collision and streaming (StressWale+PorousParticle) ---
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
