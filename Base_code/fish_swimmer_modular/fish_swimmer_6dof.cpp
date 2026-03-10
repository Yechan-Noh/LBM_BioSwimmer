/*
 * fish_swimmer_6dof.cpp — 3D undulatory fish swimmer.
 *
 * OpenLB 1.8, HLBM porous penalization, Smagorinsky-BGK, D3Q19.
 * NACA 0012 body of revolution with carangiform undulatory kinematics.
 * 6-DOF velocity-Verlet integrator with quaternion rotation.
 *
 * All user-settable parameters are defined below.
 *
 * Module headers (included in order):
 *   fish_geometry.h — Body shape, kinematics, painter, domain setup
 *   fish_engine.h   — Force/torque extraction, 6-DOF integrator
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
#include "functors/lattice/turbulentF3D.h"
#include <iomanip>
#include <fstream>
#include <sstream>
#include <list>
#include "particles/functions/eulerRotation.h"

using namespace olb;
using namespace olb::descriptors;
using namespace olb::graphics;
using namespace olb::util;

using T = FLOATING_POINT_TYPE;
using DESCRIPTOR = PorousParticleD3Q19Descriptor;

// ============================================================================
//  Dynamics: Smagorinsky + PorousParticle BGK
// ============================================================================
template<typename T_, typename DESCRIPTOR_, typename MOMENTA_=momenta::BulkTuple>
using SmagPorousParticleBGKdynamics = dynamics::Tuple<
  T_, DESCRIPTOR_,
  MOMENTA_,
  equilibria::SecondOrder,
  collision::SmagorinskyEffectiveOmega<collision::PorousParticle<collision::BGK>>,
  dynamics::ExposePorousParticleMomenta
>;

// ============================================================================
//  User settings
// ============================================================================

T smagoConst = 0.2;            // Smagorinsky constant

// Simulation control
T     MaTarget   = 0.05;       // target Mach number
int   res        = 1;          // quality multiplier
T     maxPhysT   = 3.0;        // [s] simulation duration
T     iTwrite    = 0.005;       // [s] output interval

// Pose control (runtime: --pose-fixed=0/1)
bool        POSE_FIXED              = false;
constexpr T POSE_UPDATE_START_TIME  = 0.00;  // [s]

// Boundary conditions
constexpr bool PERIODIC_Z = true;
#define WriteVTK

// ============================================================================
//  Physical parameters (SI)
// ============================================================================

// Domain
T lengthX = 0.15, lengthY = 0.15, lengthZ = 0.40;

// Fluid (water at 20 °C)
T physDensity   = 998.2;       // [kg/m³]
T physViscosity = 1.004e-6;    // [m²/s]

// Fish geometry (axis = Z, elliptical cross-section)
T fishLenZ = 0.10;            // [m] body length
T naca_tc  = 0.12;            // NACA thickness ratio (0.12 → NACA 0012)
T planform_tc = 0.12;         // planform thickness ratio

// Undulatory kinematics — Maertens, Gao & Triantafyllou (2017), JFM 823.
//   h(x,t) = a0 * A(x) * sin(2*pi*(x/lambda - f*t))
//   A(xi)  = 1 + c1*(xi-1) + c2*(xi²-1)
T   fishAmp0   = 0.012;       // [m] tail amplitude
T   fishHz     = 2.0;         // [Hz] tail-beat frequency
T   fishLambda = 0.10;        // [m] wavelength (= 1.0*L)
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
T phiSolid   = 1e-6;          // porosity inside solid
T penalAlpha = 200;            // penalization strength (autoset caps dynamically)

// Motion timing
T motionStartTime = 0.00;     // [s]
T rampDuration    = 0.00;     // [s]

// Initial placement
constexpr int INIT_POS_MODE = 1;  // 0 = absolute [m], 1 = domain fractions
std::array<T,3> INIT_POS_M    = { 0.075, 0.075, 0.26  };
std::array<T,3> INIT_POS_FRAC = { 0.50,  0.50,  0.66  };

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
  if (PERIODIC_Z) cuboids.setPeriodicity(Vector<bool,3>{false, false, true});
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
  P.quat  = Vector<T,4>{T(0), T(0), T(0), T(1)};  // identity [x,y,z,w]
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

  Timer<T> timer(maxIt, superGeometry.getStatistics().getNvoxel());
  timer.start();

  std::array<T,3> a_prev_trans = {T(0),T(0),T(0)};
  std::array<T,3> al_prev_rot  = {T(0),T(0),T(0)};

  for (std::size_t iT = 0; iT < maxIt; ++iT) {
    const T tPhys = converter.getPhysTime(iT);

    // Paint porosity and skeleton velocity
    paintShell(sLattice, converter, superGeometry, P, tPhys,
               fishLenZ, naca_tc, fishAmp0, fishHz, fishLambda, fishDirZ,
               envC1, envC2, planform_tc, phiSolid, penalAlpha);

    // Compute forces
    const bool printFT = (iT % stepsWrite == 0);
    const bool needFT  = !POSE_FIXED || printFT;
    FTVol ftv;
    if (needFT) {
      AABB ftBB = shellBoundingBox(P, Ro_max, fishLenZ, dx);
      ftv = computeForceTorque(sLattice, converter, superGeometry, P.X, ftBB, printFT, tPhys);
    }

    // 6-DOF pose update
    if (!POSE_FIXED && tPhys > POSE_UPDATE_START_TIME && ftv.vol > T(0)) {
      updatePose6DOF(P, ftv, tPhys, dt_phys, dx,
                     a_prev_trans, al_prev_rot,
                     mofi_xx, mofi_yy, mofi_zz, Ravg2);
    } else {
      P.U     = {T(0),T(0),T(0)};
      P.omega = {T(0),T(0),T(0)};
      a_prev_trans = {T(0),T(0),T(0)};
      al_prev_rot  = {T(0),T(0),T(0)};
    }

    // Output
    writeOutput(sLattice, converter, (int)iT, timer, P, superGeometry, ftv);
    if (iT % stepsWrite == 0) {
      writeForceTorqueCSV(ftv, tPhys);
      writePoseCSV(P, tPhys);
    }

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
                    << " or increase Smagorinsky (--smago=0.25)\n";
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
