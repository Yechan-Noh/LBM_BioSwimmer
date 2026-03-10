/*  undulatingPlate3d.cpp
 *
 *  Deforming thin plate with prescribed sinusoid using HLBM two-way coupling.
 *  Non-periodic Z with Velocity-Inlet (mat=3) and Pressure-Outlet (mat=4).
 *  - Create particles once; update kinematics in-place each step.
 *  - Use correct <GROUP,FIELD> getField/setField (OpenLB 1.8 style).
 *  - Store orientation & angular velocity in radians.
 *  - No physical z-extent overlap between slices (standard centers).
 */

#include <olb.h>
#include <cmath>
#include <vector>
#include <algorithm>

using namespace olb;
using namespace olb::descriptors;
using namespace olb::graphics;
using namespace olb::util;
using namespace olb::particles;
using namespace olb::particles::dynamics;

using T = FLOATING_POINT_TYPE;

// -------------------- Lattice / particle descriptors -------------------------
using DESCRIPTOR = PorousParticleD3Q19Descriptor;

#ifdef PARALLEL_MODE_MPI
using PARTICLETYPE = ResolvedDecomposedParticle3D;
#else
using PARTICLETYPE = ResolvedParticle3D;
#endif

#define WriteVTK

// -------------------- Discretization / time settings -------------------------
int res = 30;                         // cells along charPhysLength (lengthX)
T const charLatticeVelocity = 0.005;  // keep Mach small
T const maxPhysT = 0.2;               // [s] total simulation time
T const iTwrite  = 0.002;             // [s] output interval

// -------------------- Domain (meters) ----------------------------------------
T const lengthX = 0.01;
T const lengthY = 0.01;
T const lengthZ = 0.02;

// -------------------- Fluid properties (physical units) ----------------------
T const physDensity   = 1000.;   // [kg/m^3]
T const physViscosity = 1e-5;    // [m^2/s] kinematic ν

// -------------------- Characteristic scales ----------------------------------
T const charPhysLength   = lengthX;
T const charPhysVelocity = 0.15;

// -------------------- Plate (resolved particle) ------------------------------
T const plateDensity     = 1000.;    // [kg/m^3]
T const plateLenX        = 0.002;    // [m] span in x
T const plateLenY        = 0.0005;   // [m] thickness in y
T const plateLenZ        = 0.004;    // [m] length along z

Vector<T,3> plateCenter = { lengthX*T(0.5), lengthY*T(0.5), lengthZ*T(0.25) };

// -------------------- Prescribed undulation ----------------------------------
T const waveAmpY   = 0.001;
T const waveLambda = plateLenZ;
T const waveK      = 2.0 / waveLambda;
T const freqHz     = 32.00;
T const phi0       = 0.0;
int const Nslice   = 24;

// -------------------- Slice precompute ---------------------------------------
struct SliceGeom {
  T z;      // slice center along z
  T Ax;     // amplitude envelope at this slice
  T dA_dz;  // derivative of envelope wrt z
};

std::vector<SliceGeom> precomputeSlices() {
  std::vector<SliceGeom> s(Nslice);

  const T L      = plateLenZ;
  const T zMin   = plateCenter[2] - T(0.5)*L;
  const T segLen = L / T(Nslice);

  const T c1 = -T(0.825), c2 = T(1.625);

  for (int i=0; i<Nslice; ++i) {
    const T z = zMin + (T(i) + T(0.5)) * segLen;
    T x = (z - zMin) / L;  if (x<0) x=0; else if (x>1) x=1;

    const T Ax    = T(1) + c1*(x - T(1)) + c2*(x*x - T(1));
    const T dA_dz = (c1 + T(2)*c2*x) / L;

    s[i] = { z, Ax, dA_dz };
  }
  return s;
}

// -------------------- Update one slice (SI units / radians) ------------------
void updateSlice(int iSlice, T tPhys, Particle<T, PARTICLETYPE>& p,
                 const std::vector<SliceGeom>& geom) {
  const T z     = geom[iSlice].z;
  const T Ax    = geom[iSlice].Ax;
  const T dA_dz = geom[iSlice].dA_dz;

  const T phase = T(2.0*M_PI) * (z / waveLambda - freqHz * tPhys) + phi0;
  const T s = std::sin(phase);
  const T c = std::cos(phase);

  const T yc   = plateCenter[1] + waveAmpY * Ax * s;
  const T dYdz = waveAmpY * dA_dz * s + waveAmpY * Ax * c * (T(2.0*M_PI) / waveLambda);

  Vector<T,3> pos = p.template getField<GENERAL, POSITION>();
  pos[1] = yc;
  p.template setField<GENERAL, POSITION>(pos);

  Vector<T,3> ori = p.template getField<SURFACE, ANGLE>();
  ori[0] = std::atan(dYdz);     // radians
  ori[1] = T(0);
  ori[2] = T(0);
  p.template setField<SURFACE, ANGLE>(ori);

  const T twoPiF   = T(2.0*M_PI) * freqHz;
  const T dYdt     = - twoPiF * waveAmpY * Ax * c;
  const T ddYdz_dt = - twoPiF * waveAmpY * ( dA_dz * c - Ax * s * (T(2.0*M_PI) / waveLambda) );
  const T rollDot  = ddYdz_dt / ( T(1) + dYdz * dYdz ); // rad/s

  Vector<T,3> vLin = p.template getField<MOBILITY, VELOCITY>();
  vLin[0] = T(0); vLin[1] = dYdt; vLin[2] = T(0);
  p.template setField<MOBILITY, VELOCITY>(vLin);

  Vector<T,3> vAng = p.template getField<MOBILITY, ANG_VELOCITY>();
  vAng[0] = rollDot;  vAng[1] = T(0);  vAng[2] = T(0);
  p.template setField<MOBILITY, ANG_VELOCITY>(vAng);
}

#ifdef PARALLEL_MODE_MPI
struct ParallelSliceUpdater {
  T tPhys;
  const std::vector<SliceGeom>& geom;
  T zMin, segLen;

  ParallelSliceUpdater(T t, const std::vector<SliceGeom>& g)
    : tPhys(t), geom(g),
      zMin(plateCenter[2] - T(0.5)*plateLenZ),
      segLen(plateLenZ / T(Nslice)) {}

  void operator()(Particle<T, PARTICLETYPE>& p,
                  ParticleSystem<T, PARTICLETYPE>& /*ps*/, int /*globiC*/) const {
    const T z = p.template getField<GENERAL, POSITION>()[2];
    int i = static_cast<int>(std::llround((z - zMin) / segLen - 0.5));
    if (i < 0)         i = 0;
    if (i >= Nslice)   i = Nslice - 1;
    updateSlice(i, tPhys, p, geom);
  }
};
#endif

// -------------------- Geometry: Y walls (2), Z inlet(3)/outlet(4), bulk(1) ---
void prepareGeometry(UnitConverter<T,DESCRIPTOR> const& converter,
                     SuperGeometry<T,3>& superGeometry)
{
  OstreamManager clout(std::cout, "prepareGeometry");
  clout << "Prepare Geometry ..." << std::endl;

  const T dx = converter.getPhysDeltaX();

  // Start: everything as boundary material 2
  superGeometry.rename(0, 2);

  // Bulk fluid (material 1): full X,Z, but trimmed in Y by dx (keeps ±Y as walls=2)
  Vector<T,3> fluidExtend = { lengthX, lengthY - 2*dx, lengthZ };
  Vector<T,3> fluidOrigin = { 0,       dx,             0        };
  IndicatorCuboid3D<T> fluid(fluidExtend, fluidOrigin);
  superGeometry.rename(2, 1, fluid);   // 1 = fluid interior

  // Inlet (material 3): thin slab at z~0, same X, trimmed Y as fluid
  Vector<T,3> inExt = { lengthX, lengthY - 2*dx, 2*dx };
  Vector<T,3> inOrg = { 0,       dx,              0   };
  IndicatorCuboid3D<T> inflow(inExt, inOrg);
  superGeometry.rename(1, 3, inflow);

  // Outlet (material 4): thin slab at z~lengthZ-2*dx .. lengthZ
  Vector<T,3> outExt = { lengthX, lengthY - 2*dx, 2*dx };
  Vector<T,3> outOrg = { 0,       dx,             lengthZ - 2*dx };
  IndicatorCuboid3D<T> outflow(outExt, outOrg);
  superGeometry.rename(1, 4, outflow);

  // Clean / diagnostics
  superGeometry.clean();
  superGeometry.innerClean();
  superGeometry.checkForErrors();
  superGeometry.getStatistics().print();
  clout << "Prepare Geometry ... OK" << std::endl;
}

// -------------------- Lattice: BGK+porosity, Y bounce-back, in/out BCs -------
void prepareLattice(SuperLattice<T, DESCRIPTOR>& sLattice,
                    UnitConverter<T,DESCRIPTOR> const& converter,
                    SuperGeometry<T,3>& superGeometry)
{
  OstreamManager clout(std::cout, "prepareLattice");
  clout << "Prepare Lattice ..." << std::endl;

  const T omega = converter.getLatticeRelaxationFrequency();

  // Bulk dynamics
  sLattice.defineDynamics<PorousParticleBGKdynamics>(superGeometry, 1);

  // Walls (±Y): no-slip
  boundary::set<boundary::BounceBack>(sLattice, superGeometry, 2);

  // Inlet/Outlet BCs (old API like your cylinder3d)
  boundary::set<boundary::InterpolatedVelocity>(sLattice, superGeometry, 3); // inlet
  boundary::set<boundary::InterpolatedPressure>(sLattice, superGeometry, 4); // outlet

  // HLBM communication (porosity & velocity fraction)
  auto& communicator = sLattice.getCommunicator(stage::PostPostProcess());
  communicator.requestFields<POROSITY, VELOCITY_NUMERATOR, VELOCITY_DENOMINATOR>();
  communicator.requestOverlap(sLattice.getOverlap());
  communicator.exchangeRequests();

  // A small halo after collide is helpful for robust BC exchanges
  auto& postCollideComm = sLattice.getCommunicator(stage::PostCollide());
  postCollideComm.requestOverlap(1);
  postCollideComm.exchangeRequests();

  // Initial conditions
  AnalyticalConst3D<T,T> rho0(1.);
  AnalyticalConst3D<T,T> uZero(0.,0.,0.);

  // init bulk and walls/inlet/outlet to rest (rho=1, u=0)
  sLattice.defineRhoU(superGeometry.getMaterialIndicator({1,2,3,4}), rho0, uZero);
  sLattice.iniEquilibrium(superGeometry.getMaterialIndicator({1,2,3,4}), rho0, uZero);

  // Set relaxation
  sLattice.setParameter<descriptors::OMEGA>(omega);
  sLattice.initialize();

  clout << "Prepare Lattice ... OK" << std::endl;
}

// -------------------- Inlet ramp & outlet rho --------------------------------
void setBoundaryValues(SuperLattice<T, DESCRIPTOR>& sLattice,
                       UnitConverter<T,DESCRIPTOR> const& converter,
                       std::size_t iT,
                       SuperGeometry<T,3>& superGeometry)
{
  // Ramp length and update cadence (like cylinder3d)
  const std::size_t iTmaxStart = converter.getLatticeTime(maxPhysT * 0.40);
  const std::size_t iTupdate   = 30;

  if (iT % iTupdate == 0 && iT <= iTmaxStart) {
    // Smooth polynomial ramp from 0 -> 1
    PolynomialStartScale<T,int> startScale((int)iTmaxStart, T(1));
    int itv[1] = { (int)iT };
    T   frac[1] = { T(0) };
    startScale(frac, itv);

    // Target inlet lattice velocity along +Z
    const T uTarget = converter.getCharLatticeVelocity(); // modest, stable
    std::vector<T> uIn(3, T());
    uIn[2] = frac[0] * uTarget;

    // Apply on material 3
    AnalyticalConst3D<T,T> uInlet(uIn);
    sLattice.defineU(superGeometry, 3, uInlet);

    // Outlet pressure (rho=1) stays constant
    AnalyticalConst3D<T,T> rhoOut(1.);
    sLattice.defineRho(superGeometry, 4, rhoOut);

    // Mark we set velocities this step (OpenLB processing context hint)
    sLattice.setProcessingContext<
      Array<momenta::FixedVelocityMomentumGeneric::VELOCITY>>(ProcessingContext::Simulation);
  }
}

// -------------------- Output --------------------------------------------------
void getResults(SuperLattice<T, DESCRIPTOR>& sLattice,
                UnitConverter<T,DESCRIPTOR> const& converter, std::size_t iT,
                SuperGeometry<T,3>& superGeometry, Timer<T>& timer,
                XParticleSystem<T, PARTICLETYPE>& xParticleSystem )
{
#ifdef WriteVTK
  static SuperVTMwriter3D<T> vtkWriter("undulating_plate");
  static bool first = true;

  static SuperLatticePhysVelocity3D<T, DESCRIPTOR>         velocity(sLattice, converter);
  static SuperLatticePhysPressure3D<T, DESCRIPTOR>         pressure(sLattice, converter);
  static SuperLatticePhysExternalPorosity3D<T, DESCRIPTOR> extPor(sLattice, converter);

  if (first) {
    vtkWriter.addFunctor(velocity);
    vtkWriter.addFunctor(pressure);
    vtkWriter.addFunctor(extPor);
    SuperLatticeCuboid3D<T, DESCRIPTOR> cuboid(sLattice);
    SuperLatticeRank3D<T, DESCRIPTOR>  rank(sLattice);
    vtkWriter.write(cuboid);
    vtkWriter.write(rank);
    vtkWriter.createMasterFile();
    first = false;
  }
#endif

  const std::size_t vtmIter  = std::max<std::size_t>(1, converter.getLatticeTime(iTwrite));
  const std::size_t statIter = std::max<std::size_t>(1, converter.getLatticeTime(maxPhysT/20.));

  if (iT % vtmIter == 0) {
#ifdef WriteVTK
    sLattice.setProcessingContext(ProcessingContext::Evaluation);
    vtkWriter.write(iT);
#endif
  }

  if (iT % statIter == 0) {
    sLattice.setProcessingContext(ProcessingContext::Evaluation);
    timer.update(iT);
    timer.printStep();
    sLattice.getStatistics().print((int)iT, converter.getPhysTime(iT));

#ifndef PARALLEL_MODE_MPI
    if (xParticleSystem.size() > 0) {
      io::printResolvedParticleInfo(xParticleSystem.get(0));
    }
#endif
  }
}

// -------------------- Build plate once (no z-extent overlap) -----------------
template <typename XPSys>
void buildPlateForFrame(XPSys& psys,
                        const std::vector<SliceGeom>& geom,
                        T tPhys, T epsilon, T /*overlap*/,
                        bool doCheckErrors)
{
  psys.template defineDynamics<VerletParticleDynamics<T,PARTICLETYPE>>();

  const T segLen = plateLenZ / T(Nslice);
  const Vector<T,3> segExtent = { plateLenX, plateLenY, segLen };

  const T a0         = waveAmpY;
  const T dphase_dz  = T(2.0*M_PI) / waveLambda;
  const T twoPiF     = T(2.0*M_PI) * freqHz;

  for (int i=0; i<Nslice; ++i) {
    const T z       = geom[i].z;
    const T Ax      = geom[i].Ax;
    const T dA_dz   = geom[i].dA_dz;

    const T phase = T(2.0*M_PI)*( z / waveLambda - freqHz*tPhys ) + phi0;
    const T s = std::sin(phase);
    const T c = std::cos(phase);

    const T yc   = plateCenter[1] + a0 * Ax * s;
    const T dYdz = (a0*dA_dz)*s + (a0*Ax)*c * dphase_dz;

    const Vector<T,3> segCenter = { plateCenter[0], yc, z };
    const Vector<T,3> segOri    = { std::atan(dYdz), T(0), T(0) };

    const T dYdt     = - twoPiF * a0 * Ax * c;
    const T ddYdz_dt = - twoPiF * a0 * ( dA_dz*c - Ax*s*dphase_dz );
    const T rollDot  = ddYdz_dt / ( T(1) + dYdz*dYdz );

    const Vector<T,3> vLin = { T(0), dYdt,  T(0) };
    const Vector<T,3> vAng = { rollDot, T(0), T(0) };

    creators::addResolvedCuboid3D(psys, segCenter, segExtent,
                                  epsilon, plateDensity, segOri, vLin, vAng);
  }

  if (doCheckErrors) {
    psys.checkForErrors();
  }
}

// -------------------- Main ---------------------------------------------------
int main(int argc, char* argv[])
{
  initialize(&argc, &argv);
  singleton::directories().setOutputDir("./tmp/");
  OstreamManager clout(std::cout, "main");

  UnitConverterFromResolutionAndLatticeVelocity<T,DESCRIPTOR> converter(
    (int)res,
    (T)   charLatticeVelocity,
    (T)   charPhysLength,
    (T)   charPhysVelocity,
    (T)   physViscosity,
    (T)   physDensity
  );
  converter.print();

  // Geometry decomposition
  Vector<T,3> origin(0.);
  Vector<T,3> extend(lengthX, lengthY, lengthZ);
  IndicatorCuboid3D<T> box(extend, origin);

#ifdef PARALLEL_MODE_MPI
  CuboidDecomposition3D<T> cuboidDecomposition(box, converter.getPhysDeltaX(),
                                               singleton::mpi().getSize());
#else
  CuboidDecomposition3D<T> cuboidDecomposition(box, converter.getPhysDeltaX(), 7);
#endif
  cuboidDecomposition.print();

  HeuristicLoadBalancer<T> loadBalancer(cuboidDecomposition);
  SuperGeometry<T,3> superGeometry(cuboidDecomposition, loadBalancer, /*overlap*/2);
  prepareGeometry(converter, superGeometry);

  // Lattice
  SuperLattice<T, DESCRIPTOR> sLattice(converter, superGeometry);
  prepareLattice(sLattice, converter, superGeometry);

  // Particles
  const T dx = converter.getPhysDeltaX();
  const T epsilon = T(0.5) * dx; // smoothing

  const auto slices = precomputeSlices();

#ifdef PARALLEL_MODE_MPI
  SuperParticleSystem<T,PARTICLETYPE> framePS(superGeometry);
#else
  ParticleSystem<T,PARTICLETYPE> framePS;
#endif
  buildPlateForFrame(framePS, slices, T(0), epsilon, T(0), /*doCheckErrors=*/true);

  const Vector<T,3> zeroAccel = { T(0), T(0), T(0) };
  ParticleManager<T,DESCRIPTOR,PARTICLETYPE> pm(
    framePS, superGeometry, sLattice, converter, zeroAccel);

  // Time loop
  Timer<T> timer(converter.getLatticeTime(maxPhysT),
                 superGeometry.getStatistics().getNvoxel());
  timer.start();

  clout << "MaxIT: " << converter.getLatticeTime(maxPhysT) << std::endl;

  for (std::size_t iT = 0; iT < converter.getLatticeTime(maxPhysT); ++iT) {
    const T tPhys = converter.getPhysTime(iT);

    // Inlet/outlet BC updates (ramp)
    setBoundaryValues(sLattice, converter, iT, superGeometry);

    // Update kinematics
#ifdef PARALLEL_MODE_MPI
    ParallelSliceUpdater updater(tPhys, slices);
    communication::forParticlesInSuperParticleSystem<
      T, PARTICLETYPE, conditions::valid_particle_centres>(framePS, updater);
#else
    for (int i = 0; i < int(framePS.size()); ++i) {
      updateSlice(i, tPhys, framePS.get(i), slices);
    }
#endif

    // Two-way coupling
    pm.execute<
      couple_lattice_to_particles<T,DESCRIPTOR,PARTICLETYPE>
#ifdef PARALLEL_MODE_MPI
      , communicate_surface_force<T,PARTICLETYPE>
      , update_particle_core_distribution<T, PARTICLETYPE>
#endif
    >();
    pm.execute< couple_particles_to_lattice<T,DESCRIPTOR,PARTICLETYPE> >();

    // Step + output
    sLattice.collideAndStream();
    getResults(sLattice, converter, iT, superGeometry, timer, framePS);
  }

  timer.stop();
  timer.printSummary();
  return 0;
}
