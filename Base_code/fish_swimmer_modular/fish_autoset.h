/*
 * fish_autoset.h — Automatic parameter computation and preset selection.
 *
 * Defines resolution presets (FAST / BALANCED / ACCURATE), computes LBM
 * parameters, dynamically caps penalAlpha, and handles CLI overrides.
 *
 * Requires: fish_geometry.h (nacaHalfThickness, planformHalfWidth, PI_, etc.)
 */
#pragma once

// ============================================================================
// Autoset result
// ============================================================================
namespace autoset {

struct Result {
  T dx, dt, tau, omega, uLat, Ma_eff, cs;
  T uPeakLat;        // estimated peak lattice velocity
  int cellsThick;    // cells across body half-thickness
  int nx, ny, nz;
  long totalCells;
};

} // namespace autoset

// ============================================================================
// CLI overrides (--key=value)
// ============================================================================
static void applyCliOverrides(int argc, char** argv, T& t0, T& tr) {
  for (int i = 1; i < argc; ++i) {
    std::string a(argv[i]);
    auto eq = a.find('=');  if (eq == std::string::npos) continue;
    auto k = a.substr(0, eq), v = a.substr(eq + 1);
    try {
      if (k == "--t0")         t0             = (T)std::stod(v);
      if (k == "--ramp")       tr             = (T)std::stod(v);
      if (k == "--pose-fixed") POSE_FIXED     = (std::stoi(v) != 0);
      if (k == "--ma")         MaTarget       = (T)std::stod(v);
      if (k == "--tmax")       maxPhysT       = (T)std::stod(v);
      if (k == "--res")        res            = std::stoi(v);
      if (k == "--nu")         physViscosity  = (T)std::stod(v);
      if (k == "--freq")       fishHz         = (T)std::stod(v);
      if (k == "--amp")        fishAmp0       = (T)std::stod(v);
      if (k == "--len")        fishLenZ       = (T)std::stod(v);
      if (k == "--smago")      smagoConst     = (T)std::stod(v);
      if (k == "--auto-yes")   ;  // handled below
    } catch (...) {}
  }
}

// ============================================================================
// Preset definition
// ============================================================================
struct Preset {
  const char* name;
  const char* desc;
  T Ma;
  int cellsPerHalf;   // cells across body half-thickness
};

struct PresetInfo {
  autoset::Result cfg;
  long steps;
  T mem;
  int nlEff;
  std::string memStr;
};

// ============================================================================
// runAutoSetup — preset selection, parameter computation, user interaction
// ============================================================================
static bool runAutoSetup(int argc, char** argv,
                         autoset::Result& cfg_out,
                         UnitConverterFromResolutionAndLatticeVelocity<T,DESCRIPTOR>*& conv_out)
{
  bool autoYes = false;
  for (int i = 1; i < argc; ++i) {
    std::string a(argv[i]);
    if (a.find("--auto-yes") != std::string::npos) autoYes = true;
  }

  const T L       = fishLenZ;
  const T cs_     = T(1) / std::sqrt(T(3));

  // Characteristic velocity: tail-tip peak (with tangential factor)
  const T V_transverse = T(2) * PI_ * fishHz * fishAmp0;
  const T tangentialFactor = T(1.3);
  const T V_tail = V_transverse * tangentialFactor;

  const T Re_user = V_transverse * L / physViscosity;

  // CFL constraint
  const T uLatCFLlimit = T(0.20);
  const T Ma_CFL = uLatCFLlimit / cs_;

  // Body half-thickness at max section (~30% chord)
  const T bodyHalfThick = T(0.5) * naca_tc * L;

  // Preset definitions: resolution via cells across half-thickness
  Preset presets[3] = {
    { "FAST",     "Coarse grid, high Ma  (2 cells/half-thick)",  0.20, 2 },
    { "BALANCED", "Moderate grid and Ma  (3 cells/half-thick)",  0.10, 3 },
    { "ACCURATE", "Fine grid, low Ma     (5 cells/half-thick)",  0.05, 5 },
  };

  auto fmtSci = [](T v, int prec) {
    std::ostringstream ss; ss << std::scientific << std::setprecision(prec) << v; return ss.str();
  };
  auto fmtFix = [](T v, int prec) {
    std::ostringstream ss; ss << std::fixed << std::setprecision(prec) << v; return ss.str();
  };

  // Compute LBM parameters from preset + user physics
  auto computePreset = [&](const Preset& p) {
    T dx_thick = bodyHalfThick / p.cellsPerHalf;
    int cellsPerL_eff = std::max(1, (int)std::ceil(L / dx_thick));
    T dx_p = L / cellsPerL_eff;

    T Ma_eff = std::min(p.Ma, Ma_CFL);
    T uLat_p = Ma_eff * cs_;
    T dt_p   = uLat_p * dx_p / V_tail;
    T tau_p  = physViscosity * dt_p / (dx_p * dx_p * cs_ * cs_) + T(0.5);

    int nx_p = std::max(3, (int)std::lround(lengthX / dx_p));
    int ny_p = std::max(3, (int)std::lround(lengthY / dx_p));
    int nz_p = std::max(3, (int)std::lround(lengthZ / dx_p));
    long totalCells_p = (long)nx_p * ny_p * nz_p;

    T uPeakLat = uLat_p;
    int cellsThick = std::max(1, (int)std::lround(bodyHalfThick / dx_p));

    autoset::Result r;
    r.dx = dx_p;  r.dt = dt_p;  r.tau = tau_p;  r.omega = T(1)/tau_p;
    r.uLat = uLat_p;  r.Ma_eff = Ma_eff;  r.cs = cs_;
    r.uPeakLat = uPeakLat;  r.cellsThick = cellsThick;
    r.nx = nx_p;  r.ny = ny_p;  r.nz = nz_p;  r.totalCells = totalCells_p;
    return r;
  };

  PresetInfo info[3];
  for (int i = 0; i < 3; ++i) {
    auto& pi = info[i];
    pi.cfg = computePreset(presets[i]);
    pi.steps = (long)std::lround(maxPhysT / pi.cfg.dt);
    pi.mem = (T)pi.cfg.totalCells * T(400) / T(1e9);
    pi.nlEff = std::max(1, (int)std::lround(L / pi.cfg.dx));
    if (pi.mem < T(0.001))
      pi.memStr = fmtFix(pi.mem*T(1e6),0) + " KB";
    else if (pi.mem < T(1.0))
      pi.memStr = fmtFix(pi.mem*T(1000),0) + " MB";
    else
      pi.memStr = fmtFix(pi.mem,1) + " GB";
  }

  // Estimate Smagorinsky-enhanced tau near body
  auto tauSmago = [&](const autoset::Result& c) {
    const T S_typ = V_tail / L;
    const T nu_smago = (smagoConst * c.dx) * (smagoConst * c.dx) * S_typ;
    return c.tau + nu_smago * c.dt / (c.dx * c.dx * cs_ * cs_);
  };

  int choice = -1;

  if (singleton::mpi().isMainProcessor()) {
    std::cout << "\n"
      << "================================================================\n"
      << "  SIMULATION SETUP\n"
      << "================================================================\n"
      << "\n"
      << "  Your physics (these do NOT change between presets):\n"
      << "    Re        = " << fmtFix(Re_user,0) << "\n"
      << "    nu        = " << fmtSci(physViscosity,2) << " m^2/s\n"
      << "    V_tail    = " << fmtFix(V_tail,4) << " m/s  (charPhysVelocity)\n"
      << "    V_trans   = " << fmtFix(V_transverse,4) << " m/s  (2*pi*f*A, used for Re)\n"
      << "    Body      = " << fmtFix(L*100,1) << " cm long, "
        << fmtFix(bodyHalfThick*2*1000,1) << " mm thick (NACA "
        << fmtFix(naca_tc*100,0) << ")\n"
      << "    Domain    = " << fmtFix(lengthX*100,1) << " x "
        << fmtFix(lengthY*100,1) << " x "
        << fmtFix(lengthZ*100,1) << " cm\n"
      << "    Duration  = " << fmtFix(maxPhysT,2) << " s\n"
      << "    Collision = Smagorinsky-BGK (Cs=" << fmtFix(smagoConst,2) << ")\n"
      << "\n"
      << "  Safety limits:\n"
      << "    CFL:      Ma < " << fmtFix(Ma_CFL,2)
        << "  (tail-tip lattice vel < " << fmtFix(uLatCFLlimit,2) << ")\n"
      << "    Stability: Smagorinsky Cs=" << fmtFix(smagoConst,2)
        << " (no artificial tau floor)\n"
      << "\n"
      << "================================================================\n"
      << "  Choose numerical quality:\n"
      << "================================================================\n";

    for (int i = 0; i < 3; ++i) {
      auto& pi = info[i];
      auto& c  = pi.cfg;
      const T tau_eff = tauSmago(c);

      std::cout << "\n"
        << "  [" << (i+1) << "] " << presets[i].name << " — " << presets[i].desc << "\n"
        << "  ────────────────────────────────────────────\n";

      std::cout
        << "    N/L         = " << pi.nlEff
          << "  (" << c.cellsThick << " cells across body half-thickness)\n"
        << "    dx          = " << fmtFix(c.dx*T(1000),2) << " mm\n";

      std::cout << "    Ma          = " << fmtFix(c.Ma_eff,3);
      if (c.Ma_eff < presets[i].Ma - T(0.001))
        std::cout << "  (limited by CFL from " << fmtFix(presets[i].Ma,2) << ")";
      std::cout << "\n";

      std::cout
        << "    tau (bare)   = " << fmtFix(c.tau,6)
          << "  (tau-0.5 = " << fmtSci(c.tau - T(0.5), 2) << ")\n"
        << "    tau (smago)  ~ " << fmtFix(tau_eff,4) << "  (near body)\n"
        << "    dt          = " << fmtSci(c.dt,2) << " s\n";

      std::cout
        << "    u_peak      = " << fmtFix(c.uPeakLat,3)
          << " / " << fmtFix(uLatCFLlimit,2);
      if (c.uPeakLat < uLatCFLlimit * T(0.7))
        std::cout << "  OK";
      else if (c.uPeakLat < uLatCFLlimit)
        std::cout << "  marginal";
      else
        std::cout << "  EXCEEDED";
      std::cout << "\n";

      std::string cellStr = std::to_string(c.nx) + " x " + std::to_string(c.ny)
                          + " x " + std::to_string(c.nz);
      std::cout
        << "    grid        = " << cellStr << " = "
          << pi.cfg.totalCells << " cells\n"
        << "    time steps  = " << pi.steps << "\n"
        << "    memory      ~ " << pi.memStr << "\n";
    }

    if (info[0].steps > 0) {
      std::cout << "\n  Cost ratios (vs FAST):\n";
      const T baseCost = (T)info[0].cfg.totalCells * (T)info[0].steps;
      for (int i = 0; i < 3; ++i) {
        const T cost = (T)info[i].cfg.totalCells * (T)info[i].steps;
        std::cout << "    " << presets[i].name << ": "
                  << fmtFix(cost/baseCost, 1) << "x\n";
      }
    }

    std::cout << "\n"
      << "================================================================\n";

    if (!autoYes) {
      std::cout << "  Select [1/2/3] or q to quit: ";
      std::cout.flush();
    }
  }

  // User input
  if (autoYes) {
    choice = 1;
    if (singleton::mpi().isMainProcessor())
      std::cout << "[AutoSetup] --auto-yes: using preset 1 (FAST).\n\n";
  } else {
    if (singleton::mpi().isMainProcessor()) {
      std::string input;
      std::getline(std::cin, input);
      auto trim = [](std::string& s) {
        s.erase(0, s.find_first_not_of(" \t\n\r"));
        s.erase(s.find_last_not_of(" \t\n\r") + 1);
      };
      trim(input);

      if (input == "q" || input == "Q" || input == "quit") {
        choice = 0;
      } else if (input == "1" || input.empty()) {
        choice = 1;
      } else if (input == "2") {
        choice = 2;
      } else if (input == "3") {
        choice = 3;
      } else {
        std::cout << "[AutoSetup] Invalid choice '" << input << "', defaulting to 1 (FAST).\n";
        choice = 1;
      }
    }

#ifdef PARALLEL_MODE_MPI
    MPI_Bcast(&choice, 1, MPI_INT, 0, MPI_COMM_WORLD);
#endif
  }

  if (choice == 0) {
    if (singleton::mpi().isMainProcessor())
      std::cout << "[AutoSetup] Simulation aborted by user.\n";
    return false;
  }

  // Apply chosen preset
  const Preset& chosen = presets[choice - 1];
  const PresetInfo& pi = info[choice - 1];
  cfg_out = pi.cfg;

  const int resEquiv = std::max(1, (int)std::lround(fishLenZ / cfg_out.dx));
  conv_out = new UnitConverterFromResolutionAndLatticeVelocity<T,DESCRIPTOR>(
      resEquiv, cfg_out.uLat, fishLenZ, V_tail,
      physViscosity, physDensity);

  // Dynamic penalAlpha capping: alpha_max ≈ 0.4 / (tau - 0.5)
  {
    const T tau_actual = conv_out->getLatticeRelaxationTime();
    const T dtau = std::max(tau_actual - T(0.5), T(0.001));
    const T alpha_max = T(0.4) / dtau;
    if (penalAlpha > alpha_max) {
      penalAlpha = alpha_max;
    }
    if (singleton::mpi().isMainProcessor()) {
      std::cout << "[AutoSetup] penalAlpha = " << penalAlpha
                << " (max for tau=" << tau_actual << " is " << alpha_max << ")\n";
    }
  }

  // Summary output
  if (singleton::mpi().isMainProcessor()) {
    const T maxPlanfHalf = planformHalfWidth(T(0.3), fishLenZ, planform_tc);
    const T tau_eff = tauSmago(cfg_out);

    std::cout << "\n"
      << "================================================================\n"
      << "  " << chosen.name << " preset selected — simulation parameters\n"
      << "================================================================\n"
      << "\n"
      << "  Physics\n"
      << "  -------\n"
      << "    Re           = " << fmtFix(Re_user,0) << "\n"
      << "    nu           = " << fmtSci(physViscosity,2) << " m^2/s\n"
      << "    rho          = " << fmtFix(physDensity,0) << " kg/m^3\n"
      << "    V_tail       = " << fmtFix(V_tail,4) << " m/s  (charPhysVelocity)\n"
      << "    V_trans      = " << fmtFix(V_transverse,4) << " m/s  (2*pi*f*A)\n"
      << "\n"
      << "  Fish body\n"
      << "  ---------\n"
      << "    length       = " << fmtFix(fishLenZ*100,1) << " cm\n"
      << "    NACA profile = " << fmtFix(naca_tc*100,0)
        << "  (max half-height " << fmtFix(bodyHalfThick*1000,1) << " mm)\n"
      << "    planform     = " << fmtFix(planform_tc,2)
        << "  (max half-width " << fmtFix(maxPlanfHalf*1000,1) << " mm)\n"
      << "    freq         = " << fmtFix(fishHz,1) << " Hz"
        << "    amp = " << fmtFix(fishAmp0*1000,1) << " mm"
        << "    lambda = " << fmtFix(fishLambda*100,1) << " cm\n"
      << "    envelope     = c1=" << fmtFix(envC1,3)
        << ", c2=" << fmtFix(envC2,3) << "\n"
      << "    density      = " << fmtFix(bodyDensity,0) << " kg/m^3\n"
      << "    added mass   = transverse " << fmtFix(addedMassCoefTransverse,2)
        << ", axial " << fmtFix(addedMassCoefAxial,2) << "\n"
      << "\n"
      << "  Domain\n"
      << "  ------\n"
      << "    size         = " << fmtFix(lengthX*100,1) << " x "
        << fmtFix(lengthY*100,1) << " x "
        << fmtFix(lengthZ*100,1) << " cm\n"
      << "    duration     = " << fmtFix(maxPhysT,2) << " s\n"
      << "\n"
      << "  LBM numerics (" << chosen.name << ")\n"
      << "  ---------------\n"
      << "    Ma           = " << fmtFix(cfg_out.Ma_eff,3) << "\n"
      << "    N/L          = " << pi.nlEff
        << "  (" << cfg_out.cellsThick << " cells/half-thick)\n"
      << "    tau (bare)   = " << fmtFix(cfg_out.tau,6)
        << "  (tau-0.5 = " << fmtSci(cfg_out.tau-T(0.5),2) << ")\n"
      << "    tau (smago)  ~ " << fmtFix(tau_eff,4)
        << "  (estimated near body)\n"
      << "    dx           = " << fmtFix(cfg_out.dx*T(1000),3) << " mm\n"
      << "    dt           = " << fmtSci(cfg_out.dt,3) << " s\n"
      << "    u_lattice    = " << fmtFix(cfg_out.uLat,4) << "\n"
      << "    omega        = " << fmtFix(cfg_out.omega,4) << "\n"
      << "    Smagorinsky  = " << fmtFix(smagoConst,2) << "\n"
      << "    penalAlpha   = " << fmtFix(penalAlpha,1) << "\n"
      << "\n"
      << "  Stability\n"
      << "  ---------\n"
      << "    CFL (u_peak) = " << fmtFix(cfg_out.uPeakLat,3) << " / "
        << fmtFix(uLatCFLlimit,2);
    if (cfg_out.uPeakLat < uLatCFLlimit * T(0.7))
      std::cout << "  OK";
    else if (cfg_out.uPeakLat < uLatCFLlimit)
      std::cout << "  marginal";
    else
      std::cout << "  EXCEEDED";
    std::cout << "\n"
      << "\n"
      << "  Cost\n"
      << "  ----\n"
      << "    grid         = " << cfg_out.nx << " x " << cfg_out.ny << " x " << cfg_out.nz
        << " = " << cfg_out.totalCells << " cells\n"
      << "    time steps   = " << pi.steps << "\n"
      << "    memory       ~ " << pi.memStr << "\n"
      << "\n"
      << "================================================================\n"
      << "  Starting simulation...\n"
      << "================================================================\n\n";
  }

  return true;
}
