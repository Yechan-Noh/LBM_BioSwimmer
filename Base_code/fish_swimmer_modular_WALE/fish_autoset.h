/*
 * fish_autoset.h — Stability-aware automatic parameter computation.
 *
 * Defines resolution presets (FAST / BALANCED / ACCURATE), computes LBM
 * parameters using inverted stability-first logic, sets WALE constant (Cw),
 * and handles CLI overrides.
 *
 * Key idea: instead of prescribing Ma and hoping tau is stable, each preset
 * prescribes a tau stability margin.  dt is chosen as the most restrictive
 * of the tau constraint and the CFL constraint.  Ma becomes a consequence.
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
  T tau_smago;        // WALE-enhanced tau (approximate)
  T smagoCs;         // WALE constant Cw (auto or user-set via --smago)
  int cellsThick;    // cells across body half-thickness
  int nx, ny, nz;
  long totalCells;
  bool cflBinding;   // true if CFL was the tighter constraint
};

} // namespace autoset

// ============================================================================
// CLI overrides (--key=value)
// ============================================================================
static bool smagoOverridden = false;  // track if user set --smago

// BC name helpers
static const char* bcName(BC b) {
  switch (b) {
    case BC::WALL:     return "wall";
    case BC::PRESSURE: return "pressure";
    case BC::PERIODIC: return "periodic";
    case BC::VELOCITY: return "velocity";
  }
  return "unknown";
}

static BC parseBC(const std::string& s) {
  if (s == "wall"     || s == "w") return BC::WALL;
  if (s == "pressure" || s == "p") return BC::PRESSURE;
  if (s == "periodic" || s == "r") return BC::PERIODIC;
  if (s == "velocity" || s == "v") return BC::VELOCITY;
  return BC::WALL;  // default
}

// Face names: X−, X+, Y−, Y+, Z−, Z+
static const char* faceName[6] = {"X-","X+","Y-","Y+","Z-","Z+"};

static void applyCliOverrides(int argc, char** argv, T& t0, T& tr) {
  // BC face CLI keys: --bc-xm, --bc-xp, --bc-ym, --bc-yp, --bc-zm, --bc-zp
  const char* bcKeys[6] = {"--bc-xm","--bc-xp","--bc-ym","--bc-yp","--bc-zm","--bc-zp"};
  const char* bcVelKeys[6] = {"--bc-xm-vel","--bc-xp-vel","--bc-ym-vel",
                               "--bc-yp-vel","--bc-zm-vel","--bc-zp-vel"};

  for (int i = 1; i < argc; ++i) {
    std::string a(argv[i]);
    auto eq = a.find('=');  if (eq == std::string::npos) continue;
    auto k = a.substr(0, eq), v = a.substr(eq + 1);
    try {
      if (k == "--t0")         t0             = (T)std::stod(v);
      if (k == "--ramp")       tr             = (T)std::stod(v);
      if (k == "--pose-fixed") POSE_FIXED     = (std::stoi(v) != 0);
      if (k == "--tmax")       maxPhysT       = (T)std::stod(v);
      if (k == "--nu")         physViscosity  = (T)std::stod(v);
      if (k == "--freq")       fishHz         = (T)std::stod(v);
      if (k == "--amp")        fishAmp0       = (T)std::stod(v);
      if (k == "--len")        fishLenZ       = (T)std::stod(v);
      if (k == "--smago") {
        smagoConst     = (T)std::stod(v);
        smagoOverridden = true;
      }
      // Per-face BC overrides
      for (int f = 0; f < 6; ++f) {
        if (k == bcKeys[f])    bcFace[f] = parseBC(v);
        if (k == bcVelKeys[f]) {
          // Parse "ux,uy,uz"
          auto c1 = v.find(',');
          auto c2 = v.find(',', c1+1);
          if (c1 != std::string::npos && c2 != std::string::npos) {
            bcVelocity[f][0] = (T)std::stod(v.substr(0, c1));
            bcVelocity[f][1] = (T)std::stod(v.substr(c1+1, c2-c1-1));
            bcVelocity[f][2] = (T)std::stod(v.substr(c2+1));
          }
        }
      }
      if (k == "--collision") {
        if (v == "bgk" || v == "BGK") collisionChoice = 0;
        else if (v == "rlb" || v == "RLB") collisionChoice = 1;
      }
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
  int cellsPerHalf;   // cells across body half-thickness
  T   tauMargin;      // guaranteed (tau - 0.5) margin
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

  // Characteristic velocity: peak transverse velocity of the tail tip.
  // This is the physical velocity scale of the undulatory flow (used for Re).
  const T V_char = T(2) * PI_ * fishHz * fishAmp0;

  const T Re_user = V_char * L / physViscosity;

  // CFL safety: after dt is set, we check worst-case lattice velocity.
  // Peak surface velocity includes tangential component from wave propagation:
  //   tangentialFactor = sqrt(1 + (2*pi*A0/lambda)^2)
  // Free swimming adds body translation on top of skeleton velocity.
  const T slopeMax = T(2) * PI_ * fishAmp0 / fishLambda;
  const T tangentialFactor = std::sqrt(T(1) + slopeMax * slopeMax);
  const T freeSwimFactor   = POSE_FIXED ? T(1.0) : T(2.0);
  const T cflSafetyFactor  = tangentialFactor * freeSwimFactor;
  const T uLatCFLtarget    = T(0.100);  // CFL target for sizing dt (with headroom)
  const T uLatCFLlimit     = T(0.20);  // display: hard limit for OK/marginal/EXCEEDED

  // Body half-thickness at max section (~30% chord)
  const T bodyHalfThick = T(0.5) * naca_tc * L;

  // Typical strain rate near body (for WALE tau estimation)
  const T S_typ = V_char / L;

  // Preset definitions: resolution + stability margin
  Preset presets[3] = {
    { "FAST",     "Coarse grid, thin margin  (3 cells/half-thick)",  3, T(0.005) },
    { "BALANCED", "Moderate grid and margin  (4 cells/half-thick)",  4, T(0.01)  },
    { "ACCURATE", "Fine grid, wide margin    (5 cells/half-thick)",  5, T(0.02)  },
  };

  auto fmtSci = [](T v, int prec) {
    std::ostringstream ss; ss << std::scientific << std::setprecision(prec) << v; return ss.str();
  };
  auto fmtFix = [](T v, int prec) {
    std::ostringstream ss; ss << std::fixed << std::setprecision(prec) << v; return ss.str();
  };

  // Compute LBM parameters: stability-first logic
  auto computePreset = [&](const Preset& p) {
    // Step 1: grid spacing from body resolution
    T dx_thick = bodyHalfThick / p.cellsPerHalf;
    int cellsPerL_eff = std::max(1, (int)std::ceil(L / dx_thick));
    T dx_p = L / cellsPerL_eff;

    // Step 2: dt from tau stability constraint (tau_bare ≥ 0.5 + margin)
    T dt_from_tau = p.tauMargin * dx_p * dx_p * cs_ * cs_ / physViscosity;

    // Step 3: dt from CFL constraint (upper bound on dt)
    // The estimated peak lattice velocity (V_char × cflSafetyFactor × dt/dx)
    // must stay below uLatCFLtarget.  The safety factor accounts for
    // tangential wave-propagation velocity and free-swim body translation.
    T dt_from_CFL = uLatCFLtarget * dx_p / (V_char * cflSafetyFactor);

    // Step 4: take the tighter constraint
    bool cflBinding = (dt_from_CFL < dt_from_tau);
    T dt_p = std::min(dt_from_tau, dt_from_CFL);

    // Step 5: derived quantities (Ma is now a consequence)
    T tau_p  = physViscosity * dt_p / (dx_p * dx_p * cs_ * cs_) + T(0.5);
    T uLat_p = V_char * dt_p / dx_p;
    T Ma_p   = uLat_p / cs_;

    // Step 6: WALE constant (Cw)
    // WALE adapts locally — Cw is less sensitive than Smagorinsky Cs.
    // Standard value: Cw = 0.325 (Nicoud & Ducros 1999).
    // WALE naturally goes to zero near walls, so no over-dissipation concern.
    T Cs_auto = T(0.325);  // standard WALE constant
    if (smagoOverridden) {
      Cs_auto = smagoConst;  // user override via --smago
    }

    // Step 7: WALE-enhanced tau estimate (approximate for display only;
    // actual WALE viscosity is computed locally per cell during collision)
    T nu_smago = (Cs_auto * dx_p) * (Cs_auto * dx_p) * S_typ;
    T tau_smago_p = tau_p + nu_smago * dt_p / (dx_p * dx_p * cs_ * cs_);

    int nx_p = std::max(3, (int)std::lround(lengthX / dx_p));
    int ny_p = std::max(3, (int)std::lround(lengthY / dx_p));
    int nz_p = std::max(3, (int)std::lround(lengthZ / dx_p));
    long totalCells_p = (long)nx_p * ny_p * nz_p;

    int cellsThick = std::max(1, (int)std::lround(bodyHalfThick / dx_p));

    // uPeakLat estimates worst-case lattice velocity including tangential + free-swim
    T uPeakLat_p = V_char * cflSafetyFactor * dt_p / dx_p;

    autoset::Result r;
    r.dx = dx_p;  r.dt = dt_p;  r.tau = tau_p;  r.omega = T(1)/tau_p;
    r.uLat = uLat_p;  r.Ma_eff = Ma_p;  r.cs = cs_;
    r.uPeakLat = uPeakLat_p;  r.tau_smago = tau_smago_p;  r.smagoCs = Cs_auto;
    r.cellsThick = cellsThick;  r.cflBinding = cflBinding;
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
      << "    V_char    = " << fmtFix(V_char,4) << " m/s  (2*pi*f*A, charPhysVelocity)\n"
      << "    CFL safety= x" << fmtFix(cflSafetyFactor,2)
        << "  (tangential x" << fmtFix(tangentialFactor,2)
        << ", free-swim x" << fmtFix(freeSwimFactor,1) << ")\n"
      << "    Body      = " << fmtFix(L*100,1) << " cm long, "
        << fmtFix(bodyHalfThick*2*1000,1) << " mm thick (NACA "
        << fmtFix(naca_tc*100,0) << ")\n"
      << "    Domain    = " << fmtFix(lengthX*100,1) << " x "
        << fmtFix(lengthY*100,1) << " x "
        << fmtFix(lengthZ*100,1) << " cm\n"
      << "    Duration  = " << fmtFix(maxPhysT,2) << " s\n"
      << "    Free swim = " << (POSE_FIXED ? "NO (pose fixed)" : "YES (6-DOF)") << "\n"
      << "    Collision = " << (collisionChoice == 1 ? "RLB (regularized)" : "BGK") << "\n"
      << "    BC        = " << faceName[0] << ":" << bcName(bcFace[0])
        << "  " << faceName[1] << ":" << bcName(bcFace[1])
        << "  " << faceName[2] << ":" << bcName(bcFace[2])
        << "  " << faceName[3] << ":" << bcName(bcFace[3])
        << "  " << faceName[4] << ":" << bcName(bcFace[4])
        << "  " << faceName[5] << ":" << bcName(bcFace[5]) << "\n"
      << "\n"
      << "  Stability-first autoset: tau margin and WALE constant are\n"
      << "  auto-tuned per preset.  Ma is a consequence, not an input.\n"
      << "\n"
      << "================================================================\n"
      << "  Choose numerical quality:\n"
      << "================================================================\n";

    for (int i = 0; i < 3; ++i) {
      auto& pi = info[i];
      auto& c  = pi.cfg;

      std::cout << "\n"
        << "  [" << (i+1) << "] " << presets[i].name << " — " << presets[i].desc << "\n"
        << "  ────────────────────────────────────────────\n";

      std::cout
        << "    N/L         = " << pi.nlEff
          << "  (" << c.cellsThick << " cells across body half-thickness)\n"
        << "    dx          = " << fmtFix(c.dx*T(1000),2) << " mm\n";

      std::cout
        << "    tau margin  = " << fmtFix(presets[i].tauMargin,3)
          << "  (tau_target = " << fmtFix(T(0.5)+presets[i].tauMargin,3) << ")\n"
        << "    tau (bare)  = " << fmtFix(c.tau,6)
          << "  (tau-0.5 = " << fmtSci(c.tau - T(0.5), 2) << ")\n"
        << "    tau (WALE) ~ " << fmtFix(c.tau_smago,4) << "\n";

      std::cout
        << "    Ma          = " << fmtFix(c.Ma_eff,3)
          << "  (auto-derived, " << (c.cflBinding ? "CFL-limited" : "tau-limited") << ")\n"
        << "    dt          = " << fmtSci(c.dt,2) << " s\n";

      std::cout
        << "    WALE Cw      = " << fmtFix(info[i].cfg.smagoCs,3)
          << (smagoOverridden ? "  (user override)" : "  (auto)") << "\n";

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

  // Apply auto-computed globals
  if (!smagoOverridden) {
    smagoConst = info[choice - 1].cfg.smagoCs;
  }

  const int resEquiv = std::max(1, (int)std::lround(fishLenZ / cfg_out.dx));
  conv_out = new UnitConverterFromResolutionAndLatticeVelocity<T,DESCRIPTOR>(
      resEquiv, cfg_out.uLat, fishLenZ, V_char,
      physViscosity, physDensity);

  // Summary output
  if (singleton::mpi().isMainProcessor()) {
    const T maxPlanfHalf = planformHalfWidth(T(0.3), fishLenZ, planform_tc);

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
      << "    V_char       = " << fmtFix(V_char,4) << " m/s  (2*pi*f*A, charPhysVelocity)\n"
      << "    CFL safety   = x" << fmtFix(cflSafetyFactor,2)
        << "  (tangential x" << fmtFix(tangentialFactor,2)
        << ", free-swim x" << fmtFix(freeSwimFactor,1) << ")\n"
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
      << "    free swim    = " << (POSE_FIXED ? "NO" : "YES") << "\n"
      << "    BC  " << faceName[0] << "=" << bcName(bcFace[0])
        << "  " << faceName[1] << "=" << bcName(bcFace[1])
        << "  " << faceName[2] << "=" << bcName(bcFace[2])
        << "  " << faceName[3] << "=" << bcName(bcFace[3])
        << "  " << faceName[4] << "=" << bcName(bcFace[4])
        << "  " << faceName[5] << "=" << bcName(bcFace[5]) << "\n"
      << "\n"
      << "  LBM numerics (" << chosen.name << ")\n"
      << "  ---------------\n"
      << "    tau margin   = " << fmtFix(chosen.tauMargin,3) << "\n"
      << "    tau (bare)   = " << fmtFix(cfg_out.tau,6)
        << "  (tau-0.5 = " << fmtSci(cfg_out.tau-T(0.5),2) << ")\n"
      << "    tau (WALE)  ~ " << fmtFix(cfg_out.tau_smago,4) << "\n"
      << "    Ma           = " << fmtFix(cfg_out.Ma_eff,3)
        << "  (" << (cfg_out.cflBinding ? "CFL-limited" : "tau-limited") << ")\n"
      << "    N/L          = " << pi.nlEff
        << "  (" << cfg_out.cellsThick << " cells/half-thick)\n"
      << "    dx           = " << fmtFix(cfg_out.dx*T(1000),3) << " mm\n"
      << "    dt           = " << fmtSci(cfg_out.dt,3) << " s\n"
      << "    u_lattice    = " << fmtFix(cfg_out.uLat,4) << "\n"
      << "    omega        = " << fmtFix(cfg_out.omega,4) << "\n"
      << "    WALE Cw      = " << fmtFix(smagoConst,3)
        << (smagoOverridden ? "  (user)" : "  (auto)") << "\n"
      << "    collision    = " << (collisionChoice == 1 ? "RLB (regularized)" : "BGK")
        << "  (--collision=bgk|rlb)\n"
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
      << "    binding      = " << (cfg_out.cflBinding ? "CFL" : "tau") << "\n"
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
