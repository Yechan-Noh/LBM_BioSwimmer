/*
 * fish_io_2d.h — 2D Output: VTK fields, console progress, data dump (.txt).
 *
 * Requires: fish_geometry_2d.h (Pose, AABB) and fish_engine_2d.h (FTVol).
 */
#pragma once

// ============================================================================
// Porosity-masked physical velocity functor (2D)
// ============================================================================
// Multiplies the inner velocity functor by the porosity field so that
// cells inside the solid body report zero velocity in VTK output.
template <typename T_, typename DESCRIPTOR_>
class BlockLatticePhysVelocityPorMasked2D final : public BlockLatticePhysF2D<T_,DESCRIPTOR_> {
private:
  BlockLatticeF2D<T_,DESCRIPTOR_>& _inner;
public:
  BlockLatticePhysVelocityPorMasked2D(BlockLatticeF2D<T_,DESCRIPTOR_>& inner,
                                      BlockLattice<T_,DESCRIPTOR_>& blockLattice,
                                      const UnitConverter<T_,DESCRIPTOR_>& converter)
    : BlockLatticePhysF2D<T_,DESCRIPTOR_>(blockLattice, converter, inner.getTargetDim()),
      _inner(inner)
  {
    this->getName() = "physVelocity";
  }

  bool operator()(T_ output[], const int input[]) override {
    bool ok = _inner(output, input);
    const T_ phi = this->_blockLattice.get(input[0], input[1])
                       .template getField<POROSITY>();
    for (int i = 0; i < this->getTargetDim(); ++i) output[i] *= phi;
    return ok;
  }
};

template <typename T_, typename DESCRIPTOR_>
class SuperLatticePhysVelocityPorMasked2D final : public SuperLatticePhysF2D<T_,DESCRIPTOR_> {
private:
  SuperLatticePhysF2D<T_,DESCRIPTOR_>& _inner;
public:
  SuperLatticePhysVelocityPorMasked2D(SuperLatticePhysF2D<T_,DESCRIPTOR_>& inner,
                                      SuperLattice<T_,DESCRIPTOR_>& sLattice,
                                      const UnitConverter<T_,DESCRIPTOR_>& converter)
    : SuperLatticePhysF2D<T_,DESCRIPTOR_>(sLattice, converter, inner.getTargetDim()),
      _inner(inner)
  {
    this->getName() = "physVelocity";
    auto& lb = sLattice.getLoadBalancer();
    for (int iC = 0; iC < lb.size(); ++iC) {
      this->_blockF.emplace_back(
        new BlockLatticePhysVelocityPorMasked2D<T_,DESCRIPTOR_>(
          static_cast<BlockLatticeF2D<T_,DESCRIPTOR_>&>(inner.getBlockF(iC)),
          sLattice.getBlock(iC), converter));
    }
  }
};

// ============================================================================
// 2D physical vorticity functor  (omega_z = dUy/dx - dUx/dy)
// ============================================================================
// Computed from central finite differences on the physical velocity field.
// Returns a scalar field in [1/s].  At domain boundaries (where a neighbour
// is missing), one-sided differences are used automatically because the
// block lattice clamps indices.
template <typename T_, typename DESCRIPTOR_>
class BlockLatticePhysVorticity2D final : public BlockLatticePhysF2D<T_,DESCRIPTOR_> {
public:
  BlockLatticePhysVorticity2D(BlockLattice<T_,DESCRIPTOR_>& blockLattice,
                              const UnitConverter<T_,DESCRIPTOR_>& converter)
    : BlockLatticePhysF2D<T_,DESCRIPTOR_>(blockLattice, converter, 1)
  {
    this->getName() = "physVorticity";
  }

  bool operator()(T_ output[], const int input[]) override {
    const int iX = input[0];
    const int iY = input[1];
    const int nX = this->_blockLattice.getNx();
    const int nY = this->_blockLattice.getNy();

    // At block-edge cells (overlap boundary or domain boundary), a central
    // difference is not possible.  Output zero to avoid artifacts from
    // one-sided stencils — these cells are either overlap cells (not written
    // to VTK) or true domain-boundary cells where vorticity is ill-defined.
    if (iX < 1 || iX >= nX - 1 || iY < 1 || iY >= nY - 1) {
      output[0] = T_(0);
      return true;
    }

    // Lattice velocity at stencil neighbours
    T_ rho_dummy;
    T_ uXp[2], uXm[2], uYp[2], uYm[2];

    this->_blockLattice.get(iX + 1, iY).computeRhoU(rho_dummy, uXp);
    this->_blockLattice.get(iX - 1, iY).computeRhoU(rho_dummy, uXm);
    this->_blockLattice.get(iX, iY + 1).computeRhoU(rho_dummy, uYp);
    this->_blockLattice.get(iX, iY - 1).computeRhoU(rho_dummy, uYm);

    // Central differences (denominator is always 2 lattice spacings)
    const T_ dUy_dx = (uXp[1] - uXm[1]) * T_(0.5);
    const T_ dUx_dy = (uYp[0] - uYm[0]) * T_(0.5);

    // Convert lattice units → physical:
    //   u_lat = u_phys * dt/dx,  x_phys = ix * dx
    //   ⇒  dUy_phys/dx_phys = (dUy_lat / d_ix) / dt
    const T_ dt = this->_converter.getPhysDeltaT();
    output[0] = (dUy_dx - dUx_dy) / dt;  // [1/s]

    return true;
  }
};

template <typename T_, typename DESCRIPTOR_>
class SuperLatticePhysVorticity2D final : public SuperLatticePhysF2D<T_,DESCRIPTOR_> {
public:
  SuperLatticePhysVorticity2D(SuperLattice<T_,DESCRIPTOR_>& sLattice,
                              const UnitConverter<T_,DESCRIPTOR_>& converter)
    : SuperLatticePhysF2D<T_,DESCRIPTOR_>(sLattice, converter, 1)
  {
    this->getName() = "physVorticity";
    int maxC = sLattice.getLoadBalancer().size();
    this->_blockF.reserve(maxC);
    for (int iC = 0; iC < maxC; ++iC) {
      this->_blockF.emplace_back(
        new BlockLatticePhysVorticity2D<T_,DESCRIPTOR_>(
          sLattice.getBlock(iC), converter));
    }
  }
};

// ============================================================================
// VTK and console output
// ============================================================================
static void writeOutput(SuperLattice<T,DESCRIPTOR>& sL,
                        UnitConverter<T,DESCRIPTOR> const& conv,
                        int iT, Timer<T>& timer, const Pose& P,
                        SuperGeometry<T,2>& sg,
                        const FTVol& ftv)
{
#ifdef WriteVTK
  static SuperVTMwriter2D<T> vtk("fish_swimmer_2d_NACA");
  static bool first = true;
  static SuperLatticePhysVelocity2D<T,DESCRIPTOR>              vel(sL, conv);
  static SuperLatticePhysPressure2D<T,DESCRIPTOR>              pre(sL, conv);
  static SuperLatticePhysExternalPorosity2D<T,DESCRIPTOR>      por(sL, conv);
  static SuperLatticePhysVelocityPorMasked2D<T,DESCRIPTOR>     physVel(vel, sL, conv);
  static SuperLatticePhysVorticity2D<T,DESCRIPTOR>             vort(sL, conv);
  if (first) {
    vtk.addFunctor(physVel); vtk.addFunctor(pre);
    vtk.addFunctor(por);     vtk.addFunctor(vort);
    SuperLatticeCuboid2D<T,DESCRIPTOR> cub(sL);
    SuperLatticeRank2D<T,DESCRIPTOR>   rnk(sL);
    vtk.write(cub); vtk.write(rnk); vtk.createMasterFile();
    first = false;
  }
  static const std::size_t sw = std::max<std::size_t>(1, conv.getLatticeTime(iTwrite));
  if (iT % sw == 0) vtk.write(iT);
#endif

  const auto sw2 = std::max<std::size_t>(1, conv.getLatticeTime(iTwrite));
  if (singleton::mpi().isMainProcessor() && iT % sw2 == 0) {
    timer.update(iT);

    const T tPhys_out = conv.getPhysTime(iT);
    const T pctDone   = (maxPhysT > T(0)) ? T(100) * tPhys_out / maxPhysT : T(0);
    const T maxCFL    = sL.getStatistics().getMaxU();
    const T avgRho    = sL.getStatistics().getAverageRho();

    std::cout << std::fixed
      << "  step " << iT
      << " | t=" << std::setprecision(4) << tPhys_out << "s"
      << " (" << std::setprecision(1) << pctDone << "%)"
      << " | CFL=" << std::setprecision(4) << maxCFL
      << " | rho=" << std::setprecision(6) << avgRho
      << " | " << std::setprecision(0) << timer.getMLUPs() << " MLUPs\n";

    if (ftv.vol > T(0)) {
      std::cout << std::fixed
        << "    F=(" << std::setprecision(3)
          << ftv.F[0]*1e3 << ", " << ftv.F[1]*1e3 << ") mN";
      if (!POSE_FIXED) {
        std::cout << std::setprecision(3)
          << "  pos=(" << P.X[0]*1e3 << "," << P.X[1]*1e3 << ") mm"
          << "  U=(" << P.U[0]*1e3 << "," << P.U[1]*1e3 << ") mm/s"
          << "  angle=" << std::setprecision(4) << P.angle*180./PI_ << "°";
      }
      std::cout << "\n";
    }
  }
}

// ============================================================================
// High-frequency data dump (force, torque, pose, flow stats)
// ============================================================================
static void writeDumpTxt(const FTVol& ftv, const Pose& P, T physTime,
                         T maxCFL, T avgRho)
{
  if (!singleton::mpi().isMainProcessor()) return;
  static std::ofstream dump;
  static bool opened = false;
  if (!opened) {
    dump.open("./tmp/fish_dump_2d.txt", std::ios::out|std::ios::trunc);
    if (!dump.is_open()) dump.open("fish_dump_2d.txt", std::ios::out|std::ios::trunc);
    if (dump) {
      // Metadata block: simulation configuration for reproducibility
      auto bcName = [](BC b) -> const char* {
        switch(b) {
          case BC::WALL:     return "WALL";
          case BC::PRESSURE: return "PRESSURE";
          case BC::PERIODIC: return "PERIODIC";
          case BC::VELOCITY: return "VELOCITY";
        }
        return "?";
      };
      dump << "# fish_swimmer_2d — simulation dump (2D variant)\n"
           << "# domain: " << lengthX << " x " << lengthY << " m (2D)\n"
           << "# BC: X=" << bcName(bcFace[0]) << "/" << bcName(bcFace[1])
           <<    " Y=" << bcName(bcFace[2]) << "/" << bcName(bcFace[3]) << "\n"
           << "# fishLenY=" << fishLenY << " naca_tc=" << naca_tc
           <<   " A0=" << fishAmp0 << " fHz=" << fishHz
           <<   " lambda=" << fishLambda << "\n"
           << "# motionStartTime=" << motionStartTime
           <<   " rampDuration=" << rampDuration
           <<   " smagoCs=" << smagoConst << "\n"
           << "# phiSolid=" << phiSolid
           <<   " bodyDensity=" << bodyDensity << "\n";
      dump << std::setprecision(16)
           << "t[s]\t"
           << "Fx[N/m]\tFy[N/m]\t"
           << "Tz[N]\t"
           << "Xx[m]\tXy[m]\t"
           << "Ux[m/s]\tUy[m/s]\t"
           << "angle[rad]\t"
           << "omega[rad/s]\t"
           << "Ux_fluid[m/s]\tUy_fluid[m/s]\t"
           << "Ux_skel[m/s]\tUy_skel[m/s]\t"
           << "Vsolid[m^2]\tm[kg]\t"
           << "maxCFL\tavgRho\n";
      opened = true;
    }
  }
  if (dump) {
    dump << std::setprecision(16) << std::max(physTime, T(0))
         << "\t" << ftv.F[0] << "\t" << ftv.F[1]
         << "\t" << ftv.Torque
         << "\t" << P.X[0] << "\t" << P.X[1]
         << "\t" << P.U[0] << "\t" << P.U[1]
         << "\t" << P.angle
         << "\t" << P.omega
         << "\t" << ftv.Uavg[0] << "\t" << ftv.Uavg[1]
         << "\t" << ftv.UavgSkel[0] << "\t" << ftv.UavgSkel[1]
         << "\t" << ftv.vol << "\t" << ftv.m
         << "\t" << maxCFL << "\t" << avgRho
         << "\n";
    dump.flush();
  }
}
