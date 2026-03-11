/*
 * fish_io.h — Output: VTK fields, console progress, data dump (.txt).
 *
 * Requires: fish_geometry.h (Pose, AABB) and fish_engine.h (FTVol).
 */
#pragma once

// ============================================================================
// Porosity-masked functor (zeros velocity/vorticity inside the solid body)
// ============================================================================
template <typename T_, typename DESCRIPTOR_>
class BlockLatticePorMaskedF3D final : public BlockLatticeF3D<T_,DESCRIPTOR_> {
private:
  BlockLatticeF3D<T_,DESCRIPTOR_>& _inner;
public:
  BlockLatticePorMaskedF3D(BlockLatticeF3D<T_,DESCRIPTOR_>& inner,
                           BlockLattice<T_,DESCRIPTOR_>& blockLattice)
    : BlockLatticeF3D<T_,DESCRIPTOR_>(blockLattice, inner.getTargetDim()),
      _inner(inner)
  {
    this->getName() = "porMasked(" + inner.getName() + ")";
  }

  bool operator()(T_ output[], const int input[]) override {
    bool ok = _inner(output, input);
    const T_ phi = this->_blockLattice.get(input[0], input[1], input[2])
                       .template getField<POROSITY>();
    for (int i = 0; i < this->getTargetDim(); ++i) output[i] *= phi;
    return ok;
  }
};

template <typename T_, typename DESCRIPTOR_>
class SuperLatticePorMaskedF3D final : public SuperLatticeF3D<T_,DESCRIPTOR_> {
private:
  SuperLatticeF3D<T_,DESCRIPTOR_>& _inner;
public:
  SuperLatticePorMaskedF3D(SuperLatticeF3D<T_,DESCRIPTOR_>& inner,
                           SuperLattice<T_,DESCRIPTOR_>& sLattice)
    : SuperLatticeF3D<T_,DESCRIPTOR_>(sLattice, inner.getTargetDim()),
      _inner(inner)
  {
    this->getName() = "porMasked(" + inner.getName() + ")";
    auto& lb = sLattice.getLoadBalancer();
    for (int iC = 0; iC < lb.size(); ++iC) {
      this->_blockF.emplace_back(
        new BlockLatticePorMaskedF3D<T_,DESCRIPTOR_>(
          static_cast<BlockLatticeF3D<T_,DESCRIPTOR_>&>(inner.getBlockF(iC)),
          sLattice.getBlock(iC)));
    }
  }
};

// ============================================================================
// VTK and console output
// ============================================================================
static void writeOutput(SuperLattice<T,DESCRIPTOR>& sL,
                        UnitConverter<T,DESCRIPTOR> const& conv,
                        int iT, Timer<T>& timer, const Pose& P,
                        SuperGeometry<T,3>& sg,
                        const FTVol& ftv)
{
#ifdef WriteVTK
  static SuperVTMwriter3D<T> vtk("fish_swimmer_NACA");
  static bool first = true;
  static SuperLatticePhysVelocity3D<T,DESCRIPTOR>         vel(sL, conv);
  static SuperLatticePhysPressure3D<T,DESCRIPTOR>         pre(sL, conv);
  static SuperLatticePhysExternalPorosity3D<T,DESCRIPTOR> por(sL, conv);
  static std::list<int> mats = {1};
  static SuperLatticePhysVorticityFD3D<T,DESCRIPTOR> vort(sg, sL, mats, conv);
  static SuperLatticePorMaskedF3D<T,DESCRIPTOR> velM(vel, sL);
  static SuperLatticePorMaskedF3D<T,DESCRIPTOR> vortM(vort, sL);
  if (first) {
    vtk.addFunctor(velM); vtk.addFunctor(pre);
    vtk.addFunctor(por); vtk.addFunctor(vortM);
    SuperLatticeCuboid3D<T,DESCRIPTOR> cub(sL);
    SuperLatticeRank3D<T,DESCRIPTOR>   rnk(sL);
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
          << ftv.F[0]*1e3 << ", " << ftv.F[1]*1e3 << ", " << ftv.F[2]*1e3 << ") mN";
      if (!POSE_FIXED) {
        std::cout << std::setprecision(3)
          << "  pos=(" << P.X[0]*1e3 << "," << P.X[1]*1e3 << "," << P.X[2]*1e3 << ") mm"
          << "  U=(" << P.U[0]*1e3 << "," << P.U[1]*1e3 << "," << P.U[2]*1e3 << ") mm/s";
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
    dump.open("./tmp/fish_dump.txt", std::ios::out|std::ios::trunc);
    if (!dump.is_open()) dump.open("fish_dump.txt", std::ios::out|std::ios::trunc);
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
      dump << "# fish_swimmer_6dof — simulation dump\n"
           << "# domain: " << lengthX << " x " << lengthY << " x " << lengthZ << " m\n"
           << "# BC: X-=" << bcName(bcFace[0]) << " X+=" << bcName(bcFace[1])
           <<    " Y-=" << bcName(bcFace[2]) << " Y+=" << bcName(bcFace[3])
           <<    " Z-=" << bcName(bcFace[4]) << " Z+=" << bcName(bcFace[5]) << "\n"
           << "# fishLenZ=" << fishLenZ << " naca_tc=" << naca_tc
           <<   " planform_tc=" << planform_tc
           <<   " A0=" << fishAmp0 << " fHz=" << fishHz
           <<   " lambda=" << fishLambda << "\n"
           << "# motionStartTime=" << motionStartTime
           <<   " rampDuration=" << rampDuration
           <<   " waleCw=" << smagoConst << "\n"
           << "# phiSolid=" << phiSolid
           <<   " bodyDensity=" << bodyDensity << "\n";
      dump << std::setprecision(16)
           << "t[s]\t"
           << "Fx[N]\tFy[N]\tFz[N]\t"
           << "Tx[Nm]\tTy[Nm]\tTz[Nm]\t"
           << "Xx[m]\tXy[m]\tXz[m]\t"
           << "Ux[m/s]\tUy[m/s]\tUz[m/s]\t"
           << "ang_x[rad]\tang_y[rad]\tang_z[rad]\t"
           << "omx[rad/s]\tomy[rad/s]\tomz[rad/s]\t"
           << "Ux_fluid[m/s]\tUy_fluid[m/s]\tUz_fluid[m/s]\t"
           << "Ux_skel[m/s]\tUy_skel[m/s]\tUz_skel[m/s]\t"
           << "Vsolid[m^3]\tm[kg]\t"
           << "maxCFL\tavgRho\n";
      opened = true;
    }
  }
  if (dump) {
    dump << std::setprecision(16) << std::max(physTime, T(0))
         << "\t" << ftv.F[0] << "\t" << ftv.F[1] << "\t" << ftv.F[2]
         << "\t" << ftv.Torque[0] << "\t" << ftv.Torque[1] << "\t" << ftv.Torque[2]
         << "\t" << P.X[0] << "\t" << P.X[1] << "\t" << P.X[2]
         << "\t" << P.U[0] << "\t" << P.U[1] << "\t" << P.U[2]
         << "\t" << P.angle[0] << "\t" << P.angle[1] << "\t" << P.angle[2]
         << "\t" << P.omega[0] << "\t" << P.omega[1] << "\t" << P.omega[2]
         << "\t" << ftv.Uavg[0] << "\t" << ftv.Uavg[1] << "\t" << ftv.Uavg[2]
         << "\t" << ftv.UavgSkel[0] << "\t" << ftv.UavgSkel[1] << "\t" << ftv.UavgSkel[2]
         << "\t" << ftv.vol << "\t" << ftv.m
         << "\t" << maxCFL << "\t" << avgRho
         << "\n";
    dump.flush();
  }
}
