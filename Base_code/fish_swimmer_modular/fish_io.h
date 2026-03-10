/*
 * fish_io.h — Output: VTK fields, console progress, CSV logging.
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
  static SuperLatticeExternalScalarField3D<T,DESCRIPTOR,VELOCITY_DENOMINATOR> den(sL);
  static std::list<int> mats = {1};
  static SuperLatticePhysVorticityFD3D<T,DESCRIPTOR> vort(sg, sL, mats, conv);
  static SuperLatticePorMaskedF3D<T,DESCRIPTOR> velM(vel, sL);
  static SuperLatticePorMaskedF3D<T,DESCRIPTOR> vortM(vort, sL);
  if (first) {
    vtk.addFunctor(velM); vtk.addFunctor(pre);
    vtk.addFunctor(por); vtk.addFunctor(den); vtk.addFunctor(vortM);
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
// CSV writers
// ============================================================================
static void writeForceTorqueCSV(const FTVol& ftv, T physTime) {
  if (!singleton::mpi().isMainProcessor()) return;
  static std::ofstream csv;
  static bool opened = false;
  if (!opened) {
    csv.open("./tmp/porous_force_torque.csv", std::ios::out|std::ios::trunc);
    if (!csv.is_open()) csv.open("porous_force_torque.csv", std::ios::out|std::ios::trunc);
    if (csv) {
      csv << std::setprecision(16)
          << "t[s],Fx[N],Fy[N],Fz[N],Tx[Nm],Ty[Nm],Tz[Nm],"
          << "Ux_fluid[m/s],Uy_fluid[m/s],Uz_fluid[m/s],"
          << "Ux_skel[m/s],Uy_skel[m/s],Uz_skel[m/s],"
          << "Vsolid[m^3],m[kg]\n";
      opened = true;
    }
  }
  if (csv) {
    csv << std::setprecision(16) << std::max(physTime, T(0))
        << "," << ftv.F[0] << "," << ftv.F[1] << "," << ftv.F[2]
        << "," << ftv.Torque[0] << "," << ftv.Torque[1] << "," << ftv.Torque[2]
        << "," << ftv.Uavg[0] << "," << ftv.Uavg[1] << "," << ftv.Uavg[2]
        << "," << ftv.UavgSkel[0] << "," << ftv.UavgSkel[1] << "," << ftv.UavgSkel[2]
        << "," << ftv.vol << "," << ftv.m << "\n";
    csv.flush();
  }
}

static void writePoseCSV(const Pose& P, T physTime) {
  if (!singleton::mpi().isMainProcessor()) return;
  static std::ofstream pcsv;
  static bool pOpened = false;
  if (!pOpened) {
    pcsv.open("./tmp/pose_6dof.csv", std::ios::out|std::ios::trunc);
    if (!pcsv.is_open()) pcsv.open("pose_6dof.csv", std::ios::out|std::ios::trunc);
    if (pcsv) {
      pcsv << std::setprecision(16)
           << "t[s],Xx[m],Xy[m],Xz[m],Ux[m/s],Uy[m/s],Uz[m/s],"
           << "ang_x[rad],ang_y[rad],ang_z[rad],"
           << "omx[rad/s],omy[rad/s],omz[rad/s]\n";
      pOpened = true;
    }
  }
  if (pcsv) {
    pcsv << std::setprecision(16) << physTime
         << "," << P.X[0] << "," << P.X[1] << "," << P.X[2]
         << "," << P.U[0] << "," << P.U[1] << "," << P.U[2]
         << "," << P.angle[0] << "," << P.angle[1] << "," << P.angle[2]
         << "," << P.omega[0] << "," << P.omega[1] << "," << P.omega[2]
         << "\n";
    pcsv.flush();
  }
}
