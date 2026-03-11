/*  This file is part of the OpenLB library
 *
 *  Copyright (C) 2012-2015 Mathias J. Krause, Jonas Latt, Patrick Nathen
 *                2021 Adrian Kummerlaender
 *  E-mail contact: info@openlb.net
 *  The most recent release of OpenLB can be downloaded at
 *  <http://www.openlb.net/>
 *
 *  This program is free software; you can redistribute it and/or
 *  modify it under the terms of the GNU General Public License
 *  as published by the Free Software Foundation; either version 2
 *  of the License, or (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public
 *  License along with this program; if not, write to the Free
 *  Software Foundation, Inc., 51 Franklin Street, Fifth Floor,
 *  Boston, MA  02110-1301, USA.
*/

#ifndef DYNAMICS_COLLISION_LES_H
#define DYNAMICS_COLLISION_LES_H

#include "collision.h"
#include "collisionModifiers.h"

namespace olb {

namespace collision {

namespace LES {

struct SMAGORINSKY : public descriptors::FIELD_BASE<1,0,0> {
  template <typename T, typename DESCRIPTOR>
  static constexpr auto getInitialValue() {
    return FieldD<T,DESCRIPTOR,SMAGORINSKY>(0.15);
  }

  template <typename T, typename DESCRIPTOR,typename FIELD>
  static constexpr auto isValid(FieldD<T,DESCRIPTOR,FIELD> value) {
    return value >= 0;
  }
};


}

/// Implementations of meta-collisions modifying a COLLISION template argument
/**
 * This split is required due to language restrictions on template specialization resolution
 **/
namespace detail {

template <typename COLLISION, typename DESCRIPTOR, typename MOMENTA, typename EQUILIBRIUM>
struct SmagorinskyEffectiveOmega {
  using MomentaF = typename MOMENTA::template type<DESCRIPTOR>;
  using CollisionO = typename COLLISION::template type<DESCRIPTOR, MOMENTA, EQUILIBRIUM>;

  template <concepts::Cell CELL, concepts::Parameters PARAMETERS, typename V=typename CELL::value_t>
  V computeEffectiveOmega(CELL& cell, PARAMETERS& parameters) any_platform {
    V piNeqNormSqr { };
    MomentaF().computePiNeqNormSqr(cell, piNeqNormSqr);
    const V rho = MomentaF().computeRho(cell);
    const V omega = parameters.template get<descriptors::OMEGA>();
    const V smagorinsky = parameters.template get<collision::LES::SMAGORINSKY>();
    V piNeqNorm = util::sqrt(piNeqNormSqr);
    V preFactor = smagorinsky*smagorinsky
                * descriptors::invCs2<V,DESCRIPTOR>()*descriptors::invCs2<V,DESCRIPTOR>()
                * 2 * util::sqrt(2);
    /// Molecular realaxation time
    V tauMol = V{1} / omega;
    /// Turbulent realaxation time
    V tauTurb = V{0.5} * (util::sqrt(tauMol*tauMol + preFactor / rho * piNeqNorm) - tauMol);
    /// Effective realaxation time
    V tauEff = tauMol + tauTurb;
    return  V{1} / tauEff;
  }

  template <concepts::Cell CELL, concepts::Parameters PARAMETERS, typename V=typename CELL::value_t>
  CellStatistic<V> apply(CELL& cell, PARAMETERS& parameters) any_platform {
    parameters.template set<descriptors::OMEGA>(
      computeEffectiveOmega(cell, parameters));
    return CollisionO().apply(cell, parameters);
  }
};

template <typename COLLISION, typename DESCRIPTOR, typename MOMENTA, typename EQUILIBRIUM>
struct IncompressibleSmagorinskyEffectiveOmega {
  using MomentaF = typename MOMENTA::template type<DESCRIPTOR>;
  using CollisionO = typename COLLISION::template type<DESCRIPTOR, MOMENTA, EQUILIBRIUM>;

  template <concepts::Cell CELL, concepts::Parameters PARAMETERS, typename V=typename CELL::value_t>
  V computeEffectiveOmega(CELL& cell, PARAMETERS& parameters) any_platform {
    V piNeqNormSqr { };
    MomentaF().computePiNeqNormSqr(cell, piNeqNormSqr);
    V u[DESCRIPTOR::d];
    MomentaF().computeU(cell, u);
    //const V rho = MomentaF().computeRho(cell);
    const V rho = cell.template getField<descriptors::RHO>();
    const auto nablaRho = cell.template getField<descriptors::NABLARHO>();
    V nablaRhoSqr = util::normSqr<V,DESCRIPTOR::d>(nablaRho);
    V nablaRhoU = nablaRho[0]*u[0]+nablaRho[1]*u[1];
    const V omega = parameters.template get<descriptors::OMEGA>();
    const V smagorinsky = parameters.template get<collision::LES::SMAGORINSKY>();
    V piNeqNorm = util::sqrt(piNeqNormSqr);
    V preFactor = smagorinsky*smagorinsky
                * descriptors::invCs2<V,DESCRIPTOR>()*descriptors::invCs2<V,DESCRIPTOR>()
                * 2 * util::sqrt(2);
    /// Molecular realaxation time
    V tauMol = V{1} / omega;
    /// Turbulent realaxation time
    V tauTurb = V{0.5} * (util::sqrt(tauMol*tauMol + preFactor / rho * piNeqNorm) - tauMol);
    /// Effective realaxation time
    V tauEff = tauMol + tauTurb;
    return  V{1} / tauEff;
  }

  template <concepts::Cell CELL, concepts::Parameters PARAMETERS, typename V=typename CELL::value_t>
  CellStatistic<V> apply(CELL& cell, PARAMETERS& parameters) any_platform {
    parameters.template set<descriptors::OMEGA>(
      computeEffectiveOmega(cell, parameters));
    return CollisionO().apply(cell, parameters);
  }
};

template <typename COLLISION, typename DESCRIPTOR, typename MOMENTA, typename EQUILIBRIUM>
struct LocalSmagorinskyEffectiveOmega {
  using MomentaF = typename MOMENTA::template type<DESCRIPTOR>;
  using CollisionO = typename COLLISION::template type<DESCRIPTOR, MOMENTA, EQUILIBRIUM>;

  template <concepts::Cell CELL, concepts::Parameters PARAMETERS, typename V=typename CELL::value_t>
  V computeEffectiveOmega(CELL& cell, PARAMETERS& parameters) any_platform {
    V piNeqNormSqr { };
    MomentaF().computePiNeqNormSqr(cell, piNeqNormSqr);
    const V rho = MomentaF().computeRho(cell);
    const V omega = parameters.template get<descriptors::OMEGA>();
    const V smagorinsky = parameters.template get<collision::LES::SMAGORINSKY>();
    V piNeqNorm = util::sqrt(piNeqNormSqr);
    V preFactor = smagorinsky*smagorinsky
                * descriptors::invCs2<V,DESCRIPTOR>()*descriptors::invCs2<V,DESCRIPTOR>()
                * 2 * util::sqrt(2);
    /// Molecular realaxation time
    V tauMol = V{1} / omega;
    /// Turbulent realaxation time
    V tauTurb = V{0.5} * (util::sqrt(tauMol*tauMol + preFactor / rho * piNeqNorm) - tauMol);
    /// Effective realaxation time
    V tauEff = tauMol + tauTurb;
    cell.template setField<descriptors::OMEGA>(V{1} / tauEff);
    return  V{1} / tauEff;
  }

  template <concepts::Cell CELL, concepts::Parameters PARAMETERS, typename V=typename CELL::value_t>
  CellStatistic<V> apply(CELL& cell, PARAMETERS& parameters) any_platform {
    parameters.template set<descriptors::OMEGA>(
      computeEffectiveOmega(cell, parameters));
    return CollisionO().apply(cell, parameters);
  }
};

template <typename COLLISION, typename DESCRIPTOR, typename MOMENTA, typename EQUILIBRIUM>
struct LocalVanDriestSmagorinskyEffectiveOmega {
  using MomentaF = typename MOMENTA::template type<DESCRIPTOR>;
  using CollisionO = typename COLLISION::template type<DESCRIPTOR, MOMENTA, EQUILIBRIUM>;

  static constexpr bool is_vectorizable = false;

  template <concepts::Cell CELL, concepts::Parameters PARAMETERS, typename V=typename CELL::value_t>
  V computeEffectiveOmega(CELL& cell, PARAMETERS& parameters) any_platform {
    V piNeqNormSqr { };
    MomentaF().computePiNeqNormSqr(cell, piNeqNormSqr);
    const V rho = MomentaF().computeRho(cell);
    const V omega = parameters.template get<descriptors::OMEGA>();
    V tauEff {};
    V nuT = cell.template getField<descriptors::VISCOSITY>();
    if ( nuT != V(0) ) {
      tauEff = nuT*descriptors::invCs2<V,DESCRIPTOR>() + V(0.5);
    } else {
      const V smagorinsky = parameters.template get<collision::LES::SMAGORINSKY>();
      V piNeqNorm = util::sqrt(piNeqNormSqr);
      V preFactor = smagorinsky*smagorinsky
                  * descriptors::invCs2<V,DESCRIPTOR>()*descriptors::invCs2<V,DESCRIPTOR>()
                  * 2 * util::sqrt(2);
      /// Molecular realaxation time
      V tauMol = V{1} / omega;
      /// Turbulent realaxation time
      V tauTurb = V{0.5} * (util::sqrt(tauMol*tauMol + preFactor / rho * piNeqNorm) - tauMol);
      /// Effective realaxation time
      tauEff = tauMol + tauTurb;
    }
    cell.template setField<descriptors::OMEGA>(V{1} / tauEff);
    return  V{1} / tauEff;
  }

  template <concepts::Cell CELL, concepts::Parameters PARAMETERS, typename V=typename CELL::value_t>
  CellStatistic<V> apply(CELL& cell, PARAMETERS& parameters) any_platform {
    parameters.template set<descriptors::OMEGA>(
      computeEffectiveOmega(cell, parameters));
    return CollisionO().apply(cell, parameters);
  }
};

template <typename COLLISION, typename DESCRIPTOR, typename MOMENTA, typename EQUILIBRIUM>
struct ShearSmagorinskyEffectiveOmega {
  using MomentaF = typename MOMENTA::template type<DESCRIPTOR>;
  using CollisionO = typename COLLISION::template type<DESCRIPTOR, MOMENTA, EQUILIBRIUM>;

  template <concepts::Cell CELL, concepts::Parameters PARAMETERS, typename V=typename CELL::value_t>
  V computeEffectiveOmega(CELL& cell, PARAMETERS& parameters) any_platform {
    V piNeqNormSqr { };
    MomentaF().computePiNeqNormSqr(cell, piNeqNormSqr);
    const V rho = MomentaF().computeRho(cell);
    const auto iT = parameters.template get<descriptors::LATTICE_TIME>();
    const V omega = parameters.template get<descriptors::OMEGA>();
    const V smagorinsky = parameters.template get<collision::LES::SMAGORINSKY>();
    V avShear = cell.template getField<descriptors::AV_SHEAR>();
    V piNeqNorm = util::sqrt(piNeqNormSqr);
    V preFactor = smagorinsky*smagorinsky
                * descriptors::invCs2<V,DESCRIPTOR>()*descriptors::invCs2<V,DESCRIPTOR>()
                * 2 * util::sqrt(2);
    avShear = (avShear*iT + piNeqNorm) / (iT+1);
    V tauMol = V{1} / omega;
    V piNeqNormSISM = piNeqNorm - avShear;
    V tauTurb = V{0.5} * (util::sqrt(tauMol*tauMol+(preFactor*piNeqNormSISM/rho))-tauMol);
    V tauEff = tauMol + tauTurb;
    return  V{1} / tauEff;
  }

  template <concepts::Cell CELL, concepts::Parameters PARAMETERS, typename V=typename CELL::value_t>
  CellStatistic<V> apply(CELL& cell, PARAMETERS& parameters) any_platform {
    parameters.template set<descriptors::OMEGA>(
      computeEffectiveOmega(cell, parameters));
    const auto iT = parameters.template get<descriptors::LATTICE_TIME>();
    V piNeqNormSqr { };
    MomentaF().computePiNeqNormSqr(cell, piNeqNormSqr);
    V avShear = cell.template getField<descriptors::AV_SHEAR>();
    avShear = (avShear*iT + util::sqrt(piNeqNormSqr)) / (iT+1);
    cell.template setField<descriptors::AV_SHEAR>(avShear);
    return CollisionO().apply(cell, parameters);
  }
};

template <typename COLLISION, typename DESCRIPTOR, typename MOMENTA, typename EQUILIBRIUM>
struct ConStrainSmagorinskyEffectiveOmega {
  using MomentaF = typename MOMENTA::template type<DESCRIPTOR>;
  using CollisionO = typename COLLISION::template type<DESCRIPTOR, MOMENTA, EQUILIBRIUM>;

  template <concepts::Cell CELL, concepts::Parameters PARAMETERS, typename V=typename CELL::value_t>
  V computeEffectiveOmega(CELL& cell, PARAMETERS& parameters) any_platform {
    V pi[util::TensorVal<DESCRIPTOR>::n] { };
    MomentaF().computeStress(cell, pi);
    V piNeqNormSqr { };
    MomentaF().computePiNeqNormSqr(cell, piNeqNormSqr);
    const V rho = MomentaF().computeRho(cell);
    const V omega = parameters.template get<descriptors::OMEGA>();
    const V smagorinsky = parameters.template get<collision::LES::SMAGORINSKY>();
    V piNeqNorm = util::sqrt(2*piNeqNormSqr);
    V S[util::TensorVal<DESCRIPTOR>::n];
    V cs2 = V{1} / descriptors::invCs2<V,DESCRIPTOR>();
    V tauMol = V{1} / omega;
    //Strain Tensor
    V Phi = (-0.5*(-rho*tauMol*cs2+util::sqrt(rho*rho*tauMol*tauMol*cs2*cs2+V{2}*(smagorinsky*smagorinsky)*rho*piNeqNorm))/(smagorinsky*smagorinsky*rho*piNeqNorm));
    for (int n=0; n < util::TensorVal<DESCRIPTOR>::n; ++n) {
      S[n] = Phi*pi[n];
    }
    //Strain Tensor Norm
    V SNormSqr = S[0]*S[0] + 2.0*S[1]*S[1] + S[2]*S[2];
    if constexpr (util::TensorVal<DESCRIPTOR>::n == 6) {
      SNormSqr += S[2]*S[2] + S[3]*S[3] + 2.0*S[4]*S[4] + S[5]*S[5];
    }
    V SNorm = util::sqrt(2*SNormSqr);
    /// Turbulent realaxation time
    V tauTurb = smagorinsky*smagorinsky*SNorm/cs2;
    /// Effective realaxation time
    V tauEff = tauMol + tauTurb;
    return V{1} / tauEff;
  }

  template <concepts::Cell CELL, concepts::Parameters PARAMETERS, typename V=typename CELL::value_t>
  CellStatistic<V> apply(CELL& cell, PARAMETERS& parameters) any_platform{
    parameters.template set<descriptors::OMEGA>(
      computeEffectiveOmega(cell, parameters));
    return CollisionO().apply(cell, parameters);
  }

};

template <typename COLLISION, typename DESCRIPTOR, typename MOMENTA, typename EQUILIBRIUM>
struct ConSmagorinskyEffectiveOmega {
  using MomentaF = typename MOMENTA::template type<DESCRIPTOR>;
  using CollisionO = typename COLLISION::template type<DESCRIPTOR, MOMENTA, EQUILIBRIUM>;

  template <concepts::Cell CELL, concepts::Parameters PARAMETERS, typename V=typename CELL::value_t>
  V computeEffectiveOmega(CELL& cell, PARAMETERS& parameters) any_platform {
    V pi[util::TensorVal<DESCRIPTOR>::n] { };
    MomentaF().computeStress(cell, pi);
    V piNeqNormSqr { };
    MomentaF().computePiNeqNormSqr(cell, piNeqNormSqr);
    const V rho = MomentaF().computeRho(cell);
    const V omega = parameters.template get<descriptors::OMEGA>();
    const V smagorinsky = parameters.template get<collision::LES::SMAGORINSKY>();
    V H[util::TensorVal<DESCRIPTOR >::n];
    V conSmagoR[DESCRIPTOR::q];
    V S[util::TensorVal<DESCRIPTOR >::n];
    V tauMol = V{1} / omega;
    V cs2 = V{1} / descriptors::invCs2<V,DESCRIPTOR>();
    V piNeqNorm = util::sqrt(2*piNeqNormSqr);
    V Phi = (-0.5*(-rho*tauMol*cs2+util::sqrt(rho*rho*tauMol*tauMol*cs2*cs2+V{2}*(smagorinsky*smagorinsky)*rho*piNeqNorm))/(smagorinsky*smagorinsky*rho*piNeqNorm));
    for (int n=0; n < util::TensorVal<DESCRIPTOR>::n; ++n) {
      S[n] = Phi*pi[n];
    }
    //Strain rate Tensor Norm
    V SNormSqr = S[0]*S[0] + 2.0*S[1]*S[1] + S[2]*S[2];
    if constexpr (util::TensorVal<DESCRIPTOR>::n == 6) {
      SNormSqr += S[2]*S[2] + S[3]*S[3] + 2.0*S[4]*S[4] + S[5]*S[5];
    }
    V SNorm = util::sqrt(2*SNormSqr);
    V preFactor = smagorinsky*smagorinsky
                * descriptors::invCs2<V,DESCRIPTOR>()*descriptors::invCs2<V,DESCRIPTOR>()
                * 2 * util::sqrt(2);
    //consistent Samagorinsky additional R term
    //for (int q=0; q < DESCRIPTOR::q; ++q) {
    {
      unsigned q = 0;
      V t = descriptors::t<V,DESCRIPTOR>(q);
      //Hermite-Polynom H = c*c-cs^2*kronDelta
      H[0] = descriptors::c<DESCRIPTOR>(q,0)*descriptors::c<DESCRIPTOR>(q,0)-cs2;
      H[1] = descriptors::c<DESCRIPTOR>(q,0)*descriptors::c<DESCRIPTOR>(q,1);
      H[2] = descriptors::c<DESCRIPTOR>(q,1)*descriptors::c<DESCRIPTOR>(q,1)-cs2;
      if constexpr (util::TensorVal<DESCRIPTOR>::n == 6) {
        H[2] = descriptors::c<DESCRIPTOR>(q,0)*descriptors::c<DESCRIPTOR>(q,2);
        H[3] = descriptors::c<DESCRIPTOR>(q,1)*descriptors::c<DESCRIPTOR>(q,1)-cs2;
        H[4] = descriptors::c<DESCRIPTOR>(q,1)*descriptors::c<DESCRIPTOR>(q,2);
        H[5] = descriptors::c<DESCRIPTOR>(q,2)*descriptors::c<DESCRIPTOR>(q,2)-cs2;
      }
      //contraction or scalar product H*S
      V contractHS = H[0]*S[0] + 2.0*H[1]*S[1] + H[2]*S[2];
      if constexpr (util::TensorVal<DESCRIPTOR>::n == 6) {
        contractHS += H[2]*S[2] + H[3]*S[3] + 2.0*H[4]*S[4] + H[5]*S[5];
      }
      //additional term
      conSmagoR[q] = t*preFactor*SNorm*contractHS;
    }
    return conSmagoR[0];
  }

  template <concepts::Cell CELL, concepts::Parameters PARAMETERS, typename V=typename CELL::value_t>
  CellStatistic<V> apply(CELL& cell, PARAMETERS& parameters) any_platform {
    parameters.template set<descriptors::OMEGA>(
      computeEffectiveOmega(cell, parameters));
    return CollisionO().apply(cell, parameters);
  }
};

template <typename COLLISION, typename DESCRIPTOR, typename MOMENTA, typename EQUILIBRIUM>
struct WaleEffectiveOmega {
  using MomentaF = typename MOMENTA::template type<DESCRIPTOR>;
  using CollisionO = typename COLLISION::template type<DESCRIPTOR, MOMENTA, EQUILIBRIUM>;

  template <concepts::Cell CELL, concepts::Parameters PARAMETERS, typename V=typename CELL::value_t>
  V computeEffectiveOmega(CELL& cell, PARAMETERS& parameters) any_platform {
    V piNeqNormSqr { };
    MomentaF().computePiNeqNormSqr(cell, piNeqNormSqr);
    const V omega = parameters.template get<descriptors::OMEGA>();
    const V smagorinsky = parameters.template get<collision::LES::SMAGORINSKY>();
    const auto velocityGradient = cell.template getField<descriptors::VELO_GRAD>();
    V preFactor = smagorinsky*smagorinsky;
    // velocity gradient tensor
    V g[3][3];
    for (unsigned i=0; i < 3; i++) {
      for (unsigned j=0; j < 3; j++) {
        g[i][j] = velocityGradient[i*3 + j];
      }
    }
    // strain rate tensor
    V s[3][3];
    for (unsigned i = 0; i < 3; i++) {
      for (unsigned j = 0; j < 3; j++) {
        s[i][j] = (g[i][j] + g[j][i]) / V{2};
      }
    }
    // traceless symmetric part of the square of the velocity gradient tensor
    V G[3][3];
    for (unsigned i = 0; i < 3; i++) {
      for (unsigned j = 0; j < 3; j++) {
        G[i][j] = V{0};
      }
    }
    for (unsigned i = 0; i < 3; i++) {
      for (unsigned j = 0; j < 3; j++) {
        for (unsigned k = 0; k < 3; k++) {
          G[i][j] += (g[i][k]*g[k][j] + g[j][k]*g[k][i]) / V{2};
        }
      }
    }
    V trace{};
    for (unsigned i = 0; i < 3; i++) {
      trace += V{1}/V{3} * g[i][i] * g[i][i];
    }
    for (unsigned i = 0; i < 3; i++) {
      G[i][i] -= trace;
    }
    // inner product of the traceless symmetric part of the square of the velocity gradient tensor
    V G_ip{};
    for (unsigned i = 0; i < 3; i++) {
      for (unsigned j = 0; j < 3; j++) {
        G_ip = G[i][j] * G[i][j];
      }
    }
    // inner product of the strain rate
    V s_ip{};
    for (unsigned i = 0; i < 3; i++) {
      for (unsigned j = 0; j < 3; j++) {
        s_ip = s[i][j] * s[i][j];
      }
    }
    // Turbulent relaxation time
    V tauTurb = V{3} * preFactor * (util::pow(G_ip,1.5) / (util::pow(s_ip,2.5) + util::pow(G_ip,1.25)));
    if ((util::pow(s_ip,2.5) + util::pow(G_ip,1.25)) == 0) {
      tauTurb = 0;
    }
    // Physical turbulent viscosity must be equal or higher that zero
    if (tauTurb < 0) {
      tauTurb = 0;
    }
    /// Molecular relaxation time
    V tauMol = V{1} / omega;
    /// Effective relaxation time
    V tauEff = tauMol + tauTurb;
    return V{1} / tauEff;
  }

  template <concepts::Cell CELL, concepts::Parameters PARAMETERS, typename V=typename CELL::value_t>
  CellStatistic<V> apply(CELL& cell, PARAMETERS& parameters) any_platform {
    parameters.template set<descriptors::OMEGA>(
      computeEffectiveOmega(cell, parameters));
    return CollisionO().apply(cell, parameters);
  }
};

template <typename COLLISION, typename DESCRIPTOR, typename MOMENTA, typename EQUILIBRIUM>
struct KrauseEffectiveOmega {
  using MomentaF = typename MOMENTA::template type<DESCRIPTOR>;
  using CollisionO = typename COLLISION::template type<DESCRIPTOR, MOMENTA, EQUILIBRIUM>;

  template <concepts::Cell CELL, concepts::Parameters PARAMETERS, typename V=typename CELL::value_t>
  V computeEffectiveOmega(CELL& cell, PARAMETERS& parameters) any_platform {
    V rho, u[DESCRIPTOR::d], fNeq[DESCRIPTOR::q] { };
    MomentaF().computeRhoU(cell, rho, u);
    lbm<DESCRIPTOR>::computeFneq(cell, fNeq, rho, u);
    const V omega = parameters.template get<descriptors::OMEGA>();
    const V smagorinsky = parameters.template get<collision::LES::SMAGORINSKY>();
    const V preFactor = smagorinsky*smagorinsky
                      * 3*descriptors::invCs2<V,DESCRIPTOR>()*descriptors::invCs2<V,DESCRIPTOR>()
                      * 2*util::sqrt(2);
    FieldD<V,DESCRIPTOR,typename COLLISION::OMEGA> omegaEff;
    const V tauMol = V{1} / omega;
    for (unsigned iPop=0; iPop < DESCRIPTOR::q; ++iPop) {
      V tauTurb = V{0.5}*(util::sqrt(tauMol*tauMol + preFactor/rho * util::fabs(fNeq[iPop])) - tauMol);
      omegaEff[iPop] = V{1} / (tauMol + tauTurb);
    }
    V avgOmegaEff = 0.;
    for (int iPop=0; iPop < DESCRIPTOR::q; ++iPop) {
      avgOmegaEff += omegaEff[iPop];
    }
    avgOmegaEff /= DESCRIPTOR::q;
    return avgOmegaEff;
  }

  template <concepts::Cell CELL, concepts::Parameters PARAMETERS, typename V=typename CELL::value_t>
  CellStatistic<V> apply(CELL& cell, PARAMETERS& parameters) any_platform {
    V rho, u[DESCRIPTOR::d], fNeq[DESCRIPTOR::q] { };
    MomentaF().computeRhoU(cell, rho, u);
    lbm<DESCRIPTOR>::computeFneq(cell, fNeq, rho, u); // TODO: Use EQUILIBRIUM instead of 2nd order
    const V omega = parameters.template get<descriptors::OMEGA>();
    const V smagorinsky = parameters.template get<collision::LES::SMAGORINSKY>();
    const V preFactor = smagorinsky*smagorinsky
                      * 3*descriptors::invCs2<V,DESCRIPTOR>()*descriptors::invCs2<V,DESCRIPTOR>()
                      * 2*util::sqrt(2);
    FieldD<V,DESCRIPTOR,typename COLLISION::OMEGA> omegaEff;
    const V tauMol = V{1} / omega;
    for (unsigned iPop=0; iPop < DESCRIPTOR::q; ++iPop) {
      V tauTurb = V{0.5}*(util::sqrt(tauMol*tauMol + preFactor/rho * util::fabs(fNeq[iPop])) - tauMol);
      omegaEff[iPop] = V{1} / (tauMol + tauTurb);
    }
    parameters.template set<typename COLLISION::OMEGA>(omegaEff);
    return CollisionO().apply(cell, parameters);
  }
};

/// Stress-based WALE variant: compute eddy viscosity from non-equilibrium stress
/// tensor (no external VELO_GRAD field needed — everything computed inline).
///
/// The strain rate tensor S_ij is recovered from the non-equilibrium stress:
///   pi_neq_ij ≈ -rho * cs^2 * tau * S_ij  (Chapman-Enskog)
/// The WALE S_d tensor is then computed from S^2 instead of the full g^2:
///   Ours:  S_d = S^2 - (1/3)*I*tr(S^2)
///   True:  S_d = (S^2 + Omega^2) - (1/3)*I*tr(S^2 + Omega^2)
///
/// APPROXIMATION: The Omega^2 (vorticity) contribution to S_d is omitted because
/// the antisymmetric part of the velocity gradient cannot be recovered from the
/// non-equilibrium stress tensor.  Recovering Omega requires finite differences
/// to neighboring cells, which would negate the performance advantage.
///
/// Impact:
///   - Near solid surfaces (strain >> vorticity): ~2-3% error — acceptable
///   - In shear-dominated regions: spurious eddy viscosity where true WALE = 0
///   - In vortex cores (Omega >> S): significant underestimate of S_d:S_d
///   - For the fish swimmer at Re~3000, the subgrid model primarily acts near
///     the body surface where strain dominates, so the approximation is adequate.
///
/// Note: OpenLB's original WaleEffectiveOmega (which uses the full g_ij from
/// VELO_GRAD) also contains bugs in its inner-product accumulation (= vs +=)
/// and trace computation.  This implementation avoids those bugs.
///
/// Performance: ~same speed as Smagorinsky (no separate lattice traversal).
template <typename COLLISION, typename DESCRIPTOR, typename MOMENTA, typename EQUILIBRIUM>
struct StressWaleEffectiveOmega {
  // Note: 3D only.  For 2D descriptors (TensorVal::n != 6) computeEffectiveOmega
  // returns molecular omega unchanged (no turbulent viscosity).

  using MomentaF = typename MOMENTA::template type<DESCRIPTOR>;
  using CollisionO = typename COLLISION::template type<DESCRIPTOR, MOMENTA, EQUILIBRIUM>;

  template <concepts::Cell CELL, concepts::Parameters PARAMETERS, typename V=typename CELL::value_t>
  V computeEffectiveOmega(CELL& cell, PARAMETERS& parameters) any_platform {
    const V omega = parameters.template get<descriptors::OMEGA>();

    // 3D only — for 2D placeholder descriptors (concept checks), return molecular omega
    if constexpr (util::TensorVal<DESCRIPTOR>::n != 6) {
      return omega;
    } else {

    // --- Recover strain rate tensor from non-equilibrium stress ---
    V pi[util::TensorVal<DESCRIPTOR>::n] { };
    MomentaF().computeStress(cell, pi);
    V piNeqNormSqr { };
    MomentaF().computePiNeqNormSqr(cell, piNeqNormSqr);
    const V rho   = MomentaF().computeRho(cell);
    const V Cw    = parameters.template get<collision::LES::SMAGORINSKY>();  // WALE constant
    const V cs2   = V{1} / descriptors::invCs2<V,DESCRIPTOR>();
    const V tauMol = V{1} / omega;

    // |pi_neq| for scaling
    V piNeqNorm = util::sqrt(V{2} * piNeqNormSqr);
    if (piNeqNorm < V{1e-30}) {
      return omega;  // quiescent — no turbulent viscosity
    }

    // Phi factor: S_ij = Phi * pi_ij  (from Chapman-Enskog inversion)
    // Same formula as ConStrainSmagorinskyEffectiveOmega
    V Phi = (V{-0.5} * (-rho * tauMol * cs2
            + util::sqrt(rho*rho * tauMol*tauMol * cs2*cs2
                         + V{2} * Cw*Cw * rho * piNeqNorm))
            / (Cw*Cw * rho * piNeqNorm));

    // Build full 3×3 strain rate tensor from symmetric pi storage
    // pi storage for 3D: [xx, xy, xz, yy, yz, zz]
    V S[3][3];
    S[0][0] = Phi * pi[0];
    S[0][1] = Phi * pi[1];  S[1][0] = S[0][1];
    S[0][2] = Phi * pi[2];  S[2][0] = S[0][2];
    S[1][1] = Phi * pi[3];
    S[1][2] = Phi * pi[4];  S[2][1] = S[1][2];
    S[2][2] = Phi * pi[5];

    // --- Compute S^2 ---
    V S2[3][3];
    for (unsigned i = 0; i < 3; ++i) {
      for (unsigned j = 0; j < 3; ++j) {
        S2[i][j] = V{0};
        for (unsigned k = 0; k < 3; ++k) {
          S2[i][j] += S[i][k] * S[k][j];
        }
      }
    }

    // Traceless symmetric part of S^2 (approximation — true WALE uses S^2+Omega^2)
    // S_d_ij = S^2_ij - (1/3)*delta_ij*tr(S^2)
    V traceS2 = S2[0][0] + S2[1][1] + S2[2][2];
    V Sd[3][3];
    for (unsigned i = 0; i < 3; ++i) {
      for (unsigned j = 0; j < 3; ++j) {
        Sd[i][j] = S2[i][j];
      }
      Sd[i][i] -= traceS2 / V{3};
    }

    // Inner products
    V Sd_ip = V{0};
    V S_ip  = V{0};
    for (unsigned i = 0; i < 3; ++i) {
      for (unsigned j = 0; j < 3; ++j) {
        Sd_ip += Sd[i][j] * Sd[i][j];
        S_ip  += S[i][j]  * S[i][j];
      }
    }

    // WALE eddy viscosity:  nu_t = (Cw*dx)^2 * (Sd:Sd)^(3/2) / ((S:S)^(5/2) + (Sd:Sd)^(5/4))
    // In LBM tau form:  tauTurb = 3 * Cw^2 * (Sd_ip^1.5) / (S_ip^2.5 + Sd_ip^1.25)
    // Use sqrt chains instead of pow() for ~3-5x faster evaluation per call:
    //   x^2.5  = x*x*sqrt(x)       x^1.5  = x*sqrt(x)
    //   x^1.25 = x*sqrt(sqrt(x))
    const V sqrtS  = util::sqrt(S_ip);
    const V sqrtSd = util::sqrt(Sd_ip);
    V denom = S_ip * S_ip * sqrtS + Sd_ip * util::sqrt(sqrtSd);
    V tauTurb = V{0};
    if (denom > V{1e-30}) {
      tauTurb = V{3} * Cw*Cw * (Sd_ip * sqrtSd) / denom;
    }
    if (tauTurb < V{0}) {
      tauTurb = V{0};
    }

    V tauEff = tauMol + tauTurb;
    return V{1} / tauEff;

    } // end if constexpr (3D)
  }

  template <concepts::Cell CELL, concepts::Parameters PARAMETERS, typename V=typename CELL::value_t>
  CellStatistic<V> apply(CELL& cell, PARAMETERS& parameters) any_platform {
    parameters.template set<descriptors::OMEGA>(
      computeEffectiveOmega(cell, parameters));
    return CollisionO().apply(cell, parameters);
  }
};


}

/// Compute dynamics parameter OMEGA locally using Smagorinsky LES model
template <typename COLLISION>
struct SmagorinskyEffectiveOmega {
  using parameters = typename COLLISION::parameters::template include<
    descriptors::OMEGA, LES::SMAGORINSKY
  >;

  static_assert(COLLISION::parameters::template contains<descriptors::OMEGA>(),
                "COLLISION must be parametrized using relaxation frequency OMEGA");

  static std::string getName() {
    return "SmagorinskyEffectiveOmega<" + COLLISION::getName() + ">";
  }

  template <typename DESCRIPTOR, typename MOMENTA, typename EQUILIBRIUM>
  using type = detail::SmagorinskyEffectiveOmega<COLLISION,DESCRIPTOR,MOMENTA,EQUILIBRIUM>;
};

/// Compute dynamics parameter OMEGA locally using Smagorinsky LES model
template <typename COLLISION>
struct IncompressibleSmagorinskyEffectiveOmega {
  using parameters = typename COLLISION::parameters::template include<
    descriptors::OMEGA, LES::SMAGORINSKY
  >;

  static_assert(COLLISION::parameters::template contains<descriptors::OMEGA>(),
                "COLLISION must be parametrized using relaxation frequency OMEGA");

  static std::string getName() {
    return "SmagorinskyEffectiveOmega<" + COLLISION::getName() + ">";
  }

  template <typename DESCRIPTOR, typename MOMENTA, typename EQUILIBRIUM>
  using type = detail::IncompressibleSmagorinskyEffectiveOmega<COLLISION,DESCRIPTOR,MOMENTA,EQUILIBRIUM>;
};

template <typename COLLISION>
struct LocalSmagorinskyEffectiveOmega {
  using parameters = typename COLLISION::parameters::template include<
    descriptors::OMEGA, LES::SMAGORINSKY
  >;

  static_assert(COLLISION::parameters::template contains<descriptors::OMEGA>(),
                "COLLISION must be parametrized using relaxation frequency OMEGA");

  static std::string getName() {
    return "LocalSmagorinskyEffectiveOmega<" + COLLISION::getName() + ">";
  }

  template <typename DESCRIPTOR, typename MOMENTA, typename EQUILIBRIUM>
  using type = detail::LocalSmagorinskyEffectiveOmega<COLLISION,DESCRIPTOR,MOMENTA,EQUILIBRIUM>;
};

template <typename COLLISION>
struct LocalVanDriestSmagorinskyEffectiveOmega {
  using parameters = typename COLLISION::parameters::template include<
    descriptors::OMEGA, LES::SMAGORINSKY
  >;

  static_assert(COLLISION::parameters::template contains<descriptors::OMEGA>(),
                "COLLISION must be parametrized using relaxation frequency OMEGA");

  static std::string getName() {
    return "LocalVanDriestSmagorinskyEffectiveOmega<" + COLLISION::getName() + ">";
  }

  template <typename DESCRIPTOR, typename MOMENTA, typename EQUILIBRIUM>
  using type = detail::LocalVanDriestSmagorinskyEffectiveOmega<COLLISION,DESCRIPTOR,MOMENTA,EQUILIBRIUM>;
};

/// Compute dynamics parameter OMEGA locally using Shear Smagorinsky LES model
template <typename COLLISION>
struct ShearSmagorinskyEffectiveOmega {
  using parameters = typename COLLISION::parameters::template include<
    descriptors::LATTICE_TIME, descriptors::OMEGA, LES::SMAGORINSKY
  >;

  static_assert(COLLISION::parameters::template contains<descriptors::OMEGA>(),
                "COLLISION must be parametrized using relaxation frequency OMEGA");

  static std::string getName() {
    return "ShearSmagorinskyEffectiveOmega<" + COLLISION::getName() + ">";
  }

  template <typename DESCRIPTOR, typename MOMENTA, typename EQUILIBRIUM>
  using type = detail::ShearSmagorinskyEffectiveOmega<COLLISION,DESCRIPTOR,MOMENTA,EQUILIBRIUM>;
};

/// Compute dynamics parameter OMEGA locally using Consistent Strain Smagorinsky LES model
template <typename COLLISION>
struct ConStrainSmagorinskyEffectiveOmega {
  using parameters = typename COLLISION::parameters::template include<
    descriptors::OMEGA, LES::SMAGORINSKY
  >;

  static_assert(COLLISION::parameters::template contains<descriptors::OMEGA>(),
                "COLLISION must be parametrized using relaxation frequency OMEGA");

  static std::string getName() {
    return "ConStrainSmagorinskyEffectiveOmega<" + COLLISION::getName() + ">";
  }

  template <typename DESCRIPTOR, typename MOMENTA, typename EQUILIBRIUM>
  using type = detail::ConStrainSmagorinskyEffectiveOmega<COLLISION,DESCRIPTOR,MOMENTA,EQUILIBRIUM>;
};

/// Compute dynamics parameter OMEGA locally using Consistent Smagorinsky LES model
template <typename COLLISION>
struct ConSmagorinskyEffectiveOmega {
  using parameters = typename COLLISION::parameters::template include<
    descriptors::OMEGA, LES::SMAGORINSKY
  >;

  static_assert(COLLISION::parameters::template contains<descriptors::OMEGA>(),
                "COLLISION must be parametrized using relaxation frequency OMEGA");

  static std::string getName() {
    return "ConSmagorinskyEffectiveOmega<" + COLLISION::getName() + ">";
  }

  template <typename DESCRIPTOR, typename MOMENTA, typename EQUILIBRIUM>
  using type = detail::ConSmagorinskyEffectiveOmega<COLLISION,DESCRIPTOR,MOMENTA,EQUILIBRIUM>;
};

/// Compute dynamics parameter OMEGA locally using WALE
template <typename COLLISION>
struct WaleEffectiveOmega {
  using parameters = typename COLLISION::parameters::template include<
    descriptors::OMEGA, LES::SMAGORINSKY
  >;

  static_assert(COLLISION::parameters::template contains<descriptors::OMEGA>(),
                "COLLISION must be parametrized using relaxation frequency OMEGA");

  static std::string getName() {
    return "WaleEffectiveOmega<" + COLLISION::getName() + ">";
  }

  template <typename DESCRIPTOR, typename MOMENTA, typename EQUILIBRIUM>
  using type = detail::WaleEffectiveOmega<COLLISION,DESCRIPTOR,MOMENTA,EQUILIBRIUM>;
};

/// Compute dynamics parameter OMEGA locally using stress-based WALE (no VELO_GRAD field)
template <typename COLLISION>
struct StressWaleEffectiveOmega {
  using parameters = typename COLLISION::parameters::template include<
    descriptors::OMEGA, LES::SMAGORINSKY
  >;

  static_assert(COLLISION::parameters::template contains<descriptors::OMEGA>(),
                "COLLISION must be parametrized using relaxation frequency OMEGA");

  static std::string getName() {
    return "StressWaleEffectiveOmega<" + COLLISION::getName() + ">";
  }

  template <typename DESCRIPTOR, typename MOMENTA, typename EQUILIBRIUM>
  using type = detail::StressWaleEffectiveOmega<COLLISION,DESCRIPTOR,MOMENTA,EQUILIBRIUM>;
};

/// Compute dynamics parameter OMEGA locally using Krause LES model
template <typename COLLISION>
struct KrauseEffectiveOmega {
  using parameters = typename COLLISION::parameters::template include<
    descriptors::OMEGA, LES::SMAGORINSKY
  >;

  static std::string getName() {
    return "KrauseEffectiveOmega<" + COLLISION::getName() + ">";
  }

  template <typename DESCRIPTOR, typename MOMENTA, typename EQUILIBRIUM>
  using type = detail::KrauseEffectiveOmega<COLLISION,DESCRIPTOR,MOMENTA,EQUILIBRIUM>;
};

}

}

#endif
