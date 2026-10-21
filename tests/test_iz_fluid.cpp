#include <array>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>

#include "cross_sections.hpp"
#include "distr_fct.hpp"
#include "elec_iz_ej.hpp"
#include "elec_iz_in.hpp"
#include "elec_iz_rad.hpp"
#include "elec_iz_sc.hpp"
#include "gyroaverage.hpp"
#include "ion_iz.hpp"
#include "normalisation.hpp"
#include "numpy_like.hpp"
#include "sigma_v.hpp"

int main() {

  constexpr std::size_t N_pt_v_pll = 128;
  constexpr std::size_t N_pt_v_perp = 64;
  constexpr std::size_t vperp_precision = N_pt_v_perp * 2;
  constexpr double v_max = 8;
  constexpr double REL_PRECISION = 1e-3;

  Normalisation_infos normalisation;
  normalisation.B_0 = 30;
  normalisation.n_0 = 1e20;
  normalisation.sqrt_mi_me = std::sqrt(1836);
  normalisation.T_0 = 20;

  std::array<double, N_pt_v_pll> v_pll = linspace<N_pt_v_pll>(-v_max, v_max);
  std::array<double, N_pt_v_perp> v_perp = linspace<N_pt_v_perp>(0, v_max);

  Neutrals_Infos neutrals;
  neutrals.temperature = 0;
  neutrals.v_fluid_pll = 0;

  std::unique_ptr<Elec_IZ_in<N_pt_v_pll, N_pt_v_perp, vperp_precision>> iz_in =
      std::make_unique<Elec_IZ_in<N_pt_v_pll, N_pt_v_perp, vperp_precision>>();
  iz_in->precompute_neutrals(neutrals, v_pll, v_max + 1, normalisation);

  std::array<double, 5> plasma_temp{0.5, 0.75, 1, 1.25, 1.5};

  for (double T_e : plasma_temp) {
    GyroDistrFct<N_pt_v_pll, N_pt_v_perp> f_e =
        fill_drifting_maxwellian<N_pt_v_pll, N_pt_v_perp>(v_pll, v_perp, T_e,
                                                          0.);
    GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_in_e{};
    iz_in->compute_term(S_in_e, f_e, v_pll, v_perp);

    double n_in = density(S_in_e, v_pll, v_perp);
    double error =
        std::abs(n_in -
                 normalised_sigma_v_iz(sigma_I_beb, T_e, normalisation)) /
        (n_in + normalised_sigma_v_iz(sigma_I_beb, T_e, normalisation));
    assert(similar(error, 0., REL_PRECISION));
  }

  return 0;
}
