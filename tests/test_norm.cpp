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

int main() {

  constexpr std::size_t N_pt_v_pll = 32;
  constexpr std::size_t N_pt_v_perp = 16;
  constexpr std::size_t u_precision = N_pt_v_pll / 2;
  constexpr std::size_t vperp_precision = N_pt_v_pll / 2;
  constexpr double v_max = 8;
  constexpr double M_PRECISION = 1e-14;

  std::array<double, N_pt_v_pll> v_pll = linspace<N_pt_v_pll>(-v_max, v_max);
  std::array<double, N_pt_v_perp> v_perp = linspace<N_pt_v_perp>(0, v_max);

  // first normalisation and neutrals
  Normalisation_infos norm_1;
  norm_1.B_0 = 3;
  norm_1.n_0 = 1e20;
  norm_1.sqrt_mi_me = 1. / 2.;
  norm_1.T_0 = 20;

  Neutrals_Infos neutrals_1;
  neutrals_1.temperature = 40;
  neutrals_1.v_fluid_pll = 0;

  std::unique_ptr<Elec_IZ_in<N_pt_v_pll, N_pt_v_perp, vperp_precision>>
      iz_in_1 = std::make_unique<
          Elec_IZ_in<N_pt_v_pll, N_pt_v_perp, vperp_precision>>();
  iz_in_1->precompute_neutrals(neutrals_1, v_pll, v_max + 1, norm_1);
  std::unique_ptr<
      Elec_IZ_sc<N_pt_v_pll, N_pt_v_perp, u_precision, vperp_precision>>
      iz_sc_1 = std::make_unique<
          Elec_IZ_sc<N_pt_v_pll, N_pt_v_perp, u_precision, vperp_precision>>();
  iz_sc_1->precompute_neutrals(neutrals_1, v_pll, v_max + 1, norm_1);
  std::unique_ptr<Elec_IZ_ej<N_pt_v_pll, N_pt_v_perp, u_precision, vperp_precision>> iz_ej_1 =
      std::make_unique<Elec_IZ_ej<N_pt_v_pll, N_pt_v_perp, u_precision, vperp_precision>>();
  iz_ej_1->precompute_neutrals(neutrals_1, v_pll, v_max + 1, norm_1);

  // second normalisation and neutrals
  Normalisation_infos norm_2;
  norm_2.B_0 = 3;
  norm_2.n_0 = 1e20;
  norm_2.sqrt_mi_me = 1;
  norm_2.T_0 = 20;

  Neutrals_Infos neutrals_2;
  neutrals_2.temperature = 40. * 4.;
  neutrals_2.v_fluid_pll = 0;

  std::unique_ptr<Elec_IZ_in<N_pt_v_pll, N_pt_v_perp, vperp_precision>>
      iz_in_2 = std::make_unique<
          Elec_IZ_in<N_pt_v_pll, N_pt_v_perp, vperp_precision>>();
  iz_in_2->precompute_neutrals(neutrals_2, v_pll, v_max + 1, norm_2);
  std::unique_ptr<
      Elec_IZ_sc<N_pt_v_pll, N_pt_v_perp, u_precision, vperp_precision>>
      iz_sc_2 = std::make_unique<
          Elec_IZ_sc<N_pt_v_pll, N_pt_v_perp, u_precision, vperp_precision>>();
  iz_sc_2->precompute_neutrals(neutrals_2, v_pll, v_max + 1, norm_2);
  std::unique_ptr<
      Elec_IZ_ej<N_pt_v_pll, N_pt_v_perp, u_precision, vperp_precision>>
      iz_ej_2 = std::make_unique<
          Elec_IZ_ej<N_pt_v_pll, N_pt_v_perp, u_precision, vperp_precision>>();
  iz_ej_2->precompute_neutrals(neutrals_2, v_pll, v_max + 1, norm_2);

  // comparison
  std::array<double, 5> plasma_temp{0.5, 0.75, 1, 1.25, 1.5};
  std::array<double, 3> plasma_vel{0., 0.2, 0.4};

  std::size_t current = 0;
  std::size_t total = 5 * 3;

  for (double T_e : plasma_temp) {
    for (double v_e : plasma_vel) {
      current++;
      GyroDistrFct<N_pt_v_pll, N_pt_v_perp> f_e =
          fill_drifting_maxwellian<N_pt_v_pll, N_pt_v_perp>(v_pll, v_perp, T_e,
                                                            v_e);
      GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_in_e_1{};
      iz_in_1->compute_term(S_in_e_1, f_e, v_pll, v_perp);
      GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_sc_e_1{};
      iz_sc_1->compute_term(S_sc_e_1, f_e, v_pll, v_perp, norm_1, neutrals_1);
      GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_ej_e_1{};
      iz_ej_1->compute_term(S_ej_e_1, f_e, v_pll, v_perp, norm_1, neutrals_1);

      GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_i_1{};
      // for the moment it takes too long to compute this
      // ion_iz(S_i_1, f_e, v_pll, v_perp, neutrals_1, norm_1);

      GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_in_e_2{};
      iz_in_2->compute_term(S_in_e_2, f_e, v_pll, v_perp);
      GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_sc_e_2{};
      iz_sc_2->compute_term(S_sc_e_2, f_e, v_pll, v_perp, norm_2, neutrals_2);
      GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_ej_e_2{};
      iz_ej_2->compute_term(S_ej_e_2, f_e, v_pll, v_perp, norm_2, neutrals_2);

      GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_i_2{};
      // ion_iz(S_i_2, f_e, v_pll, v_perp, neutrals_2, norm_2);

      S_in_e_2 = (norm_1.sqrt_mi_me / norm_2.sqrt_mi_me) * S_in_e_2;
      S_sc_e_2 = (norm_1.sqrt_mi_me / norm_2.sqrt_mi_me) * S_sc_e_2;
      S_ej_e_2 = (norm_1.sqrt_mi_me / norm_2.sqrt_mi_me) * S_ej_e_2;

      double abs_error_in = abs_max(S_in_e_1 - S_in_e_2);
      double rel_error_in =
          abs_error_in / (abs_max(S_in_e_1) + abs_max(S_in_e_2));
      assert(similar(rel_error_in, 0., M_PRECISION));

      double abs_error_sc = abs_max(S_sc_e_1 - S_sc_e_2);
      double rel_error_sc =
          abs_error_sc / (abs_max(S_sc_e_1) + abs_max(S_sc_e_2));
      std::cout << rel_error_sc << std::endl;
      assert(similar(rel_error_sc, 0., M_PRECISION));

      double abs_error_ej = abs_max(S_ej_e_1 - S_ej_e_2);
      double rel_error_ej =
          abs_error_ej / (abs_max(S_ej_e_1) + abs_max(S_ej_e_2));
      assert(similar(rel_error_ej, 0., M_PRECISION));

      std::cout << current << " on " << total << " passed" << std::endl;
    }
  }

  return 0;
}
