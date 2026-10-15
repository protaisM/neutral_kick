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

  constexpr std::size_t N_pt_v_pll = 48;
  constexpr std::size_t N_pt_v_perp = 24;
  constexpr double v_max = 6;
  constexpr double PRECISION = 1e-5;
  constexpr std::size_t term_precision = 64;

  Normalisation_infos normalisation;
  normalisation.B_0 = 30;
  normalisation.n_0 = 1e20;
  normalisation.sqrt_mi_me = std::sqrt(1836);
  normalisation.T_0 = 20;

  std::array<double, N_pt_v_pll> v_pll = linspace<N_pt_v_pll>(-v_max, v_max);
  std::array<double, N_pt_v_perp> v_perp = linspace<N_pt_v_perp>(0, v_max);

  Neutrals_Infos neutrals;
  neutrals.temperature = 4;
  neutrals.v_fluid_pll = 0;

  std::unique_ptr<Elec_IZ_in<N_pt_v_pll, N_pt_v_perp>> iz_in =
      std::make_unique<Elec_IZ_in<N_pt_v_pll, N_pt_v_perp>>();
  iz_in->precompute_neutrals(neutrals, v_pll, v_perp, normalisation);
  std::unique_ptr<Elec_IZ_sc<N_pt_v_pll, N_pt_v_perp, term_precision>> iz_sc =
      std::make_unique<Elec_IZ_sc<N_pt_v_pll, N_pt_v_perp, term_precision>>();
  iz_sc->precompute_neutrals(neutrals, v_pll, v_perp, normalisation);
  std::unique_ptr<Elec_IZ_ej<N_pt_v_pll, N_pt_v_perp, term_precision>> iz_ej =
      std::make_unique<Elec_IZ_ej<N_pt_v_pll, N_pt_v_perp, term_precision>>();
  iz_ej->precompute_neutrals(neutrals, v_pll, v_perp, normalisation);

  std::array<double, 3> plasma_temp{0.5, 1, 1.5};
  std::array<double, 2> plasma_vel{0., 0.2};

  std::size_t current = 0;
  std::size_t total = 3 * 2;

  for (double T_e : plasma_temp) {
    for (double v_e : plasma_vel) {
      current++;
      GyroDistrFct<N_pt_v_pll, N_pt_v_perp> f_e =
          fill_drifting_maxwellian<N_pt_v_pll, N_pt_v_perp>(v_pll, v_perp, T_e,
                                                            v_e);
      GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_in_e{};
      iz_in->compute_term(S_in_e, f_e);
      GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_sc_e{};
      iz_sc->compute_term(S_sc_e, f_e, v_pll, v_perp, normalisation, neutrals);
      GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_ej_e{};
      iz_ej->compute_term(S_ej_e, f_e, v_pll, v_perp);
      GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_rad{};
      elec_iz_rad(S_rad, f_e, v_pll, v_perp, normalisation);
      GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_i{};
      ion_iz(S_i, f_e, v_pll, v_perp, neutrals, normalisation);

      double n_in = density(S_in_e, v_pll, v_perp);
      double n_sc = density(S_sc_e, v_pll, v_perp);
      double n_ej = density(S_ej_e, v_pll, v_perp);
      double n_rad = density(S_rad, v_pll, v_perp);
      double n_i = density(S_i, v_pll, v_perp);

      if (!similar(n_in, n_sc, PRECISION)) {
        std::cerr << "Density for sc not matching\n";
      }
      if (!similar(n_in, n_ej, PRECISION)) {
        std::cerr << "Density for ej not matching\n";
      }
      if (!similar(n_rad, 0, PRECISION)) {
        std::cerr << "Density for rad not 0\n";
      }
      if (!similar(n_in, n_i, PRECISION)) {
        std::cerr << "Density for ions not matching\n";
      }
      if (v_e == 0) {
        if (!similar(n_in,
                     normalised_sigma_v_iz(sigma_I_beb, T_e, normalisation),
                     PRECISION)) {
          std::cerr << "Density for fluid not matching\n";
        }
        double S_E = energy_density(S_sc_e - S_in_e + S_ej_e, v_pll, v_perp);
        if (!similar(S_E,
                     -(E_I / normalisation.T_0) *
                         normalised_sigma_v_iz(sigma_I_beb, T_e, normalisation),
                     PRECISION)) {
          std::cerr << "Energy density for fluid not matching\n";
        }
        double E = energy(S_sc_e - S_in_e + S_ej_e, v_pll, v_perp);
        if (!similar(E, -(E_I / normalisation.T_0), PRECISION)) {
          std::cerr << "Energy for fluid not matching\n";
        }
        double S_E_rad = energy_density(S_rad, v_pll, v_perp);
        if (!similar(
                S_E_rad,
                (Delta_E_1_3 / normalisation.T_0) *
                    normalised_sigma_v_iz(sigma_exc_1_3, T_e, normalisation),
                PRECISION)) {
          std::cerr << "Energy for rad not matching\n";
        }
        double E_rad = energy(S_rad, v_pll, v_perp);
        if (!similar(E_rad, (Delta_E_1_3 / normalisation.T_0), PRECISION)) {
          std::cerr << "Energy for rad not matching\n";
        }
      }
      std::cout << current << " on " << total << " passed" << std::endl;
    }
  }

  return 0;
}
