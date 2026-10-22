#include <array>
#include <cmath>
#include <iostream>

#include "elec_iz_ej.hpp"
#include "elec_iz_in.hpp"
#include "elec_iz_sc.hpp"
#include "gyroaverage.hpp"
#include "ion_cx.hpp"
#include "normalisation.hpp"
#include "numpy_like.hpp"

int main() {

  constexpr std::size_t N_pt_v_pll = 48;
  constexpr std::size_t N_pt_v_perp = 24;
  constexpr double v_max = 6;
  constexpr double M_PRECISION = 1e-14;
  constexpr std::size_t term_precision = N_pt_v_pll / 2;

  Normalisation_infos normalisation;
  normalisation.B_0 = 3;
  normalisation.n_0 = 1e20;
  normalisation.sqrt_mi_me = std::sqrt(1836);
  normalisation.T_0 = 20;

  std::array<double, N_pt_v_pll> v_pll_arr =
      linspace<N_pt_v_pll>(-v_max, v_max);
  std::array<double, N_pt_v_perp> v_perp_arr = linspace<N_pt_v_perp>(0, v_max);

  Neutrals_Infos neutrals;
  neutrals.temperature = 4;
  neutrals.v_fluid_pll = 0;

  for (double delta_v_pll : v_perp_arr) {
    for (double v_perp : v_perp_arr) {
      for (double w_perp : v_perp_arr) {
        double G_cx_1 =
            compute_G_cx(delta_v_pll, v_perp, w_perp, normalisation);
        double G_cx_2 =
            compute_G_cx(delta_v_pll, w_perp, v_perp, normalisation);
        assert(similar(G_cx_1, G_cx_2, M_PRECISION));

        double G_I_1 = compute_G_I(delta_v_pll, v_perp, w_perp, normalisation);
        double G_I_2 = compute_G_I(delta_v_pll, w_perp, v_perp, normalisation);
        assert(similar(G_I_1, G_I_2, M_PRECISION));

        std::array<double, term_precision> u_arr =
            create_u_arr_sc<term_precision>(delta_v_pll, v_perp,
                                            std::sqrt(2 * v_max * v_max),
                                            normalisation, neutrals);
        for (double u : u_arr) {
          double G_sc_1 =
              compute_G_sc(delta_v_pll, v_perp, w_perp, u, normalisation);
          double G_sc_2 =
              compute_G_sc(delta_v_pll, w_perp, v_perp, u, normalisation);
          assert(similar(G_sc_1, G_sc_2, M_PRECISION));

          double G_ej_1 =
              compute_G_ej(delta_v_pll, v_perp, w_perp, u, normalisation);
          double G_ej_2 =
              compute_G_ej(delta_v_pll, w_perp, v_perp, u, normalisation);
          assert(similar(G_ej_1, G_ej_2, M_PRECISION));
        }
      }
    }
  }

  return 0;
}
