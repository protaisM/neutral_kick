#include <array>
#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>

#include "distr_fct.hpp"
#include "gyroaverage.hpp"
#include "ion_cx.hpp"
#include "normalisation.hpp"
#include "numpy_like.hpp"

int main() {

  constexpr std::size_t N_pt_v_pll = 64;
  constexpr std::size_t N_pt_v_perp = 64;
  constexpr double v_max = 6;
  constexpr double PRECISION = 1e-5;

  Normalisation_infos norm_infos;
  norm_infos.B_0 = 30;
  norm_infos.n_0 = 1e20;
  norm_infos.sqrt_mi_me = std::sqrt(1836);

  std::array<double, N_pt_v_pll> v_pll = linspace<N_pt_v_pll>(-v_max, v_max);
  std::array<double, N_pt_v_perp> v_perp = linspace<N_pt_v_perp>(0, v_max);

  // neutrals
  Neutrals_Infos neutrals;
  std::array<double, 2> plasma_temp{10, 50};
  std::array<double, 2> neutral_temp{4, 10};
  std::array<double, 2> plasma_vpll{0, 0.5};
  std::array<double, 2> neutral_vpll{-0.25, 0.};

  std::size_t current = 0;
  std::size_t total = 2 * 2 * 2 * 2;

  for (double T0 : plasma_temp) {
    norm_infos.T_0 = T0;
    for (double T_N : neutral_temp) {
      neutrals.temperature = T_N;
      for (double v_0 : plasma_vpll) {
        for (double v_N : neutral_vpll) {
          current++;
          neutrals.v_fluid_pll = v_N;
          GyroDistrFct<N_pt_v_pll, N_pt_v_perp> f_i =
              fill_drifting_maxwellian<N_pt_v_pll, N_pt_v_perp>(v_pll, v_perp,
                                                                1., v_0);
          GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_CX_pos{};
          GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_CX_neg{};
          ion_cx(S_CX_pos, S_CX_neg, f_i, v_pll, v_perp, neutrals, norm_infos);
          assert(similar(density(S_CX_pos, v_pll, v_perp),
                         density(S_CX_neg, v_pll, v_perp), PRECISION));
          double rel_error = std::abs(density(S_CX_pos, v_pll, v_perp) -
                                      density(S_CX_neg, v_pll, v_perp)) /
                             (density(S_CX_pos, v_pll, v_perp) +
                              density(S_CX_neg, v_pll, v_perp));
          assert(similar(rel_error, 0., PRECISION));
          std::cout << current << " on " << total << " passed" << std::endl;
        }
      }
    }
  }

  return 0;
}
