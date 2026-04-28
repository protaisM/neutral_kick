#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>

#include "distr_fct.hpp"
#include "gyro_terms.hpp"
#include "gyroaverage.hpp"
#include "numpy_like.hpp"

int main() {

  constexpr std::size_t N_pt_v_pll = 64;
  constexpr std::size_t N_pt_v_perp = 32;
  constexpr double v_max = 4;

  std::array<double, N_pt_v_pll> v_pll = linspace<N_pt_v_pll>(-v_max, v_max);
  std::array<double, N_pt_v_perp> v_perp = linspace<N_pt_v_perp>(0, v_max);

  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> f_N =
      fill_maxwellian<N_pt_v_pll, N_pt_v_perp>(v_pll, v_perp);
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> f_i =
      fill_drifting_maxwellian<N_pt_v_pll, N_pt_v_perp>(v_pll, v_perp);

  std::unique_ptr<Precomputed<N_pt_v_pll, N_pt_v_perp>> G_CX =
      std::make_unique<Precomputed<N_pt_v_pll, N_pt_v_perp>>();
  compute_G_CX(*G_CX, v_pll, v_perp);

  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_CX;
  compute_CX_term(S_CX, f_i, f_N, v_pll, v_perp, *G_CX);

  serialize(f_i, "f_i");
  serialize(f_N, "f_N");
  serialize(v_pll, "v_pll");
  serialize(v_perp, "v_perp");
  serialize(*G_CX, "G_CX");
  serialize(S_CX, "S_CX");

  return 0;
}
