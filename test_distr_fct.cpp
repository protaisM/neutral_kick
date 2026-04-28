#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>

#include "distr_fct.hpp"
#include "numpy_like.hpp"

int main() {

  constexpr std::size_t N_pt_v_pll = 256;
  constexpr std::size_t N_pt_v_perp = 256;
  constexpr double v_max = 4;

  std::array<double, N_pt_v_pll> v_pll = linspace<N_pt_v_pll>(-v_max, v_max);
  std::array<double, N_pt_v_perp> v_perp = linspace<N_pt_v_perp>(0, v_max);

  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> f_i =
      fill_maxwellian<N_pt_v_pll, N_pt_v_perp>(v_pll, v_perp);

  serialize(f_i, "f_i");
  serialize(v_pll, "v_pll");
  serialize(v_perp, "v_perp");

  // test of integration
  std::array<double, 500> x_arr = linspace<500>(0, 3);
  std::array<double, 500> function_x;
  for (unsigned int i = 0; i < 500; i++) {
    // x^2-1 has integral x^3/3 - x
    function_x[i] = x_arr[i] * x_arr[i] - 1;
  }
  std::cout << "Analytic value: 6\n"
            << "Approximate value: " << integrate(function_x, x_arr)
            << std::endl;

  return 0;
}
