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
  constexpr double v_max = 6;

  std::array<double, N_pt_v_pll> v_pll_arr =
      linspace<N_pt_v_pll>(-v_max, v_max);
  std::array<double, N_pt_v_perp> v_perp_arr = linspace<N_pt_v_perp>(0, v_max);

  double temp_f = 2.;
  double u_pll_f = 0.5;
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> f =
      fill_drifting_maxwellian<N_pt_v_pll, N_pt_v_perp>(v_pll_arr, v_perp_arr,
                                                        temp_f, u_pll_f);
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> g =
      fill_centred_maxwellian<N_pt_v_pll, N_pt_v_perp>(v_pll_arr, v_perp_arr);

  std::cout << "### Density ###" << std::endl;
  std::cout << "Density of f: " << density(f, v_pll_arr, v_perp_arr)
            << std::endl;
  std::cout << "Density of g: " << density(g, v_pll_arr, v_perp_arr)
            << std::endl;
  std::cout << "Sum of the two: "
            << density(f, v_pll_arr, v_perp_arr) +
                   density(g, v_pll_arr, v_perp_arr)
            << std::endl;
  std::cout << "Density of the sum: " << density(f + g, v_pll_arr, v_perp_arr)
            << std::endl;
  std::cout << "Density of the difference: "
            << density(f - g, v_pll_arr, v_perp_arr) << std::endl;

  std::cout << "### Fluid velocity ###" << std::endl;
  std::cout << "Fluid velocity of f: "
            << fluid_velocity_pll(f, v_pll_arr, v_perp_arr) << std::endl;
  std::cout << "Fluid velocity of g: "
            << fluid_velocity_pll(g, v_pll_arr, v_perp_arr) << std::endl;
  std::cout << "Sum of the two: "
            << fluid_velocity_pll(f, v_pll_arr, v_perp_arr) +
                   fluid_velocity_pll(g, v_pll_arr, v_perp_arr)
            << std::endl;
  std::cout << "Fluid velocity of the sum: "
            << fluid_velocity_pll(f + g, v_pll_arr, v_perp_arr) << std::endl;

  std::cout << "### energy ###" << std::endl;
  std::cout << "Energy of f: " << energy(f, v_pll_arr, v_perp_arr) << std::endl;
  std::cout << "Energy of g: " << energy(g, v_pll_arr, v_perp_arr) << std::endl;
  std::cout << "Sum of the two: "
            << energy(f, v_pll_arr, v_perp_arr) +
                   energy(g, v_pll_arr, v_perp_arr)
            << std::endl;
  std::cout << "Energy of the sum: " << energy(f + g, v_pll_arr, v_perp_arr)
            << std::endl;
  double avg_error = 0;
  double avg_rel_error = 0;
  unsigned int nb_pts = 0;

  // test of interpolation
  for (double w_perp = 0; w_perp < v_max; w_perp += 0.01) {
    for (double w_pll = -v_max; w_pll < v_max; w_pll += 0.01) {
      nb_pts++;
      double interpolated =
          interp2D_uniform(f, v_pll_arr, v_perp_arr, w_pll, w_perp);
      double real =
          normalised_drifting_maxwellian_gyro(w_pll, w_perp, temp_f, u_pll_f);
      avg_error += std::abs(interpolated - real);
      if (std::abs(interpolated + real) > 0) {
        avg_rel_error +=
            std::abs(interpolated - real) / std::abs(interpolated + real);
      }
    }
  }
  avg_error /= nb_pts;
  avg_rel_error /= nb_pts;
  std::cout << "### Interpolation ###" << std::endl;
  std::cout << "Average of absolute error: " << avg_error << std::endl;
  std::cout << "Average of relative error: " << avg_rel_error << std::endl;

  // test of maxwellian
  double thermal_ratio = 2;
  double temperature_ratio = 1 / (thermal_ratio * thermal_ratio);
  double fluid_pll = 0.5;
  double cum_error = 0;
  for (std::size_t i_vpll = 0; i_vpll < N_pt_v_pll; i_vpll++) {
    double v_pll = v_pll_arr[i_vpll];
    for (std::size_t i_vperp = 0; i_vperp < N_pt_v_perp; i_vperp++) {
      double v_perp = v_perp_arr[i_vperp];
      double first = std::pow(thermal_ratio, 3) *
                     normalised_drifting_maxwellian_gyro(v_pll * thermal_ratio,
                                                         v_perp * thermal_ratio,
                                                         1.0, fluid_pll);
      double second = normalised_drifting_maxwellian_gyro(
          v_pll, v_perp, temperature_ratio, fluid_pll / thermal_ratio);
      cum_error += std::abs(first - second);
    }
  }
  std::cout << "### Maxwellians ###" << std::endl;
  std::cout << "Cumulative error: " << cum_error << std::endl;

  // test of integration
  std::array<double, 500> x_arr = linspace<500>(0, 3);
  std::array<double, 500> function_x;
  for (unsigned int i = 0; i < 500; i++) {
    // x^2-1 has integral x^3/3 - x
    function_x[i] = x_arr[i] * x_arr[i] - 1;
  }
  std::cout << "### Integration ###" << std::endl;
  std::cout << "Analytic value: 6\n"
            << "Approximate value: " << integrate(function_x, x_arr)
            << std::endl;

  // of serialization
  std::array<double, 500> to_serialize = linspace<500>(1, 2);
  serialize(to_serialize, "serialization");
  std::array<double, 500> serialized = deserialize<500>("serialization");
  double error = 0;
  for (unsigned int i = 0; i < 500; i++) {
    error += std::abs(to_serialize[i] - serialized[i]);
  }
  std::cout << "### Serialization ###" << std::endl;
  std::cout << "Sum of errors: " << error << std::endl;

  return 0;
}
