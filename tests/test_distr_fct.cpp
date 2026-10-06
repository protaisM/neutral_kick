#include <array>
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

#include "distr_fct.hpp"
#include "numpy_like.hpp"

int main() {

  constexpr std::size_t N_pt_v_pll = 512;
  constexpr std::size_t N_pt_v_perp = 256;
  constexpr double v_max = 8;
  constexpr double PRECISION = 1e-3;
  constexpr double M_PRECISION = 1e-14;

  std::array<double, N_pt_v_pll> v_pll_arr =
      linspace<N_pt_v_pll>(-v_max, v_max);
  std::array<double, N_pt_v_perp> v_perp_arr = linspace<N_pt_v_perp>(0, v_max);

  double const temp_f = 2.;
  double const u_pll_f = 0.5;
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> f =
      fill_drifting_maxwellian<N_pt_v_pll, N_pt_v_perp>(v_pll_arr, v_perp_arr,
                                                        temp_f, u_pll_f);
  double const temp_g = 1.;
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> g =
      fill_centred_maxwellian<N_pt_v_pll, N_pt_v_perp>(v_pll_arr, v_perp_arr,
                                                       temp_g);

  std::cout << "### Density cheks ###" << std::endl;
  if (!similar(density(f, v_pll_arr, v_perp_arr), 1., PRECISION)) {
    throw std::runtime_error("Wrong density");
  }
  if (!similar(density(g, v_pll_arr, v_perp_arr), 1., PRECISION)) {
    throw std::runtime_error("Wrong density");
  }
  if (!similar(density(f, v_pll_arr, v_perp_arr) +
                   density(g, v_pll_arr, v_perp_arr),
               density(f + g, v_pll_arr, v_perp_arr), PRECISION)) {
    throw std::runtime_error("Wrong density");
  }
  if (!similar(density(f - g, v_pll_arr, v_perp_arr), 0., PRECISION)) {
    throw std::runtime_error("Wrong density");
  }
  std::cout << "passed" << std::endl;

  std::cout << "### Fluid velocity checks ###" << std::endl;
  if (!similar(pll_fluid_velocity(f, v_pll_arr, v_perp_arr), u_pll_f,
               PRECISION)) {
    throw std::runtime_error("Wrong fluid velocity");
  }
  if (!similar(pll_fluid_velocity(g, v_pll_arr, v_perp_arr), 0., PRECISION)) {
    throw std::runtime_error("Wrong fluid velocity");
  }
  if (!similar(pll_fluid_velocity(f + g, v_pll_arr, v_perp_arr),
               0.5 * (pll_fluid_velocity(f, v_pll_arr, v_perp_arr) +
                      pll_fluid_velocity(g, v_pll_arr, v_perp_arr)),
               PRECISION)) {
    throw std::runtime_error("Wrong fluid velocity");
  }
  std::cout << "passed" << std::endl;

  std::cout << "### Energy checks ###" << std::endl;
  if (!similar(energy(f, v_pll_arr, v_perp_arr),
               0.5 * u_pll_f * u_pll_f + 1.5 * temp_f, PRECISION)) {
    throw std::runtime_error("Wrong energy");
  }
  if (!similar(energy(g, v_pll_arr, v_perp_arr), 1.5 * temp_g, PRECISION)) {
    throw std::runtime_error("Wrong energy");
  }
  if (!similar(energy(f + g, v_pll_arr, v_perp_arr),
               0.5 * (energy(f, v_pll_arr, v_perp_arr) +
                      energy(g, v_pll_arr, v_perp_arr)),
               PRECISION)) {
    throw std::runtime_error("Wrong energy");
  }
  std::cout << "passed" << std::endl;

  // test of interpolation
  double avg_error = 0;
  double avg_rel_error = 0;
  unsigned int nb_pts = 0;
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
  std::cout << "### Interpolation checks ###" << std::endl;
  if (!similar(avg_error, 0., PRECISION)) {
    throw std::runtime_error("Error too big");
  }
  if (!similar(avg_rel_error, 0., PRECISION)) {
    throw std::runtime_error("Relative error too big");
  }
  std::cout << "passed" << std::endl;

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
  std::cout << "### Maxwellians checks ###" << std::endl;
  if (!similar(cum_error, 0., PRECISION)) {
    throw std::runtime_error("Cumulative error too big");
  }
  std::cout << "passed" << std::endl;

  // test of integration
  std::array<double, 500> x_arr = linspace<500>(0, 3);
  std::array<double, 500> function_x;
  for (unsigned int i = 0; i < 500; i++) {
    // x^2-1 has integral x^3/3 - x
    function_x[i] = x_arr[i] * x_arr[i] - 1;
  }
  std::cout << "### Integration checks ###" << std::endl;
  if (!similar(trapz_integrate(function_x, x_arr), 6., PRECISION)) {
    throw std::runtime_error("Integration error too big");
  }
  std::cout << "passed" << std::endl;

  // of serialization
  std::array<double, 500> to_serialize = linspace<500>(1, 2);
  serialize(to_serialize, "serialization");
  std::array<double, 500> serialized = deserialize<500>("serialization");
  double error = 0;
  for (unsigned int i = 0; i < 500; i++) {
    error += std::abs(to_serialize[i] - serialized[i]);
  }
  std::cout << "### Serialization checks ###" << std::endl;
  if (!similar(error, 0., M_PRECISION)) {
    throw std::runtime_error("Serialization error too big");
  }
  std::cout << "passed" << std::endl;

  return 0;
}
