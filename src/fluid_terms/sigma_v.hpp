#pragma once

#include <array>
#include <cmath>
#include <functional>

#include "distr_fct.hpp"
#include "normalisation.hpp"
#include "numpy_like.hpp"

double normalised_sigma_v_iz(std::function<double(double)> cross_section,
                             double norm_temperature,
                             Normalisation_infos norm) {
  double temperature = norm_temperature * norm.T_0;

  constexpr std::size_t N_pt_v = 500;
  double v_max = 6.;
  std::array<double, N_pt_v> v_arr = linspace<N_pt_v>(-v_max, v_max);

  std::array<double, N_pt_v> fe_v = fill_1d_norm_maxwellian(v_arr);
  std::array<double, N_pt_v> integrand{};
  for (std::size_t i = 0; i < N_pt_v; i++) {
    double v = v_arr[i];
    double E = 0.5 * v * v;
    double sigma = cross_section(E * temperature);
    integrand[i] = sigma * std::abs(std::pow(v, 3)) * fe_v[i];
  }
  return norm.elec_thermal_velocity_T0() * std::sqrt(norm_temperature) *
         norm.n_0 * trapz_integrate(integrand, v_arr) / norm.ion_cyclotron_freq();
}

double normalised_sigma_v_cx(std::function<double(double)> cross_section,
                             double norm_temperature,
                             Normalisation_infos norm) {
  double temperature = norm_temperature * norm.T_0;

  constexpr std::size_t N_pt_v = 500;
  double v_max = 6.;
  std::array<double, N_pt_v> v_arr = linspace<N_pt_v>(-v_max, v_max);

  std::array<double, N_pt_v> fi_v = fill_1d_norm_maxwellian(v_arr);
  std::array<double, N_pt_v> integrand{};
  for (std::size_t i = 0; i < N_pt_v; i++) {
    double v = v_arr[i];
    double E = 0.5 * v * v;
    double sigma = cross_section(E * temperature);
    integrand[i] = sigma * std::abs(std::pow(v, 3)) * fi_v[i];
  }
  return (norm.elec_thermal_velocity_T0() /
          norm.sqrt_mi_me) // ion thermal velocity
         * std::sqrt(norm_temperature) * norm.n_0 *
         trapz_integrate(integrand, v_arr) / norm.ion_cyclotron_freq();
}
