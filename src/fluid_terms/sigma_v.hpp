#pragma once

#include <array>
#include <cmath>
#include <functional>

#include "ADAS_data.hpp"
#include "distr_fct.hpp"
#include "normalisation.hpp"
#include "numpy_like.hpp"

double normalised_sigma_v_iz(std::function<double(double)> cross_section,
                             double norm_temperature,
                             Normalisation_infos const &norm) {
  double temperature = norm_temperature * norm.T_0;

  constexpr std::size_t N_pt_v = 500;
  double v_max = 6.;
  std::array<double, N_pt_v> v_arr = linspace<N_pt_v>(-v_max, v_max);

  std::array<double, N_pt_v> fe_v = normalised_1d_maxwellian(v_arr);
  std::array<double, N_pt_v> integrand{};
  for (std::size_t i = 0; i < N_pt_v; i++) {
    double v = v_arr[i];
    double E = 0.5 * v * v;
    double sigma = cross_section(E * temperature);
    integrand[i] = sigma * std::abs(std::pow(v, 3.)) * fe_v[i];
  }
  return norm.elec_thermal_velocity_T0() * std::sqrt(norm_temperature) *
         norm.n_0 * trapz_integrate(integrand, v_arr) /
         norm.ion_cyclotron_freq();
}

double normalised_sigma_v_cx(std::function<double(double)> cross_section,
                             double norm_temperature,
                             Normalisation_infos const &norm) {
  double temperature = norm_temperature * norm.T_0;

  constexpr std::size_t N_pt_v = 500;
  double v_max = 6.;
  std::array<double, N_pt_v> v_arr = linspace<N_pt_v>(-v_max, v_max);

  std::array<double, N_pt_v> fi_v = normalised_1d_maxwellian(v_arr);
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

double normalized_ADAS_sv_iz(double norm_temperature, double norm_density,
                             Normalisation_infos const &norm) {
  const double temperature = norm_temperature * norm.T_0;
  const double density = norm_density * norm.n_0;
  if (temperature <= 0.0 || density <= 0.0) {
    throw std::invalid_argument("Temperature and density must be positive.");
  }

  // Find density and temperature interval
  auto itTe = std::upper_bound(Te.begin(), Te.end(), temperature);
  if (itTe == Te.begin() || itTe == Te.end()) {
    throw std::out_of_range("Temperature outside ADAS data range.");
  }
  const std::size_t iTe = std::distance(Te.begin(), itTe) - 1;

  auto itNe = std::upper_bound(Ne.begin(), Ne.end(), density);
  if (itNe == Ne.begin() || itNe == Ne.end()) {
    throw std::out_of_range("Density outside ADAS data range.");
  }
  const std::size_t iNe = std::distance(Ne.begin(), itNe) - 1;

  // Bilinear interpolation
  const double logTe = std::log10(temperature);
  const double logNe = std::log10(density);
  const double t = (logTe - std::log10(Te[iTe])) /
                   (std::log10(Te[iTe + 1]) - std::log10(Te[iTe]));

  const double u = (logNe - std::log10(Ne[iNe])) /
                   (std::log10(Ne[iNe + 1]) - std::log10(Ne[iNe]));

  const double sv00 = std::log10(ADAS_svi[iNe][iTe]);
  const double sv01 = std::log10(ADAS_svi[iNe][iTe + 1]);
  const double sv10 = std::log10(ADAS_svi[iNe + 1][iTe]);
  const double sv11 = std::log10(ADAS_svi[iNe + 1][iTe + 1]);

  const double sv_interp = (1.0 - u) * (1.0 - t) * sv00 + (1.0 - u) * t * sv01 +
                           u * (1.0 - t) * sv10 + u * t * sv11;

  const double sv = std::pow(10.0, sv_interp);

  return sv * norm.n_0 / norm.ion_cyclotron_freq();
}

double normalized_ADAS_Esv_iz(double norm_temperature, double norm_density,
                              Normalisation_infos const &norm) {

  const double temperature = norm_temperature * norm.T_0;
  const double density = norm_density * norm.n_0;
  if (temperature <= 0.0 || density <= 0.0) {
    throw std::invalid_argument("Temperature and density must be positive.");
  }

  // Find density and temperature interval
  auto itTe = std::upper_bound(Te.begin(), Te.end(), temperature);
  if (itTe == Te.begin() || itTe == Te.end()) {
    throw std::out_of_range("Temperature outside ADAS data range.");
  }
  const std::size_t iTe = std::distance(Te.begin(), itTe) - 1;

  auto itNe = std::upper_bound(Ne.begin(), Ne.end(), density);
  if (itNe == Ne.begin() || itNe == Ne.end()) {
    throw std::out_of_range("Density outside ADAS data range.");
  }
  const std::size_t iNe = std::distance(Ne.begin(), itNe) - 1;

  // Bilinear interpolation
  const double logTe = std::log10(temperature);
  const double logNe = std::log10(density);
  const double t = (logTe - std::log10(Te[iTe])) /
                   (std::log10(Te[iTe + 1]) - std::log10(Te[iTe]));

  const double u = (logNe - std::log10(Ne[iNe])) /
                   (std::log10(Ne[iNe + 1]) - std::log10(Ne[iNe]));

  const double Esv00 = std::log10(ADAS_Esvi[iNe][iTe]);
  const double Esv01 = std::log10(ADAS_Esvi[iNe][iTe + 1]);
  const double Esv10 = std::log10(ADAS_Esvi[iNe + 1][iTe]);
  const double Esv11 = std::log10(ADAS_Esvi[iNe + 1][iTe + 1]);

  const double Esv_interp = (1.0 - u) * (1.0 - t) * Esv00 +
                            (1.0 - u) * t * Esv01 + u * (1.0 - t) * Esv10 +
                            u * t * Esv11;

  const double Esv = std::pow(10.0, Esv_interp);
  return (Esv * norm.n_0 / norm.ion_cyclotron_freq()) / norm.T_0;
}
