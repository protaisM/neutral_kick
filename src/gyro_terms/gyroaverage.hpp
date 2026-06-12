#pragma once

#include <array>
#include <cmath>
#include <string>

#include "cross_sections.hpp"
#include "distr_fct.hpp"
#include "numpy_like.hpp"

template <std::size_t precision>
std::array<double, precision>
compute_sin2_theta(std::array<double, precision> theta_arr) {
  std::array<double, precision> sin2_theta;
  for (std::size_t t = 0; t < precision; t++) {
    double s = std::sin(theta_arr[t]);
    sin2_theta[t] = s * s;
  }
  return sin2_theta;
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
using Precomputed_GyroAvg =
    std::array<std::array<std::array<double, N_pt_vperp>, N_pt_vperp>,
               N_pt_vpll>;

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
void serialize(Precomputed_GyroAvg<N_pt_vpll, N_pt_vperp> const &stored_array,
               std::string filename) {
  std::ofstream out(filename + ".bin", std::ios::binary);
  // we are already contiguous in memory
  out.write(reinterpret_cast<const char *>(stored_array.data()),
            sizeof(stored_array));
}

// Using neutral infos
struct Neutrals_Infos {
  double v_fluid_pll;
  double temperature;

  void serialize(std::string const &filename) const {
    std::ofstream out(filename + ".bin", std::ios::binary);
    if (!out) {
      throw std::runtime_error("Failed to open file for writing");
    }
    out.write(reinterpret_cast<char const *>(this), sizeof(*this));
    if (!out) {
      throw std::runtime_error("Failed to write data");
    }
  }

  void deserialize(const std::string &filename) {
    std::ifstream in(filename + ".bin", std::ios::binary);
    if (!in) {
      throw std::runtime_error("Failed to open file for reading");
    }

    in.read(reinterpret_cast<char *>(this), sizeof(*this));
    if (!in) {
      throw std::runtime_error("Failed to read data");
    }
    in.close();
  }
};

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
double average_G_over_fN(Precomputed_GyroAvg<N_pt_vpll, N_pt_vperp> const &G,
                         std::size_t i_v_pll, std::size_t i_v_perp,
                         std::array<double, N_pt_vpll> const &v_pll_arr,
                         std::array<double, N_pt_vperp> const &v_perp_arr,
                         Neutrals_Infos neutrals, double const sqrt_mi_me) {
  double v_pll = v_pll_arr[i_v_pll];

  // double integration in delta_v_pll and w_perp
  std::array<double, N_pt_vpll> outer_integrand{};
  for (unsigned int i_deltavpll = 0; i_deltavpll < N_pt_vpll; i_deltavpll++) {
    std::array<double, N_pt_vperp> inner_integrand{};
    double delta_vpll = v_pll_arr[i_deltavpll];
    double w_pll = v_pll - delta_vpll;

    for (unsigned int i_wperp = 0; i_wperp < N_pt_vperp; i_wperp++) {
      double w_perp = v_perp_arr[i_wperp];
      double f_N_vshifted = normalised_drifting_maxwellian_gyro(
          sqrt_mi_me * w_pll, sqrt_mi_me * w_perp, neutrals.temperature,
          neutrals.v_fluid_pll);
      inner_integrand[i_wperp] =
          w_perp * f_N_vshifted * G[i_deltavpll][i_v_perp][i_wperp];
    }
    // integrate once
    outer_integrand[i_deltavpll] = integrate(inner_integrand, v_perp_arr);
  }
  double result = integrate(outer_integrand, v_pll_arr);
  return result;
}

// for the lambda dependant G

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp, std::size_t precision>
using LambdaGrid =
    std::array<std::array<std::array<double, precision>, N_pt_vperp>,
               N_pt_vpll>;
