#pragma once

#include <array>
#include <cmath>
#include <fstream>

#include "numpy_like.hpp"

// the first direction is v_pll
// the second in v_perp
template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
using GyroDistrFct = std::array<std::array<double, N_pt_vperp>, N_pt_vpll>;

// base operations
template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
GyroDistrFct<N_pt_vpll, N_pt_vperp>
operator-(GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f,
          GyroDistrFct<N_pt_vpll, N_pt_vperp> const &g) {
  GyroDistrFct<N_pt_vpll, N_pt_vperp> result;
  for (unsigned int i = 0; i < N_pt_vpll; i++) {
    for (unsigned int j = 0; j < N_pt_vperp; j++) {
      result[i][j] = f[i][j] - g[i][j];
    }
  }
  return result;
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
GyroDistrFct<N_pt_vpll, N_pt_vperp>
operator+(GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f,
          GyroDistrFct<N_pt_vpll, N_pt_vperp> const &g) {
  GyroDistrFct<N_pt_vpll, N_pt_vperp> result;
  for (unsigned int i = 0; i < N_pt_vpll; i++) {
    for (unsigned int j = 0; j < N_pt_vperp; j++) {
      result[i][j] = f[i][j] + g[i][j];
    }
  }
  return result;
}

// Everything related to maxwellians
double normalised_drifting_maxwellian_gyro(double v_pll, double v_perp) {
  double norm_sq = (v_pll - 1) * (v_pll - 1) + v_perp * v_perp;
  return std::exp(-0.5 * norm_sq) / std::pow(sqrt(2 * M_PI), 3);
}

double normalised_centered_maxwellian_gyro(double v_pll, double v_perp) {
  double norm_sq = v_pll * v_pll + v_perp * v_perp;
  return std::exp(-0.5 * norm_sq) / std::pow(sqrt(2 * M_PI), 3);
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
GyroDistrFct<N_pt_vpll, N_pt_vperp>
fill_maxwellian(std::array<double, N_pt_vpll> const &v_pll,
                std::array<double, N_pt_vperp> const &v_perp) {
  GyroDistrFct<N_pt_vpll, N_pt_vperp> result;
  for (unsigned int i = 0; i < N_pt_vpll; i++) {
    for (unsigned int j = 0; j < N_pt_vpll; j++) {
      result[i][j] = normalised_centered_maxwellian_gyro(v_pll[i], v_perp[j]);
    }
  }
  return result;
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
GyroDistrFct<N_pt_vpll, N_pt_vperp>
fill_drifting_maxwellian(std::array<double, N_pt_vpll> const &v_pll,
                         std::array<double, N_pt_vperp> const &v_perp) {
  GyroDistrFct<N_pt_vpll, N_pt_vperp> result;
  for (unsigned int i = 0; i < N_pt_vpll; i++) {
    for (unsigned int j = 0; j < N_pt_vpll; j++) {
      result[i][j] = normalised_drifting_maxwellian_gyro(v_pll[i], v_perp[j]);
    }
  }
  return result;
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
std::array<double, N_pt_vpll * N_pt_vperp>
flatten(GyroDistrFct<N_pt_vpll, N_pt_vperp> const &to_flatten) {
  std::array<double, N_pt_vpll * N_pt_vperp> flattened;
  // flatten
  for (unsigned int i = 0; i < N_pt_vpll; i++) {
    for (unsigned int j = 0; j < N_pt_vperp; j++) {
      flattened[i * N_pt_vperp + j] = to_flatten[i][j];
    }
  }
  return flattened;
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
void serialize(GyroDistrFct<N_pt_vpll, N_pt_vperp> const &stored_array,
               std::string filename) {
  std::ofstream out(filename + ".bin", std::ios::binary);
  // we are already contiguous in memory
  out.write(reinterpret_cast<const char *>(stored_array.data()),
            sizeof(stored_array));
}
