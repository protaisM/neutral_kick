#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>

#include "distr_fct.hpp"

template <std::size_t N_phi, std::size_t N_r, std::size_t N_theta,
          class T = double>
using Space_array = std::array<std::array<std::array<T, N_theta>, N_r>, N_phi>;

template <std::size_t N_phi, std::size_t N_r, std::size_t N_theta,
          std::size_t N_pll, std::size_t N_mu>
using FullGyroDft = Space_array<N_phi, N_r, N_theta, GyroDistrFct<N_pll, N_mu>>;

template <std::size_t N_phi, std::size_t N_r, std::size_t N_theta, class T>
Space_array<N_phi, N_r, N_theta, T>
operator+(Space_array<N_phi, N_r, N_theta, T> const &f,
          Space_array<N_phi, N_r, N_theta, T> const &g) {
  Space_array<N_phi, N_r, N_theta, T> result;
  for (std::size_t i_phi = 0; i_phi < N_phi; i_phi++) {
    for (std::size_t i_r = 0; i_r < N_r; i_r++) {
      for (std::size_t i_theta = 0; i_theta < N_theta; i_theta++) {
        result[i_phi][i_r][i_theta] =
            f[i_phi][i_r][i_theta] + g[i_phi][i_r][i_theta];
      }
    }
  }
  return result;
}

template <std::size_t N_phi, std::size_t N_r, std::size_t N_theta, class T>
Space_array<N_phi, N_r, N_theta, T>
operator*(Space_array<N_phi, N_r, N_theta, T> const &f, double const &x) {
  Space_array<N_phi, N_r, N_theta, T> result;
  for (std::size_t i_phi = 0; i_phi < N_phi; i_phi++) {
    for (std::size_t i_r = 0; i_r < N_r; i_r++) {
      for (std::size_t i_theta = 0; i_theta < N_theta; i_theta++) {
        result[i_phi][i_r][i_theta] = f[i_phi][i_r][i_theta] * x;
      }
    }
  }
  return result;
}

template <std::size_t N_phi, std::size_t N_r, std::size_t N_theta, class T>
Space_array<N_phi, N_r, N_theta, T>
operator*(double const &x, Space_array<N_phi, N_r, N_theta, T> const &f) {
  return f * x;
}

template <std::size_t N_phi, std::size_t N_r, std::size_t N_theta, class T>
Space_array<N_phi, N_r, N_theta, T>
operator-(Space_array<N_phi, N_r, N_theta, T> const &f,
          Space_array<N_phi, N_r, N_theta, T> const &g) {
  return f + (-1) * g;
}

template <std::size_t N_phi, std::size_t N_r, std::size_t N_theta, class T>
Space_array<N_phi, N_r, N_theta, T>
operator/(Space_array<N_phi, N_r, N_theta, T> const &f, double const &x) {
  return f * (1 / x);
}
