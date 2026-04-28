#pragma once

#include <array>
#include <cmath>
#include <omp.h>
#include <string>

#include "cross_sections.hpp"
#include "numpy_like.hpp"

template <std::size_t N_pt_vpll, // double the usual one !
          std::size_t N_pt_vperp>
using Precomputed =
    std::array<std::array<std::array<double, N_pt_vperp>, N_pt_vperp>,
               N_pt_vpll>;

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp,
          std::size_t precision = 8>
void compute_G_CX(Precomputed<N_pt_vpll, N_pt_vperp> &out,
                  std::array<double, N_pt_vpll> const &full_diff_vpll,
                  std::array<double, N_pt_vperp> const &v_perp_arr) {
  std::array<double, precision> theta_arr = linspace<precision>(0, M_PI / 2);

  // precomputing sin theta
  std::array<double, precision> sin_theta2;
  for (std::size_t t = 0; t < precision; t++) {
    double s = std::sin(theta_arr[t]);
    sin_theta2[t] = s * s;
  }

  // parallelizing outer loop
  // #pragma omp parallel for
  for (unsigned int i_deltavpll = 0; i_deltavpll < N_pt_vpll; i_deltavpll++) {
    for (unsigned int i_vperp = 0; i_vperp < N_pt_vperp; i_vperp++) {
      for (unsigned int i_wperp = 0; i_wperp < N_pt_vperp; i_wperp++) {
        double delta_vpll = full_diff_vpll[i_deltavpll];
        double v_perp = v_perp_arr[i_vperp];
        double w_perp = v_perp_arr[i_wperp];
        double E_min = 0.5 * (delta_vpll * delta_vpll +
                              (v_perp - w_perp) * (v_perp - w_perp));

        // compute the integral in theta
        std::array<double, precision> integrand;
        for (unsigned int i_theta = 0; i_theta < precision; i_theta++) {
          // missing sigma
          double sigma =
              sigma_cx(E_min + 2 * v_perp * w_perp * sin_theta2[i_theta]);
          integrand[i_theta] =
              sigma *
              std::sqrt(2 * E_min + 4 * v_perp * w_perp * sin_theta2[i_theta]);
        }
        out[i_deltavpll][i_vperp][i_wperp] = integrate(integrand, theta_arr);
      }
    }
  }
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
std::array<double, N_pt_vpll * N_pt_vperp * N_pt_vperp>
flatten(Precomputed<N_pt_vpll, N_pt_vperp> const &to_flatten) {
  std::array<double, N_pt_vpll * N_pt_vperp * N_pt_vperp> flattened;
  // flatten
  for (unsigned int i = 0; i < N_pt_vpll; i++) {
    for (unsigned int j = 0; j < N_pt_vperp; j++) {
      for (unsigned int k = 0; k < N_pt_vperp; k++) {
        flattened[i * N_pt_vperp * N_pt_vperp + j * N_pt_vperp + k] =
            to_flatten[i][j][k];
      }
    }
  }
  return flattened;
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
void serialize(Precomputed<N_pt_vpll, N_pt_vperp> const &stored_array,
               std::string filename) {
  std::ofstream out(filename + ".bin", std::ios::binary);
  // we are already contiguous in memory
  out.write(reinterpret_cast<const char *>(stored_array.data()),
            sizeof(stored_array));
}
