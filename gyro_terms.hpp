#pragma once

#include <algorithm>
#include <array>
#include <omp.h>

#include "distr_fct.hpp"
#include "gyroaverage.hpp"
#include "numpy_like.hpp"

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
void compute_CX_ion(GyroDistrFct<N_pt_vpll, N_pt_vperp> &out,
                    GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f_i,
                    GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f_N,
                    std::array<double, N_pt_vpll> const &v_pll_arr,
                    std::array<double, N_pt_vperp> const &v_perp_arr,
                    Precomputed<N_pt_vpll, N_pt_vperp> const &G_cx) {

  for (unsigned int i_vpll = 0; i_vpll < N_pt_vpll; i_vpll++) {

    // precomputation of everything needed for interpolation
    // of f_i and f_N afterwards
    std::array<double, N_pt_vpll> precomputed_indexes{};
    std::array<double, N_pt_vpll> precomputed_weights{};
    for (unsigned int i_deltavpll = 0; i_deltavpll < N_pt_vpll; i_deltavpll++) {
      double v_pll = v_pll_arr[i_vpll];
      double delta_vpll = v_pll_arr[i_deltavpll];
      double shifted_v_pll = v_pll + delta_vpll;
      double idx = binary_search(shifted_v_pll, v_pll_arr);
      precomputed_indexes[i_deltavpll] = idx;
      precomputed_weights[i_deltavpll] =
          get_weight(v_pll_arr, shifted_v_pll, idx);
    }

    for (unsigned int i_vperp = 0; i_vperp < N_pt_vperp; i_vperp++) {

      double v_pll = v_pll_arr[i_vpll];
      double f_i_v = f_i[i_vpll][i_vperp];
      double f_N_v = f_N[i_vpll][i_vperp];

      std::array<double, N_pt_vperp> f_i_slice{};
      std::array<double, N_pt_vperp> f_N_slice{};
      std::array<double, N_pt_vperp> f_i_next_slice{};
      std::array<double, N_pt_vperp> f_N_next_slice{};

      // double integration in delta_v_pll and w_perp
      std::array<double, N_pt_vpll> outer_integrand{};

      for (unsigned int i_deltavpll = 0; i_deltavpll < N_pt_vpll;
           i_deltavpll++) {

        std::array<double, N_pt_vperp> inner_integrand{};

        double delta_vpll = v_pll_arr[i_deltavpll];
        double shifted_v_pll = v_pll + delta_vpll;
        double idx = precomputed_indexes[i_deltavpll];

        // first, if the interpolation fall outside of the
        // v_pll range, we continue, and let the inner integrand
        // filled with 0
        if (shifted_v_pll < v_pll_arr[0] ||
            shifted_v_pll > v_pll_arr[N_pt_vpll - 1]) {
          continue;
        }
        // otherwise, we slice f_i and f_N at the points we are interested in
        f_i_slice = f_i[idx];
        f_N_slice = f_N[idx];
        f_i_next_slice = f_i[idx + 1];
        f_N_next_slice = f_N[idx + 1];

        for (unsigned int i_wperp = 0; i_wperp < N_pt_vperp; i_wperp++) {
          double w_perp = v_perp_arr[i_wperp];

          // interpolation of the distr fct at the point we want
          // using the precomputed weights
          double weight = precomputed_weights[i_deltavpll];
          double f_i_shifted = (1.0 - weight) * f_i_slice[i_wperp] +
                               weight * f_i_next_slice[i_wperp];
          double f_N_shifted = (1.0 - weight) * f_N_slice[i_wperp] +
                               weight * f_N_next_slice[i_wperp];

          // difference of distribution functions
          double f_term = f_N_v * f_i_shifted - f_i_v * f_N_shifted;
          inner_integrand[i_wperp] =
              w_perp * f_term * G_cx[i_deltavpll][i_vperp][i_wperp];
        }
        // integrate once
        outer_integrand[i_deltavpll] = integrate(inner_integrand, v_perp_arr);
      }
      // integrate a second time,
      // and store the result
      out[i_vpll][i_vperp] = integrate(outer_integrand, v_pll_arr);
    }
  }
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
void compute_I_ion(GyroDistrFct<N_pt_vpll, N_pt_vperp> &out,
                   GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f_e,
                   GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f_N,
                   std::array<double, N_pt_vpll> const &v_pll_arr,
                   std::array<double, N_pt_vperp> const &v_perp_arr,
                   Precomputed<N_pt_vpll, N_pt_vperp> const &G_I) {

  for (unsigned int i_vpll = 0; i_vpll < N_pt_vpll; i_vpll++) {

    // precomputation of everything needed for interpolation
    // of f_e afterwards
    std::array<double, N_pt_vpll> precomputed_indexes{};
    std::array<double, N_pt_vpll> precomputed_weights{};
    for (unsigned int i_deltavpll = 0; i_deltavpll < N_pt_vpll; i_deltavpll++) {
      double v_pll = v_pll_arr[i_vpll];
      double delta_vpll = v_pll_arr[i_deltavpll];
      double shifted_v_pll = v_pll + delta_vpll;
      double idx = binary_search(shifted_v_pll, v_pll_arr);
      precomputed_indexes[i_deltavpll] = idx;
      precomputed_weights[i_deltavpll] =
          get_weight(v_pll_arr, shifted_v_pll, idx);
    }

    for (unsigned int i_vperp = 0; i_vperp < N_pt_vperp; i_vperp++) {

      // no need to interpolate f_N
      double v_pll = v_pll_arr[i_vpll];
      double f_N_v = f_N[i_vpll][i_vperp];

      std::array<double, N_pt_vperp> f_e_slice{};
      std::array<double, N_pt_vperp> f_e_next_slice{};

      // double integration in delta_v_pll and w_perp
      std::array<double, N_pt_vpll> outer_integrand{};

      for (unsigned int i_deltavpll = 0; i_deltavpll < N_pt_vpll;
           i_deltavpll++) {

        std::array<double, N_pt_vperp> inner_integrand{};

        double delta_vpll = v_pll_arr[i_deltavpll];
        double shifted_v_pll = v_pll + delta_vpll;
        double idx = precomputed_indexes[i_deltavpll];

        // first, if the interpolation fall outside of the
        // v_pll range, we continue, and let the inner integrand
        // filled with 0
        if (shifted_v_pll < v_pll_arr[0] ||
            shifted_v_pll > v_pll_arr[N_pt_vpll - 1]) {
          continue;
        }
        // otherwise, we slice f_e at the points we are interested in
        f_e_slice = f_e[idx];
        f_e_next_slice = f_e[idx + 1];

        for (unsigned int i_wperp = 0; i_wperp < N_pt_vperp; i_wperp++) {
          double w_perp = v_perp_arr[i_wperp];

          // interpolation of the distr fct at the point we want
          // using the precomputed weights
          double weight = precomputed_weights[i_deltavpll];
          double f_e_shifted = (1.0 - weight) * f_e_slice[i_wperp] +
                               weight * f_e_next_slice[i_wperp];

          // difference of distribution functions
          inner_integrand[i_wperp] =
              w_perp * f_e_shifted * G_I[i_deltavpll][i_vperp][i_wperp];
        }
        // integrate once
        outer_integrand[i_deltavpll] = integrate(inner_integrand, v_perp_arr);
      }
      // integrate a second time,
      // and store the result
      out[i_vpll][i_vperp] = f_N_v * integrate(outer_integrand, v_pll_arr);
    }
  }
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
void compute_sink_elec(GyroDistrFct<N_pt_vpll, N_pt_vperp> &out,
                       GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f_e,
                       GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f_N,
                       std::array<double, N_pt_vpll> const &v_pll_arr,
                       std::array<double, N_pt_vperp> const &v_perp_arr,
                       Precomputed<N_pt_vpll, N_pt_vperp> const &G_I) {

  for (unsigned int i_vpll = 0; i_vpll < N_pt_vpll; i_vpll++) {

    // precomputation of everything needed for interpolation
    // of f_N afterwards
    std::array<double, N_pt_vpll> precomputed_indexes{};
    std::array<double, N_pt_vpll> precomputed_weights{};
    for (unsigned int i_deltavpll = 0; i_deltavpll < N_pt_vpll; i_deltavpll++) {
      double v_pll = v_pll_arr[i_vpll];
      double delta_vpll = v_pll_arr[i_deltavpll];
      double shifted_v_pll = v_pll + delta_vpll;
      double idx = binary_search(shifted_v_pll, v_pll_arr);
      precomputed_indexes[i_deltavpll] = idx;
      precomputed_weights[i_deltavpll] =
          get_weight(v_pll_arr, shifted_v_pll, idx);
    }

    for (unsigned int i_vperp = 0; i_vperp < N_pt_vperp; i_vperp++) {

      // no need to interpolate f_e
      double v_pll = v_pll_arr[i_vpll];
      double f_e_v = f_e[i_vpll][i_vperp];

      std::array<double, N_pt_vperp> f_N_slice{};
      std::array<double, N_pt_vperp> f_N_next_slice{};

      // double integration in delta_v_pll and w_perp
      std::array<double, N_pt_vpll> outer_integrand{};

      for (unsigned int i_deltavpll = 0; i_deltavpll < N_pt_vpll;
           i_deltavpll++) {

        std::array<double, N_pt_vperp> inner_integrand{};

        double delta_vpll = v_pll_arr[i_deltavpll];
        double shifted_v_pll = v_pll + delta_vpll;
        double idx = precomputed_indexes[i_deltavpll];

        // first, if the interpolation fall outside of the
        // v_pll range, we continue, and let the inner integrand
        // filled with 0
        if (shifted_v_pll < v_pll_arr[0] ||
            shifted_v_pll > v_pll_arr[N_pt_vpll - 1]) {
          continue;
        }
        // otherwise, we slice f_e at the points we are interested in
        f_N_slice = f_N[idx];
        f_N_next_slice = f_N[idx + 1];

        for (unsigned int i_wperp = 0; i_wperp < N_pt_vperp; i_wperp++) {
          double w_perp = v_perp_arr[i_wperp];

          // interpolation of the distr fct at the point we want
          // using the precomputed weights
          double weight = precomputed_weights[i_deltavpll];
          double f_N_shifted = (1.0 - weight) * f_N_slice[i_wperp] +
                               weight * f_N_next_slice[i_wperp];

          // difference of distribution functions
          inner_integrand[i_wperp] =
              w_perp * f_N_shifted * G_I[i_deltavpll][i_vperp][i_wperp];
        }
        // integrate once
        outer_integrand[i_deltavpll] = integrate(inner_integrand, v_perp_arr);
      }
      // integrate a second time,
      // and store the result
      out[i_vpll][i_vperp] = f_e_v * integrate(outer_integrand, v_pll_arr);
    }
  }
}
