#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <memory>
#include <omp.h>

#include "distr_fct.hpp"
#include "gyroaverage.hpp"
#include "neutral_gyroaverage.hpp"
#include "numpy_like.hpp"

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
void compute_CX_ion(GyroDistrFct<N_pt_vpll, N_pt_vperp> &out,
                    GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f_i,
                    NeutralsInfos neutrals,
                    std::array<double, N_pt_vpll> const &v_pll_arr,
                    std::array<double, N_pt_vperp> const &v_perp_arr,
                    Precomputed_GyroAvg<N_pt_vpll, N_pt_vperp> const &G_cx) {

  for (unsigned int i_vpll = 0; i_vpll < N_pt_vpll; i_vpll++) {

    for (unsigned int i_vperp = 0; i_vperp < N_pt_vperp; i_vperp++) {
      double v_perp = v_perp_arr[i_vperp];
      double v_pll = v_pll_arr[i_vpll];

      double f_i_v = f_i[i_vpll][i_vperp];
      double f_N_v = normalised_drifting_maxwellian_gyro(
          v_pll, v_perp, neutrals.temperature, neutrals.v_fluid_pll);

      // double integration in delta_v_pll and w_perp
      std::array<double, N_pt_vpll> outer_integrand{};
      for (unsigned int i_deltavpll = 0; i_deltavpll < N_pt_vpll;
           i_deltavpll++) {
        std::array<double, N_pt_vperp> inner_integrand{};
        double delta_vpll = v_pll_arr[i_deltavpll];
        double shifted_v_pll = v_pll + delta_vpll;

        // first, if the interpolation fall outside of the
        // v_pll range, we continue, and let the inner integrand
        // filled with 0
        if (shifted_v_pll < v_pll_arr[0] ||
            shifted_v_pll > v_pll_arr[N_pt_vpll - 1]) {
          continue;
        }

        for (unsigned int i_wperp = 0; i_wperp < N_pt_vperp; i_wperp++) {
          double w_perp = v_perp_arr[i_wperp];
          double f_N_vshifted = normalised_drifting_maxwellian_gyro(
              shifted_v_pll, w_perp, neutrals.temperature,
              neutrals.v_fluid_pll);

          // interpolation of the distr fct at the point we want
          double f_i_vshifted = interp2D_uniform(f_i, v_pll_arr, v_perp_arr,
                                                 shifted_v_pll, w_perp);

          // difference of distribution functions
          double f_term = f_N_v * f_i_vshifted - f_i_v * f_N_vshifted;
          inner_integrand[i_wperp] =
              w_perp * f_term * G_cx[i_deltavpll][i_vperp][i_wperp];
        }
        // integrate once
        outer_integrand[i_deltavpll] = integrate(inner_integrand, v_perp_arr);
      }
      // integrate a second time,
      // and store the result
      out[i_vpll][i_vperp] =
          neutrals.norm_density * integrate(outer_integrand, v_pll_arr);
    }
  }
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
void compute_I_ion(GyroDistrFct<N_pt_vpll, N_pt_vperp> &out,
                   GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f_e,
                   NeutralsInfos neutrals,
                   std::array<double, N_pt_vpll> const &v_pll_arr,
                   std::array<double, N_pt_vperp> const &v_perp_arr,
                   Precomputed_GyroAvg<N_pt_vpll, N_pt_vperp> const &G_I) {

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

      double v_perp = v_perp_arr[i_vperp];
      double v_pll = v_pll_arr[i_vpll];
      double f_N_v = normalised_drifting_maxwellian_gyro(
          v_pll, v_perp, neutrals.temperature, neutrals.v_fluid_pll);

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
      out[i_vpll][i_vperp] =
          neutrals.norm_density * f_N_v * integrate(outer_integrand, v_pll_arr);
    }
  }
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
void compute_sink_elec(GyroDistrFct<N_pt_vpll, N_pt_vperp> &out,
                       GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f_e,
                       NeutralsInfos neutrals,
                       std::array<double, N_pt_vpll> const &v_pll_arr,
                       std::array<double, N_pt_vperp> const &v_perp_arr,
                       Precomputed_GyroAvg<N_pt_vpll, N_pt_vperp> const &G_I,
                       double const sqrt_mi_me) {

  for (unsigned int i_vpll = 0; i_vpll < N_pt_vpll; i_vpll++) {
    for (unsigned int i_vperp = 0; i_vperp < N_pt_vperp; i_vperp++) {
      double f_e_v = f_e[i_vpll][i_vperp];
      double average = average_G_over_fN(G_I, i_vpll, i_vperp, v_pll_arr,
                                         v_perp_arr, neutrals, sqrt_mi_me);
      out[i_vpll][i_vperp] = neutrals.norm_density * f_e_v * average;
    }
  }
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp, std::size_t precision>
using LambdaGrid =
    std::array<std::array<std::array<double, precision>, N_pt_vperp>,
               N_pt_vpll>;

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp, std::size_t precision>
LambdaGrid<N_pt_vpll, N_pt_vperp, precision>
create_lambda_sd_grid(std::array<double, N_pt_vpll> const &v_pll_arr,
                      std::array<double, N_pt_vperp> const &v_perp_arr,
                      double T0) {
  LambdaGrid<N_pt_vpll, N_pt_vperp, precision> lambda_sd_grid{};
  for (unsigned int i_vpll = 0; i_vpll < N_pt_vpll; i_vpll++) {
    for (unsigned int i_vperp = 0; i_vperp < N_pt_vperp; i_vperp++) {
      double v_pll = v_pll_arr[i_vpll];
      double v_perp = v_perp_arr[i_vperp];

      // best lambda values, according to v_pll and v_perp
      double min_Esc = 0.5 * (v_pll * v_pll + v_perp * v_perp) * T0;
      double lambda_min = std::sqrt((min_Esc + E_I) / min_Esc);
      double lambda_max = std::sqrt((2 * min_Esc + E_I) / min_Esc);
      std::array<double, precision> lambda_arr =
          linspace<precision>(lambda_min, lambda_max);
      lambda_sd_grid[i_vpll][i_vperp] = lambda_arr;
    }
  }
  return lambda_sd_grid;
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
void compute_source_elec(GyroDistrFct<N_pt_vpll, N_pt_vperp> &out,
                         GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f_e,
                         NeutralsInfos neutrals,
                         std::array<double, N_pt_vpll> const &v_pll_arr,
                         std::array<double, N_pt_vperp> const &v_perp_arr,
                         double const sqrt_mi_me, double const T0) {

  // allocate memory
  std::unique_ptr<Precomputed_GyroAvg<N_pt_vpll, N_pt_vperp>> G_source =
      std::make_unique<Precomputed_GyroAvg<N_pt_vpll, N_pt_vperp>>();

  // create grid for lambda_sd
  constexpr std::size_t lambda_precision = 10;
  LambdaGrid<N_pt_vpll, N_pt_vperp, lambda_precision> lambda_sd_grid =
      create_lambda_sd_grid<N_pt_vpll, N_pt_vperp, lambda_precision>(
          v_pll_arr, v_perp_arr, T0);

  // at every point in (vpll, vperp)
  for (unsigned int i_vpll = 0; i_vpll < N_pt_vpll; i_vpll++) {
    for (unsigned int i_vperp = 0; i_vperp < N_pt_vperp; i_vperp++) {
      double v_pll = v_pll_arr[i_vpll];
      double v_perp = v_perp_arr[i_vperp];

      // get the grid in lambda
      std::array<double, lambda_precision> lambda_arr =
          lambda_sd_grid[i_vpll][i_vperp];

      // compute the integral in lambda_sd
      std::array<double, lambda_precision> integrand_lambda{};
      for (unsigned int i_lambda = 0; i_lambda < lambda_precision; i_lambda++) {
        double lambda_sd = lambda_arr[i_lambda];
        double shifted_vpll = v_pll * lambda_sd;
        double shifted_vperp = v_perp * lambda_sd;
        double f_e_shiftedv = interp2D_uniform(f_e, v_pll_arr, v_perp_arr,
                                               shifted_vpll, shifted_vperp);
        compute_G_source_fixed_lambda(*G_source, lambda_sd, v_pll_arr,
                                      v_perp_arr, T0);
        double G_N = average_G_over_fN(*G_source, i_vpll, i_vperp, v_pll_arr,
                                       v_perp_arr, neutrals, sqrt_mi_me);
        integrand_lambda[i_lambda] =
            lambda_sd * lambda_sd * lambda_sd * f_e_shiftedv * G_N;
      }
      out[i_vpll][i_vperp] =
          neutrals.norm_density * integrate(integrand_lambda, lambda_arr);
    }
  }
}
