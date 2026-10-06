#pragma once

#include <array>
#include <cstddef>
#include <omp.h>

#include "cross_sections.hpp"
#include "distr_fct.hpp"
#include "gyroaverage.hpp"
#include "normalisation.hpp"
#include "numpy_like.hpp"

template <std::size_t precision = 8>
inline double compute_G_cx(double delta_v_pll, double v_perp, double w_perp,
                           Normalisation_infos normalisation) {

  double normalisation_factor = normalisation.n_0 *
                                normalisation.ion_thermal_velocity_T0() /
                                normalisation.ion_cyclotron_freq();

  static const std::array<double, precision> theta_arr =
      linspace<precision>(0, M_PI / 2);
  static const std::array<double, precision> sin2_theta =
      compute_sin2_theta(theta_arr);

  std::array<double, precision> integrand{};
  double E_min_cx =
      0.5 * (delta_v_pll * delta_v_pll + (v_perp - w_perp) * (v_perp - w_perp));

  for (std::size_t i_theta = 0; i_theta < precision; i_theta++) {
    double E_theta = E_min_cx + 2 * v_perp * w_perp * sin2_theta[i_theta];
    double sigma = sigma_cx(normalisation.T_0 * E_theta);
    double velocity_theta = std::sqrt(2 * E_theta);
    integrand[i_theta] = sigma * velocity_theta;
  }
  return 2 * normalisation_factor * trapz_integrate(integrand, theta_arr);
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
void ion_cx(GyroDistrFct<N_pt_vpll, N_pt_vperp> &out_pos,
            GyroDistrFct<N_pt_vpll, N_pt_vperp> &out_neg,
            GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f_i,
            std::array<double, N_pt_vpll> const &v_pll_arr,
            std::array<double, N_pt_vperp> const &v_perp_arr,
            Neutrals_Infos neutrals, Normalisation_infos const normalisation) {

  double ratio_vTN_vTi = std::sqrt(neutrals.temperature / normalisation.T_0);
  double ratio_vTi_vTN = 1. / ratio_vTN_vTi;

  // precomputation of f_N on the ion grid
  GyroDistrFct<N_pt_vpll, N_pt_vperp> f_N_i{};
  for (std::size_t iwpll = 0; iwpll < N_pt_vpll; ++iwpll) {
    for (std::size_t iwperp = 0; iwperp < N_pt_vperp; ++iwperp) {
      f_N_i[iwpll][iwperp] =
          std::pow(ratio_vTi_vTN, 3) * normalised_drifting_maxwellian_gyro(
                                           v_pll_arr[iwpll] * ratio_vTi_vTN,
                                           v_perp_arr[iwperp] * ratio_vTi_vTN,
                                           1.0, neutrals.v_fluid_pll);
    }
  }

  // precomputation of G_CX
  std::array<std::array<std::array<double, N_pt_vperp>, N_pt_vperp>, N_pt_vpll>
      G_CX{};
  const double dvpll = v_pll_arr[1] - v_pll_arr[0];
  for (std::size_t i_delta = 0; i_delta < N_pt_vpll; ++i_delta) {
    const double delta_vpll = i_delta * dvpll;
    for (std::size_t i_vperp = 0; i_vperp < N_pt_vperp; ++i_vperp) {
      for (std::size_t i_wperp = 0; i_wperp < N_pt_vperp; ++i_wperp) {
        G_CX[i_delta][i_vperp][i_wperp] =
            compute_G_cx<8>(delta_vpll, v_perp_arr[i_vperp],
                            v_perp_arr[i_wperp], normalisation);
      }
    }
  }

  // computation of the terms
  for (std::size_t i_vpll = 0; i_vpll < N_pt_vpll; i_vpll++) {
    for (std::size_t i_vperp = 0; i_vperp < N_pt_vperp; i_vperp++) {
      // double integration in delta_v_pll and w_perp
      std::array<double, N_pt_vpll> outer_integrand_pos{};
      std::array<double, N_pt_vpll> outer_integrand_neg{};
      for (std::size_t i_wpll = 0; i_wpll < N_pt_vpll; i_wpll++) {
        std::array<double, N_pt_vperp> inner_integrand_pos{};
        std::array<double, N_pt_vperp> inner_integrand_neg{};

        for (std::size_t i_wperp = 0; i_wperp < N_pt_vperp; i_wperp++) {
          double f_i_w = f_i[i_wpll][i_wperp];
          double f_N_w = f_N_i[i_wpll][i_wperp];
          std::size_t delta_idx =
              std::abs(static_cast<int>(i_vpll) - static_cast<int>(i_wpll));
          double G = G_CX[delta_idx][i_vperp][i_wperp];
          double w_perp = v_perp_arr[i_wperp];
          inner_integrand_pos[i_wperp] = w_perp * f_i_w * G;
          inner_integrand_neg[i_wperp] = w_perp * f_N_w * G;
        }
        // integrate once
        outer_integrand_pos[i_wpll] =
            trapz_integrate(inner_integrand_pos, v_perp_arr);
        outer_integrand_neg[i_wpll] =
            trapz_integrate(inner_integrand_neg, v_perp_arr);
      }
      double f_i_v = f_i[i_vpll][i_vperp];
      double f_N_v = f_N_i[i_vpll][i_vperp];
      // integrate a second time,
      out_pos[i_vpll][i_vperp] =
          2 * f_N_v * trapz_integrate(outer_integrand_pos, v_pll_arr);
      out_neg[i_vpll][i_vperp] =
          2 * f_i_v * trapz_integrate(outer_integrand_neg, v_pll_arr);
    }
  }
}
