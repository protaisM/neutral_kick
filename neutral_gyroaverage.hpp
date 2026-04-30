#pragma once

#include "distr_fct.hpp"
#include "gyroaverage.hpp"

struct NeutralsInfos {
  double v_fluid_pll;
  double temperature;
  double norm_density;
};

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
double average_G_over_fN(Precomputed_GyroAvg<N_pt_vpll, N_pt_vperp> const &G,
                         std::size_t i_v_pll, std::size_t i_v_perp,
                         std::array<double, N_pt_vpll> const &v_pll_arr,
                         std::array<double, N_pt_vperp> const &v_perp_arr,
                         NeutralsInfos neutrals, double const sqrt_mi_me) {
  double v_pll = v_pll_arr[i_v_pll];

  // double integration in delta_v_pll and w_perp
  std::array<double, N_pt_vpll> outer_integrand{};
  for (unsigned int i_deltavpll = 0; i_deltavpll < N_pt_vpll; i_deltavpll++) {
    std::array<double, N_pt_vperp> inner_integrand{};
    double delta_vpll = v_pll_arr[i_deltavpll];
    double shifted_v_pll = v_pll + delta_vpll;

    for (unsigned int i_wperp = 0; i_wperp < N_pt_vperp; i_wperp++) {
      double w_perp = v_perp_arr[i_wperp];
      double f_N_vshifted = normalised_drifting_maxwellian_gyro(
          sqrt_mi_me * shifted_v_pll, sqrt_mi_me * w_perp, neutrals.temperature,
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
