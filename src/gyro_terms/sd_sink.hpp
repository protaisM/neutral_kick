#pragma once

#include "distr_fct.hpp"
#include "gyroaverage.hpp"
#include "numpy_like.hpp"

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp,
          std::size_t precision = 8>
void compute_G_sink(Precomputed_GyroAvg<N_pt_vpll, N_pt_vperp> &G_I,
                    std::array<double, N_pt_vpll> const &v_pll_arr,
                    std::array<double, N_pt_vperp> const &v_perp_arr,
                    double const T0) {

  // precomputing sin^2(theta)
  std::array<double, precision> theta_arr = linspace<precision>(0, M_PI / 2);
  std::array<double, precision> sin2_theta = precompute_sin2_theta(theta_arr);

  // compute G_I(delta_v_pll, v_verp, w_perp)
  for (unsigned int i_deltavpll = 0; i_deltavpll < N_pt_vpll; i_deltavpll++) {
    for (unsigned int i_vperp = 0; i_vperp < N_pt_vperp; i_vperp++) {
      for (unsigned int i_wperp = 0; i_wperp < N_pt_vperp; i_wperp++) {
        double delta_vpll = v_pll_arr[i_deltavpll];
        double v_perp = v_perp_arr[i_vperp];
        double w_perp = v_perp_arr[i_wperp];
        double E_min_I = 0.5 * (delta_vpll * delta_vpll +
                                (v_perp - w_perp) * (v_perp - w_perp));

        // compute the integral in theta
        std::array<double, precision> integrand;
        for (unsigned int i_theta = 0; i_theta < precision; i_theta++) {
          // inization cross section
          double sigma = sigma_I_beb(
              T0 * (E_min_I + 2 * v_perp * w_perp * sin2_theta[i_theta]));
          integrand[i_theta] =
              sigma * std::sqrt(2 * E_min_I +
                                4 * v_perp * w_perp * sin2_theta[i_theta]);
        }
        G_I[i_deltavpll][i_vperp][i_wperp] =
            4 * integrate(integrand, theta_arr);
      }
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
