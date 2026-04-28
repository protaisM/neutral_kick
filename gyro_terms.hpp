#pragma once

#include <array>

#include "distr_fct.hpp"
#include "gyroaverage.hpp"
#include "numpy_like.hpp"

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
void compute_CX_term(GyroDistrFct<N_pt_vpll, N_pt_vperp> &out,
                     GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f_i,
                     GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f_N,
                     std::array<double, N_pt_vpll> const &v_pll_arr,
                     std::array<double, N_pt_vperp> const &v_perp_arr,
                     Precomputed<N_pt_vpll, N_pt_vperp> const &G_cx) {

  for (unsigned int i_vpll = 0; i_vpll < N_pt_vpll; i_vpll++) {
    for (unsigned int i_vperp = 0; i_vperp < N_pt_vperp; i_vperp++) {
      double v_pll = v_pll_arr[i_vpll];
      double v_perp = v_perp_arr[i_vperp];

      // double integration in delta_v_pll and w_perp
      std::array<double, N_pt_vperp> outer_integrand;
      for (unsigned int i_wperp = 0; i_wperp < N_pt_vperp; i_wperp++) {
        double w_perp = v_perp_arr[i_wperp];
        std::array<double, N_pt_vpll> inner_integrand;
        for (unsigned int i_deltavpll = 0; i_deltavpll < N_pt_vpll;
             i_deltavpll++) {
          double delta_vpll = v_pll_arr[i_deltavpll];

          double shifted_v_pll = v_pll + delta_vpll;
          double f_i_shifted =
              interpolate(f_i, v_pll_arr, v_perp_arr, shifted_v_pll, w_perp);
          double f_N_shifted =
              interpolate(f_N, v_pll_arr, v_perp_arr, shifted_v_pll, w_perp);

          // difference of distribution functions
          double f_term = f_N[i_vpll][i_vperp] * f_i_shifted -
                          f_i[i_vpll][i_vperp] * f_N_shifted;
          inner_integrand[i_deltavpll] =
              f_term * G_cx[i_deltavpll][i_vperp][i_wperp];
        }
        outer_integrand[i_wperp] =
            w_perp * integrate(inner_integrand, v_pll_arr);
      }
      // storing the result
      out[i_vpll][i_vperp] = integrate(outer_integrand, v_perp_arr);
    }
  }
}
