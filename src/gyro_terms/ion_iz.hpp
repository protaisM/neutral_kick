#pragma once

#include "elec_iz_in.hpp"
#include "gyroaverage.hpp"
#include "normalisation.hpp"
#include "numpy_like.hpp"

template <std::size_t precision = 8>
inline double compute_G_I_ion(double delta_v_pll, double v_perp, double w_perp,
                              Normalisation_infos normalisation) {
  // all the velocitites are assumed to be normalised to the electron thermal
  // velocity

  return compute_G_I(delta_v_pll, v_perp, w_perp, normalisation);
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
void ion_iz(GyroDistrFct<N_pt_vpll, N_pt_vperp> &out,
            GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f_e,
            std::array<double, N_pt_vpll> const &v_pll_arr,
            std::array<double, N_pt_vperp> const &v_perp_arr,
            Neutrals_Infos neutrals, Normalisation_infos const normalisation) {

  double ratio_vTe_vTN = normalisation.sqrt_mi_me *
                         std::sqrt(normalisation.T_0 / neutrals.temperature);
  double ratio_vTN_vTe = 1. / ratio_vTe_vTN;

  // both v_pll and v_perp are normalised to v_T_i
  // because it is the final normalisation of the term
  for (std::size_t i_vpll = 0; i_vpll < N_pt_vpll; i_vpll++) {
    double v_pll = v_pll_arr[i_vpll];
    for (std::size_t i_vperp = 0; i_vperp < N_pt_vperp; i_vperp++) {
      double v_perp = v_perp_arr[i_vperp];

      // double integration in w_pll and w_perp
      // both are normalised to v_T_e to avoid interpolation
      std::array<double, N_pt_vpll> integrand_wpll{};
      for (std::size_t i_wpll = 0; i_wpll < N_pt_vpll; i_wpll++) {
        double w_pll = v_pll_arr[i_wpll];
        double delta_vpll = v_pll / normalisation.sqrt_mi_me - w_pll;

        std::array<double, N_pt_vperp> integrand_wperp{};
        for (std::size_t i_wperp = 0; i_wperp < N_pt_vperp; i_wperp++) {
          double w_perp = v_perp_arr[i_wperp];

          double G_I =
              compute_G_I_ion<8>(delta_vpll, v_perp / normalisation.sqrt_mi_me,
                                 w_perp, normalisation);
          double f_e_w = f_e[i_wpll][i_wperp];
          integrand_wperp[i_wperp] = w_perp * f_e_w * G_I;
        }
        // integrate once
        integrand_wpll[i_wpll] = integrate(integrand_wperp, v_perp_arr);
      }
      // integrate twice
      double G_e = integrate(integrand_wpll, v_pll_arr);

      double ratio_vTi_vTN =
          std::sqrt(normalisation.T_0 / neutrals.temperature);
      double f_N_v = normalised_drifting_maxwellian_gyro(
          v_pll, v_perp, neutrals.temperature / normalisation.T_0,
          neutrals.v_fluid_pll / ratio_vTi_vTN);
      out[i_vpll][i_vperp] = 2 * f_N_v * G_e;
    }
  }
}
