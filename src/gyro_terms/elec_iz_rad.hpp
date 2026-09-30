#pragma once

#include <cmath>
#include <functional>

#include "cross_sections.hpp"
#include "distr_fct.hpp"
#include "normalisation.hpp"
#include "numpy_like.hpp"

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
void compute_S_rad(GyroDistrFct<N_pt_vpll, N_pt_vperp> &out,
                   GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f_e,
                   std::array<double, N_pt_vpll> const &v_pll_arr,
                   std::array<double, N_pt_vperp> const &v_perp_arr,
                   double const neutral_density,
                   Normalisation_infos const normalisation) {

  // TODO: change C_E
  double C_E = 1; // correction wrt the CRM, doesn't depend on v
  double normalized_delta_E = Delta_E_1_3 / normalisation.T_0;
  double normalisation_factor = normalisation.n_0 *
                                normalisation.elec_thermal_velocity_T0() /
                                normalisation.ion_cyclotron_freq();

  for (unsigned int i_vpll = 0; i_vpll < N_pt_vpll; i_vpll++) {
    for (unsigned int i_vperp = 0; i_vperp < N_pt_vperp; i_vperp++) {
      double f_e_v = f_e[i_vpll][i_vperp];
      double v_pll = v_pll_arr[i_vpll];
      double v_perp = v_perp_arr[i_vperp];
      double v = std::sqrt(v_pll * v_pll + v_perp * v_perp);
      double E_v = 0.5 * v * v;
      double normalized_sigma_E_v =
          normalisation_factor * sigma_exc_1_3(normalisation.T_0 * E_v);

      double shift = std::sqrt(v * v + 2 * normalized_delta_E);
      double v_pll_shifted = shift * v_pll / v;
      double v_perp_shifted = shift * v_perp / v;
      double f_e_shifted = interp2D_uniform(f_e, v_pll_arr, v_perp_arr,
                                            v_pll_shifted, v_perp_shifted);
      double normalized_sigma_E_shifted =
          normalisation_factor *
          sigma_exc_1_3(normalisation.T_0 * E_v + Delta_E_1_3);
      double shifting_factor = v + 2 * normalized_delta_E / v;

      out[i_vpll][i_vperp] =
          C_E * neutral_density *
          (shifting_factor * normalized_sigma_E_shifted * f_e_shifted -
           v * normalized_sigma_E_v * f_e_v);
    }
  }
}
