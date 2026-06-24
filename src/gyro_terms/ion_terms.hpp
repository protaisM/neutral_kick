#pragma once

#include <array>
#include <cstddef>
#include <omp.h>

#include "distr_fct.hpp"
#include "gyroaverage.hpp"
#include "normalisation.hpp"
#include "numpy_like.hpp"

template <std::size_t precision = 8>
inline double compute_G_CX(double delta_v_pll, double v_perp, double w_perp,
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

  for (unsigned int i_theta = 0; i_theta < precision; i_theta++) {
    double E_theta = E_min_cx + 2 * v_perp * w_perp * sin2_theta[i_theta];
    // charge exchange cross section
    double sigma = sigma_cx(normalisation.T_0 * E_theta);
    double velocity_theta = std::sqrt(2 * E_theta);
    integrand[i_theta] = sigma * velocity_theta;
  }
  return 4 * normalisation_factor * integrate(integrand, theta_arr);
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
void compute_CX_ion(GyroDistrFct<N_pt_vpll, N_pt_vperp> &out_pos,
                    GyroDistrFct<N_pt_vpll, N_pt_vperp> &out_neg,
                    GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f_i,
                    std::array<double, N_pt_vpll> const &v_pll_arr,
                    std::array<double, N_pt_vperp> const &v_perp_arr,
                    Neutrals_Infos neutrals,
                    Normalisation_infos const normalisation,
                    double ratio_nN_ne) {

  double ratio_vTN_vTi = std::sqrt(neutrals.temperature / normalisation.T_0);
  double ratio_vTi_vTN = 1. / ratio_vTN_vTi;

  for (std::size_t i_vpll = 0; i_vpll < N_pt_vpll; i_vpll++) {
    double v_pll = v_pll_arr[i_vpll]; // normalised to vTi

    for (std::size_t i_vperp = 0; i_vperp < N_pt_vperp; i_vperp++) {
      double v_perp = v_perp_arr[i_vperp]; // normalised to vTi

      double f_i_v = f_i[i_vpll][i_vperp];
      double f_N_v = normalised_drifting_maxwellian_gyro(
          ratio_vTN_vTi * v_pll,  // normalised to vTN
          ratio_vTN_vTi * v_perp, // normalised to vTN
          1.,                     // = T_N / T_N
          neutrals.v_fluid_pll);

      // double integration in delta_v_pll and w_perp
      std::array<double, N_pt_vpll> outer_integrand_pos{};
      std::array<double, N_pt_vpll> outer_integrand_neg{};

      for (unsigned int i_wpll = 0; i_wpll < N_pt_vpll; i_wpll++) {
        std::array<double, N_pt_vperp> inner_integrand_pos{};
        double w_pll = v_pll_arr[i_wpll];  // normalised to vTi
        double delta_vpll = v_pll - w_pll; // normalised to vTi

        for (unsigned int i_wperp = 0; i_wperp < N_pt_vperp; i_wperp++) {
          double w_perp = v_perp_arr[i_wperp]; // normalised to vTi

          // interpolation of the distr fct at the point we want
          double f_i_w = interp2D_uniform(f_i, v_pll_arr, v_perp_arr,
                                          w_pll, // normalised to vTi
                                          w_perp // normalised to vTi
          );
          double G_CX = compute_G_CX<16>(delta_vpll, // normalised to vTi
                                         v_perp,     // normalised to vTi
                                         w_perp,     // normalised to vTi
                                         normalisation);
          // difference of distribution functions
          double f_pos = f_N_v * f_i_w;
          inner_integrand_pos[i_wperp] = w_perp * f_pos * G_CX;
        }
        // integrate once
        outer_integrand_pos[i_wpll] =
            ratio_vTN_vTi * integrate(inner_integrand_pos, v_perp_arr);
      }

      for (unsigned int i_wpll = 0; i_wpll < N_pt_vpll; i_wpll++) {
        std::array<double, N_pt_vperp> inner_integrand_neg{};
        double w_pll = v_pll_arr[i_wpll];                  // normalised to vTN
        double delta_vpll = v_pll - ratio_vTN_vTi * w_pll; // normalised to vTi

        for (unsigned int i_wperp = 0; i_wperp < N_pt_vperp; i_wperp++) {
          double w_perp = v_perp_arr[i_wperp]; // normalised to vTN
          double f_N_w =
              normalised_drifting_maxwellian_gyro(w_pll,  // normalised to vTN
                                                  w_perp, // normalised to vTN
                                                  1.,     // = T_N / T_N
                                                  neutrals.v_fluid_pll);
          double G_CX =
              compute_G_CX<16>(delta_vpll,             // normalised to vTi
                               v_perp,                 // normalised to vTi
                               ratio_vTi_vTN * w_perp, // normalised to vTi
                               normalisation);

          // difference of distribution functions
          double f_neg = f_i_v * f_N_w;
          inner_integrand_neg[i_wperp] = w_perp * f_neg * G_CX;
        }
        // integrate once
        outer_integrand_neg[i_wpll] =
            ratio_vTi_vTN * integrate(inner_integrand_neg, v_perp_arr);
      }

      // integrate a second time,
      // and store the result
      out_pos[i_vpll][i_vperp] = ratio_vTN_vTi * ratio_nN_ne *
                                 integrate(outer_integrand_pos, v_pll_arr);
      out_neg[i_vpll][i_vperp] = ratio_vTi_vTN * ratio_nN_ne *
                                 integrate(outer_integrand_neg, v_pll_arr);
    }
  }
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
void compute_I_ion(GyroDistrFct<N_pt_vpll, N_pt_vperp> &out,
                   GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f_e,
                   Neutrals_Infos neutrals,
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
      double shifted_v_pll = v_pll - delta_vpll;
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
      out[i_vpll][i_vperp] = f_N_v * integrate(outer_integrand, v_pll_arr);
    }
  }
}
