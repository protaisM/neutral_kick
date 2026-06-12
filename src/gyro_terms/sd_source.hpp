#pragma once

#include <array>
#include <fstream>
#include <iostream>
#include <memory>

#include "distr_fct.hpp"
#include "gyroaverage.hpp"
#include "normalisation.hpp"
#include "numpy_like.hpp"

template <std::size_t theta_precision>
inline double compute_G_source(double delta_v_pll, double v_perp, double w_perp,
                               double lambda_sd,
                               Normalisation_infos const &normalisation) {

  double normalisation_factor = normalisation.n_0 *
                                normalisation.elec_thermal_velocity_T0() /
                                normalisation.ion_cyclotron_freq();

  static const std::array<double, theta_precision> theta_arr =
      linspace<theta_precision>(0, M_PI / 2);
  static const std::array<double, theta_precision> sin2_theta =
      compute_sin2_theta(theta_arr);
  std::array<double, theta_precision> integrand{};

  double E_min_I =
      0.5 * (delta_v_pll * delta_v_pll + (v_perp - w_perp) * (v_perp - w_perp));
  double lsd_2 = lambda_sd * lambda_sd;

  for (unsigned int i_theta = 0; i_theta < theta_precision; i_theta++) {
    double E_theta = (E_min_I + 2 * v_perp * w_perp * sin2_theta[i_theta]);
    // inization differential cross section
    double dsigma =
        normalisation.T_0 * dsde_beb(normalisation.T_0 * lsd_2 * E_theta,
                                     normalisation.T_0 * E_theta);
    double velocity_theta = std::sqrt(2 * E_theta);
    double velocity_3 = velocity_theta * velocity_theta * velocity_theta;
    integrand[i_theta] = dsigma * velocity_3;
  }
  return 4 * normalisation_factor * integrate(integrand, theta_arr);
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp,
          std::size_t lambda_sd_precision>
LambdaGrid<N_pt_vpll, N_pt_vperp, lambda_sd_precision>
create_lambda_sd_grid(std::array<double, N_pt_vpll> const &v_pll_arr,
                      std::array<double, N_pt_vperp> const &v_perp_arr,
                      Normalisation_infos const norm) {
  LambdaGrid<N_pt_vpll, N_pt_vperp, lambda_sd_precision> lambda_sd_grid{};
  for (unsigned int i_vpll = 0; i_vpll < N_pt_vpll; i_vpll++) {
    for (unsigned int i_vperp = 0; i_vperp < N_pt_vperp; i_vperp++) {
      double v_pll = v_pll_arr[i_vpll];
      double v_perp = v_perp_arr[i_vperp];

      // best lambda values, according to v_pll and v_perp
      double E_v = 0.5 * (v_pll * v_pll + v_perp * v_perp) * norm.T_0;
      double lambda_min = 1.;
      double lambda_max = 1.;
      // lambda_min = std::sqrt((E_v + E_I) / E_v);

      // security to not miss the effect of neutrals at low velocity
      double security = 1 + 1. / norm.sqrt_mi_me;
      if (E_v > 0) {
        lambda_max = security * std::sqrt((2 * E_v + E_I) / E_v);
      }

      // cutoff for optimization
      lambda_max = std::min({lambda_max, v_perp_arr[N_pt_vperp - 1] / v_perp,
                             std::abs(v_pll_arr[N_pt_vpll - 1] / v_pll)});
      lambda_min = std::min(lambda_min, lambda_max);

      // should this be a linspace? -> no
      std::array<double, lambda_sd_precision> lambda_arr =
          linspace<lambda_sd_precision>(lambda_min, lambda_max);
      lambda_sd_grid[i_vpll][i_vperp] = lambda_arr;
    }
  }
  return lambda_sd_grid;
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp,
          std::size_t lambda_precision>
struct Precomputable_source {
  std::array<std::array<std::array<double, lambda_precision>, N_pt_vperp>,
             N_pt_vpll>
      m_G_N;
  LambdaGrid<N_pt_vpll, N_pt_vperp, lambda_precision> m_lambda_sd_grid;

  void operator()(Neutrals_Infos const &neutrals,
                  std::array<double, N_pt_vpll> const &v_pll_arr,
                  std::array<double, N_pt_vperp> const &v_perp_arr,
                  Normalisation_infos const &normalisation) {

    double ratio_vTe_vTN = normalisation.sqrt_mi_me *
                           std::sqrt(normalisation.T_0 / neutrals.temperature);
    double ratio_vTN_vTe = 1. / ratio_vTe_vTN;

    // first, the grid in lambda_sd
    m_lambda_sd_grid =
        create_lambda_sd_grid<N_pt_vpll, N_pt_vperp, lambda_precision>(
            v_pll_arr, v_perp_arr, normalisation);

    // compute G_N(v_pll, v_perp, lambda_sd)
    for (std::size_t i_vpll = 0; i_vpll < N_pt_vpll; i_vpll++) {
      double v_pll = v_pll_arr[i_vpll];

      for (std::size_t i_vperp = 0; i_vperp < N_pt_vperp; i_vperp++) {
        double v_perp = v_perp_arr[i_vperp];

        for (std::size_t i_lambda = 0; i_lambda < lambda_precision;
             i_lambda++) {
          double lambda_sd = m_lambda_sd_grid[i_vpll][i_vperp][i_lambda];

          // computations of G_N
          // double integration in delta_v_pll and w_perp
          std::array<double, N_pt_vpll> integrand_deltavpll{};
          for (std::size_t i_deltavpll = 0; i_deltavpll < N_pt_vpll;
               i_deltavpll++) {
            double w_pll = v_pll_arr[i_deltavpll]; // normalised to vTN
            double delta_vpll =
                v_pll - ratio_vTN_vTe * w_pll; // normalised to vTe

            std::array<double, N_pt_vperp> integrand_wperp{};
            for (std::size_t i_wperp = 0; i_wperp < N_pt_vperp; i_wperp++) {
              double w_perp = v_perp_arr[i_wperp]; // normalised to vTN

              double G_source = compute_G_source<16>(delta_vpll, v_perp,
                                                     ratio_vTN_vTe * w_perp,
                                                     lambda_sd, normalisation);

              double f_N_w =
                  normalised_drifting_maxwellian_gyro(w_pll, w_perp,
                                                      1., // = T_N / T_N
                                                      neutrals.v_fluid_pll);

              integrand_wperp[i_wperp] = w_perp * f_N_w * G_source;
            }
            // integrate once
            integrand_deltavpll[i_deltavpll] =
                integrate(integrand_wperp, v_perp_arr);
          }

          // integrate twice
          double average_fN = integrate(integrand_deltavpll, v_pll_arr);
          m_G_N[i_vpll][i_vperp][i_lambda] = average_fN;
        }
      }
    }
  }

  void serialize(std::string filename) {
    std::ofstream out(filename + ".bin", std::ios::binary);
    out.write(reinterpret_cast<const char *>(m_G_N.data()), sizeof(m_G_N));
    out.write(reinterpret_cast<const char *>(m_lambda_sd_grid.data()),
              sizeof(m_lambda_sd_grid));
    out.close();
  }

  void deserialize(const std::string &filename) {
    std::ifstream in(filename + ".bin", std::ios::binary);
    if (!in) {
      throw std::runtime_error("Failed to open file for reading");
    }

    in.read(reinterpret_cast<char *>(m_G_N.data()), sizeof(m_G_N));
    in.read(reinterpret_cast<char *>(m_lambda_sd_grid.data()),
            sizeof(m_lambda_sd_grid));
    if (!in) {
      throw std::runtime_error("Failed to read array data");
    }
    in.close();
  }
};

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp,
          std::size_t lambda_precision>
void compute_source_elec(
    GyroDistrFct<N_pt_vpll, N_pt_vperp> &out,
    Precomputable_source<N_pt_vpll, N_pt_vperp, lambda_precision> const
        &precomputed_values,
    GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f_e,
    std::array<double, N_pt_vpll> const &v_pll_arr,
    std::array<double, N_pt_vperp> const &v_perp_arr, double neutral_density) {

  // at every point in (vpll, vperp)
  for (unsigned int i_vpll = 0; i_vpll < N_pt_vpll; i_vpll++) {
    for (unsigned int i_vperp = 0; i_vperp < N_pt_vperp; i_vperp++) {
      double v_pll = v_pll_arr[i_vpll];
      double v_perp = v_perp_arr[i_vperp];

      // get the grid in lambda
      std::array<double, lambda_precision> const &lambda_arr =
          precomputed_values.m_lambda_sd_grid[i_vpll][i_vperp];

      // compute the integral in lambda_sd
      std::array<double, lambda_precision> integrand_lambda{};
      for (unsigned int i_lambda = 0; i_lambda < lambda_precision; i_lambda++) {
        double lambda_sd = lambda_arr[i_lambda];
        double shifted_vpll = v_pll * lambda_sd;
        double shifted_vperp = v_perp * lambda_sd;
        double f_e_shiftedv = interp2D_uniform(f_e, v_pll_arr, v_perp_arr,
                                               shifted_vpll, shifted_vperp);
        double G_N = precomputed_values.m_G_N[i_vpll][i_vperp][i_lambda];
        integrand_lambda[i_lambda] =
            lambda_sd * lambda_sd * lambda_sd * f_e_shiftedv * G_N;
      }
      out[i_vpll][i_vperp] =
          neutral_density * integrate(integrand_lambda, lambda_arr);
    }
  }
}
