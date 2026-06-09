#pragma once

#include <array>
#include <fstream>
#include <iostream>
#include <memory>

#include "distr_fct.hpp"
#include "gyroaverage.hpp"
#include "normalisation.hpp"
#include "numpy_like.hpp"

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp,
          std::size_t precision = 8>
void compute_G_source_fixed_lambda(
    Precomputed_GyroAvg<N_pt_vpll, N_pt_vperp> &G_source_fixed_lambda,
    double lambda_sd, std::array<double, N_pt_vpll> const &v_pll_arr,
    std::array<double, N_pt_vperp> const &v_perp_arr,
    Normalisation_infos const normalisation) {

  // precomputing sin^2(theta)
  std::array<double, precision> theta_arr = linspace<precision>(0, M_PI / 2);
  std::array<double, precision> sin2_theta = precompute_sin2_theta(theta_arr);
  std::array<double, precision> integrand{};

  double normalisation_factor = normalisation.n_0 *
                                normalisation.elec_thermal_velocity_T0() /
                                normalisation.ion_cyclotron_freq();
  double lsd_2 = lambda_sd * lambda_sd;

  // compute G_source(delta_v_pll, v_verp, w_perp, lambda_sd)
  for (unsigned int i_deltavpll = 0; i_deltavpll < N_pt_vpll; i_deltavpll++) {
    for (unsigned int i_vperp = 0; i_vperp < N_pt_vperp; i_vperp++) {
      for (unsigned int i_wperp = 0; i_wperp < N_pt_vperp; i_wperp++) {
        double delta_vpll = v_pll_arr[i_deltavpll];
        double v_perp = v_perp_arr[i_vperp];
        double w_perp = v_perp_arr[i_wperp];
        double E_min_I = 0.5 * (delta_vpll * delta_vpll +
                                (v_perp - w_perp) * (v_perp - w_perp));

        // compute the integral in theta
        for (unsigned int i_theta = 0; i_theta < precision; i_theta++) {
          double E_theta =
              (E_min_I + 2 * v_perp * w_perp * sin2_theta[i_theta]);
          // inization differential cross section
          double dsigma =
              normalisation.T_0 * dsde_beb(normalisation.T_0 * lsd_2 * E_theta,
                                           normalisation.T_0 * E_theta);
          double velocity_theta = std::sqrt(2 * E_theta);
          double velocity_3 = velocity_theta * velocity_theta * velocity_theta;
          integrand[i_theta] = dsigma * velocity_3;
        }
        G_source_fixed_lambda[i_deltavpll][i_vperp][i_wperp] =
            normalisation_factor * 4 * integrate(integrand, theta_arr);
      }
    }
  }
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
      // lambda_min = std::sqrt((E_v + E_I) / E_v);

      // security to not miss the effect of neutrals at low velocity
      double security = 1 + 1. / norm.sqrt_mi_me;
      double lambda_max = security * std::sqrt((2 * E_v + E_I) / E_v);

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
      G_N;
  LambdaGrid<N_pt_vpll, N_pt_vperp, lambda_precision> lambda_sd_grid;

  void operator()(Neutrals_Infos neutrals,
                  std::array<double, N_pt_vpll> const &v_pll_arr,
                  std::array<double, N_pt_vperp> const &v_perp_arr,
                  Normalisation_infos const norm) {

    // first, the grid in lambda_sd
    lambda_sd_grid =
        create_lambda_sd_grid<N_pt_vpll, N_pt_vperp, lambda_precision>(
            v_pll_arr, v_perp_arr, norm);

    // allocate memory
    std::unique_ptr<Precomputed_GyroAvg<N_pt_vpll, N_pt_vperp>> G_source =
        std::make_unique<Precomputed_GyroAvg<N_pt_vpll, N_pt_vperp>>();

    // compute G_N(v_pll, v_perp, lambda_sd)
    for (unsigned int i_vpll = 0; i_vpll < N_pt_vpll; i_vpll++) {
      for (unsigned int i_vperp = 0; i_vperp < N_pt_vperp; i_vperp++) {
        for (unsigned int i_lambda = 0; i_lambda < lambda_precision;
             i_lambda++) {
          double lambda_sd = lambda_sd_grid[i_vpll][i_vperp][i_lambda];
          compute_G_source_fixed_lambda(*G_source, lambda_sd, v_pll_arr,
                                        v_perp_arr, norm);
          G_N[i_vpll][i_vperp][i_lambda] =
              average_G_over_fN(*G_source, i_vpll, i_vperp, v_pll_arr,
                                v_perp_arr, neutrals, norm.sqrt_mi_me);
        }
      }
    }
  }

  void serialize(std::string filename) {
    std::ofstream out(filename + ".bin", std::ios::binary);
    out.write(reinterpret_cast<const char *>(G_N.data()), sizeof(G_N));
    out.write(reinterpret_cast<const char *>(lambda_sd_grid.data()),
              sizeof(lambda_sd_grid));
    out.close();
  }

  void deserialize(const std::string &filename) {
    std::ifstream in(filename + ".bin", std::ios::binary);
    if (!in) {
      throw std::runtime_error("Failed to open file for reading");
    }

    in.read(reinterpret_cast<char *>(G_N.data()), sizeof(G_N));
    in.read(reinterpret_cast<char *>(lambda_sd_grid.data()),
            sizeof(lambda_sd_grid));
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

  std::array<double, lambda_precision> lambda_arr{};

  // at every point in (vpll, vperp)
  for (unsigned int i_vpll = 0; i_vpll < N_pt_vpll; i_vpll++) {
    for (unsigned int i_vperp = 0; i_vperp < N_pt_vperp; i_vperp++) {
      double v_pll = v_pll_arr[i_vpll];
      double v_perp = v_perp_arr[i_vperp];

      // get the grid in lambda
      lambda_arr = precomputed_values.lambda_sd_grid[i_vpll][i_vperp];

      // compute the integral in lambda_sd
      std::array<double, lambda_precision> integrand_lambda{};
      for (unsigned int i_lambda = 0; i_lambda < lambda_precision; i_lambda++) {
        double lambda_sd = lambda_arr[i_lambda];
        double shifted_vpll = v_pll * lambda_sd;
        double shifted_vperp = v_perp * lambda_sd;
        double f_e_shiftedv = interp2D_uniform(f_e, v_pll_arr, v_perp_arr,
                                               shifted_vpll, shifted_vperp);
        double G_N = precomputed_values.G_N[i_vpll][i_vperp][i_lambda];
        integrand_lambda[i_lambda] =
            lambda_sd * lambda_sd * lambda_sd * f_e_shiftedv * G_N;
      }
      out[i_vpll][i_vperp] =
          neutral_density * integrate(integrand_lambda, lambda_arr);
    }
  }
}
