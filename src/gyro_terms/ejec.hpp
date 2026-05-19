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
          std::size_t theta_precision = 8>
void compute_G_ejec_fixed_lambda(
    Precomputed_GyroAvg<N_pt_vpll, N_pt_vperp> &G_ejec_fixed_lambda,
    double lambda_ej, std::array<double, N_pt_vpll> const &v_pll_arr,
    std::array<double, N_pt_vperp> const &v_perp_arr,
    Normalisation_infos const norm) {

  // precomputing sin^2(theta)
  std::array<double, theta_precision> theta_arr =
      linspace<theta_precision>(0, M_PI / 2);
  std::array<double, theta_precision> sin2_theta =
      precompute_sin2_theta(theta_arr);
  std::array<double, theta_precision> integrand{};

  double norm_factor =
      norm.n_0 * norm.elec_thermal_velocity_T0() / norm.ion_cyclotron_freq();

  // compute G_ejec(delta_v_pll, v_verp, w_perp, lambda_ej)
  for (unsigned int i_deltavpll = 0; i_deltavpll < N_pt_vpll; i_deltavpll++) {
    for (unsigned int i_vperp = 0; i_vperp < N_pt_vperp; i_vperp++) {
      for (unsigned int i_wperp = 0; i_wperp < N_pt_vperp; i_wperp++) {
        double delta_vpll = v_pll_arr[i_deltavpll];
        double v_perp = v_perp_arr[i_vperp];
        double w_perp = v_perp_arr[i_wperp];
        double E_min_I = 0.5 * (delta_vpll * delta_vpll +
                                (v_perp - w_perp) * (v_perp - w_perp));

        // compute the integral in theta
        for (unsigned int i_theta = 0; i_theta < theta_precision; i_theta++) {
          double E0 = (E_min_I + 2 * v_perp * w_perp * sin2_theta[i_theta]);
          double lej_2 = lambda_ej * lambda_ej;
          // ionization differential cross section
          double dsigma =
              norm.T_0 * dsde_beb(lej_2 * norm.T_0 * E0,
                                  norm.T_0 * E0 * (lej_2 - 1) - E_I);
          double E0_sqrt = std::sqrt(E0);
          double E0_3_2 = E0 * E0_sqrt;
          integrand[i_theta] = dsigma * E0_3_2;
        }
        G_ejec_fixed_lambda[i_deltavpll][i_vperp][i_wperp] =
            norm_factor * 2 * integrate(integrand, theta_arr);
      }
    }
  }
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp,
          std::size_t lambda_ej_precision>
LambdaGrid<N_pt_vpll, N_pt_vperp, lambda_ej_precision>
create_lambda_ej_grid(std::array<double, N_pt_vpll> const &v_pll_arr,
                      std::array<double, N_pt_vperp> const &v_perp_arr,
                      double T0) {
  double epsilon = 0.001;
  LambdaGrid<N_pt_vpll, N_pt_vperp, lambda_ej_precision> lambda_ej_grid{};
  for (unsigned int i_vpll = 0; i_vpll < N_pt_vpll; i_vpll++) {
    for (unsigned int i_vperp = 0; i_vperp < N_pt_vperp; i_vperp++) {
      double v_pll = v_pll_arr[i_vpll];
      double v_perp = v_perp_arr[i_vperp];

      // best lambda values, according to v_pll and v_perp
      double avg_Eej = 0.5 * (v_pll * v_pll + v_perp * v_perp) * T0;
      double max_E_pll =
          0.5 * (v_pll_arr[N_pt_vpll - 1] * v_pll_arr[N_pt_vpll - 1]) * T0;
      double lambda_min = 0.;
      double lambda_max = 1.;
      if (avg_Eej > 0) {
        lambda_min = std::sqrt(std::max((2 * avg_Eej + E_I) / avg_Eej, 0.));
        lambda_max = std::max(std::sqrt(std::max(max_E_pll / avg_Eej, 0.)),
                              lambda_min + epsilon);
      }
      // should this be a linspace?
      std::array<double, lambda_ej_precision> lambda_arr =
          linspace<lambda_ej_precision>(lambda_min, lambda_max);
      lambda_ej_grid[i_vpll][i_vperp] = lambda_arr;
    }
  }
  return lambda_ej_grid;
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp,
          std::size_t lambda_precision>
struct Precomputable_ejec {
  std::array<std::array<std::array<double, lambda_precision>, N_pt_vperp>,
             N_pt_vpll>
      G_N;
  LambdaGrid<N_pt_vpll, N_pt_vperp, lambda_precision> lambda_ej_grid;

  void operator()(Neutrals_Infos neutrals,
                  std::array<double, N_pt_vpll> const &v_pll_arr,
                  std::array<double, N_pt_vperp> const &v_perp_arr,
                  Normalisation_infos norm) {

    // first, the grid in lambda_ej
    lambda_ej_grid =
        create_lambda_ej_grid<N_pt_vpll, N_pt_vperp, lambda_precision>(
            v_pll_arr, v_perp_arr, norm.T_0);

    // allocate memory
    std::unique_ptr<Precomputed_GyroAvg<N_pt_vpll, N_pt_vperp>> G_ejec =
        std::make_unique<Precomputed_GyroAvg<N_pt_vpll, N_pt_vperp>>();

    // compute G_N_ejec(v_pll, v_perp, lambda_ej)
    for (unsigned int i_vpll = 0; i_vpll < N_pt_vpll; i_vpll++) {
      for (unsigned int i_vperp = 0; i_vperp < N_pt_vperp; i_vperp++) {
        for (unsigned int i_lambda = 0; i_lambda < lambda_precision;
             i_lambda++) {
          double lambda_ej = lambda_ej_grid[i_vpll][i_vperp][i_lambda];
          compute_G_ejec_fixed_lambda(*G_ejec, lambda_ej, v_pll_arr, v_perp_arr,
                                      norm);
          G_N[i_vpll][i_vperp][i_lambda] =
              average_G_over_fN(*G_ejec, i_vpll, i_vperp, v_pll_arr, v_perp_arr,
                                neutrals, norm.sqrt_mi_me);
        }
      }
    }
  }

  void serialize(std::string filename) {
    std::ofstream out(filename + ".bin", std::ios::binary);
    out.write(reinterpret_cast<const char *>(G_N.data()), sizeof(G_N));
    out.write(reinterpret_cast<const char *>(lambda_ej_grid.data()),
              sizeof(lambda_ej_grid));
    out.close();
  }

  void deserialize(const std::string &filename) {
    std::ifstream in(filename + ".bin", std::ios::binary);
    if (!in) {
      throw std::runtime_error("Failed to open file for reading");
    }

    in.read(reinterpret_cast<char *>(G_N.data()), sizeof(G_N));
    in.read(reinterpret_cast<char *>(lambda_ej_grid.data()),
            sizeof(lambda_ej_grid));
    if (!in) {
      throw std::runtime_error("Failed to read array data");
    }
    in.close();
  }
};

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp,
          std::size_t lambda_precision>
void compute_ejec_elec(
    GyroDistrFct<N_pt_vpll, N_pt_vperp> &out,
    Precomputable_ejec<N_pt_vpll, N_pt_vperp, lambda_precision> const
        &precomputed_values,
    GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f_e,
    std::array<double, N_pt_vpll> const &v_pll_arr,
    std::array<double, N_pt_vperp> const &v_perp_arr, double neutral_density) {

  // at every point in (vpll, vperp)
  for (unsigned int i_vpll = 0; i_vpll < N_pt_vpll; i_vpll++) {
    for (unsigned int i_vperp = 0; i_vperp < N_pt_vperp; i_vperp++) {
      double v_pll = v_pll_arr[i_vpll];
      double v_perp = v_perp_arr[i_vperp];
      double norm_v = std::sqrt(v_pll * v_pll + v_perp * v_perp);

      // get the grid in lambda
      std::array<double, lambda_precision> lambda_arr =
          precomputed_values.lambda_ej_grid[i_vpll][i_vperp];

      // compute the integral in lambda_ej
      std::array<double, lambda_precision> integrand_lambda{};
      for (unsigned int i_lambda = 0; i_lambda < lambda_precision; i_lambda++) {
        double lambda_ej = lambda_arr[i_lambda];
        double lej_2 = lambda_ej * lambda_ej;

        // skip the problems of lej=0
        if (lambda_ej <= 0) {
          integrand_lambda[i_lambda] = 0.;
          continue;
        }

        // compute the integral in alpha
        std::array<double, lambda_precision> alpha_arr =
            linspace<lambda_precision>(-lambda_ej, lambda_ej);
        std::array<double, lambda_precision> integrand_alpha;
        for (unsigned int i_alpha = 0; i_alpha < lambda_precision; i_alpha++) {
          double alpha = alpha_arr[i_alpha];
          double u_pll = alpha * norm_v;
          double u_perp =
              std::sqrt(std::max(lej_2 - alpha * alpha, 0.)) * norm_v;
          integrand_alpha[i_alpha] =
              interp2D_uniform(f_e, v_pll_arr, v_perp_arr, u_pll, u_perp);
        }
        double f_e_value = integrate(integrand_alpha, alpha_arr);
        double G_N = precomputed_values.G_N[i_vpll][i_vperp][i_lambda];
        integrand_lambda[i_lambda] = lej_2 * f_e_value * G_N;
      }
      out[i_vpll][i_vperp] =
          neutral_density * integrate(integrand_lambda, lambda_arr);
    }
  }
}
