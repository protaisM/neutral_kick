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
void compute_G_ejec_fixed_norm_u(
    Precomputed_GyroAvg<N_pt_vpll, N_pt_vperp> &G_ejec_fixed_norm_u,
    double norm_u, std::array<double, N_pt_vpll> const &v_pll_arr,
    std::array<double, N_pt_vperp> const &v_perp_arr,
    Normalisation_infos const normalisation) {

  // precomputing sin^2(theta)
  std::array<double, theta_precision> theta_arr =
      linspace<theta_precision>(0, M_PI / 2);
  std::array<double, theta_precision> sin2_theta =
      precompute_sin2_theta(theta_arr);
  std::array<double, theta_precision> integrand{};

  double normalisation_factor = normalisation.n_0 *
                                normalisation.elec_thermal_velocity_T0() /
                                normalisation.ion_cyclotron_freq();
  double E_u = 0.5 * norm_u * norm_u;

  // compute G_ejec(delta_v_pll, v_verp, w_perp, norm_u)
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
          double E_theta =
              (E_min_I + 2 * v_perp * w_perp * sin2_theta[i_theta]);
          // ionization differential cross section
          double dsigma = normalisation.T_0 *
                          dsde_beb(E_u * normalisation.T_0,
                                   normalisation.T_0 * (E_u - E_theta) - E_I);
          double velocity_theta = std::sqrt(2 * E_theta);
          integrand[i_theta] = dsigma / velocity_theta;
        }
        G_ejec_fixed_norm_u[i_deltavpll][i_vperp][i_wperp] =
            2 * normalisation_factor * integrate(integrand, theta_arr);
      }
    }
  }
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp,
          std::size_t norm_u_precision>
struct Precomputable_ejec {
  std::array<std::array<std::array<double, norm_u_precision>, N_pt_vperp>,
             N_pt_vpll>
      G_N;
  LambdaGrid<N_pt_vpll, N_pt_vperp, norm_u_precision> lambda_ej_grid;

  void operator()(Neutrals_Infos neutrals,
                  std::array<double, N_pt_vpll> const &v_pll_arr,
                  std::array<double, N_pt_vperp> const &v_perp_arr,
                  Normalisation_infos norm) {

    // allocate memory
    std::unique_ptr<Precomputed_GyroAvg<N_pt_vpll, N_pt_vperp>> G_ejec =
        std::make_unique<Precomputed_GyroAvg<N_pt_vpll, N_pt_vperp>>();

    std::array<double, norm_u_precision> norm_u_arr =
        linspace<norm_u_precision>(0, v_pll_arr[N_pt_vpll - 1]);

    // compute G_N_ejec(v_pll, v_perp, norm_u)
    for (unsigned int i_vpll = 0; i_vpll < N_pt_vpll; i_vpll++) {
      for (unsigned int i_vperp = 0; i_vperp < N_pt_vperp; i_vperp++) {
        for (unsigned int i_norm_u = 0; i_norm_u < norm_u_precision;
             i_norm_u++) {
          double norm_u = norm_u_arr[i_norm_u];
          compute_G_ejec_fixed_norm_u(*G_ejec, norm_u, v_pll_arr, v_perp_arr,
                                      norm);
          G_N[i_vpll][i_vperp][i_norm_u] =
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
          std::size_t u_precision>
void compute_ejec_elec(
    GyroDistrFct<N_pt_vpll, N_pt_vperp> &out,
    Precomputable_ejec<N_pt_vpll, N_pt_vperp, u_precision> const
        &precomputed_values,
    GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f_e,
    std::array<double, N_pt_vpll> const &v_pll_arr,
    std::array<double, N_pt_vperp> const &v_perp_arr, double neutral_density) {

  std::array<double, u_precision> norm_u_arr =
      linspace<u_precision>(0, v_pll_arr[N_pt_vpll - 1]);
  // at every point in (vpll, vperp)
  for (unsigned int i_vpll = 0; i_vpll < N_pt_vpll; i_vpll++) {
    for (unsigned int i_vperp = 0; i_vperp < N_pt_vperp; i_vperp++) {

      // compute the integral in norm_u
      std::array<double, u_precision> integrand_norm_u{};
      for (unsigned int i_norm_u = 0; i_norm_u < u_precision; i_norm_u++) {
        double norm_u = norm_u_arr[i_norm_u];
        double norm_u_2 = norm_u * norm_u;

        // skip the problems of norm_u=0
        if (norm_u <= 0) {
          integrand_norm_u[i_norm_u] = 0.;
          continue;
        }

        // compute the integral in upll
        std::array<double, u_precision> upll_arr =
            linspace<u_precision>(-norm_u, norm_u);
        std::array<double, u_precision> integrand_upll;
        for (unsigned int i_upll = 0; i_upll < u_precision; i_upll++) {
          double u_pll = upll_arr[i_upll];
          double u_pll_2 = u_pll * u_pll;
          double u_perp = std::sqrt(std::abs(norm_u_2 - u_pll_2));
          integrand_upll[i_upll] =
              interp2D_uniform(f_e, v_pll_arr, v_perp_arr, u_pll, u_perp);
        }
        double f_e_value = integrate(integrand_upll, upll_arr);
        double G_N = precomputed_values.G_N[i_vpll][i_vperp][i_norm_u];
        integrand_norm_u[i_norm_u] = norm_u_2 * f_e_value * G_N;
      }
      out[i_vpll][i_vperp] =
          neutral_density * integrate(integrand_norm_u, norm_u_arr);
    }
  }
}
