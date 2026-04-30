#pragma once

#include <array>
#include <cmath>
#include <string>

#include "cross_sections.hpp"
#include "numpy_like.hpp"

template <std::size_t precision>
std::array<double, precision>
precompute_sin2_theta(std::array<double, precision> theta_arr) {
  std::array<double, precision> sin2_theta;
  for (std::size_t t = 0; t < precision; t++) {
    double s = std::sin(theta_arr[t]);
    sin2_theta[t] = s * s;
  }
  return sin2_theta;
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
using Precomputed_GyroAvg =
    std::array<std::array<std::array<double, N_pt_vperp>, N_pt_vperp>,
               N_pt_vpll>;

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp,
          std::size_t precision = 8>
void compute_G_CX(Precomputed_GyroAvg<N_pt_vpll, N_pt_vperp> &G_cx,
                  std::array<double, N_pt_vpll> const &v_pll_arr,
                  std::array<double, N_pt_vperp> const &v_perp_arr,
                  double const T0) {

  std::array<double, precision> theta_arr = linspace<precision>(0, M_PI / 2);
  std::array<double, precision> sin2_theta = precompute_sin2_theta(theta_arr);

  // compute G_cx(delta_v_pll, v_verp, w_perp)
  for (unsigned int i_deltavpll = 0; i_deltavpll < N_pt_vpll; i_deltavpll++) {
    for (unsigned int i_vperp = 0; i_vperp < N_pt_vperp; i_vperp++) {
      for (unsigned int i_wperp = 0; i_wperp < N_pt_vperp; i_wperp++) {
        double delta_vpll = v_pll_arr[i_deltavpll];
        double v_perp = v_perp_arr[i_vperp];
        double w_perp = v_perp_arr[i_wperp];
        double E_min_cx = 0.5 * (delta_vpll * delta_vpll +
                                 (v_perp - w_perp) * (v_perp - w_perp));

        // compute the integral in theta
        std::array<double, precision> integrand;
        for (unsigned int i_theta = 0; i_theta < precision; i_theta++) {
          // charge exchange cross section
          double sigma = sigma_cx(
              T0 * (E_min_cx + 2 * v_perp * w_perp * sin2_theta[i_theta]));
          integrand[i_theta] =
              sigma * std::sqrt(2 * E_min_cx +
                                4 * v_perp * w_perp * sin2_theta[i_theta]);
        }
        G_cx[i_deltavpll][i_vperp][i_wperp] =
            4 * integrate(integrand, theta_arr);
      }
    }
  }
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp,
          std::size_t precision = 8>
void compute_G_I(Precomputed_GyroAvg<N_pt_vpll, N_pt_vperp> &G_I,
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

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp,
          std::size_t precision = 8>
void compute_G_source_fixed_lambda(
    Precomputed_GyroAvg<N_pt_vpll, N_pt_vperp> &G_source_fixed_lambda,
    double lambda_sd, std::array<double, N_pt_vpll> const &v_pll_arr,
    std::array<double, N_pt_vperp> const &v_perp_arr, double const T0) {

  // precomputing sin^2(theta)
  std::array<double, precision> theta_arr = linspace<precision>(0, M_PI / 2);
  std::array<double, precision> sin2_theta = precompute_sin2_theta(theta_arr);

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
        std::array<double, precision> integrand;
        for (unsigned int i_theta = 0; i_theta < precision; i_theta++) {
          double E0 = (E_min_I + 2 * v_perp * w_perp * sin2_theta[i_theta]);
          // inization differential cross section
          double dsigma =
              T0 * dsde_beb(T0 * lambda_sd * lambda_sd * E0, T0 * E0);
          integrand[i_theta] = dsigma * std::pow(E0, 3. / 2.);
        }
        G_source_fixed_lambda[i_deltavpll][i_vperp][i_wperp] =
            4 * integrate(integrand, theta_arr);
      }
    }
  }
}
template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
void average_G_source_over_fN_at_fixed_lambda(

) {}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp,
          std::size_t N_pt_lambda, std::size_t precision = 8>
void compute_G_source_forall_lambda(
    std::array<Precomputed_GyroAvg<N_pt_vpll, N_pt_vperp>, N_pt_lambda>
        &G_source,
    std::array<double, N_pt_lambda> lambda_sd_arr,
    std::array<double, N_pt_vpll> const &v_pll_arr,
    std::array<double, N_pt_vperp> const &v_perp_arr, double const T0) {

  for (unsigned int i_lambda = 0; i_lambda < N_pt_lambda; i_lambda++) {
    double lambda_sd = lambda_sd_arr[i_lambda];
    compute_G_source_fixed_lambda(G_source[i_lambda], lambda_sd, v_pll_arr,
                                  v_perp_arr, T0);
  }
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
void serialize(Precomputed_GyroAvg<N_pt_vpll, N_pt_vperp> const &stored_array,
               std::string filename) {
  std::ofstream out(filename + ".bin", std::ios::binary);
  // we are already contiguous in memory
  out.write(reinterpret_cast<const char *>(stored_array.data()),
            sizeof(stored_array));
}
