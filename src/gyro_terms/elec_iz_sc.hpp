#pragma once

#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>

#include "distr_fct.hpp"
#include "gyroaverage.hpp"
#include "normalisation.hpp"
#include "numpy_like.hpp"

template <std::size_t theta_precision = 32>
inline double compute_G_source(double delta_v_pll, double v_perp, double w_perp,
                               double norm_u,
                               Normalisation_infos const &normalisation) {

  double normalisation_factor = normalisation.n_0 *
                                normalisation.elec_thermal_velocity_T0() /
                                normalisation.ion_cyclotron_freq();

  static const std::array<double, theta_precision> theta_arr =
      linspace<theta_precision>(0, M_PI / 2);
  static const std::array<double, theta_precision> sin2_theta =
      compute_sin2_theta(theta_arr);
  std::array<double, theta_precision> integrand{};

  double E_u = 0.5 * norm_u * norm_u;
  double E_min_I =
      0.5 * (delta_v_pll * delta_v_pll + (v_perp - w_perp) * (v_perp - w_perp));

  for (unsigned int i_theta = 0; i_theta < theta_precision; i_theta++) {
    double E_theta = (E_min_I + 2 * v_perp * w_perp * sin2_theta[i_theta]);
    double velocity_theta = std::sqrt(2 * E_theta);

    // ionization differential cross section
    double dsigma = normalisation.T_0 * dsde_beb(normalisation.T_0 * E_u,
                                                 normalisation.T_0 * E_theta);
    integrand[i_theta] = dsigma / velocity_theta;
  }
  return 2 * normalisation_factor * integrate(integrand, theta_arr);
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp,
          std::size_t norm_u_precision>
struct Precomputable_source {
  std::array<std::array<std::array<double, norm_u_precision>, N_pt_vperp>,
             N_pt_vpll>
      m_G_N;

  void operator()(Neutrals_Infos neutrals,
                  std::array<double, N_pt_vpll> const &v_pll_arr,
                  std::array<double, N_pt_vperp> const &v_perp_arr,
                  Normalisation_infos normalisation) {

    double ratio_vTe_vTN = normalisation.sqrt_mi_me *
                           std::sqrt(normalisation.T_0 / neutrals.temperature);
    double ratio_vTN_vTe = 1. / ratio_vTe_vTN;

    for (unsigned int i_vpll = 0; i_vpll < N_pt_vpll; i_vpll++) {
      double v_pll = v_pll_arr[i_vpll];

      for (unsigned int i_vperp = 0; i_vperp < N_pt_vperp; i_vperp++) {
        double v_perp = v_perp_arr[i_vperp];
        double E_min =
            0.5 * (v_pll * v_pll + v_perp * v_perp); // take some margin
        double E_max =
            2 * (0.5 * (v_pll * v_pll + v_perp * v_perp) +
                 E_I / normalisation.T_0); // no margin : problematic?
        double u_max = std::min(
            std::sqrt(2 * E_max),
            std::sqrt(v_pll_arr[N_pt_vpll - 1] * v_pll_arr[N_pt_vpll - 1] +
                      v_perp_arr[N_pt_vperp - 1] * v_perp_arr[N_pt_vperp - 1]));
        double u_min = std::min(std::sqrt(2 * E_min), u_max);
        std::array<double, norm_u_precision> norm_u_arr =
            linspace<norm_u_precision>(u_min, u_max);

        for (unsigned int i_norm_u = 0; i_norm_u < norm_u_precision;
             i_norm_u++) {
          double norm_u = norm_u_arr[i_norm_u];

          // computations of G_N
          // double integration in delta_v_pll and w_perp
          std::array<double, N_pt_vpll> integrand_deltavpll{};
          for (unsigned int i_wpll = 0; i_wpll < N_pt_vpll; i_wpll++) {
            double w_pll = v_pll_arr[i_wpll]; // normalised to vTN
            double delta_vpll =
                v_pll - ratio_vTN_vTe * w_pll; // normalised to vTe

            std::array<double, N_pt_vperp> integrand_wperp{};
            for (unsigned int i_wperp = 0; i_wperp < N_pt_vperp; i_wperp++) {
              double w_perp = v_perp_arr[i_wperp]; // normalised to vTN

              double G_source = compute_G_source<8>(delta_vpll, v_perp,
                                                    ratio_vTN_vTe * w_perp,
                                                    norm_u, normalisation);

              double f_N_w =
                  normalised_drifting_maxwellian_gyro(w_pll, w_perp,
                                                      1., // = T_N / T_N
                                                      neutrals.v_fluid_pll);

              integrand_wperp[i_wperp] = w_perp * f_N_w * G_source;
            }
            // integrate once
            integrand_deltavpll[i_wpll] =
                integrate(integrand_wperp, v_perp_arr);
          }

          double average_fN = integrate(integrand_deltavpll, v_pll_arr);
          m_G_N[i_vpll][i_vperp][i_norm_u] = average_fN;
        }
      }
    }
  }

  void serialize(std::string filename) {
    std::ofstream out(filename + ".bin", std::ios::binary);
    out.write(reinterpret_cast<const char *>(m_G_N.data()), sizeof(m_G_N));
    out.close();
  }

  void deserialize(const std::string &filename) {
    std::ifstream in(filename + ".bin", std::ios::binary);
    if (!in) {
      throw std::runtime_error("Failed to open file for reading");
    }

    in.read(reinterpret_cast<char *>(m_G_N.data()), sizeof(m_G_N));
    if (!in) {
      throw std::runtime_error("Failed to read array data");
    }
    in.close();
  }
};

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp,
          std::size_t u_precision>
void compute_source_elec(
    GyroDistrFct<N_pt_vpll, N_pt_vperp> &out,
    Precomputable_source<N_pt_vpll, N_pt_vperp, u_precision> const
        &precomputed_values,
    GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f_e,
    std::array<double, N_pt_vpll> const &v_pll_arr,
    std::array<double, N_pt_vperp> const &v_perp_arr, double neutral_density,
    Normalisation_infos normalisation) {

  // at every point in (vpll, vperp)
  for (unsigned int i_vpll = 0; i_vpll < N_pt_vpll; i_vpll++) {
    for (unsigned int i_vperp = 0; i_vperp < N_pt_vperp; i_vperp++) {

      double v_pll = v_pll_arr[i_vpll];
      double v_perp = v_perp_arr[i_vperp];
      double norm_v = std::sqrt(v_pll * v_pll + v_perp * v_perp);
      // compute the integral in norm_u
      std::array<double, u_precision> integrand_norm_u{};
      double E_min =
          0.5 * (v_pll * v_pll + v_perp * v_perp); // take some margin
      double E_max = 2 * (0.5 * (v_pll * v_pll + v_perp * v_perp) +
                          E_I / normalisation.T_0); // no margin : problematic?
      double u_max = std::min(
          std::sqrt(2 * E_max),
          std::sqrt(v_pll_arr[N_pt_vpll - 1] * v_pll_arr[N_pt_vpll - 1] +
                    v_perp_arr[N_pt_vperp - 1] * v_perp_arr[N_pt_vperp - 1]));
      double u_min = std::min(std::sqrt(2 * E_min), u_max);
      std::array<double, u_precision> norm_u_arr =
          linspace<u_precision>(u_min, u_max);
      for (unsigned int i_norm_u = 0; i_norm_u < u_precision; i_norm_u++) {
        double norm_u = norm_u_arr[i_norm_u];
        double norm_u_3 = norm_u * norm_u * norm_u;

        // skip the problems of norm_u=0
        if (norm_u <= 0) {
          integrand_norm_u[i_norm_u] = 0.;
          continue;
        }
        double f_e_value =
            interp2D_uniform(f_e, v_pll_arr, v_perp_arr,
                             v_pll * norm_u / norm_v, v_perp * norm_u / norm_v);
        double G_N = precomputed_values.m_G_N[i_vpll][i_vperp][i_norm_u];
        integrand_norm_u[i_norm_u] = norm_u_3 * f_e_value * G_N;
      }
      out[i_vpll][i_vperp] =
          2 * neutral_density * integrate(integrand_norm_u, norm_u_arr);
    }
  }
}
