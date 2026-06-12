#pragma once

#include <fstream>
#include <memory>

#include "distr_fct.hpp"
#include "gyroaverage.hpp"
#include "normalisation.hpp"
#include "numpy_like.hpp"

template <std::size_t theta_precision = 8>
inline double compute_G_sink(double delta_v_pll, double v_perp, double w_perp,
                             Normalisation_infos const normalisation) {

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

  for (unsigned int i_theta = 0; i_theta < theta_precision; i_theta++) {
    double E_theta = E_min_I + 2 * v_perp * w_perp * sin2_theta[i_theta];
    // inization cross section
    double sigma = sigma_I_beb(normalisation.T_0 * E_theta);
    double velocity_theta = std::sqrt(2 * E_theta);
    integrand[i_theta] = sigma * velocity_theta;
  }
  return 4 * normalisation_factor * integrate(integrand, theta_arr);
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
struct Precomputable_sink {
  GyroDistrFct<N_pt_vpll, N_pt_vperp> m_G_N;

  void operator()(Neutrals_Infos const neutrals,
                  std::array<double, N_pt_vpll> const &v_pll_arr,
                  std::array<double, N_pt_vperp> const &v_perp_arr,
                  Normalisation_infos const normalisation) {

    double ratio_vTe_vTN = normalisation.sqrt_mi_me *
                           std::sqrt(normalisation.T_0 / neutrals.temperature);
    double ratio_vTN_vTe = 1. / ratio_vTe_vTN;

    for (std::size_t i_vpll = 0; i_vpll < N_pt_vpll; i_vpll++) {
      double v_pll = v_pll_arr[i_vpll];

      for (std::size_t i_vperp = 0; i_vperp < N_pt_vperp; i_vperp++) {
        double v_perp = v_perp_arr[i_vperp];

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

            double G_sink = compute_G_sink<16>(
                delta_vpll, v_perp, ratio_vTN_vTe * w_perp, normalisation);

            double f_N_w =
                normalised_drifting_maxwellian_gyro(w_pll, w_perp,
                                                    1., // = T_N / T_N
                                                    neutrals.v_fluid_pll);

            integrand_wperp[i_wperp] = w_perp * f_N_w * G_sink;
          }
          // integrate once
          integrand_deltavpll[i_deltavpll] =
              integrate(integrand_wperp, v_perp_arr);
        }

        // integrate twice
        double average_fN = integrate(integrand_deltavpll, v_pll_arr);
        m_G_N[i_vpll][i_vperp] = average_fN;
      }
    }
  }

  void serialize(std::string filename) const {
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

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
void compute_sink_elec(
    GyroDistrFct<N_pt_vpll, N_pt_vperp> &out,
    Precomputable_sink<N_pt_vpll, N_pt_vperp> const &precomputed_sink,
    GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f_e,
    double const neutral_density) {

  for (unsigned int i_vpll = 0; i_vpll < N_pt_vpll; i_vpll++) {
    for (unsigned int i_vperp = 0; i_vperp < N_pt_vperp; i_vperp++) {
      double f_e_v = f_e[i_vpll][i_vperp];
      double G_N = precomputed_sink.m_G_N[i_vpll][i_vperp];
      out[i_vpll][i_vperp] = neutral_density * f_e_v * G_N;
    }
  }
}
