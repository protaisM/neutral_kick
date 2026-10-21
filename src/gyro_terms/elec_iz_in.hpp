#pragma once

#include <fstream>
#include <memory>

#include "cross_sections.hpp"
#include "distr_fct.hpp"
#include "gyroaverage.hpp"
#include "normalisation.hpp"
#include "numpy_like.hpp"

template <std::size_t theta_precision = 8>
inline double compute_G_I(double delta_v_pll, double v_perp, double w_perp,
                          Normalisation_infos const normalisation) {
  // all the velocitites are assumed to be normalised to the electron thermal
  // velocity

  double normalisation_factor = normalisation.n_0 *
                                normalisation.elec_thermal_velocity_T0() /
                                normalisation.ion_cyclotron_freq();

  std::array<double, theta_precision> integrand{};
  double E_min_I =
      0.5 * (delta_v_pll * delta_v_pll + (v_perp - w_perp) * (v_perp - w_perp));

  for (unsigned int i_theta = 0; i_theta < theta_precision; i_theta++) {
    double E_theta =
        E_min_I + 2 * v_perp * w_perp * sin2_theta<theta_precision>[i_theta];
    // inization cross section
    double sigma = sigma_I_beb(normalisation.T_0 * E_theta);
    double velocity_theta = std::sqrt(2 * E_theta);
    integrand[i_theta] = sigma * velocity_theta;
  }
  return 2 * normalisation_factor *
         trapz_integrate(integrand, theta_arr<theta_precision>);
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp,
          std::size_t vperp_precision>
struct Elec_IZ_in {
  GyroDistrFct<N_pt_vpll, vperp_precision> m_G_N;
  std::array<double, vperp_precision> m_vperp_arr_precomputation;

  void precompute_neutrals(Neutrals_Infos const neutrals,
                           std::array<double, N_pt_vpll> const &v_pll_arr,
                           double const v_perp_max,
                           Normalisation_infos const normalisation) {
    m_vperp_arr_precomputation = linspace<vperp_precision>(0., v_perp_max);

    double ratio_vTe_vTN = normalisation.sqrt_mi_me *
                           std::sqrt(normalisation.T_0 / neutrals.temperature);
    double ratio_vTN_vTe = 1. / ratio_vTe_vTN;

    for (std::size_t i_vpll = 0; i_vpll < N_pt_vpll; i_vpll++) {
      double v_pll = v_pll_arr[i_vpll];

      for (std::size_t i_vperp = 0; i_vperp < vperp_precision; i_vperp++) {
        double v_perp = m_vperp_arr_precomputation[i_vperp];

        // computations of G_N
        // double integration in w_pll and w_perp
        std::array<double, N_pt_vpll> integrand_wpll{};
        for (std::size_t i_wpll = 0; i_wpll < N_pt_vpll; i_wpll++) {
          double w_pll = v_pll_arr[i_wpll]; // normalised to vTN
          double delta_vpll =
              v_pll - ratio_vTN_vTe * w_pll; // normalised to vTe

          std::array<double, vperp_precision> integrand_wperp{};
          for (std::size_t i_wperp = 0; i_wperp < vperp_precision; i_wperp++) {
            double w_perp =
                m_vperp_arr_precomputation[i_wperp]; // normalised to vTN

            double G_I = compute_G_I<8>(delta_vpll, v_perp,
                                        ratio_vTN_vTe * w_perp, normalisation);

            double f_N_w =
                normalised_drifting_maxwellian_gyro(w_pll, w_perp,
                                                    1., // = T_N / T_N
                                                    neutrals.v_fluid_pll);

            integrand_wperp[i_wperp] = w_perp * f_N_w * G_I;
          }
          // integrate once
          integrand_wpll[i_wpll] =
              trapz_integrate(integrand_wperp, m_vperp_arr_precomputation);
        }

        // integrate twice
        double average_fN = trapz_integrate(integrand_wpll, v_pll_arr);
        m_G_N[i_vpll][i_vperp] = average_fN;
      }
    }
  }

  void compute_term(GyroDistrFct<N_pt_vpll, N_pt_vperp> &out,
                    GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f_e,
                    std::array<double, N_pt_vpll> const &v_pll_arr,
                    std::array<double, N_pt_vperp> const &v_perp_arr) {

    for (unsigned int i_vpll = 0; i_vpll < N_pt_vpll; i_vpll++) {
      for (unsigned int i_vperp = 0; i_vperp < N_pt_vperp; i_vperp++) {
        double f_e_v = f_e[i_vpll][i_vperp];
        double v_perp = v_perp_arr[i_vperp];
        double v_pll = v_pll_arr[i_vpll];

        double G_N = interp2D_uniform(
            m_G_N, v_pll_arr, m_vperp_arr_precomputation, v_pll, v_perp);
        out[i_vpll][i_vperp] = 2 * f_e_v * G_N;
      }
    }
  }

  void serialize(std::string filename) const {
    std::ofstream out(filename, std::ios::binary);
    out.write(reinterpret_cast<const char *>(m_G_N.data()), sizeof(m_G_N));
    out.write(reinterpret_cast<const char *>(m_vperp_arr_precomputation.data()),
              sizeof(m_vperp_arr_precomputation));
    out.close();
  }

  void deserialize(const std::string &filename) {
    std::ifstream in(filename, std::ios::binary);
    if (!in) {
      throw std::runtime_error("Failed to open file for reading");
    }

    in.read(reinterpret_cast<char *>(m_G_N.data()), sizeof(m_G_N));
    in.read(reinterpret_cast<char *>(m_vperp_arr_precomputation.data()),
            sizeof(m_vperp_arr_precomputation));
    if (!in) {
      throw std::runtime_error("Failed to read array data");
    }
    in.close();
  }
};
