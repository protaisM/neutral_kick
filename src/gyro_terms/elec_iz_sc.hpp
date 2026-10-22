#pragma once

#include <array>
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>

#include "cross_sections.hpp"
#include "distr_fct.hpp"
#include "gyroaverage.hpp"
#include "normalisation.hpp"
#include "numpy_like.hpp"

template <std::size_t u_precision>
inline std::array<double, u_precision>
create_u_arr_sc(double v_pll, double v_perp, double norm_v_max,
                Normalisation_infos const &normalisation,
                Neutrals_Infos neutrals) {
  /*
   * This function takes a point in velocity (v_pll, v_perp)
   * and output the grid in u that needs to be considered for electrons
   * scattering. For this, it needs to have the maximal velocity norm that could
   * be considered, along with all the normalisation and neutral informations.
   */

  const double normalised_E_I = E_I / normalisation.T_0;
  const double E_v = 0.5 * (v_pll * v_pll + v_perp * v_perp);
  const double inv_mass_ratio =
      1. / (normalisation.sqrt_mi_me * normalisation.sqrt_mi_me);
  const double neutral_margin = std::max(
      0., norm_v_max * std::sqrt(E_v * inv_mass_ratio * neutrals.temperature /
                                 normalisation.T_0) -
              inv_mass_ratio * neutrals.temperature / normalisation.T_0);
  double E_min = E_v + normalised_E_I;
  double E_max = 2 * E_v + normalised_E_I;

  // Apply the margin for the effect of neutrals
  E_min = std::max(0., E_min - neutral_margin);
  E_max = E_max + neutral_margin;

  const double u_max = std::min(std::sqrt(2 * E_max), norm_v_max);
  const double u_min = std::min(std::sqrt(2 * E_min), u_max);
  return linspace<u_precision>(u_min, u_max);
}

template <std::size_t theta_precision = 8>
inline double compute_G_sc(double delta_v_pll, double v_perp, double w_perp,
                           double norm_u,
                           Normalisation_infos const &normalisation) {
  assert(delta_v_pll >= 0);
  assert(v_perp >= 0);
  assert(w_perp >= 0);

  const double normalisation_factor = normalisation.n_0 *
                                      normalisation.elec_thermal_velocity_T0() /
                                      normalisation.ion_cyclotron_freq();

  const double E_u = 0.5 * norm_u * norm_u;
  const double E_min_I =
      0.5 * (delta_v_pll * delta_v_pll + (v_perp - w_perp) * (v_perp - w_perp));

  std::array<double, theta_precision> integrand{};
  for (std::size_t i_theta = 0; i_theta < theta_precision; i_theta++) {
    const double E_theta =
        (E_min_I + 2 * v_perp * w_perp * sin2_theta<theta_precision>[i_theta]);
    if (E_theta == 0) {
      integrand[i_theta] = 0;
      continue;
    }
    const double velocity_theta = std::sqrt(2 * E_theta);

    // ionization differential cross section (d sigma / d E)
    const double dsigma =
        normalisation.T_0 *
        dsde_beb(normalisation.T_0 * E_u, normalisation.T_0 * E_theta);
    integrand[i_theta] = dsigma / velocity_theta;
  }
  return 2 * normalisation_factor *
         trapz_integrate(integrand, theta_arr<theta_precision>);
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp,
          std::size_t norm_u_precision, std::size_t vperp_precision>
struct Elec_IZ_sc {
  std::array<std::array<std::array<double, norm_u_precision>, vperp_precision>,
             N_pt_vpll>
      m_G_N;
  std::array<double, vperp_precision> m_vperp_arr_precomputation;

  void precompute_neutrals(Neutrals_Infos const &neutrals,
                           std::array<double, N_pt_vpll> const &v_pll_arr,
                           double const v_perp_max,
                           Normalisation_infos const &normalisation) {
    m_vperp_arr_precomputation = linspace<vperp_precision>(0., v_perp_max);

    const double ratio_vTN_vTe =
        1. / (normalisation.sqrt_mi_me *
              std::sqrt(normalisation.T_0 / neutrals.temperature));
    // We know an upper bound on the norm of any velocity point
    const double norm_v_max =
        std::sqrt(v_pll_arr[N_pt_vpll - 1] * v_pll_arr[N_pt_vpll - 1] +
                  v_perp_max * v_perp_max);

    // we take the same grid in w as in v
    GyroDistrFct<N_pt_vpll, vperp_precision> f_N_w =
        fill_drifting_maxwellian(v_pll_arr, m_vperp_arr_precomputation,
                                 1., // = T_N / T_N
                                 neutrals.v_fluid_pll);

    for (unsigned int i_vpll = 0; i_vpll < N_pt_vpll; i_vpll++) {
      for (unsigned int i_vperp = 0; i_vperp < vperp_precision; i_vperp++) {
        const double v_pll = v_pll_arr[i_vpll];
        const double v_perp = m_vperp_arr_precomputation[i_vperp];

        // the grid in u depends on v to not integrate a bunch of zeros
        const std::array<double, norm_u_precision> norm_u_arr =
            create_u_arr_sc<norm_u_precision>(v_pll, v_perp, norm_v_max,
                                              normalisation, neutrals);

        for (unsigned int i_norm_u = 0; i_norm_u < norm_u_precision;
             i_norm_u++) {
          const double norm_u = norm_u_arr[i_norm_u];

          // computations of G_N
          // double integration in w_pll and w_perp
          std::array<double, N_pt_vpll> integrand_deltavpll{};
          for (unsigned int i_wpll = 0; i_wpll < N_pt_vpll; i_wpll++) {
            const double w_pll = v_pll_arr[i_wpll]; // normalised to vTN
            const double delta_vpll =
                std::abs(v_pll - ratio_vTN_vTe * w_pll); // normalised to vTe

            std::array<double, vperp_precision> integrand_wperp{};
            for (unsigned int i_wperp = 0; i_wperp < vperp_precision;
                 i_wperp++) {
              const double w_perp =
                  m_vperp_arr_precomputation[i_wperp]; // normalised to vTN
              const double G_sc =
                  compute_G_sc<8>(delta_vpll, v_perp, ratio_vTN_vTe * w_perp,
                                  norm_u, normalisation);
              integrand_wperp[i_wperp] = w_perp * f_N_w[i_wpll][i_wperp] * G_sc;
            }
            // integrate once
            integrand_deltavpll[i_wpll] =
                trapz_integrate(integrand_wperp, m_vperp_arr_precomputation);
          }

          const double average_fN =
              trapz_integrate(integrand_deltavpll, v_pll_arr);
          m_G_N[i_vpll][i_vperp][i_norm_u] = average_fN;
        }
      }
    }
  }

  void compute_term(GyroDistrFct<N_pt_vpll, N_pt_vperp> &out,
                    GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f_e,
                    std::array<double, N_pt_vpll> const &v_pll_arr,
                    std::array<double, N_pt_vperp> const &v_perp_arr,
                    Normalisation_infos const &normalisation,
                    Neutrals_Infos const &neutrals) const {

    const double norm_v_max =
        std::sqrt(v_pll_arr[N_pt_vpll - 1] * v_pll_arr[N_pt_vpll - 1] +
                  m_vperp_arr_precomputation[vperp_precision - 1] *
                      m_vperp_arr_precomputation[vperp_precision - 1]);

    // at every point in (vpll, vperp)
    for (unsigned int i_vpll = 0; i_vpll < N_pt_vpll; i_vpll++) {
      for (unsigned int i_vperp = 0; i_vperp < N_pt_vperp; i_vperp++) {
        const double v_pll = v_pll_arr[i_vpll];
        const double v_perp = v_perp_arr[i_vperp];
        const double norm_v = std::sqrt(v_pll * v_pll + v_perp * v_perp);

        const std::array<double, norm_u_precision> norm_u_arr =
            create_u_arr_sc<norm_u_precision>(v_pll, v_perp, norm_v_max,
                                              normalisation, neutrals);

        // compute the integral in norm_u
        std::array<double, norm_u_precision> integrand_norm_u{};
        for (unsigned int i_norm_u = 0; i_norm_u < norm_u_precision;
             i_norm_u++) {
          double f_e_value{};
          double norm_u = norm_u_arr[i_norm_u];
          double norm_u_3 = norm_u * norm_u * norm_u;
          if (norm_v == 0.) {
            f_e_value =
                interp2D_uniform(f_e, v_pll_arr, v_perp_arr, norm_u, norm_u);
          } else {
            f_e_value = interp2D_uniform(f_e, v_pll_arr, v_perp_arr,
                                         v_pll * norm_u / norm_v,
                                         v_perp * norm_u / norm_v);
          }

          double G_N = get_GN_value(i_vpll, v_perp, i_norm_u);
          integrand_norm_u[i_norm_u] = norm_u_3 * f_e_value * G_N;
        }
        out[i_vpll][i_vperp] =
            2 * trapz_integrate(integrand_norm_u, norm_u_arr);
      }
    }
  }

  inline double get_GN_value(std::size_t i_vpll, double v_perp,
                             std::size_t i_norm_u) const {
    if (v_perp > m_vperp_arr_precomputation[vperp_precision - 1] ||
        v_perp < 0) {
      return 0;
    }
    // assume uniform
    const double delta =
        m_vperp_arr_precomputation[1] - m_vperp_arr_precomputation[0];
    const double coord = (v_perp - m_vperp_arr_precomputation[0]) / delta;
    const int i = static_cast<int>(coord);
    const double x = coord - i;

    return (1. - x) * m_G_N[i_vpll][i][i_norm_u] +
           x * m_G_N[i_vpll][i + 1][i_norm_u];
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
