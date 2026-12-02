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
   * scattering. For this, it needs to have the maximal velocity norm
   * (norm_v_max) that could be considered, along with all the normalisation
   * information (normalisation) and neutral information (neutrals).
   * The grid is computed by taking some margin to not miss important
   * points. This margin depends both on the neutral temperature and
   * on the normalisation. The grid is then uniform
   */

  const double normalised_E_I = E_I / normalisation.T_0;
  const double E_v = 0.5 * (v_pll * v_pll + v_perp * v_perp);
  const double me_over_mi =
      1. / (normalisation.sqrt_mi_me * normalisation.sqrt_mi_me);
  const double neutral_margin = std::max(
      0., norm_v_max * std::sqrt(E_v * me_over_mi * neutrals.temperature /
                                 normalisation.T_0) -
              me_over_mi * neutrals.temperature / normalisation.T_0);
  double E_min = E_v + normalised_E_I;
  double E_max = 2 * E_v + normalised_E_I;

  // Apply the margin for the effect of neutrals
  E_min = std::max(0., E_min - neutral_margin);
  E_max = E_max + 2 * neutral_margin;

  const double u_max = std::min(std::sqrt(2 * E_max), norm_v_max);
  const double u_min = std::min(std::sqrt(2 * E_min), u_max);
  return linspace<u_precision>(u_min, u_max);
}

template <std::size_t theta_precision = 8>
inline double compute_G_sc(double delta_v_pll, double v_perp, double w_perp,
                           double norm_u,
                           Normalisation_infos const &normalisation) {
  /* Compute the gyroaveraged $v \times d\sigma/dE(v)$ quantity,
   * required for the computation of the scattered electron term.
   * G_sc depends on the difference of velocity between the neutral
   * and the electron (delta_v_pll), on the perpendicular velocity
   * of the electron (v_perp) and of the neutral (w_perp)
   * Another input parameter (norm_u) is the relative incident velocity
   * of the collision
   * All the input velocitites are assumed to be normalised to the
   * electron thermal velocity, and the output is normalised too,
   * wrt (normalisation)
   * The computation requires an integration in the angle theta,
   * whose precision is given by the template parameter (theta_precision)
   */

  assert(delta_v_pll >= 0);
  assert(v_perp >= 0);
  assert(w_perp >= 0);
  assert(norm_u >= 0);

  const double normalisation_factor = normalisation.n_0 *
                                      normalisation.elec_thermal_velocity_T0() /
                                      normalisation.ion_cyclotron_freq();

  const double E_u = 0.5 * norm_u * norm_u; // incident energy
  const double E_min_I =
      0.5 * (delta_v_pll * delta_v_pll + (v_perp - w_perp) * (v_perp - w_perp));

  std::array<double, theta_precision> integrand{};
  for (std::size_t i_theta = 0; i_theta < theta_precision; i_theta++) {
    // scattered energy
    const double E_theta =
        (E_min_I + 2 * v_perp * w_perp * sin2_theta<theta_precision>[i_theta]);
    if (E_theta == 0) {
      integrand[i_theta] = 0;
      continue;
    }
    const double velocity_theta = std::sqrt(2 * E_theta);

    // ionization differential cross section $d\sigma / dE$
    // using BEB approximation
    const double dsigma_dE =
        normalisation.T_0 *
        dsde_beb(normalisation.T_0 * E_u, normalisation.T_0 * E_theta);
    integrand[i_theta] = dsigma_dE / velocity_theta;
  }
  return 2 * normalisation_factor *
         trapz_integrate(integrand, theta_arr<theta_precision>);
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp,
          std::size_t norm_u_precision, std::size_t N_pt_table,
          std::size_t N_pt_wperp = N_pt_table,
          std::size_t N_pt_wpll = N_pt_vpll>
struct Elec_IZ_sc {
  /*
   * This class is used to compute the scattered electron term for
   * ionization
   * The output will be a term for the electron species in
   * (v_pll, v_perp). Before computing it, it precomputes the kernel,
   * depending on the neutral distribution function. As the v_perp grid will
   * depend on space, the precomputation is done on a bigger grid, called
   * the table.
   * The computation is done by integrating in a variable called norm_u,
   * whith norm_u_precision being the number of integration point
   *
   * N_pt_vpll: number of point in the parallel direction for the plasma
   * N_pt_vperp: number of point in the perpendicular direction for the plasma
   * norm_u_precision: number of point for the integration
   * N_pt_table: number of point in the perpendicular direction for the
   * precomputation
   * N_pt_wperp: number of point in the perpendicular direction
   * for the neutral species
   */

  // the precomputed kernel
  std::array<std::array<std::array<double, norm_u_precision>, N_pt_table>,
             N_pt_vpll>
      m_G_N;

  // the vperp table on which the precomputation of the kernel is done
  std::array<double, N_pt_table> m_vperp_table;

  void precompute_neutrals(Neutrals_Infos const &neutrals,
                           std::array<double, N_pt_vpll> const &v_pll_arr,
                           double const v_perp_max,
                           Normalisation_infos const &normalisation) {
    /* Precompute the kernel m_G_N on a grid in v_pll, v_perp
     * The size of the grid is (N_pt_vpll, N_pt_table)
     * The perpendicular dimension is [0, v_perp_table_max]
     * For each point, the grid in norm_u for the precomputation is
     * different, to avoid only having zero values
     *
     * @in neutrals All the information concerning the neutrals
     * @in v_pll_arr The grid in v_pll
     * @in v_perp_table_max The upper bound for the perp direction
     * @in normalisation All normalisation quantities
     */

    m_vperp_table = linspace<N_pt_table>(0., v_perp_max);
    const std::array<double, N_pt_wperp> wperp_arr =
        linspace<N_pt_wperp>(0., v_perp_max);

    // We know an upper bound on the norm of any velocity point
    const double norm_v_max =
        std::sqrt(v_pll_arr[N_pt_vpll - 1] * v_pll_arr[N_pt_vpll - 1] +
                  v_perp_max * v_perp_max);

<<<<<<< Updated upstream
=======
#pragma omp parallel for simd collapse(2)
>>>>>>> Stashed changes
    for (unsigned int i_vpll = 0; i_vpll < N_pt_vpll; i_vpll++) {
      for (unsigned int i_vperp = 0; i_vperp < N_pt_table; i_vperp++) {
        const double v_pll = v_pll_arr[i_vpll];
        const double v_perp = m_vperp_table[i_vperp];

        // the grid in u depends on v to not integrate a bunch of zeros
        const std::array<double, norm_u_precision> norm_u_arr =
            create_u_arr_sc<norm_u_precision>(v_pll, v_perp, norm_v_max,
                                              normalisation, neutrals);

        for (unsigned int i_norm_u = 0; i_norm_u < norm_u_precision;
             i_norm_u++) {
          const double norm_u = norm_u_arr[i_norm_u];
          // we use the same grid in pll for the neutrals and the electrons,
          // even though the normalisation used is different
          m_G_N[i_vpll][i_vperp][i_norm_u] =
              _compute_G_N_at_location(v_pll, v_perp, norm_u, normalisation,
                                       neutrals, v_pll_arr, wperp_arr);
        }
      }
    }
  }

  double
  _compute_G_N_at_location(double v_pll, double v_perp, double norm_u,
                           Normalisation_infos const &normalisation,
                           Neutrals_Infos const &neutrals,
                           std::array<double, N_pt_wpll> const &w_pll_arr,
                           std::array<double, N_pt_wperp> const &w_perp_arr) {
    /* Precompute the kernel m_G_N at a given point (v_pll, v_perp, norm_u)
     * by integrating next to the neutral distribution function
     * of the grid given by (w_pll_arr, w_perp_arr)
     *
     * @in v_pll The parallel velocity of the scattered electron
     * @in v_perp The perpendicular velocity of the scattered electron
     * @in norm u The relative speed of the incident electron
     * @in normalisation All normalisation quantities
     * @in neutrals All the information concerning the neutrals
     * @in w_pll_arr The grid in pll direction for the neutrals
     * @in w_perp_arr The grid in perp direction for the neutrals
     */

    const double vTN_over_vTe =
        1. / (normalisation.sqrt_mi_me *
              std::sqrt(normalisation.T_0 / neutrals.temperature));

    // neutral distribution function, normalised to the
    // neutral thermal velocity (temperature = 1)
    GyroDistrFct<N_pt_vpll, N_pt_wperp> f_N_w =
        maxwellian_pll_perp_normalised(w_pll_arr, w_perp_arr,
                                       1., // = T_N / T_N
                                       neutrals.v_fluid_pll);

    // double integration in w_pll and w_perp
    std::array<double, N_pt_wpll> integrand_wpll{};
    for (unsigned int i_wpll = 0; i_wpll < N_pt_wpll; i_wpll++) {
      const double w_pll = w_pll_arr[i_wpll]; // normalised to vTN
      const double delta_vpll =
          std::abs(v_pll - vTN_over_vTe * w_pll); // normalised to vTe

      std::array<double, N_pt_wperp> integrand_wperp{};
      for (unsigned int i_wperp = 0; i_wperp < N_pt_wperp; i_wperp++) {
        const double w_perp = w_perp_arr[i_wperp]; // normalised to vTN

        // use 8 points in theta for the precision
        const double G_sc = compute_G_sc<8>(
            delta_vpll,            // already has the right normalisation
            v_perp,                // same
            vTN_over_vTe * w_perp, // neutral one -> electron one
            norm_u,                // already has the right normalisation
            normalisation);
        integrand_wperp[i_wperp] = w_perp * f_N_w[i_wpll][i_wperp] * G_sc;
      }
      // integrate once in pll
      integrand_wpll[i_wpll] = trapz_integrate(integrand_wperp, w_perp_arr);
    }

    // integrate a second time in perp
    return trapz_integrate(integrand_wpll, w_pll_arr);
  }

  void compute_term(GyroDistrFct<N_pt_vpll, N_pt_vperp> &out,
                    GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f_e,
                    std::array<double, N_pt_vpll> const &v_pll_arr,
                    std::array<double, N_pt_vperp> const &v_perp_arr,
                    Normalisation_infos const &normalisation,
                    Neutrals_Infos const &neutrals) const {
    /* Actually compute the scattered electron term, given the precomputed
     * kernel. At each point we need to recompute the grid in norm_u to
     * integrate
     *
     * @inout out: the resulting term
     * @in f_e: electron distribution function
     * @in v_pll_arr: the parallel dimension on which to compute the term
     * @in v_perp_arr: the perpendicular dimension on which to compute the term
     * @in normalisation: the normalisation infos
     * @in neutrals: the neutral infos
     */

    const double norm_v_max = std::sqrt(
        v_pll_arr[N_pt_vpll - 1] * v_pll_arr[N_pt_vpll - 1] +
        m_vperp_table[N_pt_table - 1] * m_vperp_table[N_pt_table - 1]);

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
            // special case, if norm_v == 0, take the limit to avoid 0 division
            f_e_value = interp_2d(f_e, v_pll_arr, v_perp_arr, norm_u, norm_u);
          } else {
            f_e_value =
                interp_2d(f_e, v_pll_arr, v_perp_arr, v_pll * norm_u / norm_v,
                          v_perp * norm_u / norm_v);
          }

          double G_N = _get_GN_value(i_vpll, v_perp, i_norm_u);
          integrand_norm_u[i_norm_u] = norm_u_3 * f_e_value * G_N;
        }
        out[i_vpll][i_vperp] =
            2 * trapz_integrate(integrand_norm_u, norm_u_arr);
      }
    }
  }

  inline double _get_GN_value(std::size_t i_vpll, double v_perp,
                              std::size_t i_norm_u) const {
    /* 1D-interpolation of G_N on v_perp, at index (i_vpll, i_norm_u) */
    if (v_perp < 0.) {
      return 0.;
    }
    if (v_perp >= m_vperp_table[N_pt_table - 1]) {
      return m_G_N[i_vpll][N_pt_table - 1][i_norm_u];
    }

    auto it =
        std::upper_bound(m_vperp_table.begin(), m_vperp_table.end(), v_perp);
    const std::size_t i = std::distance(m_vperp_table.begin(), it) - 1;
    const double t =
        (v_perp - m_vperp_table[i]) / (m_vperp_table[i + 1] - m_vperp_table[i]);
    return (1. - t) * m_G_N[i_vpll][i][i_norm_u] +
           t * m_G_N[i_vpll][i + 1][i_norm_u];
  }

  void serialize(std::string filename) const {
    /* Dump the object to a binary file */

    std::ofstream out(filename, std::ios::binary);
    out.write(reinterpret_cast<const char *>(m_G_N.data()), sizeof(m_G_N));
    out.write(reinterpret_cast<const char *>(m_vperp_table.data()),
              sizeof(m_vperp_table));
    out.close();
  }

  void serialize_kernel(std::string filename) const {
    /* Dump the kernel to a binary file */

    std::ofstream out(filename, std::ios::binary);
    out.write(reinterpret_cast<const char *>(m_G_N.data()), sizeof(m_G_N));
    out.close();
  }

  void deserialize(const std::string &filename) {
    /* Restore the object from a binary file */

    std::ifstream in(filename, std::ios::binary);
    if (!in) {
      throw std::runtime_error("Failed to open file for reading");
    }

    in.read(reinterpret_cast<char *>(m_G_N.data()), sizeof(m_G_N));
    in.read(reinterpret_cast<char *>(m_vperp_table.data()),
            sizeof(m_vperp_table));
    if (!in) {
      throw std::runtime_error("Failed to read array data");
    }
    in.close();
  }
};
