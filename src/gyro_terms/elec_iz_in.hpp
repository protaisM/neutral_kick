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
  /* Compute the gyroaveraged $v \times \sigma_I(v)$ quantity,
   * required for the computation of the incident electron term.
   * G_I depends on the difference of velocity between the neutral
   * and the electron (delta_v_pll), on the perpendicular velocity
   * of the electron (v_perp) and of the neutral (w_perp)
   * All the input velocitites are assumed to be normalised to the
   * electron thermal velocity, and the output is normalised too,
   * wrt (normalisation)
   * The computation requires an integration in the angle theta,
   * whose precision is given by the template parameter (theta_precision)
   */

  assert(delta_v_pll >= 0);
  assert(v_perp >= 0);
  assert(w_perp >= 0);

  double normalisation_factor = normalisation.n_0 *
                                normalisation.elec_thermal_velocity_T0() /
                                normalisation.ion_cyclotron_freq();

  std::array<double, theta_precision> integrand{};
  const double E_min_I =
      0.5 * (delta_v_pll * delta_v_pll + (v_perp - w_perp) * (v_perp - w_perp));

  for (unsigned int i_theta = 0; i_theta < theta_precision; i_theta++) {
    const double E_theta =
        E_min_I + 2 * v_perp * w_perp * sin2_theta<theta_precision>[i_theta];

    // using BEB analytical approximation for the ionization cross section
    const double sigma_I = sigma_I_beb(normalisation.T_0 * E_theta);
    const double velocity_theta = std::sqrt(2 * E_theta);
    integrand[i_theta] = sigma_I * velocity_theta;
  }
  return 2 * normalisation_factor *
         trapz_integrate(integrand, theta_arr<theta_precision>);
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp, std::size_t N_pt_table,
          std::size_t N_pt_wperp = N_pt_table>
struct Elec_IZ_in {
  /*
   * This class is used to compute the incident electron term for ionization
   * The output will be a term for the electron species in (v_pll, v_perp).
   * Before computing it, it precomputes the kernel, depending on the
   * neutral distribution function. As the v_perp grid will depend on space,
   * the precomputation is done on a bigger grid, called the table.
   *
   * N_pt_vpll: number of point in the parallel direction for the plasma
   * N_pt_vperp: number of point in the perpendicular direction for the plasma
   * N_pt_table: number of point in the perpendicular direction for the
   * precomputation
   * N_pt_wperp: number of point in the perpendicular direction for the neutral
   * species
   */

  // the precomputed kernel
  GyroDistrFct<N_pt_vpll, N_pt_table> m_G_N;

  // the vperp table on which the precomputation of the kernel is done
  std::array<double, N_pt_table> m_vperp_table;

  void precompute_neutrals(Neutrals_Infos const neutrals,
                           std::array<double, N_pt_vpll> const &v_pll_arr,
                           double const v_perp_table_max,
                           Normalisation_infos const normalisation) {
    /* Precompute the kernel m_G_N on a grid in v_pll, v_perp
     * The size of the grid is (N_pt_vpll, N_pt_table)
     * The perpendicular dimension is [0, v_perp_table_max]
     *
     * @in neutrals All the information concerning the neutrals
     * @in v_pll_arr The grid in v_pll
     * @in v_perp_table_max The upper bound for the perp direction
     * @in normalisation All normalisation quantities
     */

    m_vperp_table = linspace<N_pt_table>(0., v_perp_table_max);
    const std::array<double, N_pt_wperp> wperp_arr =
        linspace<N_pt_wperp>(0., v_perp_table_max);

    const double vTe_over_vTN =
        normalisation.sqrt_mi_me *
        std::sqrt(normalisation.T_0 / neutrals.temperature);
    const double vTN_over_vTe = 1. / vTe_over_vTN;

    // neutral distribution function, normalised to the
    // neutral thermal velocity (temperature = 1)
    GyroDistrFct<N_pt_vpll, N_pt_wperp> f_N_w =
        maxwellian_pll_perp_normalised(v_pll_arr, wperp_arr,
                                       1., // = T_N / T_N
                                       neutrals.v_fluid_pll);

    // computation of G_N at each (v_pll,v_perp) point

    #pragma omp parallel for simd collapse(2)
    for (std::size_t i_vpll = 0; i_vpll < N_pt_vpll; i_vpll++) {
      for (std::size_t i_vperp = 0; i_vperp < N_pt_table; i_vperp++) {
        const double v_pll = v_pll_arr[i_vpll];
        const double v_perp = m_vperp_table[i_vperp];

        // double integration in w_pll and w_perp
        // Careful, the same array is used for w_pll and v_pll,
        // namely v_pll_arr, but the normalisation is different
        std::array<double, N_pt_vpll> integrand_wpll{};
        for (std::size_t i_wpll = 0; i_wpll < N_pt_vpll; i_wpll++) {
          const double w_pll = v_pll_arr[i_wpll]; // normalised to vTN
          const double delta_vpll =
              std::abs(v_pll - vTN_over_vTe * w_pll); // normalised to vTe

          std::array<double, N_pt_wperp> integrand_wperp{};
          for (std::size_t i_wperp = 0; i_wperp < N_pt_wperp; i_wperp++) {
            const double w_perp = wperp_arr[i_wperp]; // normalised to vTN

            const double G_I = compute_G_I<8>(
                delta_vpll,            // already has the right normalisation
                v_perp,                // same
                vTN_over_vTe * w_perp, // neutral one -> electron one
                normalisation);
            integrand_wperp[i_wperp] = w_perp * f_N_w[i_wpll][i_wperp] * G_I;
          }
          // integrate once in pll
          integrand_wpll[i_wpll] = trapz_integrate(integrand_wperp, wperp_arr);
        }

        // integrate a second time in perp
        m_G_N[i_vpll][i_vperp] = trapz_integrate(integrand_wpll, v_pll_arr);
      }
    }
  }

  void compute_term(GyroDistrFct<N_pt_vpll, N_pt_vperp> &out,
                    GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f_e,
                    std::array<double, N_pt_vpll> const &v_pll_arr,
                    std::array<double, N_pt_vperp> const &v_perp_arr) {
    /* Actually compute the incident electron term, given the precomputed
     * kernel
     *
     * @inout out: the resulting term
     * @in f_e: electron distribution function
     * @in v_pll_arr: the parallel dimension on which to compute the term
     * @in v_perp_arr: the perpendicular dimension on which to compute the term
     */

    // compute for all location (v_pll, v_perp)
    for (unsigned int i_vpll = 0; i_vpll < N_pt_vpll; i_vpll++) {
      for (unsigned int i_vperp = 0; i_vperp < N_pt_vperp; i_vperp++) {
        const double f_e_v = f_e[i_vpll][i_vperp];
        const double v_perp = v_perp_arr[i_vperp];
        const double v_pll = v_pll_arr[i_vpll];

        // the kernel has been computed on a larger grid, so we need
        // to interpolate on (v_pll, v_perp)
        const double G_N =
            interp_2d(m_G_N, v_pll_arr, m_vperp_table, v_pll, v_perp);
        out[i_vpll][i_vperp] = 2 * f_e_v * G_N;
      }
    }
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
