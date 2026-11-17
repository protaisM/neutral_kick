#pragma once

#include "distr_fct.hpp"
#include "dressing.hpp"
#include "elec_iz_ej.hpp"
#include "elec_iz_in.hpp"
#include "elec_iz_rad.hpp"
#include "elec_iz_sc.hpp"
#include "ion_cx.hpp"
#include "ion_iz.hpp"
#include "normalisation.hpp"
#include <filesystem>

template <std::size_t N_r, std::size_t N_theta, std::size_t N_phi,
          std::size_t N_pll, std::size_t N_mu>
using FullGyroDft =
    std::array<std::array<std::array<GyroDistrFct<N_pll, N_mu>, N_theta>, N_r>,
               N_phi>;
template <std::size_t N_r, std::size_t N_theta, std::size_t N_phi>
using Space_array =
    std::array<std::array<std::array<double, N_theta>, N_r>, N_phi>;

template <std::size_t N_pt>
std::array<double, N_pt>
from_mu_to_vperp(std::array<double, N_pt> const &mu_arr, double B) {
  std::array<double, N_pt> vperp_arr{};
  for (std::size_t i = 0; i < N_pt; i++) {
    vperp_arr[i] = std::sqrt(2 * mu_arr[i] * B);
  }
  return vperp_arr;
}

template <std::size_t N_pt_vpll, std::size_t N_pt_mu> class Neutrals {
public:
  static constexpr std::size_t u_precision = N_pt_vpll / 2;
  static constexpr std::size_t vperp_table_precision = N_pt_mu * 2;

private:
  Elec_IZ_in<N_pt_vpll, N_pt_mu, vperp_table_precision> m_iz_in;
  Elec_IZ_sc<N_pt_vpll, N_pt_mu, u_precision, vperp_table_precision> m_iz_sc;
  Elec_IZ_ej<N_pt_vpll, N_pt_mu, u_precision, vperp_table_precision> m_iz_ej;

  std::array<double, N_pt_vpll> m_grid_vpll;
  std::array<double, N_pt_mu> m_grid_mu;
  Normalisation_infos m_norm;
  Neutrals_Infos m_neutrals;
  double m_B_max;

public:
  Neutrals(std::array<double, N_pt_vpll> const &grid_vpll,
           std::array<double, N_pt_mu> const &grid_mu, double B_0, double n_0,
           double T_0, double mass_ratio, double T_N, double u_pll_N,
           double B_max)
      : m_grid_vpll(grid_vpll), m_grid_mu(grid_mu), m_B_max(B_max) {
    m_norm.B_0 = B_0;
    m_norm.n_0 = n_0;
    m_norm.T_0 = T_0;
    m_norm.sqrt_mi_me = std::sqrt(mass_ratio);
    m_neutrals.temperature = T_N;
    m_neutrals.v_fluid_pll = u_pll_N;
  }

  void output_params(std::ofstream &file) {
    file << "# Normalization\n";
    file << "T_0: " << m_norm.T_0 << "\n";
    file << "n_0: " << m_norm.n_0 << "\n";
    file << "B_0: " << m_norm.B_0 << "\n";
    file << "sqrt_mi_me: " << m_norm.sqrt_mi_me << "\n";

    file << "\n# Neutrals\n";
    file << "T_N: " << m_neutrals.temperature << "\n";
    file << "u_N: " << m_neutrals.v_fluid_pll << " # normalized to v_{T_N}"
         << "\n";

    file << "\n# Resolution\n";
    file << "N_vpll: " << N_pt_vpll << "\n";
    file << "v_pll_max: " << m_grid_vpll[N_pt_vpll - 1] << "\n";
    file << "N_mu: " << N_pt_mu << "\n";
    file << "mu_max: " << m_grid_mu[N_pt_mu - 1] << "\n";
    file << "N_u: " << u_precision << "\n";

    file << "\n# Precomputation\n";
    file << "v_perp_max: " << std::sqrt(2 * m_grid_mu[N_pt_mu - 1] * m_B_max)
         << "\n";
    file << "N_vperp_table: " << vperp_table_precision << "\n";
  }

  void serialize() {
    std::filesystem::create_directories("./NEUTRALS");
    serialize_array(m_grid_vpll, "NEUTRALS/v_pll_grid.bin");
    serialize_array(m_grid_mu, "NEUTRALS/mu_grid.bin");
    m_norm.serialize("NEUTRALS/normalisation.bin");
    m_neutrals.serialize("NEUTRALS/neutrals.bin");
    m_iz_in.serialize("NEUTRALS/G_N_in.bin");
    m_iz_sc.serialize("NEUTRALS/G_N_sc.bin");
    m_iz_ej.serialize("NEUTRALS/G_N_ej.bin");

    const double vperp_max = std::sqrt(2 * m_grid_mu[N_pt_mu - 1] * m_B_max);
    std::array<double, vperp_table_precision> vperp_table =
        linspace<vperp_table_precision>(0., vperp_max);
    serialize_array(vperp_table, "NEUTRALS/v_perp_table.bin");
  }

  void precompute_all(std::ofstream &log) {
    const double vperp_max = std::sqrt(2 * m_grid_mu[N_pt_mu - 1] * m_B_max);

    auto begin_time = std::chrono::system_clock::now();
    m_iz_in.precompute_neutrals(m_neutrals, m_grid_vpll, vperp_max, m_norm);
    auto elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                          std::chrono::system_clock::now() - begin_time)
                          .count();
    log << "Precomputation of G_N_in: " << elapsed_ns * 1e-9 << " seconds"
        << std::endl;

    begin_time = std::chrono::system_clock::now();
    m_iz_sc.precompute_neutrals(m_neutrals, m_grid_vpll, vperp_max, m_norm);
    elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                     std::chrono::system_clock::now() - begin_time)
                     .count();
    log << "Precomputation of G_N_sc: " << elapsed_ns * 1e-9 << " seconds"
        << std::endl;

    begin_time = std::chrono::system_clock::now();
    m_iz_ej.precompute_neutrals(m_neutrals, m_grid_vpll, vperp_max, m_norm);
    elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                     std::chrono::system_clock::now() - begin_time)
                     .count();
    log << "Precomputation of G_N_ej: " << elapsed_ns * 1e-9 << " seconds"
        << std::endl;
  }

  template <std::size_t N_r, std::size_t N_theta, std::size_t N_phi>
  void compute_sources(
      FullGyroDft<N_r, N_theta, N_phi, N_pt_vpll, N_pt_mu> &elec_term,
      FullGyroDft<N_r, N_theta, N_phi, N_pt_vpll, N_pt_mu> &ion_term,
      FullGyroDft<N_r, N_theta, N_phi, N_pt_vpll, N_pt_mu> const &f_e,
      FullGyroDft<N_r, N_theta, N_phi, N_pt_vpll, N_pt_mu> const &f_i,
      Space_array<N_r, N_theta, N_phi> const &B,
      Space_array<N_r, N_theta, N_phi> const &neutral_density, double dt) {

    for (std::size_t i_phi = 0; i_phi < N_phi; i_phi++) {
      for (std::size_t i_r = 0; i_r < N_r; i_r++) {
        for (std::size_t i_theta = 0; i_theta < N_theta; i_theta++) {
          compute_at_location(
              elec_term[i_phi][i_r][i_theta], ion_term[i_phi][i_r][i_theta],
              f_e[i_phi][i_r][i_theta], f_i[i_phi][i_r][i_theta], dt,
              B[i_phi][i_r][i_theta], neutral_density[i_phi][i_r][i_theta]);
        }
      }
    }
  }

private:
  void compute_at_location(GyroDistrFct<N_pt_vpll, N_pt_mu> &elec_term,
                           GyroDistrFct<N_pt_vpll, N_pt_mu> &ion_term,
                           GyroDistrFct<N_pt_vpll, N_pt_mu> const &f_e,
                           GyroDistrFct<N_pt_vpll, N_pt_mu> const &f_i,
                           double dt, double B, double neutral_density) {

    std::array<double, N_pt_mu> grid_vperp = from_mu_to_vperp(m_grid_mu, B);

    // Ionization
    GyroDistrFct<N_pt_vpll, N_pt_mu> S_in_e{};
    m_iz_in.compute_term(S_in_e, f_e, m_grid_vpll, grid_vperp);

    GyroDistrFct<N_pt_vpll, N_pt_mu> S_sc_e{};
    m_iz_sc.compute_term(S_sc_e, f_e, m_grid_vpll, grid_vperp, m_norm,
                         m_neutrals);

    GyroDistrFct<N_pt_vpll, N_pt_mu> S_ej_e{};
    m_iz_ej.compute_term(S_ej_e, f_e, m_grid_vpll, grid_vperp, m_norm,
                         m_neutrals);

    GyroDistrFct<N_pt_vpll, N_pt_mu> S_rad{};
    elec_iz_rad(S_rad, f_e, m_grid_vpll, grid_vperp, m_norm);

    GyroDistrFct<N_pt_vpll, N_pt_mu> S_i{};
    ion_iz(S_i, f_e, m_grid_vpll, grid_vperp, m_neutrals, m_norm);

    // dressing of the terms
    const double norm_Te = temperature(f_e, m_grid_vpll, grid_vperp);
    const double norm_ne = density(f_e, m_grid_vpll, grid_vperp);
    const double D_n = density_dressing(norm_Te, norm_ne, m_norm);
    const double D_E = energy_dressing(norm_Te, norm_ne, m_norm);
    S_in_e = D_n * S_in_e;
    S_sc_e = D_n * S_sc_e;
    S_ej_e = D_n * S_ej_e;
    S_rad = D_E * S_rad;
    S_i = D_n * S_i;

    // Charge exchange
    GyroDistrFct<N_pt_vpll, N_pt_mu> S_CX_pos{};
    GyroDistrFct<N_pt_vpll, N_pt_mu> S_CX_neg{};
    ion_cx(S_CX_pos, S_CX_neg, f_i, m_grid_vpll, grid_vperp, m_neutrals,
           m_norm);

    // Enforce the densities to match
    const double n_in = density(S_in_e, m_grid_vpll, grid_vperp);
    const double n_sc = density(S_sc_e, m_grid_vpll, grid_vperp);
    const double n_ej = density(S_ej_e, m_grid_vpll, grid_vperp);
    const double n_i = density(S_i, m_grid_vpll, grid_vperp);
    const double n_pos = density(S_CX_pos, m_grid_vpll, grid_vperp);
    const double n_neg = density(S_CX_neg, m_grid_vpll, grid_vperp);
    S_sc_e = (n_in / n_sc) * S_sc_e;
    S_ej_e = (n_in / n_ej) * S_ej_e;
    S_i = (n_in / n_i) * S_i;
    S_CX_pos = (n_neg / n_pos) * S_CX_pos;

    elec_term = dt * neutral_density * (S_sc_e - S_in_e + S_ej_e + S_rad);
    ion_term = dt * neutral_density * (S_i + S_CX_pos - S_CX_neg);

    return;
  }
};
