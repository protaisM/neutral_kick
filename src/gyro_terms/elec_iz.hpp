#pragma once

#include "distr_fct.hpp"
#include "elec_iz_ej.hpp"
#include "elec_iz_in.hpp"
#include "elec_iz_rad.hpp"
#include "elec_iz_sc.hpp"
#include "normalisation.hpp"

template <std::size_t N_pt_vpll, std::size_t N_pt_mu> struct Neutrals {
  static constexpr std::size_t u_precision = N_pt_vpll / 2;
  static constexpr std::size_t vperp_precision = N_pt_mu * 2;

  Elec_IZ_in<N_pt_vpll, N_pt_mu> m_iz_in;
  Elec_IZ_sc<N_pt_vpll, N_pt_mu, u_precision> m_iz_sc;
  Elec_IZ_ej<N_pt_vpll, N_pt_mu, u_precision> m_iz_ej;

  std::array<double, N_pt_vpll> m_grid_vpll;
  std::array<double, N_pt_mu> m_grid_mu;
  Normalisation_infos m_norm;
  Neutrals_Infos m_neutrals;

  Neutrals(std::array<double, N_pt_vpll> const &grid_vpll,
           std::array<double, N_pt_mu> const &grid_mu, double B_0, double n_0,
           double T_0, double mass_ratio, double T_N, double u_pll_N)
      : m_grid_vpll(grid_vpll), m_grid_mu(grid_mu) {
    m_norm.B_0 = B_0;
    m_norm.n_0 = n_0;
    m_norm.T_0 = T_0;
    m_norm.sqrt_mi_me = std::sqrt(mass_ratio);
    m_neutrals.temperature = T_N;
    m_neutrals.v_fluid_pll = u_pll_N;
  }

  void precomputation() { m_iz_in.precompute_neutrals(m_neutrals, ); }
};
