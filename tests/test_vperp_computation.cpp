#include <array>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>

#include "cross_sections.hpp"
#include "distr_fct.hpp"
#include "elec_iz_ej.hpp"
#include "elec_iz_in.hpp"
#include "elec_iz_rad.hpp"
#include "elec_iz_sc.hpp"
#include "gyroaverage.hpp"
#include "ion_iz.hpp"
#include "normalisation.hpp"
#include "numpy_like.hpp"
#include "sigma_v.hpp"

int main() {

  constexpr std::size_t N_pt_v_pll = 16;
  constexpr std::size_t N_pt_v_perp = 14;
  constexpr double v_max = 4;
  constexpr double M_PRECISION = 1e-14;
  constexpr std::size_t u_precision = N_pt_v_pll / 2;

  // The grids are included in each other
  constexpr std::size_t vperp_precision_low = N_pt_v_perp;
  constexpr std::size_t vperp_precision_mid = N_pt_v_perp * 2 - 1;
  constexpr std::size_t vperp_precision_high = N_pt_v_perp * 4 - 3;

  constexpr std::size_t w_perp_precision = N_pt_v_perp * 4 - 3;

  std::array<double, N_pt_v_pll> v_pll = linspace<N_pt_v_pll>(-v_max, v_max);
  std::array<double, N_pt_v_perp> v_perp = linspace<N_pt_v_perp>(0, v_max);

  Normalisation_infos normalisation;
  normalisation.B_0 = 3;
  normalisation.n_0 = 1e20;
  normalisation.sqrt_mi_me = std::sqrt(1836.);
  normalisation.T_0 = 20;

  Neutrals_Infos neutrals;
  neutrals.temperature = 4;
  neutrals.v_fluid_pll = 0;

  using GFct = GyroDistrFct<N_pt_v_pll, N_pt_v_perp>;
  GFct f_e = fill_drifting_maxwellian<N_pt_v_pll, N_pt_v_perp>(v_pll, v_perp,
                                                               0.8, 0.2);

  { // test for the incident term

    Elec_IZ_in<N_pt_v_pll, N_pt_v_perp, vperp_precision_low, w_perp_precision>
        iz_in_low;
    Elec_IZ_in<N_pt_v_pll, N_pt_v_perp, vperp_precision_mid, w_perp_precision>
        iz_in_mid;
    Elec_IZ_in<N_pt_v_pll, N_pt_v_perp, vperp_precision_high, w_perp_precision>
        iz_in_high;
    iz_in_low.precompute_neutrals(neutrals, v_pll, v_max, normalisation);
    iz_in_mid.precompute_neutrals(neutrals, v_pll, v_max, normalisation);
    iz_in_high.precompute_neutrals(neutrals, v_pll, v_max, normalisation);

    // std::unique_ptr<
    //     Elec_IZ_ej<N_pt_v_pll, N_pt_v_perp, u_precision, vperp_precision>>
    //     iz_ej = std::make_unique<
    //         Elec_IZ_ej<N_pt_v_pll, N_pt_v_perp, u_precision,
    //         vperp_precision>>();
    // iz_ej->precompute_neutrals(neutrals, v_pll, v_max + 1, normalisation);

    GFct S_in_low{};
    iz_in_low.compute_term(S_in_low, f_e, v_pll, v_perp);
    GFct S_in_mid{};
    iz_in_mid.compute_term(S_in_mid, f_e, v_pll, v_perp);
    GFct S_in_high{};
    iz_in_high.compute_term(S_in_high, f_e, v_pll, v_perp);

    // iz_ej->compute_term(S_ej_e, f_e, v_pll, v_perp, normalisation,
    // neutrals); GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_rad{};
    // elec_iz_rad(S_rad, f_e, v_pll, v_perp, normalisation);
    // GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_i{};
    // ion_iz(S_i, f_e, v_pll, v_perp, neutrals, normalisation);

    assert(similar(abs_max(S_in_low - S_in_mid) / abs_max(S_in_low + S_in_mid),
                   0., M_PRECISION));
    assert(
        similar(abs_max(S_in_mid - S_in_high) / abs_max(S_in_mid + S_in_high),
                0., M_PRECISION));
  }

  { // test for the scattered term

    Elec_IZ_sc<N_pt_v_pll, N_pt_v_perp, u_precision, vperp_precision_low,
               w_perp_precision>
        iz_sc_low;
    Elec_IZ_sc<N_pt_v_pll, N_pt_v_perp, u_precision, vperp_precision_mid,
               w_perp_precision>
        iz_sc_mid;
    Elec_IZ_sc<N_pt_v_pll, N_pt_v_perp, u_precision, vperp_precision_high,
               w_perp_precision>
        iz_sc_high;
    iz_sc_low.precompute_neutrals(neutrals, v_pll, v_max, normalisation);
    iz_sc_mid.precompute_neutrals(neutrals, v_pll, v_max, normalisation);
    iz_sc_high.precompute_neutrals(neutrals, v_pll, v_max, normalisation);

    GFct S_sc_low{};
    iz_sc_low.compute_term(S_sc_low, f_e, v_pll, v_perp, normalisation,
                           neutrals);
    GFct S_sc_mid{};
    iz_sc_mid.compute_term(S_sc_mid, f_e, v_pll, v_perp, normalisation,
                           neutrals);
    GFct S_sc_high{};
    iz_sc_high.compute_term(S_sc_high, f_e, v_pll, v_perp, normalisation,
                            neutrals);

    assert(similar(abs_max(S_sc_low - S_sc_mid) / abs_max(S_sc_low + S_sc_mid),
                   0., M_PRECISION));
    assert(
        similar(abs_max(S_sc_mid - S_sc_high) / abs_max(S_sc_mid + S_sc_high),
                0., M_PRECISION));
  }

  { // test for the ejected term

    Elec_IZ_ej<N_pt_v_pll, N_pt_v_perp, u_precision, vperp_precision_low,
               w_perp_precision>
        iz_ej_low;
    Elec_IZ_ej<N_pt_v_pll, N_pt_v_perp, u_precision, vperp_precision_mid,
               w_perp_precision>
        iz_ej_mid;
    Elec_IZ_ej<N_pt_v_pll, N_pt_v_perp, u_precision, vperp_precision_high,
               w_perp_precision>
        iz_ej_high;
    iz_ej_low.precompute_neutrals(neutrals, v_pll, v_max, normalisation);
    iz_ej_mid.precompute_neutrals(neutrals, v_pll, v_max, normalisation);
    iz_ej_high.precompute_neutrals(neutrals, v_pll, v_max, normalisation);

    GFct S_ej_low{};
    iz_ej_low.compute_term(S_ej_low, f_e, v_pll, v_perp, normalisation,
                           neutrals);
    GFct S_ej_mid{};
    iz_ej_mid.compute_term(S_ej_mid, f_e, v_pll, v_perp, normalisation,
                           neutrals);
    GFct S_ej_high{};
    iz_ej_high.compute_term(S_ej_high, f_e, v_pll, v_perp, normalisation,
                            neutrals);

    assert(similar(abs_max(S_ej_low - S_ej_mid) / abs_max(S_ej_low + S_ej_mid),
                   0., M_PRECISION));
    assert(
        similar(abs_max(S_ej_mid - S_ej_high) / abs_max(S_ej_mid + S_ej_high),
                0., M_PRECISION));
  }

  return 0;
}
