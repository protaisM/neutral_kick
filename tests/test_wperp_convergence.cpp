#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>

#include "cross_sections.hpp"
#include "distr_fct.hpp"
#include "elec_iz_ej.hpp"
#include "elec_iz_in.hpp"
#include "elec_iz_sc.hpp"
#include "gyroaverage.hpp"
#include "normalisation.hpp"
#include "numpy_like.hpp"

int main() {

  constexpr std::size_t N_pt_v_pll = 16;
  constexpr std::size_t N_pt_v_perp = 14;

  constexpr std::size_t N_pt_vperp_table = 18;

  // Neutral perpendicular integration resolutions
  constexpr std::size_t N_w_1 = 8;
  constexpr std::size_t N_w_2 = 16;
  constexpr std::size_t N_w_3 = 32;
  constexpr std::size_t N_w_4 = 64;
  constexpr std::size_t N_w_5 = 128;

  constexpr double v_max = 4.;
  constexpr double v_table_max = 5.;

  const std::array<double, N_pt_v_pll> v_pll =
      linspace<N_pt_v_pll>(-v_max, v_max);
  const std::array<double, N_pt_v_perp> v_perp =
      linspace<N_pt_v_perp>(0, v_max);

  Normalisation_infos norm;
  norm.B_0 = 30;
  norm.n_0 = 1e20;
  norm.sqrt_mi_me = std::sqrt(1836.);
  norm.T_0 = 20.;

  Neutrals_Infos neutrals;
  neutrals.temperature = 4.;
  neutrals.v_fluid_pll = 0.;

  using GFct = GyroDistrFct<N_pt_v_pll, N_pt_v_perp>;
  GFct f_e = fill_drifting_maxwellian<N_pt_v_pll, N_pt_v_perp>(v_pll, v_perp,
                                                               0.8, 0.2);

  {
    Elec_IZ_in<N_pt_v_pll, N_pt_v_perp, N_pt_vperp_table, N_w_1> iz_in_1;
    Elec_IZ_in<N_pt_v_pll, N_pt_v_perp, N_pt_vperp_table, N_w_2> iz_in_2;
    Elec_IZ_in<N_pt_v_pll, N_pt_v_perp, N_pt_vperp_table, N_w_3> iz_in_3;
    Elec_IZ_in<N_pt_v_pll, N_pt_v_perp, N_pt_vperp_table, N_w_4> iz_in_4;
    Elec_IZ_in<N_pt_v_pll, N_pt_v_perp, N_pt_vperp_table, N_w_5> iz_in_5;
    iz_in_1.precompute_neutrals(neutrals, v_pll, v_table_max, norm);
    iz_in_2.precompute_neutrals(neutrals, v_pll, v_table_max, norm);
    iz_in_3.precompute_neutrals(neutrals, v_pll, v_table_max, norm);
    iz_in_4.precompute_neutrals(neutrals, v_pll, v_table_max, norm);
    iz_in_5.precompute_neutrals(neutrals, v_pll, v_table_max, norm);

    GFct S1{};
    GFct S2{};
    GFct S3{};
    GFct S4{};
    GFct S5{};

    iz_in_1.compute_term(S1, f_e, v_pll, v_perp);
    iz_in_2.compute_term(S2, f_e, v_pll, v_perp);
    iz_in_3.compute_term(S3, f_e, v_pll, v_perp);
    iz_in_4.compute_term(S4, f_e, v_pll, v_perp);
    iz_in_5.compute_term(S5, f_e, v_pll, v_perp);

    double rel_1_2 = abs_max(S2 - S1) / abs_max(S2);
    double rel_2_3 = abs_max(S3 - S2) / abs_max(S3);
    double rel_3_4 = abs_max(S4 - S3) / abs_max(S4);
    double rel_4_5 = abs_max(S5 - S4) / abs_max(S5);
    assert(rel_1_2 >= rel_2_3);
    assert(rel_2_3 >= rel_3_4);
    assert(rel_3_4 >= rel_4_5);

    double conv_order_1 = std::log(rel_1_2 / rel_2_3) / std::log(2.);
    double conv_order_2 = std::log(rel_2_3 / rel_3_4) / std::log(2.);
    double conv_order_3 = std::log(rel_3_4 / rel_4_5) / std::log(2.);

    assert(conv_order_1 > 1.5);
    assert(conv_order_2 > 1.5);
    assert(conv_order_3 > 1.5);
  }

  {
    Elec_IZ_sc<N_pt_v_pll, N_pt_v_perp, N_pt_vperp_table, N_w_1> iz_sc_1;
    Elec_IZ_sc<N_pt_v_pll, N_pt_v_perp, N_pt_vperp_table, N_w_2> iz_sc_2;
    Elec_IZ_sc<N_pt_v_pll, N_pt_v_perp, N_pt_vperp_table, N_w_3> iz_sc_3;
    Elec_IZ_sc<N_pt_v_pll, N_pt_v_perp, N_pt_vperp_table, N_w_4> iz_sc_4;
    Elec_IZ_sc<N_pt_v_pll, N_pt_v_perp, N_pt_vperp_table, N_w_5> iz_sc_5;
    iz_sc_1.precompute_neutrals(neutrals, v_pll, v_table_max, norm);
    iz_sc_2.precompute_neutrals(neutrals, v_pll, v_table_max, norm);
    iz_sc_3.precompute_neutrals(neutrals, v_pll, v_table_max, norm);
    iz_sc_4.precompute_neutrals(neutrals, v_pll, v_table_max, norm);
    iz_sc_5.precompute_neutrals(neutrals, v_pll, v_table_max, norm);

    GFct S1{};
    GFct S2{};
    GFct S3{};
    GFct S4{};
    GFct S5{};

    iz_sc_1.compute_term(S1, f_e, v_pll, v_perp, norm, neutrals);
    iz_sc_2.compute_term(S2, f_e, v_pll, v_perp, norm, neutrals);
    iz_sc_3.compute_term(S3, f_e, v_pll, v_perp, norm, neutrals);
    iz_sc_4.compute_term(S4, f_e, v_pll, v_perp, norm, neutrals);
    iz_sc_5.compute_term(S5, f_e, v_pll, v_perp, norm, neutrals);

    double rel_1_2 = abs_max(S2 - S1) / abs_max(S2);
    double rel_2_3 = abs_max(S3 - S2) / abs_max(S3);
    double rel_3_4 = abs_max(S4 - S3) / abs_max(S4);
    double rel_4_5 = abs_max(S5 - S4) / abs_max(S5);
    assert(rel_1_2 >= rel_2_3);
    assert(rel_2_3 >= rel_3_4);
    assert(rel_3_4 >= rel_4_5);

    double conv_order_1 = std::log(rel_1_2 / rel_2_3) / std::log(2.);
    double conv_order_2 = std::log(rel_2_3 / rel_3_4) / std::log(2.);
    double conv_order_3 = std::log(rel_3_4 / rel_4_5) / std::log(2.);

    assert(conv_order_1 > 1.5);
    assert(conv_order_2 > 1.5);
    assert(conv_order_3 > 1.5);
  }

  {
    Elec_IZ_ej<N_pt_v_pll, N_pt_v_perp, N_pt_vperp_table, N_w_1> iz_ej_1;
    Elec_IZ_ej<N_pt_v_pll, N_pt_v_perp, N_pt_vperp_table, N_w_2> iz_ej_2;
    Elec_IZ_ej<N_pt_v_pll, N_pt_v_perp, N_pt_vperp_table, N_w_3> iz_ej_3;
    Elec_IZ_ej<N_pt_v_pll, N_pt_v_perp, N_pt_vperp_table, N_w_4> iz_ej_4;
    Elec_IZ_ej<N_pt_v_pll, N_pt_v_perp, N_pt_vperp_table, N_w_5> iz_ej_5;
    iz_ej_1.precompute_neutrals(neutrals, v_pll, v_table_max, norm);
    iz_ej_2.precompute_neutrals(neutrals, v_pll, v_table_max, norm);
    iz_ej_3.precompute_neutrals(neutrals, v_pll, v_table_max, norm);
    iz_ej_4.precompute_neutrals(neutrals, v_pll, v_table_max, norm);
    iz_ej_5.precompute_neutrals(neutrals, v_pll, v_table_max, norm);

    GFct S1{};
    GFct S2{};
    GFct S3{};
    GFct S4{};
    GFct S5{};

    iz_ej_1.compute_term(S1, f_e, v_pll, v_perp, norm, neutrals);
    iz_ej_2.compute_term(S2, f_e, v_pll, v_perp, norm, neutrals);
    iz_ej_3.compute_term(S3, f_e, v_pll, v_perp, norm, neutrals);
    iz_ej_4.compute_term(S4, f_e, v_pll, v_perp, norm, neutrals);
    iz_ej_5.compute_term(S5, f_e, v_pll, v_perp, norm, neutrals);

    double rel_1_2 = abs_max(S2 - S1) / abs_max(S2);
    double rel_2_3 = abs_max(S3 - S2) / abs_max(S3);
    double rel_3_4 = abs_max(S4 - S3) / abs_max(S4);
    double rel_4_5 = abs_max(S5 - S4) / abs_max(S5);
    assert(rel_1_2 >= rel_2_3);
    assert(rel_2_3 >= rel_3_4);
    assert(rel_3_4 >= rel_4_5);

    double conv_order_1 = std::log(rel_1_2 / rel_2_3) / std::log(2.);
    double conv_order_2 = std::log(rel_2_3 / rel_3_4) / std::log(2.);
    double conv_order_3 = std::log(rel_3_4 / rel_4_5) / std::log(2.);

    assert(conv_order_1 > 1.5);
    assert(conv_order_2 > 1.5);
    assert(conv_order_3 > 1.5);
  }

  return 0;
}
