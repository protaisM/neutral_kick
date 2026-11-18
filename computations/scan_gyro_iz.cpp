#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>

#include "distr_fct.hpp"
#include "dressing.hpp"
#include "elec_iz_ej.hpp"
#include "elec_iz_in.hpp"
#include "elec_iz_rad.hpp"
#include "elec_iz_sc.hpp"
#include "gyroaverage.hpp"
#include "ion_iz.hpp"
#include "normalisation.hpp"
#include "numpy_like.hpp"

int main() {

  // careful: these should match the discretization
  // of the computation of G_N
  constexpr std::size_t N_pt_v_pll = 256;
  constexpr std::size_t N_pt_v_perp = 128;
  constexpr std::size_t u_precision = N_pt_v_pll / 2;
  constexpr std::size_t vperp_precision = N_pt_v_perp * 2;

  double normalised_n_N = 1.;

  Normalisation_infos normalisation;
  normalisation.deserialize("IZ/normalisation.bin");
  Neutrals_Infos neutrals;
  neutrals.deserialize("IZ/neutrals.bin");

  std::cout << "You are currently using neutrals with temperature "
            << neutrals.temperature << " and parallel fluid velocity "
            << neutrals.v_fluid_pll << std::endl;
  std::cout << "The normalisation for the plasma is T_0 = " << normalisation.T_0
            << " and the mass ratio is "
            << std::pow(normalisation.sqrt_mi_me, 2) << std::endl;

  // *******************************************************
  // ****************** Deserialization ********************
  // *******************************************************

  std::cout << std::endl << "### Deserialization ###" << std::endl;

  std::unique_ptr<Elec_IZ_in<N_pt_v_pll, N_pt_v_perp, vperp_precision>> iz_in =
      std::make_unique<Elec_IZ_in<N_pt_v_pll, N_pt_v_perp, vperp_precision>>();
  iz_in->deserialize("IZ/G_N_in.bin");

  std::unique_ptr<
      Elec_IZ_sc<N_pt_v_pll, N_pt_v_perp, u_precision, vperp_precision>>
      iz_sc = std::make_unique<
          Elec_IZ_sc<N_pt_v_pll, N_pt_v_perp, u_precision, vperp_precision>>();
  iz_sc->deserialize("IZ/G_N_sc.bin");

  std::unique_ptr<
      Elec_IZ_ej<N_pt_v_pll, N_pt_v_perp, u_precision, vperp_precision>>
      iz_ej = std::make_unique<
          Elec_IZ_ej<N_pt_v_pll, N_pt_v_perp, u_precision, vperp_precision>>();
  iz_ej->deserialize("IZ/G_N_ej.bin");

  // *******************************************************
  // ***************** Input for the scan ******************
  // *******************************************************

  double T_e_min, T_e_max;
  std::cout << std::endl;
  std::cout << "What do you want to scan? (everything is normalised)"
            << std::endl;
  std::cout << "Min electron temperature: ";
  std::cin >> T_e_min;
  std::cout << "Max electron temperature: ";
  std::cin >> T_e_max;
  constexpr std::size_t N_temp = 30;
  std::array<double, N_temp> temp_arr = linspace<N_temp>(T_e_min, T_e_max);

  std::array<double, N_pt_v_pll> v_pll =
      deserialize_array<N_pt_v_pll>("IZ/v_pll.bin");
  std::array<double, N_pt_v_perp> v_perp =
      deserialize_array<N_pt_v_perp>("IZ/v_perp.bin");

  for (std::size_t i_temp = 0; i_temp < N_temp; i_temp++) {
    double norm_Te = temp_arr[i_temp];
    double v_0 = 0;

    std::string dir =
        "IZ/Te_" + std::to_string(norm_Te) + "_ue_" + std::to_string(v_0);
    std::filesystem::create_directories(dir);
    std::ofstream file(dir + "/input.yaml");
    file << "T_e: " << norm_Te << " # normalized to T_0" << "\n";
    file << "u_e: " << v_0 << " # normalized to v_{T_0}" << "\n";

    // electrons
    GyroDistrFct<N_pt_v_pll, N_pt_v_perp> f_e =
        maxwellian_pll_perp_normalised(v_pll, v_perp, norm_Te, v_0);
    serialize_2darray(f_e, dir + "/f_e.bin");

    // *******************************************************
    // ***************** Terms computations ******************
    // *******************************************************

    // dressing of the terms
    const double norm_ne = density(f_e, v_pll, v_perp);
    const double D_n = density_dressing(norm_Te, norm_ne, normalisation);
    const double D_E = energy_dressing(norm_Te, norm_ne, normalisation);
    std::cout << "Density dressing: " << D_n << std::endl;
    std::cout << "Energy dressing: " << D_E << std::endl;

    GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_in_e{};
    iz_in->compute_term(S_in_e, f_e, v_pll, v_perp);
    S_in_e = normalised_n_N * S_in_e;
    S_in_e = D_n * S_in_e;
    serialize_2darray(S_in_e, dir + "/S_in_e.bin");

    GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_sc_e{};
    iz_sc->compute_term(S_sc_e, f_e, v_pll, v_perp, normalisation, neutrals);
    S_sc_e = normalised_n_N * S_sc_e;
    S_sc_e = D_n * S_sc_e;
    serialize_2darray(S_sc_e, dir + "/S_sc_e.bin");

    GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_ej_e{};
    iz_ej->compute_term(S_ej_e, f_e, v_pll, v_perp, normalisation, neutrals);
    S_ej_e = normalised_n_N * S_ej_e;
    S_ej_e = D_n * S_ej_e;
    serialize_2darray(S_ej_e, dir + "/S_ej_e.bin");

    GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_rad{};
    elec_iz_rad(S_rad, f_e, v_pll, v_perp, normalisation);
    S_rad = normalised_n_N * S_rad;
    S_rad = D_E * S_rad;
    serialize_2darray(S_rad, dir + "/S_rad.bin");

    GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_i{};
    ion_iz(S_i, f_e, v_pll, v_perp, neutrals, normalisation);
    S_i = normalised_n_N * S_i;
    S_i = D_n * S_i;
    serialize_2darray(S_i, dir + "/S_i.bin");

    std::cout << "Terms computed: " << i_temp + 1 << " on " << N_temp
              << std::endl;
  }

  return 0;
}
