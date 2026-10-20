#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>

#include "distr_fct.hpp"
#include "elec_iz_ej.hpp"
#include "elec_iz_in.hpp"
#include "elec_iz_rad.hpp"
#include "elec_iz_sc.hpp"
#include "gyroaverage.hpp"
#include "ion_iz.hpp"
#include "normalisation.hpp"
#include "numpy_like.hpp"

int main(int argc, char *argv[]) {

  // careful: these should match the discretization
  // of the computation of G_N
  constexpr std::size_t N_pt_v_pll = 47;
  constexpr std::size_t N_pt_v_perp = 24;
  constexpr std::size_t precision = N_pt_v_pll / 2;
  double normalised_n_N = 1.;

  std::array<double, N_pt_v_pll> v_pll =
      deserialize<N_pt_v_pll>("IZ/v_pll.bin");
  std::array<double, N_pt_v_perp> v_perp =
      deserialize<N_pt_v_perp>("IZ/v_perp.bin");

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

  std::string dir{};
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> f_e{};
  double v_0, norm_Te;

  if (argc > 1) {
    // input for f_e provided
    std::string filename = argv[1];
    std::cout << "Using file for f_e: " << filename << '\n';
    dir = "IZ/input_fe";
    deserialize(f_e, filename);

    // TODO:Change
    v_0 = 0;
    norm_Te = 0;

  } else {
    std::cout << "No f_e file provided" << std::endl;

    std::cout << "Normalised (T_0) temperature for electrons: ";
    std::cin >> norm_Te;
    std::cout << "Any fluid velocity in the parallel direction? ";
    std::cin >> v_0;
    dir = "IZ/Te_" + std::to_string(norm_Te) + "_ue_" + std::to_string(v_0);
    f_e = fill_drifting_maxwellian<N_pt_v_pll, N_pt_v_perp>(v_pll, v_perp,
                                                            norm_Te, v_0);
  }

  // store f_e and T_e, u_e
  std::filesystem::create_directories(dir);
  std::ofstream file(dir + "/input.yaml");
  file << "T_e: " << norm_Te << " # normalized to T_0" << "\n";
  file << "u_e: " << v_0 << " # normalized to v_{T_0}" << "\n";
  file.close();
  serialize(f_e, dir + "/f_e.bin");

  // *******************************************************
  // ****************** Deserialization ********************
  // *******************************************************

  std::cout << std::endl << "### Deserialization ###" << std::endl;

  std::unique_ptr<Elec_IZ_in<N_pt_v_pll, N_pt_v_perp>> iz_in =
      std::make_unique<Elec_IZ_in<N_pt_v_pll, N_pt_v_perp>>();
  iz_in->deserialize("IZ/G_N_in.bin");

  std::unique_ptr<Elec_IZ_sc<N_pt_v_pll, N_pt_v_perp, precision>> iz_sc =
      std::make_unique<Elec_IZ_sc<N_pt_v_pll, N_pt_v_perp, precision>>();
  iz_sc->deserialize("IZ/G_N_sc.bin");

  std::unique_ptr<Elec_IZ_ej<N_pt_v_pll, N_pt_v_perp, precision>> iz_ej =
      std::make_unique<Elec_IZ_ej<N_pt_v_pll, N_pt_v_perp, precision>>();
  iz_ej->deserialize("IZ/G_N_ej.bin");

  // *******************************************************
  // ***************** Terms computations ******************
  // *******************************************************

  std::cout << std::endl << "### Computation of the terms ###" << std::endl;

  double begin_time = clock();
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_in_e{};
  iz_in->compute_term(S_in_e, f_e);
  S_in_e = normalised_n_N * S_in_e;
  std::cout << "Computation of (df_e/dt)_in: "
            << float(clock() - begin_time) / CLOCKS_PER_SEC << " seconds"
            << std::endl;
  serialize(S_in_e, dir + "/S_in_e.bin");

  begin_time = clock();
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_sc_e{};
  iz_sc->compute_term(S_sc_e, f_e, v_pll, v_perp, normalisation, neutrals);
  S_sc_e = normalised_n_N * S_sc_e;
  std::cout << "Computation of (df_e/dt)_sc: "
            << float(clock() - begin_time) / CLOCKS_PER_SEC << " seconds"
            << std::endl;
  serialize(S_sc_e, dir + "/S_sc_e.bin");

  begin_time = clock();
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_ej_e{};
  iz_ej->compute_term(S_ej_e, f_e, v_pll, v_perp, normalisation, neutrals);
  S_ej_e = normalised_n_N * S_ej_e;
  std::cout << "Computation of (df_e/dt)_ej: "
            << float(clock() - begin_time) / CLOCKS_PER_SEC << " seconds"
            << std::endl;
  serialize(S_ej_e, dir + "/S_ej_e.bin");

  begin_time = clock();
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_rad{};
  elec_iz_rad(S_rad, f_e, v_pll, v_perp, normalisation);
  S_rad = normalised_n_N * S_rad;
  std::cout << "Computation of S_rad: "
            << float(clock() - begin_time) / CLOCKS_PER_SEC << " seconds"
            << std::endl;
  serialize(S_rad, dir + "/S_rad.bin");

  begin_time = clock();
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_i{};
  ion_iz(S_i, f_e, v_pll, v_perp, neutrals, normalisation);
  S_i = normalised_n_N * S_i;
  std::cout << "Computation of S_i: "
            << float(clock() - begin_time) / CLOCKS_PER_SEC << " seconds"
            << std::endl;
  serialize(S_i, dir + "/S_i.bin");

  // *******************************************************
  // ******************* Verifications *********************
  // *******************************************************

  std::cout << std::endl << "### Verification ###" << std::endl;
  double n_in = density(S_in_e, v_pll, v_perp);
  double n_sc = density(S_sc_e, v_pll, v_perp);
  double n_ej = density(S_ej_e, v_pll, v_perp);
  double n_rad = density(S_rad, v_pll, v_perp);
  double n_i = density(S_i, v_pll, v_perp);
  std::cout << "In density: " << n_in << std::endl;
  std::cout << "Sc density: " << n_sc << std::endl;
  std::cout << "Ej density: " << n_ej << std::endl;
  std::cout << "Rad density: " << n_rad << std::endl;
  std::cout << "Ion density: " << n_i << std::endl;
  std::cout << "Error in sc: " << 100 * std::abs(n_sc - n_in) / n_in << "%"
            << std::endl;
  std::cout << "Error in ej: " << 100 * std::abs(n_ej - n_in) / n_in << "%"
            << std::endl;
  std::cout << "Error in rad: " << 100 * std::abs(n_rad) / n_in << "%"
            << std::endl;
  std::cout << "Error in ions: " << 100 * std::abs(n_i - n_in) / n_in << "%"
            << std::endl;

  return 0;
}
