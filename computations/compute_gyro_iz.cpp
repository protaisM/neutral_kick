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
#include "normalisation.hpp"
#include "numpy_like.hpp"

int main(int argc, char *argv[]) {

  // careful: these should match the discretization
  // of the computation of G_N
  constexpr std::size_t N_pt_v_pll = 48;
  constexpr std::size_t N_pt_v_perp = 24;
  double ratio_nN_ne = 1.;

  std::array<double, N_pt_v_pll> v_pll = deserialize<N_pt_v_pll>("IZ/v_pll.bin");
  std::array<double, N_pt_v_perp> v_perp =
      deserialize<N_pt_v_perp>("IZ/v_perp.bin");

  Normalisation_infos norm_infos;
  norm_infos.deserialize("IZ/normalisation.bin");
  Neutrals_Infos neutrals;
  neutrals.deserialize("IZ/neutrals.bin");
  std::cout << "You are currently using neutrals with temperature "
            << neutrals.temperature << " and parallel fluid velocity "
            << neutrals.v_fluid_pll << std::endl;
  std::cout << "The normalisation for the plasma is T_0 = " << norm_infos.T_0
            << " and the mass ratio is " << std::pow(norm_infos.sqrt_mi_me, 2)
            << std::endl;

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
  serialize(f_e, dir + "/f_e.bin");

  // *******************************************************
  // ****************** Precomputations ********************
  // *******************************************************

  std::cout << std::endl << "### Deserialization ###" << std::endl;

  std::unique_ptr<Precomputable_sink<N_pt_v_pll, N_pt_v_perp>>
      precomputed_sink =
          std::make_unique<Precomputable_sink<N_pt_v_pll, N_pt_v_perp>>();
  precomputed_sink->deserialize("IZ/G_N_sink.bin");

  std::unique_ptr<Precomputable_source<N_pt_v_pll, N_pt_v_perp, 128>>
      precomputed_source = std::make_unique<
          Precomputable_source<N_pt_v_pll, N_pt_v_perp, 128>>();
  precomputed_source->deserialize("IZ/G_N_source.bin");

  std::unique_ptr<Precomputable_ejec<N_pt_v_pll, N_pt_v_perp, 128>>
      precomputed_ejec =
          std::make_unique<Precomputable_ejec<N_pt_v_pll, N_pt_v_perp, 128>>();
  precomputed_ejec->deserialize("IZ/G_N_ejec.bin");

  // *******************************************************
  // ***************** Terms computations ******************
  // *******************************************************

  std::cout << std::endl << "### Computation of the terms ###" << std::endl;

  double begin_time = clock();
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_sink_e{};
  compute_sink_elec(S_sink_e, *precomputed_sink, f_e, ratio_nN_ne);
  std::cout << "Computation of (df_e/dt)_in: "
            << float(clock() - begin_time) / CLOCKS_PER_SEC << " seconds"
            << std::endl;
  serialize(S_sink_e, dir + "/S_sink_e.bin");

  begin_time = clock();
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_source_e{};
  compute_source_elec(S_source_e, *precomputed_source, f_e, v_pll, v_perp,
                      ratio_nN_ne, norm_infos);
  std::cout << "Computation of (df_e/dt)_sc: "
            << float(clock() - begin_time) / CLOCKS_PER_SEC << " seconds"
            << std::endl;
  serialize(S_source_e, dir + "/S_source_e.bin");

  begin_time = clock();
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_ejec_e{};
  compute_ejec_elec(S_ejec_e, *precomputed_ejec, f_e, v_pll, v_perp,
                    ratio_nN_ne);
  std::cout << "Computation of (df_e/dt)_ej: "
            << float(clock() - begin_time) / CLOCKS_PER_SEC << " seconds"
            << std::endl;
  serialize(S_ejec_e, dir + "/S_ejec_e.bin");

  begin_time = clock();
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_rad{};
  compute_S_rad(S_rad, f_e, v_pll, v_perp, ratio_nN_ne, norm_infos);
  std::cout << "Computation of S_rad: "
            << float(clock() - begin_time) / CLOCKS_PER_SEC << " seconds"
            << std::endl;
  serialize(S_rad, dir + "/S_rad.bin");

  // *******************************************************
  // ******************* Verifications *********************
  // *******************************************************

  std::cout << std::endl << "### Verification ###" << std::endl;
  double n_in = density(S_sink_e, v_pll, v_perp);
  double n_sc = density(S_source_e, v_pll, v_perp);
  double n_ej = density(S_ejec_e, v_pll, v_perp);
  std::cout << "Sink density: " << n_in << std::endl;
  std::cout << "Source density: " << n_sc << std::endl;
  std::cout << "Ejec density: " << n_ej << std::endl;
  std::cout << "Error in source: " << 100 * std::abs(n_sc - n_in) / n_in << "%"
            << std::endl;
  std::cout << "Error in ejec: " << 100 * std::abs(n_ej - n_in) / n_in << "%"
            << std::endl;

  return 0;
}
