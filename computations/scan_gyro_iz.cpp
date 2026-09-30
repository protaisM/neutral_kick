#include <array>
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

int main() {

  // careful: these should match the discretization
  // of the computation of G_N
  constexpr std::size_t N_pt_v_pll = 48;
  constexpr std::size_t N_pt_v_perp = 24;
  constexpr std::size_t precision = 128;

  double ratio_nN_ne = 1.;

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

  // *******************************************************
  // ****************** Precomputations ********************
  // *******************************************************

  std::cout << std::endl << "### Deserialization ###" << std::endl;

  // sd_sink for electrons
  std::unique_ptr<Precomputable_sink<N_pt_v_pll, N_pt_v_perp>>
      precomputed_sink =
          std::make_unique<Precomputable_sink<N_pt_v_pll, N_pt_v_perp>>();
  precomputed_sink->deserialize("IZ/G_N_sink.bin");

  // sd_source for electrons
  std::unique_ptr<Precomputable_source<N_pt_v_pll, N_pt_v_perp, precision>>
      precomputed_source = std::make_unique<
          Precomputable_source<N_pt_v_pll, N_pt_v_perp, precision>>();
  precomputed_source->deserialize("IZ/G_N_source.bin");

  // ejec for electrons
  std::unique_ptr<Precomputable_ejec<N_pt_v_pll, N_pt_v_perp, precision>>
      precomputed_ejec = std::make_unique<
          Precomputable_ejec<N_pt_v_pll, N_pt_v_perp, precision>>();
  precomputed_ejec->deserialize("IZ/G_N_ejec.bin");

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
  constexpr std::size_t N_temp = 50;
  std::array<double, N_temp> temp_arr = linspace<N_temp>(T_e_min, T_e_max);

  std::array<double, N_pt_v_pll> v_pll = deserialize<N_pt_v_pll>("IZ/v_pll.bin");
  std::array<double, N_pt_v_perp> v_perp =
      deserialize<N_pt_v_perp>("IZ/v_perp.bin");

  for (std::size_t i_temp = 0; i_temp < N_temp; i_temp++) {

    double norm_Te = temp_arr[i_temp];
    double v_0 = 0;

    // filesystem
    std::string dir =
        "IZ/Te_" + std::to_string(norm_Te) + "_ue_" + std::to_string(v_0);
    std::filesystem::create_directories(dir);
    std::ofstream file(dir + "/input.yaml");
    file << "T_e: " << norm_Te << " # normalized to T_0" << "\n";
    file << "u_e: " << v_0 << " # normalized to v_{T_0}" << "\n";

    // electrons
    GyroDistrFct<N_pt_v_pll, N_pt_v_perp> f_e =
        fill_drifting_maxwellian<N_pt_v_pll, N_pt_v_perp>(v_pll, v_perp,
                                                          norm_Te, v_0);
    serialize(f_e, dir + "/f_e.bin");

    // *******************************************************
    // ***************** Terms computations ******************
    // *******************************************************

    std::cout << std::endl << "### Computation of the terms ###" << std::endl;

    // sd_sink for electrons
    double begin_time = clock();
    GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_sink_e;
    compute_sink_elec(S_sink_e, *precomputed_sink, f_e, ratio_nN_ne);
    std::cout << "Computation of (df_e/dt)_sink: "
              << float(clock() - begin_time) / CLOCKS_PER_SEC << " seconds"
              << std::endl;
    serialize(S_sink_e, dir + "/S_sink_e.bin");

    // sd_source for electrons
    begin_time = clock();
    GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_source_e;
    compute_source_elec(S_source_e, *precomputed_source, f_e, v_pll, v_perp,
                        ratio_nN_ne, norm_infos);
    std::cout << "Computation of (df_e/dt)_source: "
              << float(clock() - begin_time) / CLOCKS_PER_SEC << " seconds"
              << std::endl;
    serialize(S_source_e, dir + "/S_source_e.bin");

    // ejec for electrons
    begin_time = clock();
    GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_ejec_e;
    compute_ejec_elec(S_ejec_e, *precomputed_ejec, f_e, v_pll, v_perp,
                      ratio_nN_ne);
    std::cout << "Computation of (df_e/dt)_ejec: "
              << float(clock() - begin_time) / CLOCKS_PER_SEC << " seconds"
              << std::endl;
    serialize(S_ejec_e, dir + "/S_ejec_e.bin");

    // radiation
    begin_time = clock();
    GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_rad;
    compute_S_rad(S_rad, f_e, v_pll, v_perp, ratio_nN_ne, norm_infos);
    std::cout << "Computation of S_rad: "
              << float(clock() - begin_time) / CLOCKS_PER_SEC << " seconds"
              << std::endl;
    serialize(S_rad, dir + "/S_rad.bin");

    // *******************************************************
    // ******************* Verifications *********************
    // *******************************************************

    std::cout << std::endl << "### Verification ###" << std::endl;

    double sink_density = density(S_sink_e, v_pll, v_perp);
    double source_density = density(S_source_e, v_pll, v_perp);
    double ejec_density = density(S_ejec_e, v_pll, v_perp);

    std::cout << "Sink density: " << sink_density << std::endl;
    std::cout << "Source density: " << source_density << std::endl;
    std::cout << "Ejec density: " << ejec_density << std::endl;
    std::cout << "Error in source: "
              << 100 * std::abs(source_density - sink_density) / sink_density
              << "%" << std::endl;
    std::cout << "Error in ejec: "
              << 100 * std::abs(ejec_density - sink_density) / sink_density
              << "%" << std::endl;
  }

  return 0;
}
