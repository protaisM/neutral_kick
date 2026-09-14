#include <array>
#include <chrono>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>

#include "distr_fct.hpp"
#include "ejec.hpp"
#include "gyroaverage.hpp"
#include "ion_terms.hpp"
#include "normalisation.hpp"
#include "numpy_like.hpp"
#include "sd_sink.hpp"
#include "sd_source.hpp"

int main() {

  // *******************************************************
  // ******************* Initialization ********************
  // *******************************************************

  std::filesystem::create_directories("./IZ");
  std::ofstream out;
  out.open("IZ/log.log");

  auto now = std::chrono::system_clock::now();
  std::time_t now_time = std::chrono::system_clock::to_time_t(now);
  out << "####### New simulation #######" << std::endl;
  out << std::ctime(&now_time) << std::endl;

  constexpr std::size_t N_pt_v_pll = 48;
  constexpr std::size_t N_pt_v_perp = 24;
  constexpr double v_max = 4;
  constexpr std::size_t precision = 128;

  Normalisation_infos norm_infos;
  norm_infos.B_0 = 3;
  norm_infos.n_0 = 1e20;
  norm_infos.sqrt_mi_me = std::sqrt(1836);

  // neutrals
  Neutrals_Infos neutrals;

  std::cout << "Temperature of normalisation plasma [eV]: ";
  std::cin >> norm_infos.T_0;
  std::cout << "Temperature of the neutrals [eV]: ";
  std::cin >> neutrals.temperature;
  std::cout
      << "Parallel fluid velocity of the neutrals (normalised to v_{T_N}): ";
  std::cin >> neutrals.v_fluid_pll;

  std::cout << "Ion Larmor radius: " << norm_infos.ion_larmor_radius()
            << std::endl;
  std::cout << "Ion cyclotron frequency: " << norm_infos.ion_cyclotron_freq()
            << std::endl;

  out << "Size v_pll: " << N_pt_v_pll << ", v_perp: " << N_pt_v_perp
      << std::endl;
  out << "v_max: " << v_max << std::endl;
  out << "Precision for source and ejec: " << precision << std::endl;
  out << "Temperature of normalisation plasma [eV]: " << norm_infos.T_0
      << std::endl;
  out << "Temperature of the neutrals [eV]: " << neutrals.temperature
      << std::endl;
  out << "Parallel fluid velocity of the neutrals (normalised to v_{T_N}): "
      << neutrals.v_fluid_pll << std::endl;

  std::array<double, N_pt_v_pll> v_pll = linspace<N_pt_v_pll>(-v_max, v_max);
  std::array<double, N_pt_v_perp> v_perp = linspace<N_pt_v_perp>(0, v_max);
  serialize(v_pll, "IZ/v_pll");
  serialize(v_perp, "IZ/v_perp");

  // store f_N
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> f_N{};
  for (unsigned int i = 0; i < N_pt_v_pll; i++) {
    for (unsigned int j = 0; j < N_pt_v_perp; j++) {
      f_N[i][j] = normalised_drifting_maxwellian_gyro(
          v_pll[i], v_perp[j], neutrals.temperature / norm_infos.T_0,
          neutrals.v_fluid_pll);
    }
  }
  serialize(f_N, "IZ/f_N");
  norm_infos.serialize("IZ/normalisation");
  neutrals.serialize("IZ/neutrals");

  // output the simulation params
  std::ofstream param_file("IZ/input.yaml");
  param_file << "# Normalization\n";
  param_file << "T_0: " << norm_infos.T_0 << "\n";
  param_file << "n_0: " << norm_infos.n_0 << "\n";
  param_file << "B_0: " << norm_infos.B_0 << "\n";
  param_file << "sqrt_mi_me: " << norm_infos.sqrt_mi_me << "\n";

  param_file << "\n# Neutrals\n";
  param_file << "T_N: " << neutrals.temperature << "\n";
  param_file << "u_N: " << neutrals.v_fluid_pll << " # normalized to v_{T_N}"
             << "\n";

  param_file << "\n# Resolution\n";
  param_file << "v_max: " << v_max << "\n";
  param_file << "N_vpll: " << N_pt_v_pll << "\n";
  param_file << "N_vperp: " << N_pt_v_perp << "\n";

  // *******************************************************
  // ****************** Precomputations ********************
  // *******************************************************

  out << std::endl << "### Precomputations ###" << std::endl;

  // sd_sink for electrons
  double begin_time = clock();
  std::unique_ptr<Precomputable_sink<N_pt_v_pll, N_pt_v_perp>>
      precomputed_sink =
          std::make_unique<Precomputable_sink<N_pt_v_pll, N_pt_v_perp>>();
  precomputed_sink->operator()(neutrals, v_pll, v_perp, norm_infos);
  precomputed_sink->serialize("IZ/G_N_sink");
  out << "Precomputation of G_N_sink: "
      << float(clock() - begin_time) / CLOCKS_PER_SEC << " seconds"
      << std::endl;

  // sd_source for electrons
  begin_time = clock();
  std::unique_ptr<Precomputable_source<N_pt_v_pll, N_pt_v_perp, precision>>
      precomputed_source = std::make_unique<
          Precomputable_source<N_pt_v_pll, N_pt_v_perp, precision>>();
  precomputed_source->operator()(neutrals, v_pll, v_perp, norm_infos);
  precomputed_source->serialize("IZ/G_N_source");
  out << "Precomputation of G_N_source: "
      << float(clock() - begin_time) / CLOCKS_PER_SEC << " seconds"
      << std::endl;

  // ejec for electrons
  begin_time = clock();
  std::unique_ptr<Precomputable_ejec<N_pt_v_pll, N_pt_v_perp, precision>>
      precomputed_ejec = std::make_unique<
          Precomputable_ejec<N_pt_v_pll, N_pt_v_perp, precision>>();
  precomputed_ejec->operator()(neutrals, v_pll, v_perp, norm_infos);
  precomputed_ejec->serialize("IZ/G_N_ejec");
  out << "Precomputation of G_N_ejec: "
      << float(clock() - begin_time) / CLOCKS_PER_SEC << " seconds"
      << std::endl;
  out.close();

  return 0;
}
