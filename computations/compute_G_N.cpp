#include <array>
#include <chrono>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>

#include "distr_fct.hpp"
#include "elec_iz_ej.hpp"
#include "elec_iz_in.hpp"
#include "elec_iz_sc.hpp"
#include "gyroaverage.hpp"
#include "normalisation.hpp"
#include "numpy_like.hpp"

int main() {

  // *******************************************************
  // ******************* Initialization ********************
  // *******************************************************

  std::filesystem::create_directories("./IZ");
  std::ofstream out;
  out.open("IZ/log.log");

  out << "####### New simulation #######" << std::endl;
  auto now = std::chrono::system_clock::now();
  std::time_t now_time = std::chrono::system_clock::to_time_t(now);
  out << std::ctime(&now_time) << std::endl;

  constexpr std::size_t N_pt_v_pll = 256;
  constexpr std::size_t N_pt_v_perp = 128;
  // constexpr double vpll_max = 12.;
  // constexpr double vperp_max = 9.239318156660696;
  constexpr double v_pll_max = 6;
  constexpr double v_perp_max = 6;
  constexpr std::size_t u_precision = N_pt_v_pll / 2;
  constexpr std::size_t vperp_precision = N_pt_v_perp * 2;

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
  out << "v_pll_max: " << v_pll_max << std::endl;
  out << "v_perp_max: " << v_perp_max << std::endl;
  out << "Precision for source and ejec: " << u_precision << std::endl;
  out << "Temperature of normalisation plasma [eV]: " << norm_infos.T_0
      << std::endl;
  out << "Temperature of the neutrals [eV]: " << neutrals.temperature
      << std::endl;
  out << "Parallel fluid velocity of the neutrals (normalised to v_{T_N}): "
      << neutrals.v_fluid_pll << std::endl;

  std::array<double, N_pt_v_pll> v_pll =
      linspace<N_pt_v_pll>(-v_pll_max, v_pll_max);
  std::array<double, N_pt_v_perp> v_perp = linspace<N_pt_v_perp>(0, v_perp_max);
  serialize_array(v_pll, "IZ/v_pll.bin");
  serialize_array(v_perp, "IZ/v_perp.bin");

  // store f_N
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> f_N = maxwellian_pll_perp_normalised(
      v_pll, v_perp, neutrals.temperature / norm_infos.T_0,
      neutrals.v_fluid_pll / norm_infos.elec_thermal_velocity_T0());
  serialize_2darray(f_N, "IZ/f_N.bin");
  norm_infos.serialize("IZ/normalisation.bin");
  neutrals.serialize("IZ/neutrals.bin");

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
  param_file << "v_pll_max: " << v_pll_max << "\n";
  param_file << "v_perp_max: " << v_perp_max << "\n";
  param_file << "N_vpll: " << N_pt_v_pll << "\n";
  param_file << "N_vperp: " << N_pt_v_perp << "\n";
  param_file << "N_u" << u_precision << "\n";

  // *******************************************************
  // ****************** Precomputations ********************
  // *******************************************************

  out << std::endl << "### Precomputations ###" << std::endl;

  // sd_sink for electrons
  auto begin_time = std::chrono::system_clock::now();
  std::unique_ptr<Elec_IZ_in<N_pt_v_pll, N_pt_v_perp, vperp_precision>> iz_in =
      std::make_unique<Elec_IZ_in<N_pt_v_pll, N_pt_v_perp, vperp_precision>>();
  iz_in->precompute_neutrals(neutrals, v_pll, v_perp_max + 1, norm_infos);
  iz_in->serialize("IZ/G_N_in.bin");
  auto end_time = std::chrono::system_clock::now();
  auto elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        end_time - begin_time)
                        .count();
  out << "Precomputation of G_N_in: " << elapsed_ns * 1e-9 << " seconds"
      << std::endl;

  // sd_source for electrons
  begin_time = std::chrono::system_clock::now();
  std::unique_ptr<
      Elec_IZ_sc<N_pt_v_pll, N_pt_v_perp, u_precision, vperp_precision>>
      iz_sc = std::make_unique<
          Elec_IZ_sc<N_pt_v_pll, N_pt_v_perp, u_precision, vperp_precision>>();
  iz_sc->precompute_neutrals(neutrals, v_pll, v_perp_max + 1, norm_infos);
  iz_sc->serialize("IZ/G_N_sc.bin");
  end_time = std::chrono::system_clock::now();
  elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end_time -
                                                                    begin_time)
                   .count();
  out << "Precomputation of G_N_sc: " << elapsed_ns * 1e-9 << " seconds"
      << std::endl;

  // ejec for electrons
  begin_time = std::chrono::system_clock::now();
  std::unique_ptr<
      Elec_IZ_ej<N_pt_v_pll, N_pt_v_perp, u_precision, vperp_precision>>
      iz_ej = std::make_unique<
          Elec_IZ_ej<N_pt_v_pll, N_pt_v_perp, u_precision, vperp_precision>>();
  iz_ej->precompute_neutrals(neutrals, v_pll, v_perp_max + 1, norm_infos);
  iz_ej->serialize("IZ/G_N_ej.bin");
  end_time = std::chrono::system_clock::now();
  elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end_time -
                                                                    begin_time)
                   .count();
  out << "Precomputation of G_N_ej: " << elapsed_ns * 1e-9 << " seconds"
      << std::endl;
  out.close();

  return 0;
}
