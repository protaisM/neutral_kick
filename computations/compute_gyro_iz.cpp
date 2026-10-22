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

int main(int argc, char *argv[]) {

  // careful: these should match the discretization
  // of the computation of G_N
  constexpr std::size_t N_pt_v_pll = 256;
  constexpr std::size_t N_pt_v_perp = 128;
  constexpr std::size_t u_precision = N_pt_v_pll / 2;
  constexpr std::size_t vperp_precision = N_pt_v_perp * 2;
  double normalised_n_N = 1.;

  std::array<double, N_pt_v_pll> v_pll =
      deserialize_array<N_pt_v_pll>("IZ/v_pll.bin");
  std::array<double, N_pt_v_perp> v_perp =
      deserialize_array<N_pt_v_perp>("IZ/v_perp.bin");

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
    deserialize_2darray(f_e, filename);

    v_0 = pll_fluid_velocity(f_e, v_pll, v_perp);
    norm_Te = temperature(f_e, v_pll, v_perp);

  } else {
    std::cout << "No f_e file provided" << std::endl;

    std::cout << "Normalised (T_0) temperature for electrons: ";
    std::cin >> norm_Te;
    std::cout << "Any fluid velocity in the parallel direction? ";
    std::cin >> v_0;
    dir = "IZ/Te_" + std::to_string(norm_Te) + "_ue_" + std::to_string(v_0);
    f_e = maxwellian_pll_perp_normalised(v_pll, v_perp, norm_Te, v_0);
  }

  // store f_e and T_e, u_e
  std::filesystem::create_directories(dir);
  std::ofstream file(dir + "/input.yaml");
  file << "T_e: " << norm_Te << " # normalized to T_0" << "\n";
  file << "u_e: " << v_0 << " # normalized to v_{T_0}" << "\n";
  file.close();
  serialize_2darray(f_e, dir + "/f_e.bin");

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
  // ***************** Terms computations ******************
  // *******************************************************

  std::cout << std::endl << "### Computation of the terms ###" << std::endl;

  // dressing of the terms
  const double norm_ne = density(f_e, v_pll, v_perp);
  const double D_n = density_dressing(norm_Te, norm_ne, normalisation);
  const double D_E = energy_dressing(norm_Te, norm_ne, normalisation);
  std::cout << "Density dressing: " << D_n << std::endl;
  std::cout << "Energy dressing: " << D_E << std::endl;

  auto begin_time = std::chrono::system_clock::now();
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_in_e{};
  iz_in->compute_term(S_in_e, f_e, v_pll, v_perp);
  S_in_e = normalised_n_N * S_in_e;
  S_in_e = D_n * S_in_e;
  serialize_2darray(S_in_e, dir + "/S_in_e.bin");
  auto end_time = std::chrono::system_clock::now();
  auto elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        end_time - begin_time)
                        .count();
  std::cout << "Computation of (df_e/dt)_in: " << elapsed_ns * 1e-9
            << " seconds" << std::endl;

  begin_time = std::chrono::system_clock::now();
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_sc_e{};
  iz_sc->compute_term(S_sc_e, f_e, v_pll, v_perp, normalisation, neutrals);
  S_sc_e = normalised_n_N * S_sc_e;
  S_sc_e = D_n * S_sc_e;
  serialize_2darray(S_sc_e, dir + "/S_sc_e.bin");
  end_time = std::chrono::system_clock::now();
  elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end_time -
                                                                    begin_time)
                   .count();
  std::cout << "Computation of (df_e/dt)_sc: " << elapsed_ns * 1e-9
            << " seconds" << std::endl;

  begin_time = std::chrono::system_clock::now();
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_ej_e{};
  iz_ej->compute_term(S_ej_e, f_e, v_pll, v_perp, normalisation, neutrals);
  S_ej_e = normalised_n_N * S_ej_e;
  S_ej_e = D_n * S_ej_e;
  serialize_2darray(S_ej_e, dir + "/S_ej_e.bin");
  end_time = std::chrono::system_clock::now();
  elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end_time -
                                                                    begin_time)
                   .count();
  std::cout << "Computation of (df_e/dt)_ej: " << elapsed_ns * 1e-9
            << " seconds" << std::endl;

  begin_time = std::chrono::system_clock::now();
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_rad{};
  elec_iz_rad(S_rad, f_e, v_pll, v_perp, normalisation);
  S_rad = normalised_n_N * S_rad;
  S_rad = D_E * S_rad;
  serialize_2darray(S_rad, dir + "/S_rad.bin");
  end_time = std::chrono::system_clock::now();
  elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end_time -
                                                                    begin_time)
                   .count();
  std::cout << "Computation of S_rad: " << elapsed_ns * 1e-9 << " seconds"
            << std::endl;

  begin_time = std::chrono::system_clock::now();
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_i{};
  ion_iz(S_i, f_e, v_pll, v_perp, neutrals, normalisation);
  S_i = normalised_n_N * S_i;
  S_i = D_n * S_i;
  serialize_2darray(S_i, dir + "/S_i.bin");
  end_time = std::chrono::system_clock::now();
  elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end_time -
                                                                    begin_time)
                   .count();
  std::cout << "Computation of S_i: " << elapsed_ns * 1e-9 << " seconds"
            << std::endl;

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
