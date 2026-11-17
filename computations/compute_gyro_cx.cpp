#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

#include "distr_fct.hpp"
#include "gyroaverage.hpp"
#include "ion_cx.hpp"
#include "normalisation.hpp"
#include "numpy_like.hpp"

int main(int argc, char *argv[]) {

  constexpr std::size_t N_pt_v_pll = 256;
  constexpr std::size_t N_pt_v_perp = 128;
  constexpr double vpll_max = 6;
  constexpr double vperp_max = 6;

  double ratio_nN_ne = 1.;

  std::filesystem::create_directories("CX");

  Normalisation_infos norm_infos;
  norm_infos.B_0 = 3;
  norm_infos.n_0 = 1e20;
  norm_infos.sqrt_mi_me = std::sqrt(1836.);
  std::cout << "Normalisation temperature of the plasma : ";
  std::cin >> norm_infos.T_0;

  // neutrals
  Neutrals_Infos neutrals;
  std::cout << "Temperature of the neutrals [eV]: ";
  std::cin >> neutrals.temperature;
  std::cout
      << "Parallel fluid velocity of the neutrals (normalised to v_{T_N}): ";
  std::cin >> neutrals.v_fluid_pll;

  std::array<double, N_pt_v_pll> v_pll =
      linspace<N_pt_v_pll>(-vpll_max, vpll_max);
  std::array<double, N_pt_v_perp> v_perp = linspace<N_pt_v_perp>(0, vperp_max);

  std::string dir{};
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> f_i{};
  double v_0, norm_Ti;

  if (argc > 1) {
    // input for f_i provided
    std::string filename = argv[1];
    std::cout << "Using file for f_i: " << filename << '\n';
    dir = "CX/input_fi_TN_" + std::to_string(neutrals.temperature) + "_vN_" +
          std::to_string(neutrals.v_fluid_pll);
    deserialize_2darray(f_i, filename);

    v_0 = pll_fluid_velocity(f_i, v_pll, v_perp);
    norm_Ti = temperature(f_i, v_pll, v_perp);

  } else {
    std::cout << "No f_i file provided" << std::endl;

    std::cout << "Temperature of the plasma (normalised to T_0): ";
    std::cin >> norm_Ti;
    std::cout << "Any fluid velocity in the parallel direction? ";
    std::cin >> v_0;

    dir = "CX/T0_" + std::to_string(norm_infos.T_0) + "_ui_" +
          std::to_string(v_0) + "_TN_" + std::to_string(neutrals.temperature) +
          "_vN_" + std::to_string(neutrals.v_fluid_pll);
    f_i = maxwellian_pll_perp_normalised<N_pt_v_pll, N_pt_v_perp>(v_pll, v_perp,
                                                                  norm_Ti, v_0);
  }

  // store f_i and input parameters
  std::filesystem::create_directories(dir);
  std::ofstream file(dir + "/input.yaml");
  file << "T_0: " << norm_infos.T_0 << "\n";
  file << "T_i: " << norm_Ti << "\n";
  file << "u_i: " << v_0 << " # normalized to v_{T_0}" << "\n";
  file << "T_N: " << neutrals.temperature << "\n";
  file << "v_N: " << neutrals.v_fluid_pll << " # normalized to v_{T_N}" << "\n";
  file.close();
  serialize_2darray(f_i, dir + "/f_i.bin");
  serialize_array(v_pll, dir + "/v_pll.bin");
  serialize_array(v_perp, dir + "/v_perp.bin");

  // store f_N
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> f_N =
      maxwellian_pll_perp_normalised<N_pt_v_pll, N_pt_v_perp>(
          v_pll, v_perp, neutrals.temperature / norm_infos.T_0,
          neutrals.v_fluid_pll / norm_infos.ion_thermal_velocity_T0());
  serialize_2darray(f_N, dir + "/f_N.bin");

  // *******************************************************
  // ***************** Terms computations ******************
  // *******************************************************

  std::cout << std::endl << "### Computation of the term ###" << std::endl;

  // CX for ions
  auto begin_time = std::chrono::system_clock::now();
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_CX_pos;
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_CX_neg;
  ion_cx(S_CX_pos, S_CX_neg, f_i, v_pll, v_perp, neutrals, norm_infos);
  S_CX_pos = ratio_nN_ne * S_CX_pos;
  S_CX_neg = ratio_nN_ne * S_CX_neg;
  auto end_time = std::chrono::system_clock::now();
  auto elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        end_time - begin_time)
                        .count();
  std::cout << "Computation of (df_i/dt)_cx: " << elapsed_ns * 1e-9
            << " seconds" << std::endl;

  // *******************************************************
  // ******************* Verifications *********************
  // *******************************************************

  std::cout << std::endl << "### Verification ###" << std::endl;
  double n_pos = std::abs(density(S_CX_pos, v_pll, v_perp));
  double n_neg = std::abs(density(S_CX_neg, v_pll, v_perp));
  std::cout << "Error in the density: "
            << 200 * (n_neg - n_pos) / (n_pos + n_neg) << "%" << std::endl;
  std::cout << "Pos: " << n_pos << std::endl;
  std::cout << "Neg: " << n_neg << std::endl;

  serialize_2darray(S_CX_neg, dir + "/S_CX_neg.bin");
  serialize_2darray((n_neg / n_pos) * S_CX_pos, dir + "/S_CX_pos.bin");

  return 0;
}
