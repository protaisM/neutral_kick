#include <array>
#include <cmath>
#include <filesystem>
#include <iostream>

#include "distr_fct.hpp"
#include "gyroaverage.hpp"
#include "ion_cx.hpp"
#include "normalisation.hpp"
#include "numpy_like.hpp"
#include "sigma_v.hpp"

int main() {

  // *******************************************************
  // ************* To be changed every time ****************
  constexpr std::size_t N_pt_v_pll = 128;
  constexpr std::size_t N_pt_v_perp = 64;
  constexpr double v_max = 6;
  // *******************************************************

  double normalised_n_N = 1.;

  // *******************************************************
  // ************** Input for normalisation ****************
  // *******************************************************

  std::filesystem::create_directories("./CX");

  Normalisation_infos normalisation;
  normalisation.B_0 = 3;
  normalisation.n_0 = 1e20;
  normalisation.sqrt_mi_me = std::sqrt(1836);

  // neutrals
  Neutrals_Infos neutrals;
  std::cout << "Temperature of normalisation plasma [eV]: ";
  std::cin >> normalisation.T_0;
  std::cout << "Temperature of the neutrals [eV] (if 0, assumed to be T_i) :";
  std::cin >> neutrals.temperature;
  bool HOT_NEUTRALS = false;
  if (neutrals.temperature == 0) {
    HOT_NEUTRALS = true;
  }
  std::cout
      << "Parallel fluid velocity of the neutrals (normalised to v_{T_N}): ";
  std::cin >> neutrals.v_fluid_pll;

  std::string dir = "CX/comparison_T0_" + std::to_string(normalisation.T_0) +
                    "_TN_" + std::to_string(neutrals.temperature);
  std::filesystem::create_directories(dir);

  std::array<double, N_pt_v_pll> v_pll = linspace<N_pt_v_pll>(-v_max, v_max);
  std::array<double, N_pt_v_perp> v_perp = linspace<N_pt_v_perp>(0, v_max);
  serialize_array(v_pll, dir + "/v_pll.bin");
  serialize_array(v_perp, dir + "/v_perp.bin");

  // store f_N
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> f_N =
      fill_drifting_maxwellian<N_pt_v_pll, N_pt_v_perp>(
          v_pll, v_perp, neutrals.temperature / normalisation.T_0,
          neutrals.v_fluid_pll);
  serialize_2darray(f_N, dir + "/f_N.bin");
  normalisation.serialize(dir + "/normalisation.bin");
  neutrals.serialize(dir + "/neutrals.bin");

  // *******************************************************
  // ***************** Input for the scan ******************
  // *******************************************************

  double T_e_min, T_e_max;
  double v_e_min, v_e_max;
  std::cout << std::endl;
  std::cout << "What do you want to scan? (everything is normalised)"
            << std::endl;
  std::cout << "Min ion temperature: ";
  std::cin >> T_e_min;
  std::cout << "Max ion temperature: ";
  std::cin >> T_e_max;
  std::cout << "Min ion velocity: ";
  std::cin >> v_e_min;
  std::cout << "Max ion velocity: ";
  std::cin >> v_e_max;

  std::ofstream file(dir + "/input.yaml");
  file << "T_0: " << normalisation.T_0 << "\n";
  file << "T_N: " << neutrals.temperature << "\n";
  file << "T_e_min: " << T_e_min << "\n";
  file << "T_e_max: " << T_e_max << "\n";
  file << "u_e_min: " << v_e_min << "\n";
  file << "u_e_max: " << v_e_max << "\n";
  file.close();

  constexpr std::size_t N_temp = 16;
  constexpr std::size_t N_vel = 16;
  std::array<double, N_temp> temp_arr = linspace<N_temp>(T_e_min, T_e_max);
  std::array<double, N_vel> vel_arr = linspace<N_vel>(v_e_min, v_e_max);
  serialize_array(temp_arr, dir + "/T_arr.bin");
  serialize_array(vel_arr, dir + "/u_arr.bin");

  // *******************************************************
  // ***************** Terms computations ******************
  // *******************************************************

  std::cout << std::endl
            << "### Computation of the kinetic term ###" << std::endl;

  std::array<std::array<double, N_vel>, N_temp> kin_density{};
  std::array<std::array<double, N_vel>, N_temp> kin_flux{};
  std::array<std::array<double, N_vel>, N_temp> kin_energy{};

  std::array<std::array<double, N_vel>, N_temp> fluid_density{};
  std::array<std::array<double, N_vel>, N_temp> fluid_flux{};
  std::array<std::array<double, N_vel>, N_temp> fluid_energy{};

  std::size_t i_term = 0;

  for (std::size_t i_temp = 0; i_temp < N_temp; i_temp++) {
    for (std::size_t i_vel = 0; i_vel < N_vel; i_vel++) {

      double temperature = temp_arr[i_temp];
      if (HOT_NEUTRALS) {
        neutrals.temperature = temperature * normalisation.T_0;
      }
      double velocity = vel_arr[i_vel];

      GyroDistrFct<N_pt_v_pll, N_pt_v_perp> f_i =
          fill_drifting_maxwellian<N_pt_v_pll, N_pt_v_perp>(
              v_pll, v_perp, temperature, velocity);

      GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_CX_pos{};
      GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_CX_neg{};
      ion_cx(S_CX_pos, S_CX_neg, f_i, v_pll, v_perp, neutrals, normalisation);
      S_CX_pos = normalised_n_N * S_CX_pos;
      S_CX_neg = normalised_n_N * S_CX_neg;

      // *******************************************************
      // ******************* Fluid moments *********************
      // *******************************************************

      double n_pos = density(S_CX_pos, v_pll, v_perp);
      double n_neg = density(S_CX_neg, v_pll, v_perp);
      GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_CX =
          (n_neg / n_pos) * S_CX_pos - S_CX_neg;

      kin_density[i_temp][i_vel] = density(S_CX_neg, v_pll, v_perp);
      kin_flux[i_temp][i_vel] = pll_flux(S_CX, v_pll, v_perp);
      kin_energy[i_temp][i_vel] =
          energy(f_i + S_CX, v_pll, v_perp) - energy(f_i, v_pll, v_perp);

      double ratio_vTN_vTi =
          std::sqrt(neutrals.temperature / normalisation.T_0);
      double ratio_vTi_vTN = 1. / ratio_vTN_vTi;
      fluid_density[i_temp][i_vel] =
          normalised_sigma_v_cx(sigma_cx, temperature, normalisation);
      fluid_flux[i_temp][i_vel] =
          normalised_sigma_v_cx(sigma_cx, temperature, normalisation) *
          (ratio_vTi_vTN * neutrals.v_fluid_pll - velocity);
      double E_N = 1.5 * neutrals.temperature / normalisation.T_0 +
                   0.5 * ratio_vTi_vTN * ratio_vTi_vTN * neutrals.v_fluid_pll *
                       neutrals.v_fluid_pll;
      double E_i = 1.5 * temperature + 0.5 * velocity * velocity;
      fluid_energy[i_temp][i_vel] =
          normalised_sigma_v_cx(sigma_cx, temperature, normalisation) *
          (E_N - E_i);

      i_term++;
      std::cout << "Terms computed: " << i_term + 1 << " on " << N_temp * N_vel
                << std::endl;
    }
  }

  std::cout << "### End of the computations for kinetic terms ###" << std::endl;

  // *******************************************************
  // ******************* Serialization *********************
  // *******************************************************

  serialize_2darray(kin_density, dir + "/kin_density.bin");
  serialize_2darray(kin_flux, dir + "/kin_flux.bin");
  serialize_2darray(kin_energy, dir + "/kin_energy.bin");

  serialize_2darray(fluid_density, dir + "/fluid_density.bin");
  serialize_2darray(fluid_flux, dir + "/fluid_flux.bin");
  serialize_2darray(fluid_energy, dir + "/fluid_energy.bin");

  return 0;
}
