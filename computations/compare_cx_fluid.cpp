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

  double ratio_nN_ne = 1.;

  // *******************************************************
  // ************** Input for normalisation ****************
  // *******************************************************

  std::filesystem::create_directories("COMP_CX");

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

  std::cout << "Ion Larmor radius: " << normalisation.ion_larmor_radius()
            << std::endl;
  std::cout << "Ion cyclotron frequency: " << normalisation.ion_cyclotron_freq()
            << std::endl;

  std::array<double, N_pt_v_pll> v_pll = linspace<N_pt_v_pll>(-v_max, v_max);
  std::array<double, N_pt_v_perp> v_perp = linspace<N_pt_v_perp>(0, v_max);
  serialize(v_pll, "COMP_CX/v_pll.bin");
  serialize(v_perp, "COMP_CX/v_perp.bin");

  // store f_N
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> f_N =
      fill_drifting_maxwellian<N_pt_v_pll, N_pt_v_perp>(
          v_pll, v_perp, neutrals.temperature / normalisation.T_0,
          neutrals.v_fluid_pll);
  serialize(f_N, "COMP_CX/f_N.bin");
  normalisation.serialize("COMP_CX/normalisation.bin");
  neutrals.serialize("COMP_CX/neutrals.bin");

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

  constexpr std::size_t N_temp = 16;
  constexpr std::size_t N_vel = 16;

  std::array<double, N_temp> temp_arr = linspace<N_temp>(T_e_min, T_e_max);
  std::array<double, N_vel> vel_arr = linspace<N_vel>(v_e_min, v_e_max);
  serialize(temp_arr, "COMP_CX/T_arr.bin");
  serialize(vel_arr, "COMP_CX/u_arr.bin");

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

  for (std::size_t i_temp = 0; i_temp < N_temp; i_temp++) {
    for (std::size_t i_vel = 0; i_vel < N_vel; i_vel++) {

      double temperature = temp_arr[i_temp];
      if (HOT_NEUTRALS) {
        neutrals.temperature = temperature * normalisation.T_0;
      }
      double velocity = vel_arr[i_vel];
      std::cout << "Currently doing T_i = " << temperature
                << ", u_i = " << velocity << std::endl;

      // ions
      GyroDistrFct<N_pt_v_pll, N_pt_v_perp> f_i =
          fill_drifting_maxwellian<N_pt_v_pll, N_pt_v_perp>(
              v_pll, v_perp, temperature, velocity);

      // CX for ions
      GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_CX_pos{};
      GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_CX_neg{};
      ion_cx(S_CX_pos, S_CX_neg, f_i, v_pll, v_perp, neutrals, normalisation);

      // *******************************************************
      // ********************** Storage ************************
      // *******************************************************

      double pos_density = density(S_CX_pos, v_pll, v_perp);
      double neg_density = density(S_CX_neg, v_pll, v_perp);
      std::cout << "Error in density: "
                << 100 * std::abs(pos_density - neg_density) / pos_density
                << "%" << std::endl;

      GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_CX =
          (neg_density / pos_density) * S_CX_pos - S_CX_neg;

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
    }
  }

  std::cout << "### End of the computations for kinetic terms ###" << std::endl;

  // *******************************************************
  // ******************* Serialization *********************
  // *******************************************************

  serialize(kin_density, "COMP_CX/kin_density.bin");
  serialize(kin_flux, "COMP_CX/kin_flux.bin");
  serialize(kin_energy, "COMP_CX/kin_energy.bin");

  serialize(fluid_density, "COMP_CX/fluid_density.bin");
  serialize(fluid_flux, "COMP_CX/fluid_flux.bin");
  serialize(fluid_energy, "COMP_CX/fluid_energy.bin");

  return 0;
}
