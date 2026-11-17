#include <array>
#include <cmath>
#include <iostream>
#include <memory>

#include "distr_fct.hpp"
#include "elec_iz_ej.hpp"
#include "elec_iz_in.hpp"
#include "elec_iz_rad.hpp"
#include "elec_iz_sc.hpp"
#include "gyroaverage.hpp"
#include "normalisation.hpp"
#include "numpy_like.hpp"
#include "sigma_v.hpp"

int main() {

  // *******************************************************
  // ************* To be changed every time ****************
  constexpr std::size_t N_pt_v_pll = 64;
  constexpr std::size_t N_pt_v_perp = 32;
  constexpr std::size_t u_precision = N_pt_v_pll / 2;
  constexpr std::size_t vperp_precision = N_pt_v_perp * 2;
  // *******************************************************

  double ratio_nN_ne = 1.;

  // *******************************************************
  // ******** Deserialization of the computations **********
  // *******************************************************

  std::cout << std::endl << "### Deserialization ###" << std::endl;

  Normalisation_infos normalisation;
  normalisation.deserialize("IZ/normalisation.bin");
  normalisation.serialize("COMP/normalisation.bin");
  Neutrals_Infos neutrals;
  neutrals.deserialize("IZ/neutrals.bin");
  neutrals.serialize("COMP/neutrals.bin");

  std::cout << "You are currently using neutrals with temperature "
            << neutrals.temperature << " and parallel fluid velocity "
            << neutrals.v_fluid_pll << std::endl;
  std::cout << "The normalisation for the plasma is T_0 = " << normalisation.T_0
            << " and the mass ratio is "
            << std::pow(normalisation.sqrt_mi_me, 2) << std::endl;

  std::array<double, N_pt_v_pll> v_pll =
      deserialize_array<N_pt_v_pll>("IZ/v_pll.bin");
  std::array<double, N_pt_v_perp> v_perp =
      deserialize_array<N_pt_v_perp>("IZ/v_perp.bin");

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
  double v_e_min, v_e_max;
  std::cout << std::endl;
  std::cout << "What do you want to scan? (everything is normalised)"
            << std::endl;
  std::cout << "Min electron temperature: ";
  std::cin >> T_e_min;
  std::cout << "Max electron temperature: ";
  std::cin >> T_e_max;
  std::cout << "Min electron velocity: ";
  std::cin >> v_e_min;
  std::cout << "Max electron velocity: ";
  std::cin >> v_e_max;

  constexpr std::size_t N_temp = 50;
  constexpr std::size_t N_vel = 25;

  std::array<double, N_temp> temp_arr = linspace<N_temp>(T_e_min, T_e_max);
  std::array<double, N_vel> vel_arr = linspace<N_vel>(v_e_min, v_e_max);
  serialize_array(temp_arr, "COMP/T_arr.bin");
  serialize_array(vel_arr, "COMP/u_arr.bin");

  // *******************************************************
  // ***************** Terms computations ******************
  // *******************************************************

  std::cout << std::endl
            << "### Computation of the kinetic terms ###" << std::endl;

  std::array<std::array<double, N_vel>, N_temp> kin_density{};
  std::array<std::array<double, N_vel>, N_temp> kin_flux{};
  std::array<std::array<double, N_vel>, N_temp> kin_energy{};

  std::array<std::array<double, N_vel>, N_temp> fluid_density{};
  std::array<std::array<double, N_vel>, N_temp> fluid_flux{};
  std::array<std::array<double, N_vel>, N_temp> fluid_energy{};

  for (std::size_t i_temp = 0; i_temp < N_temp; i_temp++) {
    for (std::size_t i_vel = 0; i_vel < N_vel; i_vel++) {

      double temperature = temp_arr[i_temp];
      double velocity = vel_arr[i_vel];
      std::cout << "Currently doing T_e = " << temperature
                << ", u_e = " << velocity << std::endl;

      GyroDistrFct<N_pt_v_pll, N_pt_v_perp> f_e =
          maxwellian_pll_perp_normalised<N_pt_v_pll, N_pt_v_perp>(
              v_pll, v_perp, temperature, velocity);

      GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_in_e{};
      iz_in->compute_term(S_in_e, f_e, v_pll, v_perp);
      GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_sc_e{};
      iz_sc->compute_term(S_sc_e, f_e, v_pll, v_perp, normalisation, neutrals);
      GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_ej_e{};
      iz_ej->compute_term(S_ej_e, f_e, v_pll, v_perp, normalisation, neutrals);
      GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_rad{};
      elec_iz_rad(S_rad, f_e, v_pll, v_perp, normalisation);

      // *******************************************************
      // ********************** Storage ************************
      // *******************************************************

      double n_in = density(S_in_e, v_pll, v_perp);
      double n_sc = density(S_sc_e, v_pll, v_perp);
      double n_ej = density(S_ej_e, v_pll, v_perp);
      std::cout << "Error in source: " << 100 * std::abs(n_sc - n_in) / n_in
                << "%" << std::endl;
      std::cout << "Error in ejec: " << 100 * std::abs(n_ej - n_in) / n_in
                << "%" << std::endl;

      GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_sd_e =
          (n_in / n_sc) * S_sc_e - S_in_e;

      GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_I_e =
          S_sd_e + (n_in / n_ej) * S_ej_e + S_rad;

      GyroDistrFct<N_pt_v_pll, N_pt_v_perp> new_fe = f_e + S_I_e;

      kin_density[i_temp][i_vel] = density(S_I_e, v_pll, v_perp);
      kin_flux[i_temp][i_vel] = pll_flux(S_I_e, v_pll, v_perp);
      kin_energy[i_temp][i_vel] = energy_density(S_I_e, v_pll, v_perp);
      std::cout << "kin energy = " << kin_energy[i_temp][i_vel] << std::endl;

      fluid_density[i_temp][i_vel] =
          normalised_sigma_v_iz(sigma_I_beb, temperature, normalisation);
      fluid_flux[i_temp][i_vel] =
          -0.5 * velocity *
          normalised_sigma_v_iz(sigma_I_beb, temperature, normalisation);
      fluid_energy[i_temp][i_vel] =
          (-normalised_sigma_v_iz(sigma_I_beb, temperature, normalisation) *
           E_I / normalisation.T_0);
      std::cout << "fluid energy = " << fluid_energy[i_temp][i_vel]
                << std::endl;
    }
  }

  std::cout << "### End of the computations for kinetic terms ###" << std::endl;

  // *******************************************************
  // ******************* Serialization *********************
  // *******************************************************

  serialize_2darray(kin_density, "COMP/kin_density");
  serialize_2darray(kin_flux, "COMP/kin_flux");
  serialize_2darray(kin_energy, "COMP/kin_energy");

  serialize_2darray(fluid_density, "COMP/fluid_density");
  serialize_2darray(fluid_flux, "COMP/fluid_flux");
  serialize_2darray(fluid_energy, "COMP/fluid_energy");

  return 0;
}
