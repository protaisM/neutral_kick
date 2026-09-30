#include <array>
#include <cmath>
#include <iostream>
#include <memory>

#include "distr_fct.hpp"
#include "elec_iz_ej.hpp"
#include "elec_iz_in.hpp"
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
  constexpr std::size_t precision = 128;
  // *******************************************************

  double ratio_nN_ne = 1.;

  // *******************************************************
  // ******** Deserialization of the computations **********
  // *******************************************************

  std::cout << std::endl << "### Deserialization ###" << std::endl;

  Normalisation_infos norm_infos;
  norm_infos.deserialize("IZ/normalisation.bin");
  norm_infos.serialize("COMP/normalisation.bin");
  Neutrals_Infos neutrals;
  neutrals.deserialize("IZ/neutrals.bin");
  neutrals.serialize("COMP/neutrals.bin");

  std::cout << "You are currently using neutrals with temperature "
            << neutrals.temperature << " and parallel fluid velocity "
            << neutrals.v_fluid_pll << std::endl;
  std::cout << "The normalisation for the plasma is T_0 = " << norm_infos.T_0
            << " and the mass ratio is " << std::pow(norm_infos.sqrt_mi_me, 2)
            << std::endl;

  std::array<double, N_pt_v_pll> v_pll = deserialize<N_pt_v_pll>("IZ/v_pll.bin");
  std::array<double, N_pt_v_perp> v_perp =
      deserialize<N_pt_v_perp>("IZ/v_perp.bin");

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
  serialize(temp_arr, "COMP/T_arr.bin");
  serialize(vel_arr, "COMP/u_arr.bin");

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

      // electrons
      GyroDistrFct<N_pt_v_pll, N_pt_v_perp> f_e =
          fill_drifting_maxwellian<N_pt_v_pll, N_pt_v_perp>(
              v_pll, v_perp, temperature, velocity);

      // sd_sink for electrons
      GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_sink_e;
      compute_sink_elec(S_sink_e, *precomputed_sink, f_e, ratio_nN_ne);

      // sd_source for electrons
      GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_source_e;
      compute_source_elec(S_source_e, *precomputed_source, f_e, v_pll, v_perp,
                          ratio_nN_ne, norm_infos);

      // ejec for electrons
      GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_ejec_e;
      compute_ejec_elec(S_ejec_e, *precomputed_ejec, f_e, v_pll, v_perp,
                        ratio_nN_ne);

      // *******************************************************
      // ********************** Storage ************************
      // *******************************************************

      double sink_density = density(S_sink_e, v_pll, v_perp);
      double source_density = density(S_source_e, v_pll, v_perp);
      double ejec_density = density(S_ejec_e, v_pll, v_perp);
      std::cout << "Error in source: "
                << 100 * std::abs(source_density - sink_density) / sink_density
                << "%" << std::endl;
      std::cout << "Error in ejec: "
                << 100 * std::abs(ejec_density - sink_density) / sink_density
                << "%" << std::endl;

      GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_sd_e =
          (sink_density / source_density) * S_source_e - S_sink_e;

      GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_I_e =
          S_sd_e + (sink_density / ejec_density) * S_ejec_e;

      GyroDistrFct<N_pt_v_pll, N_pt_v_perp> new_fe = f_e + S_I_e;

      kin_density[i_temp][i_vel] = density(S_I_e, v_pll, v_perp);
      kin_flux[i_temp][i_vel] = pll_flux(S_I_e, v_pll, v_perp);
      kin_energy[i_temp][i_vel] = energy_density(S_I_e, v_pll, v_perp);
      std::cout << "kin energy = " << kin_energy[i_temp][i_vel] << std::endl;

      fluid_density[i_temp][i_vel] =
          normalised_sigma_v_iz(sigma_I_beb, temperature, norm_infos);
      fluid_flux[i_temp][i_vel] =
          -0.5 * velocity *
          normalised_sigma_v_iz(sigma_I_beb, temperature, norm_infos);
      fluid_energy[i_temp][i_vel] =
          (-normalised_sigma_v_iz(sigma_I_beb, temperature, norm_infos) * E_I /
           norm_infos.T_0);
      std::cout << "fluid energy = " << fluid_energy[i_temp][i_vel]
                << std::endl;
    }
  }

  std::cout << "### End of the computations for kinetic terms ###" << std::endl;

  // *******************************************************
  // ******************* Serialization *********************
  // *******************************************************

  serialize(kin_density, "COMP/kin_density");
  serialize(kin_flux, "COMP/kin_flux");
  serialize(kin_energy, "COMP/kin_energy");

  serialize(fluid_density, "COMP/fluid_density");
  serialize(fluid_flux, "COMP/fluid_flux");
  serialize(fluid_energy, "COMP/fluid_energy");

  return 0;
}
