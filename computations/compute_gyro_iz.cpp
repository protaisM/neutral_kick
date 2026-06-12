#include <array>
#include <cmath>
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

  constexpr std::size_t N_pt_v_pll = 64 / 2;
  constexpr std::size_t N_pt_v_perp = 32 / 2;

  double ratio_nN_ne = 1.;

  Normalisation_infos norm_infos;
  norm_infos.deserialize("IZ/normalisation");
  Neutrals_Infos neutrals;
  neutrals.deserialize("IZ/neutrals");

  std::cout << "You are currently using neutrals with temperature "
            << neutrals.temperature << " and parallel fluid velocity "
            << neutrals.v_fluid_pll << std::endl;
  std::cout << "The normalisation for the plasma is T_0 = " << norm_infos.T_0
            << " and the mass ratio is " << std::pow(norm_infos.sqrt_mi_me, 2)
            << std::endl;

  double v_0, norm_Te;
  std::cout << "Normalised temperature for electrons: ";
  std::cin >> norm_Te;
  std::cout << "Any fluid velocity in the parallel direction? ";
  std::cin >> v_0;

  std::array<double, N_pt_v_pll> v_pll = deserialize<N_pt_v_pll>("IZ/v_pll");
  std::array<double, N_pt_v_perp> v_perp =
      deserialize<N_pt_v_perp>("IZ/v_perp");

  // electrons
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> f_e =
      fill_drifting_maxwellian<N_pt_v_pll, N_pt_v_perp>(v_pll, v_perp, norm_Te,
                                                        v_0);
  serialize(f_e, "IZ/f_e");

  // *******************************************************
  // ****************** Precomputations ********************
  // *******************************************************

  std::cout << std::endl << "### Precomputations ###" << std::endl;

  // sd_sink for electrons
  std::unique_ptr<Precomputable_sink<N_pt_v_pll, N_pt_v_perp>>
      precomputed_sink =
          std::make_unique<Precomputable_sink<N_pt_v_pll, N_pt_v_perp>>();
  precomputed_sink->deserialize("IZ/G_N_sink");

  // sd_source for electrons
  std::unique_ptr<Precomputable_source<N_pt_v_pll, N_pt_v_perp, 128>>
      precomputed_source = std::make_unique<
          Precomputable_source<N_pt_v_pll, N_pt_v_perp, 128>>();
  precomputed_source->deserialize("IZ/G_N_source");

  // ejec for electrons
  std::unique_ptr<Precomputable_ejec<N_pt_v_pll, N_pt_v_perp, 64>>
      precomputed_ejec =
          std::make_unique<Precomputable_ejec<N_pt_v_pll, N_pt_v_perp, 64>>();
  precomputed_ejec->deserialize("IZ/G_N_ejec");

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
  serialize(S_sink_e, "IZ/S_sink_e");

  // sd_source for electrons
  begin_time = clock();
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_source_e;
  compute_source_elec(S_source_e, *precomputed_source, f_e, v_pll, v_perp,
                      ratio_nN_ne);
  std::cout << "Computation of (df_e/dt)_source: "
            << float(clock() - begin_time) / CLOCKS_PER_SEC << " seconds"
            << std::endl;
  serialize(S_source_e, "IZ/S_source_e");

  // ejec for electrons
  begin_time = clock();
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_ejec_e;
  compute_ejec_elec(S_ejec_e, *precomputed_ejec, f_e, v_pll, v_perp,
                    ratio_nN_ne);
  std::cout << "Computation of (df_e/dt)_ejec: "
            << float(clock() - begin_time) / CLOCKS_PER_SEC << " seconds"
            << std::endl;
  serialize(S_ejec_e, "IZ/S_ejec_e");

  // *******************************************************
  // ******************* Verifications *********************
  // *******************************************************

  std::cout << std::endl << "### Verification ###" << std::endl;

  double sink_density = density(S_sink_e, v_pll, v_perp);
  double source_density = density(S_source_e, v_pll, v_perp);
  double ejec_density = density(S_ejec_e, v_pll, v_perp);

  std::cout << "Sink density: " << density(S_sink_e, v_pll, v_perp)
            << std::endl;
  std::cout << "Source density: " << density(S_source_e, v_pll, v_perp)
            << std::endl;
  std::cout << "Ejec density: " << density(S_ejec_e, v_pll, v_perp)
            << std::endl;
  std::cout << "Error in source: "
            << 100 * std::abs(source_density - sink_density) / sink_density
            << "%" << std::endl;
  std::cout << "Error in ejec: "
            << 100 * std::abs(ejec_density - sink_density) / sink_density << "%"
            << std::endl;

  return 0;
}
