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
  constexpr double v_max = 4;

  Normalisation_infos norm_infos;
  norm_infos.B_0 = 3;
  norm_infos.n_0 = 1e20;
  norm_infos.sqrt_mi_me = std::sqrt(1836);

  double TN, v_0;
  std::cout << "Temperature of the plasma: ";
  std::cin >> norm_infos.T_0;
  std::cout << "Any fluid velocity in the parallel direction? ";
  std::cin >> v_0;
  std::cout << "Temperature of the neutrals: ";
  std::cin >> TN;

  std::cout << "Ion Larmor radius: " << norm_infos.ion_larmor_radius()
            << std::endl;
  std::cout << "Ion cyclotron frequency: " << norm_infos.ion_cyclotron_freq()
            << std::endl;

  std::array<double, N_pt_v_pll> v_pll = linspace<N_pt_v_pll>(-v_max, v_max);
  std::array<double, N_pt_v_perp> v_perp = linspace<N_pt_v_perp>(0, v_max);
  serialize(v_pll, "IZ/v_pll");
  serialize(v_perp, "IZ/v_perp");

  // electrons
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> f_e =
      fill_drifting_maxwellian<N_pt_v_pll, N_pt_v_perp>(v_pll, v_perp, 1., v_0);
  serialize(f_e, "IZ/f_e");

  // neutrals
  Neutrals_Infos neutrals;
  neutrals.temperature = TN / norm_infos.T_0;
  neutrals.v_fluid_pll = 0.0;
  neutrals.norm_density = .1;

  // store f_N
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> f_N{};
  for (unsigned int i = 0; i < N_pt_v_pll; i++) {
    for (unsigned int j = 0; j < N_pt_v_perp; j++) {
      f_N[i][j] = normalised_drifting_maxwellian_gyro(
          v_pll[i], v_perp[j], neutrals.temperature, neutrals.v_fluid_pll);
    }
  }
  serialize(f_N, "IZ/f_N");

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
  std::unique_ptr<Precomputable_source<N_pt_v_pll, N_pt_v_perp, 10>>
      precomputed_source =
          std::make_unique<Precomputable_source<N_pt_v_pll, N_pt_v_perp, 10>>();
  precomputed_source->deserialize("IZ/G_N_source");

  // ejec for electrons
  std::unique_ptr<Precomputable_ejec<N_pt_v_pll, N_pt_v_perp, 32>>
      precomputed_ejec =
          std::make_unique<Precomputable_ejec<N_pt_v_pll, N_pt_v_perp, 32>>();
  precomputed_ejec->deserialize("IZ/G_N_ejec");

  // *******************************************************
  // ***************** Terms computations ******************
  // *******************************************************

  std::cout << std::endl << "### Computation of the terms ###" << std::endl;

  // sd_sink for electrons
  double begin_time = clock();
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_sink_e;
  compute_sink_elec(S_sink_e, *precomputed_sink, f_e, neutrals.norm_density);
  std::cout << "Computation of (df_e/dt)_sink: "
            << float(clock() - begin_time) / CLOCKS_PER_SEC << " seconds"
            << std::endl;
  serialize(S_sink_e, "IZ/S_sink_e");

  // sd_source for electrons
  begin_time = clock();
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_source_e;
  compute_source_elec(S_source_e, *precomputed_source, f_e, v_pll, v_perp,
                      neutrals.norm_density);
  std::cout << "Computation of (df_e/dt)_source: "
            << float(clock() - begin_time) / CLOCKS_PER_SEC << " seconds"
            << std::endl;
  serialize(S_source_e, "IZ/S_source_e");

  // ejec for electrons
  begin_time = clock();
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_ejec_e;
  compute_ejec_elec(S_ejec_e, *precomputed_ejec, f_e, v_pll, v_perp,
                    neutrals.norm_density);
  std::cout << "Computation of (df_e/dt)_ejec: "
            << float(clock() - begin_time) / CLOCKS_PER_SEC << " seconds"
            << std::endl;
  serialize(S_ejec_e, "IZ/S_ejec_e");

  // ions, for the moment it's wrong
  // GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_I_i;
  // compute_I_ion(S_I_i, f_e, neutrals, v_pll, v_perp, *G_I);
  // serialize(S_I_i, "S_I_i");

  // *******************************************************
  // ******************* Verifications *********************
  // *******************************************************

  std::cout << std::endl << "### Verification ###" << std::endl;

  std::cout << "Sink density: " << density(S_sink_e, v_pll, v_perp)
            << std::endl;
  std::cout << "Source density: " << density(S_source_e, v_pll, v_perp)
            << std::endl;
  std::cout << "Ejec density: " << density(S_ejec_e, v_pll, v_perp)
            << std::endl;

  return 0;
}
