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

  constexpr std::size_t N_pt_v_pll = 128;
  constexpr std::size_t N_pt_v_perp = 64;
  constexpr double v_max = 4;

  Normalisation_infos norm_infos;
  norm_infos.B_0 = 30;
  norm_infos.n_0 = 1e20;
  norm_infos.sqrt_mi_me = std::sqrt(1836);

  double TN, v_0;
  std::cout << "Temperature of the plasma: ";
  std::cin >> norm_infos.T_0;
  std::cout << "Any fluid velocity in the parallel direction? ";
  std::cin >> v_0;
  std::cout << "Temperature of the neutrals: ";
  std::cin >> TN;
  std::cout << norm_infos.ion_larmor_radius() << std::endl;

  std::array<double, N_pt_v_pll> v_pll = linspace<N_pt_v_pll>(-v_max, v_max);
  std::array<double, N_pt_v_perp> v_perp = linspace<N_pt_v_perp>(0, v_max);
  serialize(v_pll, "v_pll");
  serialize(v_perp, "v_perp");

  // plasma
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> f_i =
      fill_drifting_maxwellian<N_pt_v_pll, N_pt_v_perp>(v_pll, v_perp, 1., v_0);
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> f_e =
      fill_drifting_maxwellian<N_pt_v_pll, N_pt_v_perp>(v_pll, v_perp, 1., v_0);
  serialize(f_i, "f_i");
  serialize(f_e, "f_e");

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
  serialize(f_N, "f_N");

  // *******************************************************
  // ****************** Precomputations ********************
  // *******************************************************

  std::cout << std::endl << "### Precomputations ###" << std::endl;

  // CX for ions
  double begin_time = clock();
  std::unique_ptr<Precomputed_GyroAvg<N_pt_v_pll, N_pt_v_perp>> G_CX =
      std::make_unique<Precomputed_GyroAvg<N_pt_v_pll, N_pt_v_perp>>();
  compute_G_CX(*G_CX, v_pll, v_perp, norm_infos);
  std::cout << "Precomputation of G_CX: "
            << float(clock() - begin_time) / CLOCKS_PER_SEC << " seconds"
            << std::endl;

  // *******************************************************
  // ***************** Terms computations ******************
  // *******************************************************

  std::cout << std::endl << "### Computation of the terms ###" << std::endl;

  // CX for ions
  begin_time = clock();
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_CX_pos;
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_CX_neg;
  compute_CX_ion(S_CX_pos, S_CX_neg, f_i, neutrals, v_pll, v_perp, *G_CX);
  std::cout << "Computation of (df_i/dt)_cx: "
            << float(clock() - begin_time) / CLOCKS_PER_SEC << " seconds"
            << std::endl;
  serialize(S_CX_pos, "S_CX_pos");
  serialize(S_CX_neg, "S_CX_neg");

  // *******************************************************
  // ******************* Verifications *********************
  // *******************************************************

  std::cout << std::endl << "### Verification ###" << std::endl;

  std::cout << "Density for CX: "
            << density(S_CX_pos, v_pll, v_perp) -
                   density(S_CX_neg, v_pll, v_perp)
            << std::endl;

  return 0;
}
