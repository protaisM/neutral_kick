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
  constexpr double v_max = 6;

  double ratio_nN_ne = 1.;

  Normalisation_infos norm_infos;
  norm_infos.B_0 = 3;
  norm_infos.n_0 = 1e20;
  norm_infos.sqrt_mi_me = std::sqrt(1836);

  // neutrals
  Neutrals_Infos neutrals;

  double v_0;
  std::cout << "Temperature of the plasma: ";
  std::cin >> norm_infos.T_0;
  std::cout << "Any fluid velocity in the parallel direction? ";
  std::cin >> v_0;
  std::cout << "Temperature of the neutrals [eV]: ";
  std::cin >> neutrals.temperature;
  std::cout
      << "Parallel fluid velocity of the neutrals (normalised to v_{T_N}): ";
  std::cin >> neutrals.v_fluid_pll;

  std::cout << "Ion Larmor radius: " << norm_infos.ion_larmor_radius()
            << std::endl;
  std::cout << "Ion cyclotron frequency: " << norm_infos.ion_cyclotron_freq()
            << std::endl;

  std::array<double, N_pt_v_pll> v_pll = linspace<N_pt_v_pll>(-v_max, v_max);
  std::array<double, N_pt_v_perp> v_perp = linspace<N_pt_v_perp>(0, v_max);
  serialize(v_pll, "CX/v_pll");
  serialize(v_perp, "CX/v_perp");

  // ions
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> f_i =
      fill_drifting_maxwellian<N_pt_v_pll, N_pt_v_perp>(v_pll, v_perp, 1., v_0);
  // fill_vth<N_pt_v_pll, N_pt_v_perp>(1., v_pll, v_perp);
  serialize(f_i, "CX/f_i");

  // store f_N
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> f_N{};
  for (unsigned int i = 0; i < N_pt_v_pll; i++) {
    for (unsigned int j = 0; j < N_pt_v_perp; j++) {
      f_N[i][j] = normalised_drifting_maxwellian_gyro(
          v_pll[i], v_perp[j], neutrals.temperature / norm_infos.T_0,
          neutrals.v_fluid_pll);
    }
  }
  serialize(f_N, "CX/f_N");

  // *******************************************************
  // ***************** Terms computations ******************
  // *******************************************************

  std::cout << std::endl << "### Computation of the term ###" << std::endl;

  // CX for ions
  double begin_time = clock();
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_CX_pos;
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> S_CX_neg;
  compute_CX_ion(S_CX_pos, S_CX_neg, f_i, v_pll, v_perp, neutrals, norm_infos,
                 ratio_nN_ne);
  std::cout << "Computation of (df_i/dt)_cx: "
            << float(clock() - begin_time) / CLOCKS_PER_SEC << " seconds"
            << std::endl;

  // *******************************************************
  // ******************* Verifications *********************
  // *******************************************************

  std::cout << std::endl << "### Verification ###" << std::endl;
  std::cout << "Error in the density: "
            << 200 * density(S_CX_pos - S_CX_neg, v_pll, v_perp) /
                   density(S_CX_pos + S_CX_neg, v_pll, v_perp)
            << "%" << std::endl;
  std::cout << "Pos: " << density(S_CX_pos, v_pll, v_perp) << std::endl;
  std::cout << "Neg: " << density(S_CX_neg, v_pll, v_perp) << std::endl;

  serialize(S_CX_neg, "CX/S_CX_neg");
  serialize(density(S_CX_neg, v_pll, v_perp) /
                density(S_CX_pos, v_pll, v_perp) * S_CX_pos,
            "CX/S_CX_pos");

  return 0;
}
