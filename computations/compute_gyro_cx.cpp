#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>

#include "distr_fct.hpp"
#include "gyroaverage.hpp"
#include "ion_cx.hpp"
#include "normalisation.hpp"
#include "numpy_like.hpp"

int main() {

  constexpr std::size_t N_pt_v_pll = 128;
  constexpr std::size_t N_pt_v_perp = 64;
  constexpr double v_max = 6;

  double ratio_nN_ne = 1.;

  Normalisation_infos norm_infos;
  norm_infos.B_0 = 3;
  norm_infos.n_0 = 1e20;
  norm_infos.sqrt_mi_me = std::sqrt(1836);

  std::filesystem::create_directories("CX");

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
  serialize_array(v_pll, "CX/v_pll.bin");
  serialize_array(v_perp, "CX/v_perp.bin");

  // ions
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> f_i =
      fill_drifting_maxwellian<N_pt_v_pll, N_pt_v_perp>(v_pll, v_perp, 1., v_0);
  serialize_2darray(f_i, "CX/f_i.bin");

  // store f_N
  GyroDistrFct<N_pt_v_pll, N_pt_v_perp> f_N =
      fill_drifting_maxwellian<N_pt_v_pll, N_pt_v_perp>(
          v_pll, v_perp, neutrals.temperature / norm_infos.T_0,
          neutrals.v_fluid_pll);
  serialize_2darray(f_N, "CX/f_N.bin");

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

  serialize_2darray(S_CX_neg, "CX/S_CX_neg.bin");
  serialize_2darray((n_neg / n_pos) * S_CX_pos, "CX/S_CX_pos.bin");

  return 0;
}
