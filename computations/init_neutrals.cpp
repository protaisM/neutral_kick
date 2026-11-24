#include <array>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>

#include "distr_fct.hpp"
#include "full_distr_fct.hpp"
#include "neutrals.hpp"
#include "numpy_like.hpp"

int main() {

  constexpr std::size_t N_pt_v_pll = 49;
  constexpr std::size_t N_pt_mu = 24;

  constexpr double v_pll_max = 5;
  constexpr double mu_max = 18;

  constexpr double B_0 = 3;
  constexpr double n_0 = 1e20;
  constexpr double T_0 = 100;
  constexpr double mass_ratio = 1836;

  constexpr double u_pll_N = 0.;

  constexpr double epsilon = 0.3;

  std::array<double, N_pt_v_pll> v_pll_grid =
      linspace<N_pt_v_pll>(-v_pll_max, v_pll_max);
  std::array<double, N_pt_mu> mu_grid = linspace<N_pt_mu>(0, std::sqrt(mu_max));
  for (std::size_t i_mu = 0; i_mu < N_pt_mu; i_mu++) {
    mu_grid[i_mu] = mu_grid[i_mu] * mu_grid[i_mu];
  }

  constexpr std::size_t nb_T_N = 20;
  std::array<double, nb_T_N> T_N_arr = linspace<nb_T_N>(5, 100);
  for (double T_N : T_N_arr) {

    Neutrals<N_pt_v_pll, N_pt_mu> neutrals(v_pll_grid, mu_grid, B_0, n_0, T_0,
                                           mass_ratio, T_N, u_pll_N,
                                           1. / (1. - epsilon));

    std::ofstream out;
    out.open("log.log");
    neutrals.precompute_all(out);
    out.close();

    neutrals.serialize();

    std::string neutral_dir = "NEUTRALS_" + std::to_string(T_N);
    std::ofstream param_file(neutral_dir + "/input.yaml");
    neutrals.output_params(param_file);
    param_file.close();

    std::size_t constexpr N_r = 1;
    std::size_t constexpr N_phi = 1;
    std::size_t constexpr N_theta = 1;

    // magnetic field, neutral density and plasma conditions
    Space_array<N_phi, N_r, N_theta> B{};
    Space_array<N_phi, N_r, N_theta> n_N{};
    Space_array<N_phi, N_r, N_theta> T_e{};
    Space_array<N_phi, N_r, N_theta> u_e{};
    Space_array<N_phi, N_r, N_theta> T_i{};
    Space_array<N_phi, N_r, N_theta> u_i{};
    Space_array<N_phi, N_r, N_theta> n_i{};
    Space_array<N_phi, N_r, N_theta> n_e{};
    for (std::size_t i_phi = 0; i_phi < N_phi; i_phi++) {
      for (std::size_t i_r = 0; i_r < N_r; i_r++) {
        for (std::size_t i_theta = 0; i_theta < N_theta; i_theta++) {
          B[i_phi][i_r][i_theta] = 1.;
          n_N[i_phi][i_r][i_theta] = 1.;
          T_e[i_phi][i_r][i_theta] = 1.;
          T_i[i_phi][i_r][i_theta] = 1.;
          u_e[i_phi][i_r][i_theta] = 0.;
          u_i[i_phi][i_r][i_theta] = 0.;
          n_e[i_phi][i_r][i_theta] = 1.;
          n_i[i_phi][i_r][i_theta] = 1.;
        }
      }
    }

    // both distribution function
    FullGyroDft<N_phi, N_r, N_theta, N_pt_v_pll, N_pt_mu> f_e =
        n_e * maxwellian_pll_mu_normalised(v_pll_grid, mu_grid, T_e, B, u_e);
    FullGyroDft<N_phi, N_r, N_theta, N_pt_v_pll, N_pt_mu> f_i =
        n_i * maxwellian_pll_mu_normalised(v_pll_grid, mu_grid, T_i, B, u_i);

    // actual computation
    FullGyroDft<N_phi, N_r, N_theta, N_pt_v_pll, N_pt_mu> source_e{};
    FullGyroDft<N_phi, N_r, N_theta, N_pt_v_pll, N_pt_mu> source_i{};
    neutrals.compute_sources(source_e, source_i, f_e, f_i, B, n_N, 1.0);

    for (std::size_t i_phi = 0; i_phi < N_phi; i_phi++) {
      for (std::size_t i_r = 0; i_r < N_r; i_r++) {
        for (std::size_t i_theta = 0; i_theta < N_theta; i_theta++) {
          const std::string dir =
              neutral_dir + "/phi_" + std::to_string(i_phi) + "_r_" +
              std::to_string(i_r) + "_theta_" + std::to_string(i_theta);
          std::filesystem::create_directories(dir);
          serialize_2darray(source_e[i_phi][i_r][i_theta], dir + "/S_e.bin");
          serialize_2darray(source_i[i_phi][i_r][i_theta], dir + "/S_i.bin");
          serialize_2darray(f_e[i_phi][i_r][i_theta], dir + "/f_e.bin");
          serialize_2darray(f_i[i_phi][i_r][i_theta], dir + "/f_i.bin");
          std::ofstream fields(dir + "/fields.yaml");
          fields << "B: " << B[i_phi][i_r][i_theta] << std::endl;
          fields << "n_N: " << n_N[i_phi][i_r][i_theta] << std::endl;
          fields << "T_e: " << T_e[i_phi][i_r][i_theta] << std::endl;
          fields << "u_e: " << u_e[i_phi][i_r][i_theta] << std::endl;
          fields << "T_i: " << T_i[i_phi][i_r][i_theta] << std::endl;
          fields << "u_i: " << u_i[i_phi][i_r][i_theta] << std::endl;
        }
      }
    }
  }

  return 0;
}
