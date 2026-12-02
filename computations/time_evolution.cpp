#include <array>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

#include "distr_fct.hpp"
#include "full_distr_fct.hpp"
#include "neutrals.hpp"
#include "numpy_like.hpp"

int main() {

  constexpr std::size_t N_pt_v_pll = 256;
  constexpr std::size_t N_pt_mu = 128;

  constexpr double v_pll_max = 6;
  constexpr double mu_max = 18;

  constexpr double B_0 = 3;
  constexpr double n_0 = 1e20;
  constexpr double T_0 = 20;
  constexpr double mass_ratio = 1836;

  constexpr double u_pll_N = 0.;
  double T_N;
  double nu_star;

  constexpr double epsilon = 0.3;

  std::array<double, N_pt_v_pll> v_pll_grid =
      linspace<N_pt_v_pll>(-v_pll_max, v_pll_max);
  std::array<double, N_pt_mu> mu_grid = linspace<N_pt_mu>(0, std::sqrt(mu_max));
  for (std::size_t i_mu = 0; i_mu < N_pt_mu; i_mu++) {
    mu_grid[i_mu] = mu_grid[i_mu] * mu_grid[i_mu];
  }

  std::cout << "Neutral temperature: ";
  std::cin >> T_N;
  std::cout << "Nu star: ";
  std::cin >> nu_star;

  Neutrals<N_pt_v_pll, N_pt_mu> neutrals(v_pll_grid, mu_grid, B_0, n_0, T_0,
                                         mass_ratio, T_N, u_pll_N,
                                         1. / (1. - epsilon));

  std::ofstream out;
  out.open("log.log");
  neutrals.precompute_all(out);
  out.close();

  neutrals.serialize();

  std::ofstream param_file("NEUTRALS_" + std::to_string(T_N) + "/input.yaml");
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
  Space_array<N_phi, N_r, N_theta> n_e{};
  Space_array<N_phi, N_r, N_theta> n_i{};
  for (std::size_t i_phi = 0; i_phi < N_phi; i_phi++) {
    for (std::size_t i_r = 0; i_r < N_r; i_r++) {
      for (std::size_t i_theta = 0; i_theta < N_theta; i_theta++) {
        B[i_phi][i_r][i_theta] = 1.;
        n_N[i_phi][i_r][i_theta] = 0.01;
        T_e[i_phi][i_r][i_theta] = 1.;
        T_i[i_phi][i_r][i_theta] = 1.;
        u_e[i_phi][i_r][i_theta] = 0.;
        u_i[i_phi][i_r][i_theta] = 0.;
        n_e[i_phi][i_r][i_theta] = 1.;
        n_i[i_phi][i_r][i_theta] = 1.;
      }
    }
  }

  FullGyroDft<N_phi, N_r, N_theta, N_pt_v_pll, N_pt_mu> f_e =
      n_e * maxwellian_pll_mu_normalised(v_pll_grid, mu_grid, T_e, B, u_e);
  FullGyroDft<N_phi, N_r, N_theta, N_pt_v_pll, N_pt_mu> f_i =
      n_i * maxwellian_pll_mu_normalised(v_pll_grid, mu_grid, T_i, B, u_i);

  constexpr double dt = 0.1;
  constexpr uint nb_iter = 100;
  for (uint i = 0; i < nb_iter; i++) {
    FullGyroDft<N_phi, N_r, N_theta, N_pt_v_pll, N_pt_mu> neutral_source_e{};
    FullGyroDft<N_phi, N_r, N_theta, N_pt_v_pll, N_pt_mu> neutral_source_i{};
    neutrals.compute_sources(neutral_source_e, neutral_source_i, f_e, f_i, B,
                             n_N);

    FullGyroDft<N_phi, N_r, N_theta, N_pt_v_pll, N_pt_mu> coll_source_e =
        nu_star * (equivalent_maxwellian(f_e, v_pll_grid, mu_grid, B) - f_e);
    FullGyroDft<N_phi, N_r, N_theta, N_pt_v_pll, N_pt_mu> coll_source_i =
        nu_star * (equivalent_maxwellian(f_i, v_pll_grid, mu_grid, B) - f_i);

    f_e = f_e + dt * neutral_source_e + dt * coll_source_e;
    f_i = f_i + dt * neutral_source_i + dt * coll_source_i;
    const std::string dir =
        "NEUTRALS_" + std::to_string(T_N) + "/time_" + std::to_string(dt * i);
    std::filesystem::create_directories(dir);
    serialize_2darray(f_e[0][0][0], dir + "/f_e.bin");
    serialize_2darray(f_i[0][0][0], dir + "/f_i.bin");
  }

  return 0;
}
