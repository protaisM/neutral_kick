#include "cross_sections.hpp"
#include "normalisation.hpp"
#include "numpy_like.hpp"
#include "sigma_v.hpp"
#include <array>
#include <iostream>

int main() {

  constexpr std::size_t N_E = 256;
  constexpr double E_max = 100;

  std::array<double, N_E> E0_arr = linspace<N_E>(0, E_max);
  std::array<double, N_E> sigma_beb{};
  std::array<double, N_E> sigma_beb_via_dsde{};

  double avg_error = 0;
  double avg_rel_error = 0;
  for (unsigned int i = 0; i < N_E; i++) {
    sigma_beb[i] = sigma_I_beb(E0_arr[i]);
    std::array<double, N_E> dsigma{};

    for (unsigned int j = 0; j < N_E; j++) {
      dsigma[j] = dsde_beb(E0_arr[i], E0_arr[j]);
    }
    sigma_beb_via_dsde[i] = integrate(dsigma, E0_arr);
    avg_error += std::abs(sigma_beb_via_dsde[i] - sigma_beb[i]);
    if (std::abs(sigma_beb_via_dsde[i] + sigma_beb[i]) > 0) {
      avg_rel_error += std::abs(sigma_beb_via_dsde[i] - sigma_beb[i]) /
                       std::abs(sigma_beb_via_dsde[i] + sigma_beb[i]);
    }
  }
  avg_error /= N_E;
  avg_rel_error /= N_E;
  std::cout << "Average of absolute error: " << avg_error << std::endl;
  std::cout << "Average of relative error: " << avg_rel_error << std::endl;

  serialize(E0_arr, "E_arr");
  serialize(sigma_beb, "sigma_beb");
  serialize(sigma_beb_via_dsde, "sigma_beb_comp");

  std::array<std::array<double, N_E>, N_E> dsde_at_Eej{};

  for (unsigned int i = 0; i < N_E; i++) {
    double Eej = E0_arr[i];
    for (unsigned int j = 0; j < N_E; j++) {
      double E0 = E0_arr[j];
      dsde_at_Eej[i][j] = dsde_beb(E0, E0 - Eej - E_I);
    }
  }
  serialize(flatten(dsde_at_Eej), "dsde");

  constexpr std::size_t N_lsd = 50;
  std::array<std::array<double, N_lsd>, N_E> dsde_in_lsd{};
  std::array<std::array<double, N_lsd>, N_E> lsd_arr{};

  for (unsigned int i = 0; i < N_E; i++) {
    double Esc = E0_arr[i];
    double lambda_min = 1.;
    lambda_min = std::sqrt(std::max((Esc + E_I) / Esc, 0.));
    double lambda_max = std::sqrt(std::max((2 * Esc + E_I) / Esc, 0.));
    lsd_arr[i] = linspace<N_lsd>(lambda_min, lambda_max);

    for (unsigned int j = 0; j < N_lsd; j++) {
      double lsd = lsd_arr[i][j];
      dsde_in_lsd[i][j] = lsd * lsd * lsd * std::pow(2 * Esc, 3. / 2.) *
                          dsde_beb(lsd * lsd * Esc, Esc);
    }
  }
  serialize(flatten(dsde_in_lsd), "dsde_lsd");
  serialize(flatten(lsd_arr), "lsd_arr");

  Normalisation_infos norm;
  norm.T_0 = 100;
  norm.B_0 = 3;
  norm.n_0 = 1e20;
  norm.sqrt_mi_me = std::sqrt(1836);
  std::cout << "Denormalised sv_cx"
            << norm.ion_cyclotron_freq() *
                   normalised_sigma_v_cx(sigma_cx, 1., norm) / norm.n_0
            << std::endl;
  std::cout << "Denormalised sv_I"
            << norm.ion_cyclotron_freq() *
                   normalised_sigma_v_iz(sigma_I_beb, 1., norm) / norm.n_0
            << std::endl;
  std::cout << "Normalised sv_I" << normalised_sigma_v_iz(sigma_I_beb, 1., norm)
            << std::endl;
  norm.T_0 = 1;
  norm.B_0 = 3;
  norm.n_0 = 1e20;
  norm.sqrt_mi_me = std::sqrt(1836);
  std::cout << "Normalised sv_I"
            << normalised_sigma_v_iz(sigma_I_beb, 100., norm) << std::endl;

  return 0;
}
