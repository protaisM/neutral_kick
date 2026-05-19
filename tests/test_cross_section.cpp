#include "cross_sections.hpp"
#include "numpy_like.hpp"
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

  return 0;
}
