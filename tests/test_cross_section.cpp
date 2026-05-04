#include "cross_sections.hpp"
#include "numpy_like.hpp"
#include <array>

int main() {

  constexpr std::size_t N_E = 256;
  constexpr double E_max = 100;

  std::array<double, N_E> E0_arr = linspace<N_E>(0, E_max);
  std::array<double, N_E> sigma_beb{};
  std::array<double, N_E> sigma_beb_via_dsde{};

  for (unsigned int i = 0; i < N_E; i++) {
    sigma_beb[i] = sigma_I_beb(E0_arr[i]);
    std::array<double, N_E> dsigma{};

    for (unsigned int j = 0; j < N_E; j++) {
      dsigma[j] = dsde_beb(E0_arr[i], E0_arr[j]);
    }
    sigma_beb_via_dsde[i] = integrate(dsigma, E0_arr);
  }

  serialize(E0_arr, "E_arr");
  serialize(sigma_beb, "sigma_beb");
  serialize(sigma_beb_via_dsde, "sigma_beb_comp");

  return 0;
}
