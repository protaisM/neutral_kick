#include "cross_sections.hpp"
#include "normalisation.hpp"
#include "numpy_like.hpp"
#include "sigma_v.hpp"
#include <array>

int main() {

  constexpr std::size_t N_E = 512;
  constexpr double E_max = 100;
  constexpr double PRECISION = 1e-2;
  constexpr double M_PRECISION = 1e-14;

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
    sigma_beb_via_dsde[i] = trapz_integrate(dsigma, E0_arr);
    avg_error += std::abs(sigma_beb_via_dsde[i] - sigma_beb[i]);
    if (std::abs(sigma_beb_via_dsde[i] + sigma_beb[i]) > 0) {
      avg_rel_error += std::abs(sigma_beb_via_dsde[i] - sigma_beb[i]) /
                       std::abs(sigma_beb_via_dsde[i] + sigma_beb[i]);
    }
  }
  avg_error /= N_E;
  avg_rel_error /= N_E;

  if (!similar(avg_error, 0., M_PRECISION)) {
    throw std::runtime_error("Absolute error too big");
  }
  if (!similar(avg_rel_error, 0., PRECISION)) {
    throw std::runtime_error("Relative error too big");
  }

  Normalisation_infos norm_1;
  norm_1.T_0 = 100;
  norm_1.B_0 = 3;
  norm_1.n_0 = 1e20;
  norm_1.sqrt_mi_me = std::sqrt(1836);
  double first_svi = normalised_sigma_v_iz(sigma_I_beb, 1., norm_1);
  Normalisation_infos norm_2;
  norm_2.T_0 = 1;
  norm_2.B_0 = 3;
  norm_2.n_0 = 1e20;
  norm_2.sqrt_mi_me = std::sqrt(1836);
  double second_svi = normalised_sigma_v_iz(sigma_I_beb, 100., norm_2);
  if (!similar(first_svi, second_svi, M_PRECISION)) {
    throw std::runtime_error("<sv>_i not matching");
  }

  double svcx = norm_1.ion_cyclotron_freq() *
                normalised_sigma_v_cx(sigma_cx, 1., norm_1) / norm_1.n_0;
  if (!similar(svcx * 1e14, 4.7731, PRECISION)) {
    throw std::runtime_error("<sv>_i not matching");
  }
  double svi = norm_1.ion_cyclotron_freq() *
               normalised_sigma_v_iz(sigma_I_beb, 1., norm_1) / norm_1.n_0;
  if (!similar(svi * 1e14, 3.09845, PRECISION)) {
    throw std::runtime_error("<sv>_i not matching");
  }

  return 0;
}
