#include <array>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>

#include "cross_sections.hpp"
#include "dressing.hpp"
#include "normalisation.hpp"
#include "numpy_like.hpp"
#include "sigma_v.hpp"

int main() {

  constexpr double PRECISION = 1e-5;

  Normalisation_infos norm;
  norm.B_0 = 3;
  norm.n_0 = 1e20;
  norm.sqrt_mi_me = std::sqrt(1836.);
  norm.T_0 = 20;

  double D_n = density_dressing(1., 1., norm);
  double D_E = energy_dressing(1., 1., norm);
  assert(similar(D_n, 1.82124, PRECISION));
  assert(similar(D_E, 5.36879, PRECISION));

  const double ground_state_sv = normalised_sigma_v_iz(sigma_I_beb, 1., norm);
  const double ADAS_sv = normalized_ADAS_sv_iz(1., 1., norm);
  assert(similar(ground_state_sv, 0.004520721397056802, PRECISION));
  assert(similar(ADAS_sv, 0.008232274610046776, PRECISION));

  const double ground_state_Esv =
      Delta_E_1_3 * normalised_sigma_v_iz(sigma_exc_1_3, 1., norm) / norm.T_0;
  const double ADAS_Esv = normalized_ADAS_Esv_iz(1., 1., norm);
  assert(similar(ground_state_Esv, 0.000520499, PRECISION));
  assert(similar(ADAS_Esv, 0.00279445, PRECISION));

  return 0;
}
