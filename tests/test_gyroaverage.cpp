#include <array>
#include <iostream>
#include <memory>

#include "gyroaverage.hpp"
#include "ion_terms.hpp"
#include "numpy_like.hpp"

int main() {

  constexpr std::size_t N_pt_v_pll = 256;
  constexpr std::size_t N_pt_v_perp = 256;
  constexpr double v_max = 4;

  constexpr std::size_t N_pt_deltav = N_pt_v_pll;

  std::array<double, N_pt_v_pll> v_pll = linspace<N_pt_v_pll>(-v_max, v_max);
  std::array<double, N_pt_v_perp> v_perp = linspace<N_pt_v_perp>(0, v_max);

  std::array<double, N_pt_deltav> full_diff_vpll =
      linspace<N_pt_deltav>(-2 * v_max, 2 * v_max);

  const clock_t begin_time = clock();
  std::unique_ptr<Precomputed_GyroAvg<N_pt_deltav, N_pt_v_perp>> G_CX =
      std::make_unique<Precomputed_GyroAvg<N_pt_deltav, N_pt_v_perp>>();
  // compute_G_CX(*G_CX, full_diff_vpll, v_perp, 1.);
  std::cout << "Term computed in "
            << float(clock() - begin_time) / CLOCKS_PER_SEC << " seconds"
            << std::endl;

  serialize(*G_CX, "G_CX");
  serialize(full_diff_vpll, "delta_vpll");
  serialize(v_pll, "v_pll");
  serialize(v_perp, "v_perp");

  return 0;
}
