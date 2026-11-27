#include <array>
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

#include "distr_fct.hpp"
#include "full_distr_fct.hpp"
#include "numpy_like.hpp"

int main() {
  constexpr double M_PRECISION = 1e-14;
  constexpr std::size_t N_pt_v_pll = 256;
  constexpr std::size_t N_pt_v_perp = 128;
  constexpr std::size_t N_pt_mu = 128;
  constexpr double v_max = 8;
  std::array<double, N_pt_v_pll> v_pll_arr =
      linspace<N_pt_v_pll>(-v_max, v_max);

  {
    constexpr double PRECISION = 1e-3;
    constexpr double REL_PRECISION = 1e-2;
    std::array<double, N_pt_v_perp> v_perp_arr =
        linspace<N_pt_v_perp>(0, v_max);

    double const temp_f = 2.;
    double const u_pll_f = 0.5;
    GyroDistrFct<N_pt_v_pll, N_pt_v_perp> f =
        maxwellian_pll_perp_normalised(v_pll_arr, v_perp_arr, temp_f, u_pll_f);
    double const temp_g = 1.;
    GyroDistrFct<N_pt_v_pll, N_pt_v_perp> g =
        maxwellian_pll_perp_normalised(v_pll_arr, v_perp_arr, temp_g);

    std::cout << "### Density cheks ###" << std::endl;
    assert(similar(density(f, v_pll_arr, v_perp_arr), 1., PRECISION));
    assert(similar(density(g, v_pll_arr, v_perp_arr), 1., PRECISION));
    assert(similar(density(f, v_pll_arr, v_perp_arr) +
                       density(g, v_pll_arr, v_perp_arr),
                   density(f + g, v_pll_arr, v_perp_arr), M_PRECISION));
    assert(similar(density(f - g, v_pll_arr, v_perp_arr), 0., PRECISION));
    std::cout << "passed" << std::endl;

    std::cout << "### Fluid velocity checks ###" << std::endl;
    assert(similar(pll_fluid_velocity(f, v_pll_arr, v_perp_arr), u_pll_f,
                   PRECISION));
    assert(
        similar(pll_fluid_velocity(g, v_pll_arr, v_perp_arr), 0., PRECISION));
    assert(similar(pll_fluid_velocity(f + g, v_pll_arr, v_perp_arr),
                   0.5 * (pll_fluid_velocity(f, v_pll_arr, v_perp_arr) +
                          pll_fluid_velocity(g, v_pll_arr, v_perp_arr)),
                   PRECISION));
    std::cout << "passed" << std::endl;

    std::cout << "### Energy checks ###" << std::endl;
    assert(similar(energy(f, v_pll_arr, v_perp_arr),
                   0.5 * u_pll_f * u_pll_f + 1.5 * temp_f, PRECISION));
    assert(similar(energy(g, v_pll_arr, v_perp_arr), 1.5 * temp_g, PRECISION));
    assert(similar(energy(f + g, v_pll_arr, v_perp_arr),
                   0.5 * (energy(f, v_pll_arr, v_perp_arr) +
                          energy(g, v_pll_arr, v_perp_arr)),
                   PRECISION));
    std::cout << "passed" << std::endl;

    // test of interpolation
    double avg_error = 0;
    double avg_rel_error = 0;
    unsigned int nb_pts = 0;
    for (double w_perp = 0; w_perp < v_max; w_perp += 0.01) {
      for (double w_pll = -v_max; w_pll < v_max; w_pll += 0.01) {
        nb_pts++;
        double interpolated =
            interp_2d(f, v_pll_arr, v_perp_arr, w_pll, w_perp);
        double real =
            _maxwellian_pll_perp_normalised(w_pll, w_perp, temp_f, u_pll_f);
        avg_error += std::abs(interpolated - real);
        if (std::abs(interpolated + real) > 0) {
          avg_rel_error +=
              std::abs(interpolated - real) / std::abs(interpolated + real);
        }
      }
    }
    avg_error /= nb_pts;
    avg_rel_error /= nb_pts;
    std::cout << "### Interpolation checks ###" << std::endl;
    assert(similar(avg_error, 0., PRECISION));
    assert(similar(avg_rel_error, 0., REL_PRECISION));
    std::cout << "passed" << std::endl;

    // test of maxwellian
    double thermal_ratio = 2;
    double temperature_ratio = 1 / (thermal_ratio * thermal_ratio);
    double fluid_pll = 0.5;
    double cum_error = 0;
    for (std::size_t i_vpll = 0; i_vpll < N_pt_v_pll; i_vpll++) {
      double v_pll = v_pll_arr[i_vpll];
      for (std::size_t i_vperp = 0; i_vperp < N_pt_v_perp; i_vperp++) {
        double v_perp = v_perp_arr[i_vperp];
        double first = std::pow(thermal_ratio, 3) *
                       _maxwellian_pll_perp_normalised(v_pll * thermal_ratio,
                                                       v_perp * thermal_ratio,
                                                       1.0, fluid_pll);
        double second = _maxwellian_pll_perp_normalised(
            v_pll, v_perp, temperature_ratio, fluid_pll / thermal_ratio);
        cum_error += std::abs(first - second);
      }
    }
    std::cout << "### Maxwellians checks ###" << std::endl;
    assert(similar(cum_error, 0., PRECISION));
    std::cout << "passed" << std::endl;
  }

  {
    constexpr double PRECISION = 1e-2;
    constexpr double H_PRECISION = 1e-4;
    // testing maxwellians in mu and in v_perp behave similarly
    std::cout << "### Maxwellians checks (mu and v_perp) ###" << std::endl;
    const double B = 1.25;
    const double T0 = 1.2;
    const double u0 = 0.5;

    // construct both grids
    std::array<double, N_pt_mu> mu_grid = linspace<N_pt_mu>(0, std::sqrt(36));
    for (std::size_t i_mu = 0; i_mu < N_pt_mu; i_mu++) {
      mu_grid[i_mu] *= mu_grid[i_mu];
    }
    std::array<double, N_pt_v_perp> v_perp_arr =
        linspace<N_pt_v_perp>(0, std::sqrt(2 * B * mu_grid.back()));

    // construct both Maxwellians
    GyroDistrFct<N_pt_v_pll, N_pt_mu> f_mu =
        maxwellian_pll_mu_normalised(v_pll_arr, mu_grid, T0, B, u0);
    GyroDistrFct<N_pt_v_pll, N_pt_v_perp> f_vperp =
        maxwellian_pll_perp_normalised(v_pll_arr, v_perp_arr, T0, u0);

    const double n_mu = density_mu(f_mu, v_pll_arr, mu_grid, B);
    const double n_vperp = density(f_vperp, v_pll_arr, v_perp_arr);
    assert(similar(n_mu, 1., PRECISION));
    assert(similar(n_vperp, 1., PRECISION));
    assert(similar(n_mu, n_vperp, PRECISION));

    const double u_mu = pll_fluid_velocity_mu(f_mu, v_pll_arr, mu_grid, B);
    const double u_vperp = pll_fluid_velocity(f_vperp, v_pll_arr, v_perp_arr);
    assert(similar(u_mu, u0, PRECISION));
    assert(similar(u_vperp, u0, PRECISION));
    assert(similar(u_mu, u_vperp, PRECISION));

    const double E_mu = energy_density_mu(f_mu, v_pll_arr, mu_grid, B);
    const double E_vperp = energy_density(f_vperp, v_pll_arr, v_perp_arr);
    assert(similar(E_mu, 1.5 * T0 + 0.5 * u0 * u0, PRECISION));
    assert(similar(E_vperp, 1.5 * T0 + 0.5 * u0 * u0, PRECISION));
    assert(similar(E_mu, E_vperp, PRECISION));

    const double e_mu = energy_mu(f_mu, v_pll_arr, mu_grid, B);
    const double e_vperp = energy(f_vperp, v_pll_arr, v_perp_arr);
    assert(similar(e_mu, 1.5 * T0 + 0.5 * u0 * u0, PRECISION));
    assert(similar(e_vperp, 1.5 * T0 + 0.5 * u0 * u0, PRECISION));
    assert(similar(e_mu, e_vperp, PRECISION));

    const double T_mu = temperature_mu(f_mu, v_pll_arr, mu_grid, B);
    const double T_vperp = temperature(f_vperp, v_pll_arr, v_perp_arr);
    assert(similar(T_mu, T0, PRECISION));
    assert(similar(T_vperp, T0, PRECISION));
    assert(similar(T_mu, T_vperp, PRECISION));

    // check initialisation
    std::size_t constexpr N_r = 2;
    std::size_t constexpr N_phi = 2;
    std::size_t constexpr N_theta = 2;

    // magnetic field and neutral density
    Space_array<N_phi, N_r, N_theta> B_field{};
    Space_array<N_phi, N_r, N_theta> T{};
    Space_array<N_phi, N_r, N_theta> u{};
    for (std::size_t i_phi = 0; i_phi < N_phi; i_phi++) {
      for (std::size_t i_r = 0; i_r < N_r; i_r++) {
        for (std::size_t i_theta = 0; i_theta < N_theta; i_theta++) {
          B_field[i_phi][i_r][i_theta] = 1 + i_phi + 2 * i_r + 4 * i_theta;
          T[i_phi][i_r][i_theta] = 1 + 1. / (B_field[i_phi][i_r][i_theta] + 1);
          u[i_phi][i_r][i_theta] = 0.1 * i_phi;
        }
      }
    }

    FullGyroDft<N_phi, N_r, N_theta, N_pt_v_pll, N_pt_mu> f_e =
        maxwellian_pll_mu_normalised(v_pll_arr, mu_grid, T, B_field, u);
    Space_array<N_phi, N_r, N_theta> T_bis =
        temperature(f_e, v_pll_arr, mu_grid, B_field);
    Space_array<N_phi, N_r, N_theta> u_bis =
        pll_fluid_velocity(f_e, v_pll_arr, mu_grid, B_field);
    for (std::size_t i_phi = 0; i_phi < N_phi; i_phi++) {
      for (std::size_t i_r = 0; i_r < N_r; i_r++) {
        for (std::size_t i_theta = 0; i_theta < N_theta; i_theta++) {
          assert(similar(T[i_phi][i_r][i_theta], T_bis[i_phi][i_r][i_theta],
                         PRECISION));
          assert(similar(u[i_phi][i_r][i_theta], u_bis[i_phi][i_r][i_theta],
                         H_PRECISION));
        }
      }
    }

    FullGyroDft<N_phi, N_r, N_theta, N_pt_v_pll, N_pt_mu> f_e_bis =
        equivalent_maxwellian(f_e, v_pll_arr, mu_grid, B_field);
    for (std::size_t i_phi = 0; i_phi < N_phi; i_phi++) {
      for (std::size_t i_r = 0; i_r < N_r; i_r++) {
        for (std::size_t i_theta = 0; i_theta < N_theta; i_theta++) {
          if (u[i_phi][i_r][i_theta] == 0) {
            assert(
                similar(temperature_mu(f_e_bis[i_phi][i_r][i_theta], v_pll_arr,
                                       mu_grid, B_field[i_phi][i_r][i_theta]),
                        T[i_phi][i_r][i_theta], PRECISION));
            assert(similar(abs_max(f_e[i_phi][i_r][i_theta] -
                                   f_e_bis[i_phi][i_r][i_theta]),
                           0., PRECISION));
          }
        }
      }
    }
    std::cout << "passed" << std::endl;
  }

  {
    constexpr double PRECISION = 1e-4;
    // test of integration
    std::array<double, 500> x_arr = linspace<500>(0, 3);
    std::array<double, 500> function_x;
    for (unsigned int i = 0; i < 500; i++) {
      // x^2-1 has integral x^3/3 - x
      function_x[i] = x_arr[i] * x_arr[i] - 1;
    }
    std::cout << "### Integration checks ###" << std::endl;
    assert(similar(trapz_integrate(function_x, x_arr), 6., PRECISION));
    std::cout << "passed" << std::endl;
  }

  {
    // test of serialization
    std::array<double, 500> to_serialize = linspace<500>(1, 2);
    serialize_array(to_serialize, "serialization");
    std::array<double, 500> serialized =
        deserialize_array<500>("serialization");
    double error = 0;
    for (unsigned int i = 0; i < 500; i++) {
      error += std::abs(to_serialize[i] - serialized[i]);
    }
    std::cout << "### Serialization checks ###" << std::endl;
    assert(similar(error, 0., M_PRECISION));
    std::cout << "passed" << std::endl;
  }

  return 0;
}
