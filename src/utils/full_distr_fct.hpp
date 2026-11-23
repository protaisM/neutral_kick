#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>

#include "distr_fct.hpp"

template <std::size_t N_phi, std::size_t N_r, std::size_t N_theta,
          class T = double>
using Space_array = std::array<std::array<std::array<T, N_theta>, N_r>, N_phi>;

template <std::size_t N_phi, std::size_t N_r, std::size_t N_theta,
          std::size_t N_pll, std::size_t N_mu>
using FullGyroDft = Space_array<N_phi, N_r, N_theta, GyroDistrFct<N_pll, N_mu>>;

template <std::size_t N_phi, std::size_t N_r, std::size_t N_theta, class T>
Space_array<N_phi, N_r, N_theta, T>
operator+(Space_array<N_phi, N_r, N_theta, T> const &f,
          Space_array<N_phi, N_r, N_theta, T> const &g) {
  Space_array<N_phi, N_r, N_theta, T> result;
  for (std::size_t i_phi = 0; i_phi < N_phi; i_phi++) {
    for (std::size_t i_r = 0; i_r < N_r; i_r++) {
      for (std::size_t i_theta = 0; i_theta < N_theta; i_theta++) {
        result[i_phi][i_r][i_theta] =
            f[i_phi][i_r][i_theta] + g[i_phi][i_r][i_theta];
      }
    }
  }
  return result;
}

template <std::size_t N_phi, std::size_t N_r, std::size_t N_theta, class T>
Space_array<N_phi, N_r, N_theta, T>
operator*(Space_array<N_phi, N_r, N_theta, T> const &f, double const &x) {
  Space_array<N_phi, N_r, N_theta, T> result;
  for (std::size_t i_phi = 0; i_phi < N_phi; i_phi++) {
    for (std::size_t i_r = 0; i_r < N_r; i_r++) {
      for (std::size_t i_theta = 0; i_theta < N_theta; i_theta++) {
        result[i_phi][i_r][i_theta] = f[i_phi][i_r][i_theta] * x;
      }
    }
  }
  return result;
}

template <std::size_t N_phi, std::size_t N_r, std::size_t N_theta, class T>
Space_array<N_phi, N_r, N_theta, T>
operator*(Space_array<N_phi, N_r, N_theta> x,
          Space_array<N_phi, N_r, N_theta, T> const &f) {
  Space_array<N_phi, N_r, N_theta, T> result;
  for (std::size_t i_phi = 0; i_phi < N_phi; i_phi++) {
    for (std::size_t i_r = 0; i_r < N_r; i_r++) {
      for (std::size_t i_theta = 0; i_theta < N_theta; i_theta++) {
        result[i_phi][i_r][i_theta] =
            x[i_phi][i_r][i_theta] * f[i_phi][i_r][i_theta];
      }
    }
  }
  return result;
}

template <std::size_t N_phi, std::size_t N_r, std::size_t N_theta, class T>
Space_array<N_phi, N_r, N_theta, T>
operator*(double const &x, Space_array<N_phi, N_r, N_theta, T> const &f) {
  return f * x;
}

template <std::size_t N_phi, std::size_t N_r, std::size_t N_theta, class T>
Space_array<N_phi, N_r, N_theta, T>
operator-(Space_array<N_phi, N_r, N_theta, T> const &f,
          Space_array<N_phi, N_r, N_theta, T> const &g) {
  return f + (-1) * g;
}

template <std::size_t N_phi, std::size_t N_r, std::size_t N_theta, class T>
Space_array<N_phi, N_r, N_theta, T>
operator/(Space_array<N_phi, N_r, N_theta, T> const &f, double const &x) {
  return f * (1 / x);
}

template <std::size_t N_pt_vpll, std::size_t N_pt_mu>
double density_mu(GyroDistrFct<N_pt_vpll, N_pt_mu> const &f,
                  std::array<double, N_pt_vpll> const &v_pll,
                  std::array<double, N_pt_mu> const &mu, double B) {

  std::array<double, N_pt_vpll> integrand_pll;
  std::array<double, N_pt_mu> integrand_mu;

  for (unsigned int i_pll = 0; i_pll < N_pt_vpll; i_pll++) {
    for (unsigned int i_mu = 0; i_mu < N_pt_mu; i_mu++) {
      integrand_mu[i_mu] = f[i_pll][i_mu];
    }
    integrand_pll[i_pll] = trapz_integrate(integrand_mu, mu);
  }
  return 2 * M_PI * B * trapz_integrate(integrand_pll, v_pll);
}

template <std::size_t N_pt_vpll, std::size_t N_pt_mu>
double pll_flux_mu(GyroDistrFct<N_pt_vpll, N_pt_mu> const &f,
                   std::array<double, N_pt_vpll> const &v_pll,
                   std::array<double, N_pt_mu> const &mu, double B) {
  std::array<double, N_pt_vpll> integrand_pll;
  std::array<double, N_pt_mu> integrand_mu;
  for (unsigned int i_pll = 0; i_pll < N_pt_vpll; i_pll++) {
    for (unsigned int i_mu = 0; i_mu < N_pt_mu; i_mu++) {
      integrand_mu[i_mu] = v_pll[i_pll] * f[i_pll][i_mu];
    }
    integrand_pll[i_pll] = trapz_integrate(integrand_mu, mu);
  }
  return 2 * M_PI * B * trapz_integrate(integrand_pll, v_pll);
}

template <std::size_t N_pt_vpll, std::size_t N_pt_mu>
double pll_fluid_velocity_mu(GyroDistrFct<N_pt_vpll, N_pt_mu> const &f,
                             std::array<double, N_pt_vpll> const &v_pll,
                             std::array<double, N_pt_mu> const &mu, double B) {
  return pll_flux_mu(f, v_pll, mu, B) / density_mu(f, v_pll, mu, B);
}

template <std::size_t N_pt_vpll, std::size_t N_pt_mu>
double energy_density_mu(GyroDistrFct<N_pt_vpll, N_pt_mu> const &f,
                         std::array<double, N_pt_vpll> const &v_pll,
                         std::array<double, N_pt_mu> const &mu, double B) {
  std::array<double, N_pt_vpll> integrand_pll;
  std::array<double, N_pt_mu> integrand_mu;
  for (unsigned int i_pll = 0; i_pll < N_pt_vpll; i_pll++) {
    for (unsigned int i_mu = 0; i_mu < N_pt_mu; i_mu++) {
      double E = 0.5 * v_pll[i_pll] * v_pll[i_pll] + mu[i_mu] * B;
      integrand_mu[i_mu] = E * f[i_pll][i_mu];
    }
    integrand_pll[i_pll] = trapz_integrate(integrand_mu, mu);
  }
  return 2 * M_PI * B * trapz_integrate(integrand_pll, v_pll);
}

template <std::size_t N_pt_vpll, std::size_t N_pt_mu>
double energy_mu(GyroDistrFct<N_pt_vpll, N_pt_mu> const &f,
                 std::array<double, N_pt_vpll> const &v_pll,
                 std::array<double, N_pt_mu> const &mu, double B) {
  return energy_density_mu(f, v_pll, mu, B) / density_mu(f, v_pll, mu, B);
}

template <std::size_t N_pt_vpll, std::size_t N_pt_mu>
double temperature_mu(GyroDistrFct<N_pt_vpll, N_pt_mu> const &f,
                      std::array<double, N_pt_vpll> const &v_pll,
                      std::array<double, N_pt_mu> const &mu, double B) {
  const double n = density_mu(f, v_pll, mu, B);
  const double u = pll_fluid_velocity_mu(f, v_pll, mu, B);
  const double E = energy_density_mu(f, v_pll, mu, B);
  return (2.0 / 3.0) * (E / n - 0.5 * u * u);
}

template <std::size_t N_phi, std::size_t N_r, std::size_t N_theta,
          std::size_t N_pll, std::size_t N_mu, typename Func>
Space_array<N_phi, N_r, N_theta>
apply_spatial_operator(FullGyroDft<N_phi, N_r, N_theta, N_pll, N_mu> const &f,
                       Func spatial_operator_in_mu,
                       std::array<double, N_pll> const &v_pll,
                       std::array<double, N_mu> const &mu,
                       Space_array<N_phi, N_r, N_theta> const &B) {
  Space_array<N_phi, N_r, N_theta> result{};
  for (std::size_t i_phi = 0; i_phi < N_phi; ++i_phi) {
    for (std::size_t i_r = 0; i_r < N_r; ++i_r) {
      for (std::size_t i_theta = 0; i_theta < N_theta; ++i_theta) {
        result[i_phi][i_r][i_theta] = spatial_operator_in_mu(
            f[i_phi][i_r][i_theta], v_pll, mu, B[i_phi][i_r][i_theta]);
      }
    }
  }
  return result;
}

template <std::size_t N_phi, std::size_t N_r, std::size_t N_theta,
          std::size_t N_pll, std::size_t N_mu>
Space_array<N_phi, N_r, N_theta>
density(FullGyroDft<N_phi, N_r, N_theta, N_pll, N_mu> const &f,
        std::array<double, N_pll> const &v_pll,
        std::array<double, N_mu> const &mu,
        Space_array<N_phi, N_r, N_theta> const &B) {
  return apply_spatial_operator(f, density_mu<N_pll, N_mu>, v_pll, mu, B);
}

template <std::size_t N_phi, std::size_t N_r, std::size_t N_theta,
          std::size_t N_pll, std::size_t N_mu>
Space_array<N_phi, N_r, N_theta>
pll_flux(FullGyroDft<N_phi, N_r, N_theta, N_pll, N_mu> const &f,
         std::array<double, N_pll> const &v_pll,
         std::array<double, N_mu> const &mu,
         Space_array<N_phi, N_r, N_theta> const &B) {
  return apply_spatial_operator(f, pll_flux_mu<N_pll, N_mu>, v_pll, mu, B);
}

template <std::size_t N_phi, std::size_t N_r, std::size_t N_theta,
          std::size_t N_pll, std::size_t N_mu>
Space_array<N_phi, N_r, N_theta>
pll_fluid_velocity(FullGyroDft<N_phi, N_r, N_theta, N_pll, N_mu> const &f,
                   std::array<double, N_pll> const &v_pll,
                   std::array<double, N_mu> const &mu,
                   Space_array<N_phi, N_r, N_theta> const &B) {
  return apply_spatial_operator(f, pll_fluid_velocity_mu<N_pll, N_mu>, v_pll,
                                mu, B);
}

template <std::size_t N_phi, std::size_t N_r, std::size_t N_theta,
          std::size_t N_pll, std::size_t N_mu>
Space_array<N_phi, N_r, N_theta>
energy_density(FullGyroDft<N_phi, N_r, N_theta, N_pll, N_mu> const &f,
               std::array<double, N_pll> const &v_pll,
               std::array<double, N_mu> const &mu,
               Space_array<N_phi, N_r, N_theta> const &B) {
  return apply_spatial_operator(f, energy_density_mu<N_pll, N_mu>, v_pll, mu,
                                B);
}

template <std::size_t N_phi, std::size_t N_r, std::size_t N_theta,
          std::size_t N_pll, std::size_t N_mu>
Space_array<N_phi, N_r, N_theta>
energy(FullGyroDft<N_phi, N_r, N_theta, N_pll, N_mu> const &f,
       std::array<double, N_pll> const &v_pll,
       std::array<double, N_mu> const &mu,
       Space_array<N_phi, N_r, N_theta> const &B) {
  return apply_spatial_operator(f, energy_mu<N_pll, N_mu>, v_pll, mu, B);
}

template <std::size_t N_phi, std::size_t N_r, std::size_t N_theta,
          std::size_t N_pll, std::size_t N_mu>
Space_array<N_phi, N_r, N_theta>
temperature(FullGyroDft<N_phi, N_r, N_theta, N_pll, N_mu> const &f,
            std::array<double, N_pll> const &v_pll,
            std::array<double, N_mu> const &mu,
            Space_array<N_phi, N_r, N_theta> const &B) {
  return apply_spatial_operator(f, temperature_mu<N_pll, N_mu>, v_pll, mu, B);
}

template <std::size_t N_phi, std::size_t N_r, std::size_t N_theta,
          std::size_t N_pll, std::size_t N_mu>
FullGyroDft<N_phi, N_r, N_theta, N_pll, N_mu>
maxwellian_pll_mu_normalised(std::array<double, N_pll> const &v_pll,
                             std::array<double, N_mu> const &mu,
                             Space_array<N_phi, N_r, N_theta> const &T,
                             Space_array<N_phi, N_r, N_theta> const &B,
                             Space_array<N_phi, N_r, N_theta> const &u) {
  FullGyroDft<N_phi, N_r, N_theta, N_pll, N_mu> f{};
  for (std::size_t i_phi = 0; i_phi < N_phi; i_phi++) {
    for (std::size_t i_r = 0; i_r < N_r; i_r++) {
      for (std::size_t i_theta = 0; i_theta < N_theta; i_theta++) {
        f[i_phi][i_r][i_theta] = maxwellian_pll_mu_normalised(
            v_pll, mu, T[i_phi][i_r][i_theta], B[i_phi][i_r][i_theta],
            u[i_phi][i_r][i_theta]);
      }
    }
  }
  return f;
}
