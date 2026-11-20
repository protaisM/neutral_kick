#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>

#include "numpy_like.hpp"

// the first direction is v_pll
// the second in v_perp
template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
using GyroDistrFct = std::array<std::array<double, N_pt_vperp>, N_pt_vpll>;

// base operations
template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
GyroDistrFct<N_pt_vpll, N_pt_vperp>
operator-(GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f,
          GyroDistrFct<N_pt_vpll, N_pt_vperp> const &g) {
  GyroDistrFct<N_pt_vpll, N_pt_vperp> result;
  for (unsigned int i = 0; i < N_pt_vpll; i++) {
    for (unsigned int j = 0; j < N_pt_vperp; j++) {
      result[i][j] = f[i][j] - g[i][j];
    }
  }
  return result;
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
GyroDistrFct<N_pt_vpll, N_pt_vperp>
operator+(GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f,
          GyroDistrFct<N_pt_vpll, N_pt_vperp> const &g) {
  GyroDistrFct<N_pt_vpll, N_pt_vperp> result;
  for (unsigned int i = 0; i < N_pt_vpll; i++) {
    for (unsigned int j = 0; j < N_pt_vperp; j++) {
      result[i][j] = f[i][j] + g[i][j];
    }
  }
  return result;
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
GyroDistrFct<N_pt_vpll, N_pt_vperp>
operator*(GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f, double x) {
  GyroDistrFct<N_pt_vpll, N_pt_vperp> result;
  for (unsigned int i = 0; i < N_pt_vpll; i++) {
    for (unsigned int j = 0; j < N_pt_vperp; j++) {
      result[i][j] = x * f[i][j];
    }
  }
  return result;
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
GyroDistrFct<N_pt_vpll, N_pt_vperp>
operator*(double x, GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f) {
  return f * x;
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
GyroDistrFct<N_pt_vpll, N_pt_vperp>
operator/(GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f, double x) {
  return (1 / x) * f;
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
GyroDistrFct<N_pt_vpll, N_pt_vperp>
operator*(GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f,
          GyroDistrFct<N_pt_vpll, N_pt_vperp> const &g) {
  GyroDistrFct<N_pt_vpll, N_pt_vperp> result;
  for (unsigned int i = 0; i < N_pt_vpll; i++) {
    for (unsigned int j = 0; j < N_pt_vperp; j++) {
      result[i][j] = f[i][j] * g[i][j];
    }
  }
  return result;
}

// Everything related to maxwellians
inline double _normalised_1d_maxwellian(double v) {
  double norm_sq = v * v;
  double factor = 1 / std::sqrt(2 * M_PI);
  return factor * std::exp(-0.5 * norm_sq);
}

template <std::size_t N_pt>
std::array<double, N_pt>
normalised_1d_maxwellian(std::array<double, N_pt> const &v_arr) {
  std::array<double, N_pt> result;
  for (std::size_t i = 0; i < N_pt; i++) {
    result[i] = _normalised_1d_maxwellian(v_arr[i]);
  }
  return result;
}

inline double _maxwellian_pll_perp_normalised(double v_pll, double v_perp,
                                              double normalised_temperature,
                                              double v_fluid_pll,
                                              double v_fluid_perp = 0.) {
  double norm_sq = (v_pll - v_fluid_pll) * (v_pll - v_fluid_pll) +
                   (v_perp - v_fluid_perp) * (v_perp - v_fluid_perp);
  double factor =
      1 / std::pow(std::sqrt(2 * M_PI * normalised_temperature), 3.);
  return factor * std::exp(-0.5 * norm_sq / normalised_temperature);
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
GyroDistrFct<N_pt_vpll, N_pt_vperp>
maxwellian_pll_perp_normalised(std::array<double, N_pt_vpll> const &v_pll,
                               std::array<double, N_pt_vperp> const &v_perp,
                               double norm_temperature, double v_fluid_pll = 0.,
                               double v_fluid_perp = 0.) {
  GyroDistrFct<N_pt_vpll, N_pt_vperp> result{};
  for (unsigned int i_pll = 0; i_pll < N_pt_vpll; i_pll++) {
    for (unsigned int i_perp = 0; i_perp < N_pt_vperp; i_perp++) {
      result[i_pll][i_perp] = _maxwellian_pll_perp_normalised(
          v_pll[i_pll], v_perp[i_perp], norm_temperature, v_fluid_pll,
          v_fluid_perp);
    }
  }
  return result;
}

inline double _maxwellian_pll_mu_normalised(double v_pll, double mu,
                                            double normalised_temperature,
                                            double B, double v_fluid_pll) {
  const double v_perp = std::sqrt(2 * mu * B);
  return _maxwellian_pll_perp_normalised(v_pll, v_perp, normalised_temperature,
                                         v_fluid_pll);
}

template <std::size_t N_pt_vpll, std::size_t N_pt_mu>
GyroDistrFct<N_pt_vpll, N_pt_mu>
maxwellian_pll_mu_normalised(std::array<double, N_pt_vpll> const &v_pll,
                             std::array<double, N_pt_mu> const &mu,
                             double norm_temperature, double B = 1.,
                             double v_fluid_pll = 0.) {
  GyroDistrFct<N_pt_vpll, N_pt_mu> result{};
  for (unsigned int i_pll = 0; i_pll < N_pt_vpll; i_pll++) {
    for (unsigned int i_mu = 0; i_mu < N_pt_mu; i_mu++) {
      result[i_pll][i_mu] = _maxwellian_pll_mu_normalised(
          v_pll[i_pll], mu[i_mu], norm_temperature, B, v_fluid_pll);
    }
  }
  return result;
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
inline double interp2D_uniform(GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f,
                               std::array<double, N_pt_vpll> const &vpll_arr,
                               std::array<double, N_pt_vperp> const &vperp_arr,
                               double vpll, double vperp) {

  // extrapolation
  if (vpll < vpll_arr[0] || vperp < vperp_arr[0] ||
      vpll > vpll_arr[N_pt_vpll - 1] || vperp > vperp_arr[N_pt_vperp - 1]) {
    return 0;
  }
  // assume uniform grids
  const double delta_pll = vpll_arr[1] - vpll_arr[0];
  const double delta_perp = vperp_arr[1] - vperp_arr[0];
  const double coord_pll = (vpll - vpll_arr[0]) / delta_pll;
  const double coord_perp = (vperp - vperp_arr[0]) / delta_perp;

  const int i =
      std::min(static_cast<int>(coord_pll), static_cast<int>(N_pt_vpll) - 2);

  const int j =
      std::min(static_cast<int>(coord_perp), static_cast<int>(N_pt_vperp) - 2);

  const double x = coord_pll - i;
  const double y = coord_perp - j;

  const double f00 = f[i][j];
  const double f10 = f[i + 1][j];
  const double f01 = f[i][j + 1];
  const double f11 = f[i + 1][j + 1];

  // Bilinear interpolation
  return (1.0 - x) * (1.0 - y) * f00 + x * (1.0 - y) * f10 +
         (1.0 - x) * y * f01 + x * y * f11;
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
void serialize_2darray(GyroDistrFct<N_pt_vpll, N_pt_vperp> const &stored_array,
                       std::string filename) {
  std::ofstream out(filename, std::ios::binary);
  out.write(reinterpret_cast<const char *>(stored_array.data()),
            sizeof(stored_array));
  out.close();
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
void deserialize_2darray(GyroDistrFct<N_pt_vpll, N_pt_vperp> &stored_array,
                         std::string filename) {
  std::ifstream in(filename, std::ios::binary);
  if (!in || in.gcount() != sizeof(stored_array)) {
    throw std::runtime_error("Failed to read complete distribution function");
  }
  in.read(reinterpret_cast<char *>(stored_array.data()), sizeof(stored_array));
  in.close();
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
double abs_max(GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f) {
  double abs_max = std::abs(f[0][0]);
  for (std::size_t i_pll = 0; i_pll < N_pt_vpll; i_pll++) {
    for (std::size_t i_perp = 0; i_perp < N_pt_vperp; i_perp++) {
      abs_max = std::max(abs_max, std::abs(f[i_pll][i_perp]));
    }
  }
  return abs_max;
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
double density(GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f,
               std::array<double, N_pt_vpll> const &v_pll,
               std::array<double, N_pt_vperp> const &v_perp) {
  std::array<double, N_pt_vpll> integrand_pll;
  std::array<double, N_pt_vperp> integrand_perp;
  for (unsigned int i_pll = 0; i_pll < N_pt_vpll; i_pll++) {
    for (unsigned int i_perp = 0; i_perp < N_pt_vperp; i_perp++) {
      integrand_perp[i_perp] = v_perp[i_perp] * f[i_pll][i_perp];
    }
    integrand_pll[i_pll] = trapz_integrate(integrand_perp, v_perp);
  }
  return 2 * M_PI * trapz_integrate(integrand_pll, v_pll);
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
double pll_flux(GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f,
                std::array<double, N_pt_vpll> const &v_pll,
                std::array<double, N_pt_vperp> const &v_perp) {
  std::array<double, N_pt_vpll> integrand_pll;
  std::array<double, N_pt_vperp> integrand_perp;
  for (unsigned int i_pll = 0; i_pll < N_pt_vpll; i_pll++) {
    for (unsigned int i_perp = 0; i_perp < N_pt_vperp; i_perp++) {
      integrand_perp[i_perp] = v_pll[i_pll] * v_perp[i_perp] * f[i_pll][i_perp];
    }
    integrand_pll[i_pll] = trapz_integrate(integrand_perp, v_perp);
  }
  return 2 * M_PI * trapz_integrate(integrand_pll, v_pll);
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
double pll_fluid_velocity(GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f,
                          std::array<double, N_pt_vpll> const &v_pll,
                          std::array<double, N_pt_vperp> const &v_perp) {
  return pll_flux(f, v_pll, v_perp) / density(f, v_pll, v_perp);
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
double energy_density(GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f,
                      std::array<double, N_pt_vpll> const &v_pll,
                      std::array<double, N_pt_vperp> const &v_perp) {
  std::array<double, N_pt_vpll> integrand_pll;
  std::array<double, N_pt_vperp> integrand_perp;
  for (unsigned int i_pll = 0; i_pll < N_pt_vpll; i_pll++) {
    for (unsigned int i_perp = 0; i_perp < N_pt_vperp; i_perp++) {
      double E =
          0.5 * (v_pll[i_pll] * v_pll[i_pll] + v_perp[i_perp] * v_perp[i_perp]);
      integrand_perp[i_perp] = E * v_perp[i_perp] * f[i_pll][i_perp];
    }
    integrand_pll[i_pll] = trapz_integrate(integrand_perp, v_perp);
  }
  return 2 * M_PI * trapz_integrate(integrand_pll, v_pll);
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
double energy(GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f,
              std::array<double, N_pt_vpll> const &v_pll,
              std::array<double, N_pt_vperp> const &v_perp) {
  return energy_density(f, v_pll, v_perp) / density(f, v_pll, v_perp);
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
double temperature(GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f,
                   std::array<double, N_pt_vpll> const &v_pll,
                   std::array<double, N_pt_vperp> const &v_perp) {
  const double n = density(f, v_pll, v_perp);
  const double u = pll_fluid_velocity(f, v_pll, v_perp);
  const double E = energy_density(f, v_pll, v_perp);
  return (2.0 / 3.0) * (E / n - 0.5 * u * u);
}
