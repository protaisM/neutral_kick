#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>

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

// Everything related to maxwellians
inline double normalised_drifting_maxwellian_gyro(double v_pll, double v_perp,
                                                  double normalised_temperature,
                                                  double v_fluid_pll,
                                                  double v_fluid_perp = 0) {
  double norm_sq = (v_pll - v_fluid_pll) * (v_pll - v_fluid_pll) +
                   (v_perp - v_fluid_perp) * (v_perp - v_fluid_perp);
  double factor =
      1 / std::pow(std::sqrt(2 * M_PI * normalised_temperature), 3.);
  return factor * std::exp(-0.5 * norm_sq / normalised_temperature);
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
GyroDistrFct<N_pt_vpll, N_pt_vperp>
fill_centred_maxwellian(std::array<double, N_pt_vpll> const &v_pll,
                        std::array<double, N_pt_vperp> const &v_perp) {
  GyroDistrFct<N_pt_vpll, N_pt_vperp> result;
  for (unsigned int i_pll = 0; i_pll < N_pt_vpll; i_pll++) {
    for (unsigned int i_perp = 0; i_perp < N_pt_vperp; i_perp++) {
      result[i_pll][i_perp] = normalised_drifting_maxwellian_gyro(
          v_pll[i_pll], v_perp[i_perp], 1., 0., 0.);
    }
  }
  return result;
}

inline double norm_1d_maxwellian(double v) {
  double norm_sq = v * v;
  double factor = 1 / std::sqrt(2 * M_PI);
  return factor * std::exp(-0.5 * norm_sq);
}

template <std::size_t N_pt>
std::array<double, N_pt>
fill_1d_norm_maxwellian(std::array<double, N_pt> const &v_arr) {
  std::array<double, N_pt> result;
  for (std::size_t i = 0; i < N_pt; i++) {
    result[i] = norm_1d_maxwellian(v_arr[i]);
  }
  return result;
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
GyroDistrFct<N_pt_vpll, N_pt_vperp>
fill_drifting_maxwellian(std::array<double, N_pt_vpll> const &v_pll,
                         std::array<double, N_pt_vperp> const &v_perp,
                         double norm_temperature, double v_fluid_pll,
                         double v_fluid_perp = 0.) {
  GyroDistrFct<N_pt_vpll, N_pt_vperp> result;
  for (unsigned int i_pll = 0; i_pll < N_pt_vpll; i_pll++) {
    for (unsigned int i_perp = 0; i_perp < N_pt_vperp; i_perp++) {
      result[i_pll][i_perp] = normalised_drifting_maxwellian_gyro(
          v_pll[i_pll], v_perp[i_perp], norm_temperature, v_fluid_pll,
          v_fluid_perp);
    }
  }
  return result;
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
GyroDistrFct<N_pt_vpll, N_pt_vperp>
fill_vth(double x, std::array<double, N_pt_vpll> const &v_pll,
         std::array<double, N_pt_vperp> const &v_perp) {
  GyroDistrFct<N_pt_vpll, N_pt_vperp> result;
  for (unsigned int i_pll = 0; i_pll < N_pt_vpll; i_pll++) {
    for (unsigned int i_perp = 0; i_perp < N_pt_vperp; i_perp++) {
      if (v_pll[i_pll] > -1 && v_pll[i_pll] < 1 && v_perp[i_perp] < 1 &&
          v_perp[i_perp] > -1) {
        result[i_pll][i_perp] = x;
      } else {
        result[i_pll][i_perp] = 0;
      }
    }
  }
  return result;
}

// interpolation

template <std::size_t N_pt_vpll>
inline std::size_t
binary_search(double v_pll_to_interpolate,
              std::array<double, N_pt_vpll> const &vpll_arr) {
  std::size_t low = 0;
  std::size_t high = N_pt_vpll - 1;
  while (high - low > 1) {
    std::size_t mid = low + (high - low) / 2;
    if (v_pll_to_interpolate < vpll_arr[mid]) {
      high = mid;
    } else {
      low = mid;
    }
  }
  return low;
}

template <std::size_t N_pt_vpll>
inline double get_weight(std::array<double, N_pt_vpll> const &vpll_arr,
                         double v_pll_to_interpolate, std::size_t index) {
  double x0 = vpll_arr[index];
  double x1 = vpll_arr[index + 1];
  double t = (v_pll_to_interpolate - x0) / (x1 - x0);
  return t;
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
inline double interpolate_vpll(GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f,
                               unsigned int i_vperp,
                               std::array<double, N_pt_vpll> const &vpll_arr,
                               double v_pll_to_interpolate) {
  // extrapolation rule : constant = 0
  // first we look at where is the point we want to interpolate in vpll_arr
  // we know the array is sorted, so we use binary search
  std::size_t low = binary_search(v_pll_to_interpolate, vpll_arr);
  double t = get_weight(vpll_arr, v_pll_to_interpolate, low);

  double f0 = f[low][i_vperp];
  double f1 = f[low + 1][i_vperp];
  // then we do the real interpolation between these two points
  return (1.0 - t) * f0 + t * f1;
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
inline double interp2D_uniform(GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f,
                               std::array<double, N_pt_vpll> const &vpll_arr,
                               std::array<double, N_pt_vperp> const &vperp_arr,
                               double vpll, double vperp) {

  const double v0_pll = vpll_arr[0];
  const double v0_perp = vperp_arr[0];

  // Extrapolation
  if (vpll < v0_pll || vperp < v0_perp || vpll > vpll_arr[N_pt_vpll - 1] ||
      vperp > vperp_arr[N_pt_vperp - 1]) {
    return 0;
  }

  // Assume uniform spacing
  const double d_pll = vpll_arr[1] - vpll_arr[0];
  const double d_perp = vperp_arr[1] - vperp_arr[0];

  // Compute floating indices
  double g_pll = (vpll - v0_pll) / d_pll;
  double g_perp = (vperp - v0_perp) / d_perp;

  // Integer cell indices
  int i = static_cast<int>(g_pll);
  int j = static_cast<int>(g_perp);

  // Local coordinates in cell
  double tx = g_pll - i;
  double ty = g_perp - j;

  // Corner values
  double f00 = f[i][j];
  double f10 = f[i + 1][j];
  double f01 = f[i][j + 1];
  double f11 = f[i + 1][j + 1];

  // Bilinear interpolation
  return (1.0 - tx) * (1.0 - ty) * f00 + tx * (1.0 - ty) * f10 +
         (1.0 - tx) * ty * f01 + tx * ty * f11;
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
void serialize(GyroDistrFct<N_pt_vpll, N_pt_vperp> const &stored_array,
               std::string filename) {
  std::ofstream out(filename + ".bin", std::ios::binary);
  // we are already contiguous in memory
  out.write(reinterpret_cast<const char *>(stored_array.data()),
            sizeof(stored_array));
  out.close();
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
void deserialize(GyroDistrFct<N_pt_vpll, N_pt_vperp> &stored_array,
                 std::string filename) {
  std::ifstream in(filename + ".bin", std::ios::binary);
  if (!in) {
    throw std::runtime_error("Failed to open file for reading");
  }
  in.read(reinterpret_cast<char *>(stored_array.data()), sizeof(stored_array));
  in.close();
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
double density(GyroDistrFct<N_pt_vpll, N_pt_vperp> f,
               std::array<double, N_pt_vpll> const &v_pll,
               std::array<double, N_pt_vperp> const &v_perp) {
  std::array<double, N_pt_vpll> integrand_pll;
  std::array<double, N_pt_vperp> integrand_perp;
  for (unsigned int i_pll = 0; i_pll < N_pt_vpll; i_pll++) {
    for (unsigned int i_perp = 0; i_perp < N_pt_vperp; i_perp++) {
      integrand_perp[i_perp] = v_perp[i_perp] * f[i_pll][i_perp];
    }
    integrand_pll[i_pll] = integrate(integrand_perp, v_perp);
  }
  return 2 * M_PI * integrate(integrand_pll, v_pll);
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
double pll_flux(GyroDistrFct<N_pt_vpll, N_pt_vperp> f,
                std::array<double, N_pt_vpll> const &v_pll,
                std::array<double, N_pt_vperp> const &v_perp) {
  std::array<double, N_pt_vpll> integrand_pll;
  std::array<double, N_pt_vperp> integrand_perp;
  for (unsigned int i_pll = 0; i_pll < N_pt_vpll; i_pll++) {
    for (unsigned int i_perp = 0; i_perp < N_pt_vperp; i_perp++) {
      integrand_perp[i_perp] = v_pll[i_pll] * v_perp[i_perp] * f[i_pll][i_perp];
    }
    integrand_pll[i_pll] = integrate(integrand_perp, v_perp);
  }
  return 2 * M_PI * integrate(integrand_pll, v_pll);
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
double fluid_velocity_pll(GyroDistrFct<N_pt_vpll, N_pt_vperp> f,
                          std::array<double, N_pt_vpll> const &v_pll,
                          std::array<double, N_pt_vperp> const &v_perp) {
  return pll_flux(f, v_pll, v_perp) / density(f, v_pll, v_perp);
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
double energy_density(GyroDistrFct<N_pt_vpll, N_pt_vperp> f,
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
    integrand_pll[i_pll] = integrate(integrand_perp, v_perp);
  }
  return 2 * M_PI * integrate(integrand_pll, v_pll);
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
double energy(GyroDistrFct<N_pt_vpll, N_pt_vperp> f,
              std::array<double, N_pt_vpll> const &v_pll,
              std::array<double, N_pt_vperp> const &v_perp) {
  return energy_density(f, v_pll, v_perp) / density(f, v_pll, v_perp);
}
