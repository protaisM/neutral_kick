#pragma once

#include <array>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>

template <std::size_t Number_Points>
constexpr std::array<double, Number_Points> linspace(double v_min,
                                                     double v_max) {
  static_assert(Number_Points > 1, "A dimension cannot have only one point");
  if (v_min > v_max) {
    throw std::runtime_error(
        "Wrong bounds for the linspace: " + std::to_string(v_min) + " , " +
        std::to_string(v_max));
  }
  std::array<double, Number_Points> arr_result{};
  double v_step = (v_max - v_min) / (double)(Number_Points - 1);
  for (std::size_t i = 0; i < Number_Points; i++) {
    arr_result[i] = v_min + i * v_step;
  }
  return arr_result;
}

template <std::size_t Number_Points>
inline double trapz_integrate(std::array<double, Number_Points> const &function,
                              std::array<double, Number_Points> const &v_arr) {
  double integral = 0;
  for (std::size_t i = 1; i < Number_Points; i++) {
    double h = v_arr[i] - v_arr[i - 1];
    integral += h * (function[i] + function[i - 1]) / 2;
  }
  return integral;
}

template <std::size_t Nb_pt_dim1, std::size_t Nb_pt_dim2>
inline double
interp_2d(std::array<std::array<double, Nb_pt_dim2>, Nb_pt_dim1> const &f,
          std::array<double, Nb_pt_dim1> const &dim1,
          std::array<double, Nb_pt_dim2> const &dim2, double x, double y) {

  auto it1 = std::upper_bound(dim1.begin(), dim1.end(), x);
  if (it1 == dim1.begin() || it1 == dim1.end()) {
    return 0;
  }
  const std::size_t ix = std::distance(dim1.begin(), it1) - 1;

  auto it2 = std::upper_bound(dim2.begin(), dim2.end(), y);
  if (it2 == dim2.begin() || it2 == dim2.end()) {
    return 0;
  }
  const std::size_t iy = std::distance(dim2.begin(), it2) - 1;

  const double t = (x - dim1[ix]) / (dim1[ix + 1] - dim1[ix]);
  const double u = (y - dim2[iy]) / (dim2[iy + 1] - dim2[iy]);

  const double f00 = f[ix][iy];
  const double f01 = f[ix][iy + 1];
  const double f10 = f[ix + 1][iy];
  const double f11 = f[ix + 1][iy + 1];
  const double f_interp = (1.0 - t) * (1.0 - u) * f00 + (1.0 - t) * u * f01 +
                          t * (1.0 - u) * f10 + t * u * f11;
  return f_interp;
}

// 1d array
template <std::size_t N_pt>
std::array<double, N_pt> log10_arr(std::array<double, N_pt> const &in) {
  std::array<double, N_pt> out;
  for (std::size_t i = 0; i < N_pt; i++) {
    out[i] = std::log10(in[i]);
  }
  return out;
}

// multi-d array
template <typename T, std::size_t N_pt>
std::array<T, N_pt> log10_arr(std::array<T, N_pt> const &in) {
  std::array<T, N_pt> out;
  for (std::size_t i = 0; i < N_pt; i++) {
    out[i] = log10_arr(in[i]);
  }
  return out;
}

inline bool similar(double const x, double const y, double const precision) {
  return (std::abs(x - y) < precision);
}

// serialization
template <std::size_t Size>
void serialize_array(std::array<double, Size> const &stored_array,
                     std::string filename) {
  std::ofstream out(filename, std::ios::binary);
  out.write(reinterpret_cast<const char *>(stored_array.data()),
            stored_array.size() * sizeof(double));
  out.close();
}

template <std::size_t Size>
std::array<double, Size> deserialize_array(const std::string &filename) {
  std::array<double, Size> loaded_array;
  std::ifstream in(filename, std::ios::binary);
  if (!in) {
    throw std::runtime_error("Failed to open file for reading");
  }

  in.read(reinterpret_cast<char *>(loaded_array.data()),
          loaded_array.size() * sizeof(double));
  if (!in) {
    throw std::runtime_error("Failed to read array data");
  }
  in.close();
  return loaded_array;
}
