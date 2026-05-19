#pragma once

#include <array>
#include <fstream>
#include <stdexcept>
#include <string>

template <std::size_t Number_Points>
std::array<double, Number_Points> linspace(double v_min, double v_max) {
  static_assert(Number_Points > 1, "A dimension cannot have only one point");
  if (v_min >= v_max) {
    throw std::runtime_error(
        "Wrong bounds for the linspace: " + std::to_string(v_min) + " , " +
        std::to_string(v_max));
  }
  std::array<double, Number_Points> arr_result{};
  double v_step = (v_max - v_min) / (double)(Number_Points - 1);
  for (unsigned int i = 0; i < Number_Points; i++) {
    arr_result[i] = v_min + i * v_step;
  }
  return arr_result;
}

template <std::size_t Number_Points>
inline double integrate(std::array<double, Number_Points> const &function,
                        std::array<double, Number_Points> const &v_arr) {
  double integral = 0;
  for (unsigned int i = 1; i < Number_Points; i++) {
    double h = v_arr[i] - v_arr[i - 1];
    integral += h * (function[i] + function[i - 1]) / 2;
  }
  return integral;
}

template <std::size_t Number_Points>
double interpolate(std::array<double, Number_Points> const &f,
                   std::array<double, Number_Points> const &x, double y) {

  auto it = std::lower_bound(x.begin(), x.end(), y);

  // Handle boundaries
  if (it == x.begin())
    return f.front();
  if (it == x.end())
    return f.back();

  std::size_t i = std::distance(x.begin(), it) - 1;

  double x0 = x[i];
  double x1 = x[i + 1];
  double f0 = f[i];
  double f1 = f[i + 1];

  // Linear interpolation
  return f0 + (f1 - f0) * (y - x0) / (x1 - x0);
}

// only for uniform spaced grids x
template <std::size_t Number_Points>
double interpolate_uniform(std::array<double, Number_Points> const &f,
                           std::array<double, Number_Points> const &x,
                           double y) {
  double dx = x[1] - x[0];
  int i = (y - x[0]) / dx;

  if (i < 0)
    return f.front();
  if (i >= (int)x.size() - 1)
    return f.back();

  double t = (y - x[i]) / dx;
  return f[i] + t * (f[i + 1] - f[i]);
}

template <std::size_t Number_Points>
void invert(std::array<double, Number_Points> &array) {
  for (unsigned int i = 1; i < Number_Points; i++) {
    array[i] = 1 / array[i];
  }
}

template <std::size_t N_1, std::size_t N_2>
std::array<double, N_1 * N_2>
flatten(std::array<std::array<double, N_2>, N_1> const &to_flatten) {
  std::array<double, N_1 * N_2> flattened;
  // flatten
  for (unsigned int i = 0; i < N_1; i++) {
    for (unsigned int j = 0; j < N_2; j++) {
      flattened[i * N_2 + j] = to_flatten[i][j];
    }
  }
  return flattened;
}

// serialization
template <std::size_t Size>
void serialize(std::array<double, Size> const &stored_array,
               std::string filename) {
  std::ofstream out(filename + ".bin", std::ios::binary);
  out.write(reinterpret_cast<const char *>(stored_array.data()),
            stored_array.size() * sizeof(double));
  out.close();
}

template <std::size_t Size>
std::array<double, Size> deserialize(const std::string &filename) {
  std::array<double, Size> loaded_array;
  std::ifstream in(filename + ".bin", std::ios::binary);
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
