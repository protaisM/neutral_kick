#pragma once

#include <array>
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
