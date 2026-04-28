#pragma once

#include <array>
#include <fstream>

template <std::size_t Number_Points>
std::array<double, Number_Points> linspace(double v_min, double v_max) {
  static_assert(Number_Points > 1, "A dimension cannot have only one point");
  std::array<double, Number_Points> arr_result;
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
inline double interpolate(std::array<double, Number_Points> const &function,
                        std::array<double, Number_Points> const &v_arr) {
  double integral = 0;
  for (unsigned int i = 1; i < Number_Points; i++) {
    double h = v_arr[i] - v_arr[i - 1];
    integral += h * (function[i] + function[i - 1]) / 2;
  }
  return integral;
}

// serialization
template <std::size_t Size>
void serialize(std::array<double, Size> const &stored_array,
               std::string filename) {
  std::ofstream out(filename.append(".bin"), std::ios::binary);
  out.write(reinterpret_cast<const char *>(stored_array.data()),
            stored_array.size() * sizeof(double));
  out.close();
}
