#pragma once

#include <array>
#include <cmath>
#include <string>

#include "cross_sections.hpp"
#include "distr_fct.hpp"
#include "numpy_like.hpp"

template <std::size_t precision>
std::array<double, precision>
compute_sin2_theta(std::array<double, precision> theta_arr) {
  std::array<double, precision> sin2_theta;
  for (std::size_t t = 0; t < precision; t++) {
    double s = std::sin(theta_arr[t]);
    sin2_theta[t] = s * s;
  }
  return sin2_theta;
}

// Using neutral infos
struct Neutrals_Infos {
  double v_fluid_pll;
  double temperature;

  void serialize(std::string const &filename) const {
    std::ofstream out(filename, std::ios::binary);
    if (!out) {
      throw std::runtime_error("Failed to open file for writing");
    }
    out.write(reinterpret_cast<char const *>(this), sizeof(*this));
    if (!out) {
      throw std::runtime_error("Failed to write data");
    }
  }

  void deserialize(const std::string &filename) {
    std::ifstream in(filename, std::ios::binary);
    if (!in) {
      throw std::runtime_error("Failed to open file for reading");
    }

    in.read(reinterpret_cast<char *>(this), sizeof(*this));
    if (!in) {
      throw std::runtime_error("Failed to read data");
    }
    in.close();
  }
};
