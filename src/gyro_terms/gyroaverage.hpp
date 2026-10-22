#pragma once

#include <array>
#include <cmath>
#include <string>

template <std::size_t precision>
std::array<double, precision> constexpr compute_sin2_theta(
    std::array<double, precision> theta_arr) {
  std::array<double, precision> sin2_theta;
  for (std::size_t t = 0; t < precision; t++) {
    double s = std::sin(theta_arr[t]);
    sin2_theta[t] = s * s;
  }
  return sin2_theta;
}

template <std::size_t theta_precision>
static constexpr std::array<double, theta_precision> theta_arr =
    linspace<theta_precision>(0, M_PI / 2);
template <std::size_t theta_precision>
static constexpr std::array<double, theta_precision> sin2_theta =
    compute_sin2_theta(linspace<theta_precision>(0, M_PI / 2));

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
