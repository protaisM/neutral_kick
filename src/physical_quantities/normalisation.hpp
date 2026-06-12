#pragma once

#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>

const double ELEMENTARY_CHARGE = 1.602176634e-19;    // [C]
const double PROTON_MASS = 1.67262158e-27;           // [kg]
const double VACUUM_PERMITTIVITY = 8.8541878188e-12; // [C2kg-1m-3s2]
const double EV_TO_JOULE = ELEMENTARY_CHARGE;        // [\]
// const double ELECTRON_MASS = 9.1093837139e-31;       // [kg]

struct Normalisation_infos {
  double B_0;
  double T_0;
  double n_0;
  double sqrt_mi_me;

  inline double ion_cyclotron_freq() const {
    return ELEMENTARY_CHARGE * B_0 / PROTON_MASS;
  }

  inline double ion_larmor_radius() const {
    return std::sqrt(EV_TO_JOULE * T_0 * PROTON_MASS) /
           (ELEMENTARY_CHARGE * B_0);
  }

  inline double ion_thermal_velocity_T0() const {
    return std::sqrt(EV_TO_JOULE * T_0 / PROTON_MASS);
  }

  inline double elec_thermal_velocity_T0() const {
    return ion_thermal_velocity_T0() * sqrt_mi_me;
  }

  void serialize(std::string const &filename) const {
    std::ofstream out(filename + ".bin", std::ios::binary);
    if (!out) {
      throw std::runtime_error("Failed to open file for writing");
    }
    out.write(reinterpret_cast<char const *>(this), sizeof(*this));
    if (!out) {
      throw std::runtime_error("Failed to write data");
    }
  }

  void deserialize(const std::string &filename) {
    std::ifstream in(filename + ".bin", std::ios::binary);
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
