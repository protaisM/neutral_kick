#pragma once

#include <cmath>

const double ELEMENTARY_CHARGE = 1.602176634e-19;    // [C]
const double PROTON_MASS = 1.67262158e-27;           // [kg]
const double VACUUM_PERMITTIVITY = 8.8541878188e-12; // [C2kg-1m-3s2]
const double EV_TO_JOULE = ELEMENTARY_CHARGE;        // [\]
const double ELECTRON_MASS = 9.1093837139e-31;       // [kg]

inline double ion_cyclotron_freq(double B0) {
  return ELEMENTARY_CHARGE * B0 / PROTON_MASS;
}

inline double ion_larmor_radius(double T0, double B0) {
  return std::sqrt(T0 * PROTON_MASS) / (ELECTRON_MASS * B0);
}

inline double ion_thermal_velocity_T0(double T0, double B0) {
  return ion_larmor_radius(T0, B0) * ion_cyclotron_freq(B0);
}
