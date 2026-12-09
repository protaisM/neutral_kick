#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <vector>

constexpr double SIGMA_B = 0.88e-20;
constexpr double E_I = 13.6;
constexpr double Delta_E_1_3 = 13.6 - 13.6 / 9;
constexpr double Delta_E_1_2 = 13.6 - 13.6 / 4;

inline double sigma_cx(double E) {
  // fit from FJ
  // /!\ not normalised
  if (E <= 0) {
    return 0;
  }
  double s = (1 - 0.155 * std::log10(E));
  double sigma =
      1e-4 * 0.6937e-14 * s * s / (1 + 0.1112e-14 * std::pow(E, 3.3));
  return sigma;
}

inline double sigma_I_beb(double E) {
  // /!\ not normalised
  if (E <= E_I) {
    return 0.;
  }
  const double t = E / E_I;
  constexpr double u = 1.;
  const double logt = std::log(t);

  double factor = 0.5 * logt * (1 - 1 / (t * t)) + 1 - 1 / t - logt / (t + 1);
  double sigma = 4 * SIGMA_B * (1 / (1 + u + t)) * factor;
  return sigma;
}

const std::vector<double> temp_nist_13 = {
    Delta_E_1_3, 13,  14,  14.5, 15,  15.6, 16,  17,   18,   19,   20,  21,
    22,          23,  24,  26,   28,  30,   32,  34,   36,   38,   40,  45,
    50,          55,  60,  65,   70,  75,   80,  85,   90,   95,   100, 110,
    120,         130, 140, 150,  160, 170,  180, 190,  200,  250,  300, 350,
    400,         450, 500, 600,  700, 800,  900, 1000, 1500, 2000, 3000};

const std::vector<double> values_nist_sigma13 = {
    0.0,     0.03033, 0.04382, 0.04908, 0.05372, 0.0598,  0.06166, 0.06827,
    0.07387, 0.07867, 0.08282, 0.08642, 0.08957, 0.09231, 0.09472, 0.09867,
    0.10169, 0.10398, 0.10569, 0.10695, 0.10782, 0.1084,  0.10872, 0.1087,
    0.10787, 0.10654, 0.1049,  0.10308, 0.10116, 0.09919, 0.09721, 0.09524,
    0.09331, 0.09142, 0.08959, 0.08607, 0.08278, 0.07972, 0.07686, 0.0742,
    0.07171, 0.0694,  0.06723, 0.0652,  0.0633,  0.05533, 0.04926, 0.04447,
    0.0406,  0.03741, 0.03471, 0.03042, 0.02715, 0.02456, 0.02246, 0.02071,
    0.01508, 0.01198, 0.00862};

const std::vector<double> temp_nist_12 = {
    Delta_E_1_2, 11,  12,  13,  14,  14.5, 15,   15.6, 16,  17,  17.6,
    18,          19,  20,  21,  22,  23,   24,   25,   26,  28,  30,
    32,          34,  35,  36,  38,  40,   45,   50,   55,  60,  65,
    70,          75,  80,  85,  90,  95,   100,  110,  120, 130, 140,
    150,         160, 170, 180, 190, 200,  250,  300,  350, 400, 450,
    500,         600, 700, 800, 900, 1000, 1500, 2000, 3000};

const std::vector<double> values_nist_sigma12 = {
    0.0,     0.15876, 0.24099, 0.30186, 0.35119, 0.3728,  0.39256, 0.4245,
    0.42786, 0.45828, 0.4778,  0.48468, 0.50768, 0.52779, 0.5454,  0.56084,
    0.57439, 0.58627, 0.5737,  0.6058,  0.62069, 0.63189, 0.64013, 0.64597,
    0.6361,  0.64986, 0.65216, 0.65315, 0.6513,  0.6452,  0.63647, 0.62615,
    0.61489, 0.60315, 0.59121, 0.57929, 0.5675,  0.55593, 0.54465, 0.53369,
    0.51276, 0.49322, 0.475,   0.45805, 0.44227, 0.42756, 0.41383, 0.401,
    0.38898, 0.37771, 0.33045, 0.29445, 0.26607, 0.24309, 0.22408, 0.20807,
    0.18254, 0.16303, 0.1476,  0.13505, 0.12463, 0.09094, 0.07236, 0.05214};

inline double sigma_exc_1_3(double energy) {
  // /!\ not normalised
  if (energy < Delta_E_1_3) {
    return 0.0;
  }

  if (energy < 13.0) { // log assumption near threshold
    constexpr double sigma_13 = 0.03033;
    return sigma_13 * std::log(energy / Delta_E_1_3) /
           std::log(13.0 / Delta_E_1_3) * 1e-20;
  }

  // Find the interval [temp_nist[i], temp_nist[i+1]]
  auto it = std::upper_bound(temp_nist_13.begin(), temp_nist_13.end(), energy);
  if (it == temp_nist_13.end()) {
    return values_nist_sigma13.back() * 1e-20;
  }

  // Linear interpolation
  std::size_t i = std::distance(temp_nist_13.begin(), it) - 1;
  const double x0 = temp_nist_13[i];
  const double x1 = temp_nist_13[i + 1];
  const double y0 = values_nist_sigma13[i];
  const double y1 = values_nist_sigma13[i + 1];
  return (y0 + (energy - x0) * (y1 - y0) / (x1 - x0)) * 1e-20;
}

inline double sigma_exc_1_2(double energy) {
  // /!\ not normalised
  if (energy < Delta_E_1_2) {
    return 0.0;
  }

  // if (energy < temp_nist_12[1]) { // log assumption near threshold
  //   constexpr double sigma_12 = 0.03033;
  //   return sigma_12 * std::log(energy / Delta_E_1_2) /
  //          std::log(temp_nist_12[1] / Delta_E_1_2) * 1e-20;
  // }

  // Find the interval [temp_nist[i], temp_nist[i+1]]
  auto it = std::upper_bound(temp_nist_12.begin(), temp_nist_12.end(), energy);
  if (it == temp_nist_12.end()) {
    return values_nist_sigma12.back() * 1e-20;
  }

  // Linear interpolation
  std::size_t i = std::distance(temp_nist_12.begin(), it) - 1;
  const double x0 = temp_nist_12[i];
  const double x1 = temp_nist_12[i + 1];
  const double y0 = values_nist_sigma12[i];
  const double y1 = values_nist_sigma12[i + 1];
  return (y0 + (energy - x0) * (y1 - y0) / (x1 - x0)) * 1e-20;
}

inline double dsde_beb(double E0, double Esc) {
  assert(E0 >= 0);
  assert(Esc >= 0);
  // /!\ not normalised
  if (E0 < Esc + E_I || 2 * Esc < E0 - E_I) {
    return 0.;
  }

  double w = Esc / E_I;
  double t = E0 / E_I;
  double u = 1.;

  double F2 = 1 / (1 + u + t);
  double F1 = -F2 / (1 + t);
  double F3 = std::log(t) / (1 + u + t);

  double A1 = 1 / (1 + w);
  double A2 = 1 / (t - w);

  double dsigma = 4 * SIGMA_B *
                  (F1 * (A1 + A2) + F2 * (A1 * A1 + A2 * A2) +
                   F3 * (A1 * A1 * A1 + A2 * A2 * A2)) /
                  E_I;
  return dsigma;
}
