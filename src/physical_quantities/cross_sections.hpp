#pragma once

#include <cmath>

constexpr double SIGMA_B = 0.88e-20;
constexpr double E_I = 13.6;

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
  constexpr double u = 0.5;
  const double logt = std::log(t);

  double factor = 0.5 * logt * (1 - 1 / (t * t)) + 1 - 1 / t - logt / (t + 1);
  double sigma = 4 * SIGMA_B * (1 / (1 + u + t)) * factor;
  return sigma;
}

inline double dsde_beb(double E0, double Esc) {
  if (E0 <= Esc + E_I || 2 * Esc <= E0 - E_I) {
    return 0.;
  }

  double w = Esc / E_I;
  double t = E0 / E_I;
  double u = 0.5;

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
