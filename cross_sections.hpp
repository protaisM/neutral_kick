#pragma once

#include <cmath>
#include <cstdio>
#include <iostream>

double sigma_cx(double E) {
  // fit from FJ
  // not normalised
  double s = (1 - 0.155 * std::log10(E));
  double sigma =
      1e-4 * 0.6937e-14 * s * s / (1 + 0.1112e-14 * std::pow(E, 3.3));
  return sigma;
}

double sigma_I_beb(double E) {
  // not normalised
  constexpr double sigma_B = 0.88e-20;
  constexpr double E_I = 13.6;
  if (E < E_I) {
    return 0;
  }
  const double t = E / E_I;
  constexpr double u = 0.5;
  const double logt = std::log(t);

  double factor = 0.5 * logt * (1 - 1 / (t * t)) + 1 - 1 / t - logt / (t + 1);
  double sigma = 4 * sigma_B * (1 / (1 + u + t)) * factor;
  return sigma;
}
