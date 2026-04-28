#pragma once

#include <cmath>
#include <cstdio>
#include <iostream>

double sigma_cx(double E) {
  // std::cout << E << std::endl;
  double s = (1 - 0.155 * std::log10(E));
  double sigma =
      1e-4 * 0.6937e-14 * s * s / (1 + 0.1112e-14 * std::pow(E, 3.3));
  // std::cout << sigma << std::endl;
  return sigma;
}
