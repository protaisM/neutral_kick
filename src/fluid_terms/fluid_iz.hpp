#pragma once

#include "distr_fct.hpp"
#include "gyroaverage.hpp"
#include "normalisation.hpp"
#include "numpy_like.hpp"

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
void compute_fluid_iz_elec(
    GyroDistrFct<N_pt_vpll, N_pt_vperp> &out,
    GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f_e,
    double const neutral_density) {

  for (unsigned int i_vpll = 0; i_vpll < N_pt_vpll; i_vpll++) {
    for (unsigned int i_vperp = 0; i_vperp < N_pt_vperp; i_vperp++) {
      double f_e_v = f_e[i_vpll][i_vperp];
      double G_N = precomputed_sink.m_G_N[i_vpll][i_vperp];
      out[i_vpll][i_vperp] = neutral_density * f_e_v * G_N;
    }
  }
}
