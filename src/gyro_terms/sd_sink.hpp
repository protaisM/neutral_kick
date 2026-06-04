#pragma once

#include <fstream>
#include <memory>

#include "distr_fct.hpp"
#include "gyroaverage.hpp"
#include "normalisation.hpp"
#include "numpy_like.hpp"

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp,
          std::size_t precision = 8>
void compute_G_sink(Precomputed_GyroAvg<N_pt_vpll, N_pt_vperp> &G_I,
                    std::array<double, N_pt_vpll> const &v_pll_arr,
                    std::array<double, N_pt_vperp> const &v_perp_arr,
                    Normalisation_infos const normalisation) {

  // precomputing sin^2(theta)
  std::array<double, precision> theta_arr = linspace<precision>(0, M_PI / 2);
  std::array<double, precision> sin2_theta = precompute_sin2_theta(theta_arr);

  double normalisation_factor = normalisation.n_0 *
                                normalisation.elec_thermal_velocity_T0() /
                                normalisation.ion_cyclotron_freq();

  // compute G_I(delta_v_pll, v_verp, w_perp)
  for (unsigned int i_deltavpll = 0; i_deltavpll < N_pt_vpll; i_deltavpll++) {
    for (unsigned int i_vperp = 0; i_vperp < N_pt_vperp; i_vperp++) {
      for (unsigned int i_wperp = 0; i_wperp < N_pt_vperp; i_wperp++) {
        double delta_vpll = v_pll_arr[i_deltavpll];
        double v_perp = v_perp_arr[i_vperp];
        double w_perp = v_perp_arr[i_wperp];
        double E_min_I = 0.5 * (delta_vpll * delta_vpll +
                                (v_perp - w_perp) * (v_perp - w_perp));

        // compute the integral in theta
        std::array<double, precision> integrand;
        for (unsigned int i_theta = 0; i_theta < precision; i_theta++) {
          // energy at a given angle
          double E_theta =
              (E_min_I + 2 * v_perp * w_perp * sin2_theta[i_theta]);
          // inization cross section
          double sigma = sigma_I_beb(normalisation.T_0 * E_theta);
          double velocity = std::sqrt(2 * E_theta);
          integrand[i_theta] = sigma * velocity;
        }
        G_I[i_deltavpll][i_vperp][i_wperp] =
            normalisation_factor * 4 * integrate(integrand, theta_arr);
      }
    }
  }
}

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
struct Precomputable_sink {
  GyroDistrFct<N_pt_vpll, N_pt_vperp> G_N;

  void operator()(Neutrals_Infos const neutrals,
                  std::array<double, N_pt_vpll> const &v_pll_arr,
                  std::array<double, N_pt_vperp> const &v_perp_arr,
                  Normalisation_infos const norm) {

    std::unique_ptr<Precomputed_GyroAvg<N_pt_vpll, N_pt_vperp>> G_I =
        std::make_unique<Precomputed_GyroAvg<N_pt_vpll, N_pt_vperp>>();
    compute_G_sink(*G_I, v_pll_arr, v_perp_arr, norm);

    for (unsigned int i_vpll = 0; i_vpll < N_pt_vpll; i_vpll++) {
      for (unsigned int i_vperp = 0; i_vperp < N_pt_vperp; i_vperp++) {
        G_N[i_vpll][i_vperp] =
            average_G_over_fN(*G_I, i_vpll, i_vperp, v_pll_arr, v_perp_arr,
                              neutrals, norm.sqrt_mi_me);
      }
    }
  }

  void serialize(std::string filename) {
    std::ofstream out(filename + ".bin", std::ios::binary);
    out.write(reinterpret_cast<const char *>(G_N.data()), sizeof(G_N));
    out.close();
  }

  void deserialize(const std::string &filename) {
    std::ifstream in(filename + ".bin", std::ios::binary);
    if (!in) {
      throw std::runtime_error("Failed to open file for reading");
    }

    in.read(reinterpret_cast<char *>(G_N.data()), sizeof(G_N));
    if (!in) {
      throw std::runtime_error("Failed to read array data");
    }
    in.close();
  }
};

template <std::size_t N_pt_vpll, std::size_t N_pt_vperp>
void compute_sink_elec(
    GyroDistrFct<N_pt_vpll, N_pt_vperp> &out,
    Precomputable_sink<N_pt_vpll, N_pt_vperp> const &precomputed_sink,
    GyroDistrFct<N_pt_vpll, N_pt_vperp> const &f_e,
    double const neutral_density) {

  for (unsigned int i_vpll = 0; i_vpll < N_pt_vpll; i_vpll++) {
    for (unsigned int i_vperp = 0; i_vperp < N_pt_vperp; i_vperp++) {
      double f_e_v = f_e[i_vpll][i_vperp];
      double G_N = precomputed_sink.G_N[i_vpll][i_vperp];
      out[i_vpll][i_vperp] = neutral_density * f_e_v * G_N;
    }
  }
}
