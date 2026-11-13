#pragma once

#include "cross_sections.hpp"
#include "normalisation.hpp"
#include "sigma_v.hpp"

double density_dressing(double norm_temperature, double norm_density,
                        Normalisation_infos const &norm) {
  const double ground_state_sv =
      normalised_sigma_v_iz(sigma_I_beb, norm_temperature, norm);
  const double ADAS_sv =
      normalized_ADAS_sv_iz(norm_temperature, norm_density, norm);

  return ADAS_sv / ground_state_sv;
}

double energy_dressing(double norm_temperature, double norm_density,
                       Normalisation_infos const &norm) {
  const double ground_state_Esv =
      Delta_E_1_3 *
      normalised_sigma_v_iz(sigma_exc_1_3, norm_temperature, norm) / norm.T_0;
  const double ADAS_Esv =
      normalized_ADAS_Esv_iz(norm_temperature, norm_density, norm);

  return ADAS_Esv / ground_state_Esv;
}
