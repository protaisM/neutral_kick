#!/usr/bin/env python3

import numpy as np

from math import sqrt

SIGMA_B = 0.88e-20
E_I = 13.6
ELEMENTARY_CHARGE = 1.602176634e-19
PROTON_MASS = 1.67262158e-27
EV_TO_JOULE = ELEMENTARY_CHARGE

Delta_1_3 = E_I - E_I / 9


def ion_cyclotron_freq(B_0):
    return ELEMENTARY_CHARGE * B_0 / PROTON_MASS


def ion_thermal_velocity_T0(T_0):
    return sqrt(EV_TO_JOULE * T_0 / PROTON_MASS)


def elec_thermal_velocity_T0(T_0, sqrt_mi_me):
    return ion_thermal_velocity_T0(T_0) * sqrt_mi_me


def sigma_I_beb(E):
    E = np.asarray(E, dtype=float)
    sigma = np.zeros_like(E)
    mask = E > E_I
    t = E[mask] / E_I
    u = 1.
    logt = np.log(t)
    factor = 0.5 * logt * (1.0 - 1.0 / t**2) + 1.0 - 1.0 / t - logt / (t + 1.0)
    sigma[mask] = 4.0 * SIGMA_B / (1.0 + u + t) * factor
    return sigma


temp_nist = np.array([12, 13, 14, 14.5, 15, 15.6, 16, 17, 18,
                      19, 20, 21, 22, 23, 24, 26, 28,
                      30, 32, 34, 36, 38, 40, 45, 50,
                      55, 60, 65, 70, 75, 80, 85, 90,
                      95, 100, 110, 120, 130, 140, 150, 160,
                      170, 180, 190, 200, 250, 300, 350, 400,
                      450, 500, 600, 700, 800, 900, 1000, 1500,
                      2000, 3000])

values_nist_sigma13 = np.array([0.0, 0.03033, 0.04382, 0.04908, 0.05372,
                                0.0598, 0.06166, 0.06827, 0.07387,
                                0.07867, 0.08282, 0.08642, 0.08957,
                                0.09231, 0.09472, 0.09867, 0.10169,
                                0.10398, 0.10569, 0.10695, 0.10782,
                                0.1084, 0.10872, 0.1087, 0.10787,
                                0.10654, 0.1049, 0.10308, 0.10116,
                                0.09919, 0.09721, 0.09524, 0.09331,
                                0.09142, 0.08959, 0.08607, 0.08278,
                                0.07972, 0.07686, 0.0742, 0.07171,
                                0.0694, 0.06723, 0.0652, 0.0633,
                                0.05533, 0.04926, 0.04447, 0.0406,
                                0.03741, 0.03471, 0.03042, 0.02715,
                                0.02456, 0.02246, 0.02071, 0.01508,
                                0.01198, 0.00862])


def sigma13(energies):
    energies = np.asarray(energies)
    sigma = np.interp(energies, temp_nist, values_nist_sigma13)
    sigma *= 1e-20
    return np.where(energies < Delta_1_3, 0.0, sigma)


def norm_1d_maxwellian(v):
    return np.exp(-0.5 * v**2) / np.sqrt(2.0 * np.pi)


def normalised_sigma_v_iz(cross_section, norm_temperature,
                          T_0, n_0, B_0, sqrt_mi_me):
    temperature = norm_temperature * T_0
    v_arr = np.linspace(-6.0, 6.0, 500)
    fe_v = norm_1d_maxwellian(v_arr)
    E = 0.5 * v_arr**2
    sigma = cross_section(E * temperature)
    integrand = sigma * np.abs(v_arr**3) * fe_v
    integral = np.trapz(integrand, v_arr)
    return elec_thermal_velocity_T0(T_0, sqrt_mi_me)\
        * np.sqrt(norm_temperature) \
        * n_0 * integral / ion_cyclotron_freq(B_0)


def norm_sigma_v_beb(norm_temperature, T_0, n_0, B_0, sqrt_mi_me):
    return normalised_sigma_v_iz(sigma_I_beb, norm_temperature,
                                 T_0, n_0, B_0, sqrt_mi_me)


def norm_sigma_rad(norm_temperature, T_0, n_0, B_0, sqrt_mi_me):
    return normalised_sigma_v_iz(sigma13, norm_temperature,
                                 T_0, n_0, B_0, sqrt_mi_me)


def normalize_sigma_v_iz(sigma_v, n_0, B_0):
    # to normalize a <sigma v> coming from databases like ADAS
    return sigma_v * n_0 / ion_cyclotron_freq(B_0)


def normalize_E_sigma_v_iz(Esigma_v, T_0, n_0, B_0):
    # to normalize a <E sigma v> coming from databases like ADAS
    return (Esigma_v * n_0 / ion_cyclotron_freq(B_0)) / T_0
