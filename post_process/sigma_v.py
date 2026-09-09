#!/usr/bin/env python3

import numpy as np

from math import sqrt

SIGMA_B = 0.88e-20
E_I = 13.6
ELEMENTARY_CHARGE = 1.602176634e-19
PROTON_MASS = 1.67262158e-27
EV_TO_JOULE = ELEMENTARY_CHARGE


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
    u = 0.5
    logt = np.log(t)

    factor = (
        0.5 * logt * (1.0 - 1.0 / t**2)
        + 1.0
        - 1.0 / t
        - logt / (t + 1.0)
    )

    sigma[mask] = (
        4.0 * SIGMA_B
        / (1.0 + u + t)
        * factor
    )

    return sigma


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

    return (
        elec_thermal_velocity_T0(T_0, sqrt_mi_me)
        * np.sqrt(norm_temperature)
        * n_0
        * integral
        / ion_cyclotron_freq(B_0)
    )


def norm_sigma_beb(norm_temperature, T_0, n_0, B_0, sqrt_mi_me):
    return normalised_sigma_v_iz(sigma_I_beb, norm_temperature,
                                 T_0, n_0, B_0, sqrt_mi_me)
