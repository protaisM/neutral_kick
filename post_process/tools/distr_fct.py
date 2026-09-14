import numpy as np
import matplotlib.pyplot as plt
from math import pi


def density(f, v_pll, v_perp):
    return 2 * pi * np.trapz(np.trapz(v_perp * f, v_perp), v_pll)


def pll_flux(f, v_pll, v_perp):
    f = np.asarray(f)
    v_pll = np.asarray(v_pll)
    v_perp = np.asarray(v_perp)

    integrand = (
        v_pll[:, None]
        * v_perp[None, :]
        * f
    )

    integral_perp = np.trapz(
        integrand,
        v_perp,
        axis=1,
    )

    return 2 * np.pi * np.trapz(
        integral_perp,
        v_pll,
    )


def fluid_velocity_pll(f, v_pll, v_perp):
    return pll_flux(f, v_pll, v_perp) / density(
        f,
        v_pll,
        v_perp,
    )


def energy_density(f, v_pll, v_perp):
    f = np.asarray(f)
    v_pll = np.asarray(v_pll)
    v_perp = np.asarray(v_perp)

    E = 0.5 * (
        v_pll[:, None] ** 2
        + v_perp[None, :] ** 2
    )

    integrand = E * v_perp[None, :] * f

    integral_perp = np.trapz(
        integrand,
        v_perp,
        axis=1,
    )

    return 2 * np.pi * np.trapz(
        integral_perp,
        v_pll,
    )


def energy(f, v_pll, v_perp):
    return energy_density(
        f,
        v_pll,
        v_perp,
    ) / density(
        f,
        v_pll,
        v_perp,
    )


def normalised_drifting_maxwellian_gyro(
    v_pll,
    v_perp,
    normalised_temperature,
    v_fluid_pll,
    v_fluid_perp=0.0,
):
    norm_sq = (
        (v_pll - v_fluid_pll) ** 2
        + (v_perp - v_fluid_perp) ** 2
    )

    factor = 1.0 / (
        np.sqrt(2.0 * np.pi * normalised_temperature) ** 3
    )

    return factor * np.exp(
        -0.5 * norm_sq / normalised_temperature
    )


def fill_drifting_maxwellian(
    v_pll,
    v_perp,
    normalised_temperature,
    v_fluid_pll,
    v_fluid_perp=0.0,
):
    v_pll = np.asarray(v_pll)
    v_perp = np.asarray(v_perp)

    f = normalised_drifting_maxwellian_gyro(
        v_pll[:, None],
        v_perp[None, :],
        normalised_temperature,
        v_fluid_pll,
        v_fluid_perp,
    )
    return f / density(f, v_pll, v_perp)
