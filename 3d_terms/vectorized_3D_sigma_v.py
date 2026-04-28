#!/usr/bin/python3

import numpy as np
from typing import Callable
import matplotlib.pyplot as plt
from math import sqrt, exp, pi, log10

import src.normalisation as norm
import src.cross_sections as cs
import src.sigma_v as sv


def normalised_centered_maxwellian_3D(abs_v):
    v = abs_v ** 2
    return np.exp(-0.5 * v) / (2 * pi) ** 1.5


def compute_sigma_v_3d(cross_section: Callable,
                       density: float,
                       temperature: float) -> float:
    n0 = density
    T0 = temperature

    N_pt = 50
    v_max = 6.0
    v = np.linspace(-v_max, v_max, N_pt)

    X, Y, Z = np.meshgrid(v, v, v, indexing="ij")

    v_sq = X**2 + Y**2 + Z**2
    v_abs = np.sqrt(v_sq)
    f_e = normalised_centered_maxwellian_3D(v_abs)
    energy = 0.5 * T0 * v_sq
    sigma = cross_section(energy)
    vte = norm.electron_thermal_velocity(n0, T0)

    integrand = f_e * sigma * vte * v_abs
    integral = np.trapz(np.trapz(np.trapz(integrand, v), v), v)
    return integral


NT = 200
lowest = 5
highest = 500

temperatures = np.logspace(np.log10(lowest), np.log10(highest), NT)
density = 1e20

sigma_v_beb = np.zeros_like(temperatures)
for i, T in enumerate(temperatures):
    sigma_v_beb[i] = compute_sigma_v_3d(cs.sigma_BEB, density, T)

sigma_v_beb_1d = sv.sigma_v_iz_beb(density, temperatures)
sigma_v_amjuel = sv.sigma_v_iz_amjuel(density, temperatures)

fig = plt.figure()
plt.loglog(temperatures, sigma_v_beb, label='via BEB', linestyle='dashdot')
plt.loglog(temperatures, sigma_v_amjuel, label='AMJUEL')
plt.loglog(temperatures, sigma_v_beb_1d,
           label='via BEB 1D', linestyle='dashdot')
plt.legend()
plt.show()
