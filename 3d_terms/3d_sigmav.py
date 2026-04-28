#!/usr/bin/python3

import numpy as np
from typing import Callable
import matplotlib.pyplot as plt
from math import sqrt, exp, pi, log10

import src.normalisation as norm
import src.cross_sections as cs
import src.sigma_v as sv


def normalised_centered_maxwellian_3D(x, y, z):
    norm_sq = x**2 + y**2 + z**2
    result = exp(- 0.5 * norm_sq) / sqrt(2 * pi)**3
    return result


def compute_sigma_v_3d(cross_section: Callable,
                       density: float,
                       temperature: float) -> float:
    n0 = density
    T0 = temperature

    N_pt = 50
    v_max = 6
    x_arr = np.linspace(-v_max, v_max, N_pt)
    y_arr = np.linspace(-v_max, v_max, N_pt)
    z_arr = np.linspace(-v_max, v_max, N_pt)
    result = np.zeros((x_arr.size, y_arr.size, z_arr.size))
    for idx_x, x in enumerate(x_arr):
        for idx_y, y in enumerate(y_arr):
            for idx_z, z in enumerate(z_arr):
                v = sqrt(x**2 + y**2 + z**2)
                f_e = normalised_centered_maxwellian_3D(x, y, z)
                energy = 0.5 * T0 * v**2
                sigma = cross_section(np.array(energy))
                vte = norm.electron_thermal_velocity(n0, T0)
                result[idx_x, idx_y, idx_z] = f_e * sigma * vte * v
    integrate_once = np.trapz(result, x_arr)
    integrate_twice = np.trapz(integrate_once, y_arr)
    sigma_v = np.trapz(integrate_twice, z_arr)
    return sigma_v


NT = 20
lowest = 5
highest = 500
temperatures = np.logspace(log10(lowest), log10(highest), NT)
density = 1e20
sigma_v_beb = np.zeros_like(temperatures)
sigma_v_beb_1d = sv.sigma_v_iz_beb(density, temperatures)
sigma_v_amjuel = sv.sigma_v_iz_amjuel(temperatures)

for idx_T, T in enumerate(temperatures):
    sigma_v_beb[idx_T] = compute_sigma_v_3d(cs.sigma_BEB, density, T)

fig = plt.figure()
plt.loglog(temperatures, sigma_v_beb, label='via BEB', linestyle='dashdot')
plt.loglog(temperatures, sigma_v_amjuel, label='AMJUEL')
plt.loglog(temperatures, sigma_v_beb_1d,
           label='via BEB 1D', linestyle='dashdot')
plt.legend()
plt.show()
