#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt
from math import pi

import distr_fct as dft

import plotting_tools as plt_tools
from matplotlib.colors import LogNorm, Normalize

# ------------------ data ------------------

location = "/home/mp281228/Documents/scripts/gyro_terms/bin/COMP"

T_arr = np.fromfile(f"{location}/T_arr.bin", dtype=np.float64)
u_arr = np.fromfile(f"{location}/u_arr.bin", dtype=np.float64)

n_T = np.size(T_arr)
n_u = np.size(u_arr)

normalisation_arr = np.fromfile(
    f"{location}/normalisation.bin", dtype=np.float64)
B_0, T_0, n_0, sqrt_mi_me = normalisation_arr
neutrals_arr = np.fromfile(f"{location}/neutrals.bin", dtype=np.float64)
v_N_fluid, T_N = neutrals_arr

print(f"T_0 = {T_0}, T_N = {T_N}, v_N_pll = {v_N_fluid}")

kin_density = np.fromfile(f"{location}/kin_density.bin",
                          dtype=np.float64).reshape((n_T, n_u))
fluid_density = np.fromfile(f"{location}/fluid_density.bin",
                            dtype=np.float64).reshape((n_T, n_u))
kin_velocity = np.fromfile(f"{location}/kin_velocity.bin",
                           dtype=np.float64).reshape((n_T, n_u))
fluid_velocity = np.fromfile(f"{location}/fluid_velocity.bin",
                             dtype=np.float64).reshape((n_T, n_u))
kin_energy = np.fromfile(f"{location}/kin_energy.bin",
                         dtype=np.float64).reshape((n_T, n_u))
fluid_energy = np.fromfile(f"{location}/fluid_energy.bin",
                           dtype=np.float64).reshape((n_T, n_u))

# param plotting
SMALL_SIZE = 13   # tiks
MEDIUM_SIZE = 20  # labels
BIGGER_SIZE = 22  # title

plt.rc('font', size=SMALL_SIZE)          # controls default text sizes
plt.rc('axes', titlesize=MEDIUM_SIZE)    # fontsize of the axes title
plt.rc('axes', labelsize=MEDIUM_SIZE)    # fontsize of the x and y labels
plt.rc('xtick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
plt.rc('ytick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
plt.rc('legend', fontsize=SMALL_SIZE)    # legend fontsize
plt.rc('figure', titlesize=BIGGER_SIZE)  # fontsize of the figure title

plt_tools.compare_fluid_kinetic(
    kin_density, fluid_density, T_arr, u_arr, T_0, "Density source")

kin_velocity = -kin_velocity
fluid_velocity = -fluid_velocity
plt_tools.compare_fluid_kinetic(
    kin_velocity, fluid_velocity, T_arr, u_arr, T_0, "Velocity sink")

kin_energy = -kin_energy
fluid_energy = -fluid_energy
plt_tools.compare_fluid_kinetic(
    kin_energy, fluid_energy, T_arr, u_arr, T_0, "Energy sink")

kin_mean_en = kin_energy / kin_density
fluid_mean_en = fluid_energy / fluid_density
plt_tools.compare_fluid_kinetic(
    kin_mean_en, fluid_mean_en, T_arr, u_arr, T_0, "Mean energy sink")
plt.show()
