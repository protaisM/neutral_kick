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

fig = plt.figure(figsize=(6.5, 3.5), layout='constrained', dpi=400)
ax = plt.gca()
im = ax.imshow(kin_density, origin='lower',
               extent=[u_arr[0], u_arr[-1], T_0 * T_arr[0], T_0 * T_arr[-1]],
               aspect='auto',
               cmap='plasma',
               # norm=LogNorm()
               )
plt.ylabel(r"$T_e$")
plt.xlabel(r"$u_e$")
plt.colorbar(im, ax=ax)

fig = plt.figure(figsize=(6.5, 3.5), layout='constrained', dpi=400)
ax = plt.gca()
im = ax.imshow(fluid_density, origin='lower',
               extent=[u_arr[0], u_arr[-1], T_0 * T_arr[0], T_0 * T_arr[-1]],
               aspect='auto',
               cmap='plasma',
               # norm=LogNorm()
               )
plt.ylabel(r"$T_e$")
plt.xlabel(r"$u_e$")
plt.colorbar(im, ax=ax)

kin_energy = -kin_energy
fluid_energy = -fluid_energy
fig, axs = plt.subplots(
    1, 2,
    figsize=(8, 3.5),
    constrained_layout=True,
    dpi=400,
    sharex=True,
    sharey=True
)

extent = [
    u_arr[0], u_arr[-1],
    T_0 * T_arr[0], T_0 * T_arr[-1]
]

# Common color scale
vmin = min(np.min(kin_energy), np.min(fluid_energy))
vmax = max(np.max(kin_energy), np.max(fluid_energy))

norm = Normalize(vmin=vmin, vmax=vmax)
# norm = LogNorm(vmin=max(vmin, 1e-30), vmax=vmax)

im0 = axs[0].imshow(
    kin_energy,
    origin='lower',
    extent=extent,
    aspect='auto',
    cmap='plasma',
    norm=norm
)

im1 = axs[1].imshow(
    fluid_energy,
    origin='lower',
    extent=extent,
    aspect='auto',
    cmap='plasma',
    norm=norm
)

axs[0].set_title("Kinetic")
axs[1].set_title("Fluid")

axs[0].set_ylabel(r"$T_e[eV]$")
for ax in axs:
    ax.set_xlabel(r"$u_e[v_{T_e}]$")
    ax.tick_params(direction="in", top=True, right=True)

# One shared colorbar
cbar = fig.colorbar(
    im0,
    ax=axs,
    location="right",
    pad=0.02
)
cbar.set_label("Energy sink")
plt.show()
