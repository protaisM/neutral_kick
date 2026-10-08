#!/usr/bin/env python3

import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import argparse
import os

import tools.plotting_tools as plt_tools

if __name__ == '__main__':

    if not os.path.exists("pdf_plots"):
        os.makedirs("pdf_plots")

    parser = argparse.ArgumentParser(
        description="Compare two (or plot one) CX scan results")
    parser.add_argument("locations", nargs="+",
                        help="Directories containing scan results")
    parser.add_argument("--show", action="store_true", help="Display figures")
    args = parser.parse_args()
    locations = [Path(loc) for loc in args.locations]

    SHOW_FIG = args.show

    for location in locations:

        T_arr = np.fromfile(f"{location}/T_arr.bin", dtype=np.float64)
        u_arr = np.fromfile(f"{location}/u_arr.bin", dtype=np.float64)
        n_T = np.size(T_arr)
        n_u = np.size(u_arr)

        normalisation_arr = np.fromfile(
            f"{location}/normalisation.bin", dtype=np.float64)
        B_0, T_0, n_0, sqrt_mi_me = normalisation_arr
        neutrals_arr = np.fromfile(
            f"{location}/neutrals.bin", dtype=np.float64)
        v_N_fluid, T_N = neutrals_arr

        print(f"T_0 = {T_0}, T_N = {T_N}, v_N_pll = {v_N_fluid}")

        kin_density = np.fromfile(f"{location}/kin_density.bin",
                                  dtype=np.float64).reshape((n_T, n_u))
        fluid_density = np.fromfile(f"{location}/fluid_density.bin",
                                    dtype=np.float64).reshape((n_T, n_u))
        kin_flux = np.fromfile(f"{location}/kin_flux.bin",
                               dtype=np.float64).reshape((n_T, n_u))
        fluid_flux = np.fromfile(f"{location}/fluid_flux.bin",
                                 dtype=np.float64).reshape((n_T, n_u))
        kin_energy = np.fromfile(f"{location}/kin_energy.bin",
                                 dtype=np.float64).reshape((n_T, n_u))
        fluid_energy = np.fromfile(f"{location}/fluid_energy.bin",
                                   dtype=np.float64).reshape((n_T, n_u))

        plt_tools.discrepency_fluid_kinetic(
            kin_density, fluid_density, T_arr, u_arr, T_0, "Density source")

        kin_flux = -kin_flux
        fluid_flux = -fluid_flux
        plt_tools.discrepency_fluid_kinetic(
            kin_flux, fluid_flux, T_arr, u_arr, T_0, "Momentum sink")

        kin_energy = -kin_energy
        fluid_energy = -fluid_energy
        plt_tools.discrepency_fluid_kinetic(
            kin_energy, fluid_energy, T_arr, u_arr, T_0, "Energy sink")

        kin_mean_en = kin_energy / kin_density
        fluid_mean_en = fluid_energy / fluid_density
        plt_tools.discrepency_fluid_kinetic(
            kin_mean_en, fluid_mean_en, T_arr, u_arr, T_0, "Mean energy sink")
        plt.show()
