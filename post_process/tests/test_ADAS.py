#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from math import log10, sqrt

import ADAS.ADAS_reaction_rates as ADAS
import tools.sigma_v as sigma_v


if __name__ == "__main__":

    n_0 = 1e20
    B_0 = 3
    T_0 = 20
    sqrt_mi_me = sqrt(1836)

    NT = 200
    lowest = 1
    highest = 500
    temperatures = np.logspace(log10(lowest), log10(highest), NT)
    densities = np.array([1e17, 1e18, 1e19, 1e20, 1e21])
    densities = np.flip(densities)
    Nn = densities.size

    svi_adas = np.zeros((Nn, NT))
    Esv_adas = np.zeros((Nn, NT))
    Tloss_adas = np.zeros((Nn, NT))

    svi_beb = np.zeros(NT)
    sv_rad = np.zeros(NT)

    for idx_T in range(NT):
        temperature = temperatures[idx_T]
        svi_beb[idx_T] = sigma_v.norm_sigma_v_beb(temperature / T_0,
                                                  T_0=T_0,
                                                  n_0=n_0,
                                                  B_0=B_0,
                                                  sqrt_mi_me=sqrt_mi_me)
        sv_rad[idx_T] = sigma_v.norm_sigma_rad(temperature / T_0,
                                               T_0=T_0,
                                               n_0=n_0,
                                               B_0=B_0,
                                               sqrt_mi_me=sqrt_mi_me)
        for idx_n in range(Nn):
            density = densities[idx_n]
            svi_adas[idx_n, idx_T] = sigma_v.normalize_sigma_v_iz(
                ADAS.ionisation_reaction_rate(density, temperature),
                n_0=n_0, B_0=B_0)

            Esv_adas[idx_n, idx_T] = sigma_v.normalize_E_sigma_v_iz(
                ADAS.ionisation_PLT(density, temperature),
                T_0=T_0, n_0=n_0, B_0=B_0)

            Tloss_adas[idx_n, idx_T] = T_0 * Esv_adas[idx_n, idx_T]\
                / svi_adas[idx_n, idx_T]

    markers = ['o', '>', 's', 'd', 'x']

    plt.rcParams['lines.linewidth'] = 1
    plt.rcParams['figure.dpi'] = 300

    plt.figure()
    for idx_n in range(Nn):
        plt.loglog(temperatures, svi_adas[idx_n],
                   label=r'$<\sigma v>_I^{CRM}(n_e=$' +
                   f'{densities[idx_n]}) (ADAS)',
                   marker=markers[idx_n], markevery=0.1+0.01*idx_n,
                   markersize=5, markerfacecolor='white')
    plt.loglog(temperatures, svi_beb, color="black",
               label=r"$<\sigma v>_{\mathrm{BEB}}$")
    plt.xlabel(r'$T_e$ [eV]', fontsize=16)
    plt.ylabel(r'$<\sigma v>_I\ [m^3s^{-1}]$', fontsize=16)
    plt.xlim(lowest, highest)
    # plt.ylim(1e-16, 1e-13)
    plt.grid(visible=True, which='both', linewidth=0.5)
    plt.legend()

    plt.figure()
    for idx_n in range(Nn):
        plt.loglog(temperatures, Esv_adas[idx_n],
                   label=r'$<E\sigma v>_I^{CRM}(n_e=$' +
                   f'{densities[idx_n]}) (ADAS)',
                   marker=markers[idx_n], markevery=0.1+0.01*idx_n,
                   markersize=5, markerfacecolor='white')
    plt.loglog(temperatures, sigma_v.Delta_1_3 * sv_rad / T_0, color="black",
               label=r"$<E \sigma v>_{\mathrm{BEB}}$")
    plt.xlabel(r'$T_e$ [eV]', fontsize=16)
    plt.ylabel(r'$<E\sigma v>_I\ [\mathrm{eV}m^3s^{-1}]$', fontsize=16)
    plt.xlim(lowest, highest)
    # plt.ylim(1e-16, 1e-13)
    plt.grid(visible=True, which='both', linewidth=0.5)
    plt.legend()

    plt.figure()
    for idx_n in range(Nn):
        plt.loglog(temperatures, Tloss_adas[idx_n],
                   label=r'$<E\sigma v>_I^{CRM}(n_e=$' +
                   f'{densities[idx_n]}) (ADAS)',
                   marker=markers[idx_n], markevery=0.1+0.01*idx_n,
                   markersize=5, markerfacecolor='white')
    plt.xlabel(r'$T_e$ [eV]', fontsize=16)
    plt.ylabel(r'$T_{\mathrm{loss}, I}\ [\mathrm{eV}]$', fontsize=16)
    plt.xlim(lowest, highest)
    # plt.ylim(1e-16, 1e-13)
    plt.grid(visible=True, which='both', linewidth=0.5)
    plt.legend()

    plt.show()
