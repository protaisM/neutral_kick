#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt
from math import pi

import distr_fct as dft

import plotting_tools as plt_tools

# ------------------ data ------------------

location = "/home/mp281228/Documents/scripts/gyro_terms/bin/IZ"

v_pll = np.fromfile(f"{location}/v_pll.bin", dtype=np.float64)
v_perp = np.fromfile(f"{location}/v_perp.bin", dtype=np.float64)

nvpll = np.size(v_pll)
nvperp = np.size(v_perp)

normalisation_arr = np.fromfile(
    f"{location}/normalisation.bin", dtype=np.float64)
B_0, T_0, n_0, sqrt_mi_me = normalisation_arr
neutrals_arr = np.fromfile(f"{location}/neutrals.bin", dtype=np.float64)
v_N_fluid, T_N = neutrals_arr

print(f"T_0 = {T_0}, T_N = {T_N}, v_N_pll = {v_N_fluid}")

f_e = np.fromfile(f"{location}/f_e.bin",
                  dtype=np.float64).reshape((nvpll, nvperp))
f_N = np.fromfile(f"{location}/f_N.bin",
                  dtype=np.float64).reshape((nvpll, nvperp))
# S_I_i = np.fromfile("build/S_I_i.bin",
#                     dtype=np.float64).reshape((nvpll, nvperp))
S_sink_e = np.fromfile(f"{location}/S_sink_e.bin",
                       dtype=np.float64).reshape((nvpll, nvperp))
S_source_e = np.fromfile(f"{location}/S_source_e.bin",
                         dtype=np.float64).reshape((nvpll, nvperp))
S_ejec_e = np.fromfile(f"{location}/S_ejec_e.bin",
                       dtype=np.float64).reshape((nvpll, nvperp))

density_sink = dft.density(S_sink_e, v_pll, v_perp)
density_err_source = abs(density_sink - dft.density(S_source_e, v_pll, v_perp))
density_err_ejec = abs(density_sink - dft.density(S_ejec_e, v_pll, v_perp))

print("Error in density: ")
print(f"Source: {100 * density_err_source / density_sink}%")
print(f"Ejec: {100 * density_err_ejec / density_sink}%")

# plt_tools.plot_heatmaps(f_e, f_N, S_I_i, v_pll, v_perp,
#                         'e', r'$(\partial f_i/\partial t)_{I}$')
plt_tools.plot_heatmaps(f_e, f_N, S_sink_e, v_pll, v_perp,
                        'e', r'$(\partial f_e/\partial t)_{\mathrm{sink}}$')
plt_tools.plot_heatmaps(f_e, f_N, S_source_e, v_pll, v_perp,
                        'e', r'$(\partial f_e/\partial t)_{\mathrm{source}}$')
plt_tools.plot_heatmaps(f_e, f_N, S_ejec_e, v_pll, v_perp,
                        'e', r'$(\partial f_e/\partial t)_{\mathrm{ejec}}$')
plt_tools.plot_heatmaps(f_e, f_N, -S_sink_e+S_source_e+S_ejec_e, v_pll, v_perp,
                        'e', r'$(\partial f_e/\partial t)_{\mathrm{I}}$')
# plt.savefig("df_de_sink.png")
# plt_tools.plot_graphs(f_e, f_N, S_I_i, v_pll, 'e',
#                       r'$(\partial f_i/\partial t)_{I}(v_\parallel, v_\perp=0)$')
plt_tools.plot_graphs(f_e[:, 0], f_N[:, 0], S_sink_e, v_pll, 'e',
                      r'$(\partial f_e/\partial t)_{\mathrm{sink}}(v_\parallel, v_\perp=0)$')
plt_tools.plot_graphs(f_e[16, :], f_N[16, :], S_sink_e[16, :], v_perp, 'e',
                      r'$(\partial f_e/\partial t)_{\mathrm{sink}}(v_\parallel=0, v_\perp)$')
plt_tools.plot_graphs(f_e[:, 0], f_N[:, 0], S_source_e, v_pll, 'e',
                      r'$(\partial f_e/\partial t)_{\mathrm{source}}(v_\parallel, v_\perp=0)$')
plt_tools.plot_graphs(f_e[16, :], f_N[16, :], S_source_e[16, :], v_perp, 'e',
                      r'$(\partial f_e/\partial t)_{\mathrm{source}}(v_\parallel=0, v_\perp)$')
plt_tools.plot_graphs(f_e[:, 0], f_N[:, 0], S_ejec_e, v_pll, 'e',
                      r'$(\partial f_e/\partial t)_{\mathrm{ejec}}(v_\parallel, v_\perp=0)$')
plt_tools.plot_graphs(f_e[:, 0], f_N[:, 0], -S_sink_e[:, 0]+S_source_e[:, 0]+S_ejec_e[:, 0], v_pll, 'e',
                      r'$(\partial f_e/\partial t)_{\mathrm{I}}(v_\parallel, v_\perp=0)$')
# plt.savefig("df_de_sink_slice.png")


plt.show()
