#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt
from math import pi

import distr_fct as dft

import plotting_tools as plt_tools
import plotting_tools_paper as paper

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
S_sink_e = np.fromfile(f"{location}/S_sink_e.bin",
                       dtype=np.float64).reshape((nvpll, nvperp))
S_source_e = np.fromfile(f"{location}/S_source_e.bin",
                         dtype=np.float64).reshape((nvpll, nvperp))
S_ejec_e = np.fromfile(f"{location}/S_ejec_e.bin",
                       dtype=np.float64).reshape((nvpll, nvperp))

# ------------------ error ------------------

density_sink = dft.density(S_sink_e, v_pll, v_perp)
density_err_source = abs(density_sink - dft.density(S_source_e, v_pll, v_perp))
density_err_ejec = abs(density_sink - dft.density(S_ejec_e, v_pll, v_perp))

print("Error in density: ")
print(f"Source: {100 * density_err_source / density_sink}%")
print(f"Ejec: {100 * density_err_ejec / density_sink}%")

# ------------------ plotting ------------------

# plt_tools.plot_heatmaps(f_e, f_N, S_sink_e, v_pll, v_perp,
#                         'e', r'$(\partial f_e/\partial t)_{\mathrm{sink}}$')
# plt_tools.plot_heatmaps(f_e, f_N, S_source_e, v_pll, v_perp,
#                         'e', r'$(\partial f_e/\partial t)_{\mathrm{source}}$')
# plt_tools.plot_heatmaps(f_e, f_N, S_ejec_e, v_pll, v_perp,
#                         'e', r'$(\partial f_e/\partial t)_{\mathrm{ejec}}$',
#                         norm="symlog", linthresh=1e-6)
# plt_tools.plot_heatmaps(f_e, f_N, -S_sink_e+S_source_e+S_ejec_e, v_pll, v_perp,
#                         'e', r'$(\partial f_e/\partial t)_{I}$',
#                         norm="symlog_centered", linthresh=1e-6)
S_I = -S_sink_e+S_source_e+S_ejec_e

paper.plot_kin_terms(f_e, f_N, S_sink_e, S_source_e, S_ejec_e, v_pll, v_perp,
                     'e', cmap="RdBu_r")
plt.savefig("all_kin_terms.pdf")

S_n = dft.density(S_I, v_pll, v_perp)
S_u = dft.fluid_velocity_pll(S_I, v_pll, v_perp)
S_u = 0
S_t = dft.energy(S_I, v_pll, v_perp)
S_t = 0
print(f"S_n = {S_n}")
print(f"S_u = {S_u}")
print(f"S_t = {S_t}")
f_e_maxw = dft.fill_drifting_maxwellian(v_pll, v_perp, 1, 0.5)
print(dft.density(f_e_maxw, v_pll, v_perp))
print(dft.fluid_velocity_pll(f_e_maxw, v_pll, v_perp))
print(dft.energy(f_e_maxw, v_pll, v_perp))
f_e_maxw_after = (1 + S_n) * \
    dft.fill_drifting_maxwellian(v_pll, v_perp, 1 + S_t, 0.5 + S_u)
fluid_source_term = f_e_maxw_after - f_e_maxw
print(f"{dft.density(fluid_source_term,v_pll,v_perp)} = {S_n}")
print(f"{dft.fluid_velocity_pll(fluid_source_term,v_pll,v_perp)} = {S_u}")
print(f"{dft.energy(fluid_source_term,v_pll,v_perp)} = {S_t}")

paper.compare_kin_fluid_dfunc(
    S_I, fluid_source_term, v_pll, v_perp, cmap="RdYlBu_r")
plt.savefig("comp_fluid_dfunc.pdf")


# plt_tools.plot_graphs(f_e[:, 0], f_N[:, 0], S_sink_e, v_pll, 'e',
#                       r'$(\partial f_e/\partial t)_{\mathrm{sink}}(v_\parallel, v_\perp=0)$')
# plt_tools.plot_graphs(f_e[16, :], f_N[16, :], S_sink_e[16, :], v_perp, 'e',
#                       r'$(\partial f_e/\partial t)_{\mathrm{sink}}(v_\parallel=0, v_\perp)$')
# plt_tools.plot_graphs(f_e[:, 0], f_N[:, 0], S_source_e, v_pll, 'e',
#                       r'$(\partial f_e/\partial t)_{\mathrm{source}}(v_\parallel, v_\perp=0)$')
# plt_tools.plot_graphs(f_e[16, :], f_N[16, :], S_source_e[16, :], v_perp, 'e',
#                       r'$(\partial f_e/\partial t)_{\mathrm{source}}(v_\parallel=0, v_\perp)$')
# plt_tools.plot_graphs(f_e[:, 0], f_N[:, 0], S_ejec_e, v_pll, 'e',
#                       r'$(\partial f_e/\partial t)_{\mathrm{ejec}}(v_\parallel, v_\perp=0)$')
# plt_tools.plot_graphs(f_e[:, 0], f_N[:, 0], -S_sink_e[:, 0]+S_source_e[:, 0]+S_ejec_e[:, 0], v_pll, 'e',
#                       r'$(\partial f_e/\partial t)_{I}(v_\parallel, v_\perp=0)$')

plt.show()
