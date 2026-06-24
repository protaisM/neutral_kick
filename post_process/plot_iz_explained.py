#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt
from math import pi

import plotting_tools as plt_tools

# ------------------ data ------------------

location = "/home/mp281228/Documents/scripts/gyro_terms/bin/IZ"

v_pll = np.fromfile(f"{location}/v_pll.bin", dtype=np.float64)
v_perp = np.fromfile(f"{location}/v_perp.bin", dtype=np.float64)

normalisation_arr = np.fromfile(
    f"{location}/normalisation.bin", dtype=np.float64)
B_0, T_0, n_0, sqrt_mi_me = normalisation_arr

nvpll = np.size(v_pll)
nvperp = np.size(v_perp)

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

E_I = 13.6
# 0.5 v^2 = E_I / T_0
# v^2 = 2E_I / T_0
energy_cutoff = 2 * E_I / T_0
vpll_curve_EI = np.linspace(-np.sqrt(energy_cutoff),
                            np.sqrt(energy_cutoff), 400)
vperp_curve_EI = np.sqrt(energy_cutoff - vpll_curve_EI**2)

E_max = 13.6 * 4.
energy_max = 2 * E_max / T_0
vpll_curve_Emax = np.linspace(-np.sqrt(energy_max), np.sqrt(energy_max), 400)
vperp_curve_Emax = np.sqrt(energy_max - vpll_curve_Emax**2)

vperp_line = np.linspace(0., v_pll[-1] / 2)
vpll_line = vperp_line * 2


ax_sink = plt_tools.plot_heatmaps(f_e, f_N, S_sink_e, v_pll, v_perp,
                                  'e', r'$(\partial f_e/\partial t)_{\mathrm{sink}}$', False)
ax_sink.plot(vperp_curve_EI, vpll_curve_EI,
             color='white', lw=1)
ax_sink.plot(vperp_curve_Emax, vpll_curve_Emax,
             color='red', lw=1)
plt.savefig("df_de_sink_curve.pdf")


sink_line = plt_tools.plot_only_heatmaps(f_e, f_N, S_sink_e, v_pll, v_perp,
                                         'e', r'$(\partial f_e/\partial t)_{\mathrm{sink}}$')
sink_line.plot(vperp_curve_EI, vpll_curve_EI,
               color='white', lw=1)
sink_line.plot(vperp_curve_Emax, vpll_curve_Emax,
               color='red', lw=1)
plt.savefig("df_de_sink_only.pdf")
sink_line.plot(vperp_line, vpll_line,
               color='white', lw=2, linestyle='dashed')
plt.savefig("df_de_sink_line.pdf")

ax_source = plt_tools.plot_only_heatmaps(f_e, f_N, S_source_e, v_pll, v_perp,
                                         'e', r'$(\partial f_e/\partial t)_{\mathrm{source}}$')
ax_source.plot(vperp_curve_EI, vpll_curve_EI,
               color='white', lw=1)
plt.savefig("df_de_source_only.pdf")
ax_source.plot(vperp_line, vpll_line,
               color='white', lw=2, linestyle='dashed')
plt.savefig("df_de_source_line.pdf")

ax_ejec = plt_tools.plot_only_heatmaps(f_e, f_N, S_ejec_e, v_pll, v_perp,
                                       'e', r'$(\partial f_e/\partial t)_{\mathrm{ejec}}$')
ax_ejec.plot(vperp_curve_EI, vpll_curve_EI,
             color='white', lw=1)
ax_ejec.set_xlim(0, 2)
ax_ejec.set_ylim(-2, 2)
plt.savefig("df_de_ejec_curve.pdf")

ax_sd = plt_tools.plot_heatmaps(f_e, f_N, -S_sink_e+S_source_e, v_pll, v_perp,
                                'e', r'$(\partial f_e/\partial t)_{\mathrm{sd}}$')
ax_sd.plot(vperp_curve_EI, vpll_curve_EI,
           color='white', lw=1)
ax_sd.plot(vperp_curve_Emax, vpll_curve_Emax,
           color='red', lw=1)
plt.savefig("df_de_sd_curve.pdf")

plt_tools.plot_graphs(f_e, f_N, S_sink_e, v_pll, 'e',
                      r'$(\partial f_e/\partial t)_{\mathrm{sink}}(v_\parallel, v_\perp=0)$')
plt_tools.plot_graphs(f_e, f_N, S_source_e, v_pll, 'e',
                      r'$(\partial f_e/\partial t)_{\mathrm{source}}(v_\parallel, v_\perp=0)$')
plt_tools.plot_graphs(f_e, f_N, S_ejec_e, v_pll, 'e',
                      r'$(\partial f_e/\partial t)_{\mathrm{ejec}}(v_\parallel, v_\perp=0)$')
plt_tools.plot_graphs(f_e, f_N, -S_sink_e+S_source_e+S_ejec_e, v_pll, 'e',
                      r'$(\partial f_e/\partial t)_{\mathrm{I}}(v_\parallel, v_\perp=0)$')


plt.show()
