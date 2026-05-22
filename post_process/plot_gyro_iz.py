#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt
from math import pi

import plotting_tools as plt_tools

# ------------------ data ------------------

location = "/home/mp281228/Documents/scripts/gyro_terms/bin/IZ"

v_pll = np.fromfile(f"{location}/v_pll.bin", dtype=np.float64)
v_perp = np.fromfile(f"{location}/v_perp.bin", dtype=np.float64)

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

density_sink = 2 * pi * \
    np.trapz(np.trapz(v_perp * S_sink_e, v_perp), v_pll)
print(density_sink)
density_source = 2 * pi * \
    np.trapz(np.trapz(v_perp * S_source_e, v_perp), v_pll)
print(density_source)
print("ratio of density: ")
print(density_sink/density_source)
density_ejec = 2 * pi * \
    np.trapz(np.trapz(v_perp * S_ejec_e, v_perp), v_pll)
print(density_ejec)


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
plt_tools.plot_graphs(f_e, f_N, S_sink_e, v_pll, 'e',
                      r'$(\partial f_e/\partial t)_{\mathrm{sink}}(v_\parallel, v_\perp=0)$')
plt_tools.plot_graphs(f_e, f_N, S_source_e, v_pll, 'e',
                      r'$(\partial f_e/\partial t)_{\mathrm{source}}(v_\parallel, v_\perp=0)$')
plt_tools.plot_graphs(f_e, f_N, S_ejec_e, v_pll, 'e',
                      r'$(\partial f_e/\partial t)_{\mathrm{ejec}}(v_\parallel, v_\perp=0)$')
plt_tools.plot_graphs(f_e, f_N, -S_sink_e+S_source_e+S_ejec_e, v_pll, 'e',
                      r'$(\partial f_e/\partial t)_{\mathrm{I}}(v_\parallel, v_\perp=0)$')
# plt.savefig("df_de_sink_slice.png")


plt.show()
