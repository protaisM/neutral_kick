#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt

import plotting_tools as plt_tools

# ------------------ data ------------------
nvpll, nvperp = 32, 16

location = "/home/mp281228/Documents/scripts/gyro_terms/bin/CX"

f_i = np.fromfile(f"{location}/f_i.bin",
                  dtype=np.float64).reshape((nvpll, nvperp))
f_N = np.fromfile(f"{location}/f_N.bin",
                  dtype=np.float64).reshape((nvpll, nvperp))
S_CX = np.fromfile(f"{location}/S_CX.bin",
                   dtype=np.float64).reshape((nvpll, nvperp))

v_pll = np.fromfile(f"{location}/v_pll.bin", dtype=np.float64)
v_perp = np.fromfile(f"{location}/v_perp.bin", dtype=np.float64)

plt_tools.plot_heatmaps(f_i, f_N, S_CX, v_pll, v_perp,
                        'i', r'$(\partial f_i/\partial t)_{\mathrm{cx}}$')
# plt.savefig("df_di_cx.png")

plt_tools.plot_graphs(f_i, f_N, S_CX, v_pll, 'i',
                      r'$(\partial f_i/\partial t)_{\mathrm{cx}}(v_\parallel, v_\perp=0)$')
# plt.savefig("df_di_cx_slice.png")

plt.show()
