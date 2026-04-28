#!/usr/bin/python3

import numpy as np

nvpll, nvperp = 4, 3

g_cx = np.fromfile("build/G_CX.bin", dtype=np.float64)
g_cx = g_cx.reshape((2 * nvpll - 1, nvperp, nvperp))

deltav_pll = np.fromfile("build/delta_vpll.bin", dtype=np.float64)
v_pll = np.fromfile("build/v_pll.bin", dtype=np.float64)
v_perp = np.fromfile("build/v_perp.bin", dtype=np.float64)

print(g_cx)
print(v_pll)
print(deltav_pll)
print(v_perp)
