#!/usr/bin/python3

import numpy as np
import matplotlib.pyplot as plt

nvpll, nvperp = 256, 256

g_cx = np.fromfile("build/G_CX.bin", dtype=np.float64)
g_cx = g_cx.reshape((2 * nvpll - 1, nvperp, nvperp))

deltav_pll = np.fromfile("build/delta_vpll.bin", dtype=np.float64)
v_pll = np.fromfile("build/v_pll.bin", dtype=np.float64)
v_perp = np.fromfile("build/v_perp.bin", dtype=np.float64)

print(g_cx)
print(v_pll)
print(deltav_pll)
print(v_perp)

figmom = plt.figure(layout='constrained')
plt.title(r'$G_{cx}(\Delta v_\parallel, v_\perp, w_\perp)$', fontsize=16)

plt.imshow(g_cx, origin='lower',
           extent=[deltav_pll[0], deltav_pll[-1],
                   v_perp[0], v_perp[-1]])
plt.colorbar()
plt.ylabel(r'$U_e/v_{T_e}$', fontsize=13)
plt.xlabel(r'$T_e$ (eV)', fontsize=13)
plt.savefig('Figures/G_cx.pdf')
