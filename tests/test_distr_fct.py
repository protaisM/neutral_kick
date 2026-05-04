#!/usr/bin/python3

import numpy as np
import matplotlib.pyplot as plt

nvpll, nvperp = 256, 256

f_i = np.fromfile("build/f_i.bin", dtype=np.float64)
f_i = f_i.reshape((nvpll, nvperp))

v_pll = np.fromfile("build/v_pll.bin", dtype=np.float64)
v_perp = np.fromfile("build/v_perp.bin", dtype=np.float64)

fig = plt.figure(layout='constrained')
plt.title(r'$G_{cx}(\Delta v_\parallel, v_\perp, w_\perp)$', fontsize=16)

plt.imshow(f_i, origin='lower',
           extent=[v_pll[0], v_pll[-1],
                   v_perp[0], v_perp[-1]])
plt.colorbar()
plt.ylabel(r'$v_\parallel$', fontsize=13)
plt.xlabel(r'$v_\perp$', fontsize=13)
plt.show()
