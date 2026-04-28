#!/usr/bin/python3

import numpy as np
import matplotlib.pyplot as plt

nvpll, nvperp = 64, 32

g_cx = np.fromfile("build/G_CX.bin", dtype=np.float64)
g_cx = g_cx.reshape((nvpll, nvperp, nvperp))

f_i = np.fromfile("build/f_i.bin", dtype=np.float64)
f_i = f_i.reshape((nvpll, nvperp))

f_N = np.fromfile("build/f_N.bin", dtype=np.float64)
f_N = f_N.reshape((nvpll, nvperp))

S_CX = np.fromfile("build/S_CX.bin", dtype=np.float64)
S_CX = S_CX.reshape((nvpll, nvperp))

v_pll = np.fromfile("build/v_pll.bin", dtype=np.float64)
v_perp = np.fromfile("build/v_perp.bin", dtype=np.float64)

fig = plt.figure(layout='constrained')
gs = fig.add_gridspec(2, 2, width_ratios=[1, 2])

# axes
ax1 = fig.add_subplot(gs[0, 0])
ax2 = fig.add_subplot(gs[1, 0])
ax3 = fig.add_subplot(gs[:, 1])

# --- shared color scale ---
vmin = min(np.min(f_i), np.min(f_N), np.min(S_CX))
vmax = max(np.max(f_i), np.max(f_N), np.max(S_CX))

# plots
im1 = ax1.imshow(f_i, origin='lower',
                 extent=[v_perp[0], v_perp[-1],
                         v_pll[0], v_pll[-1]],
                 aspect=nvperp / nvpll,
                 vmin=vmin, vmax=vmax)
ax1.set_title(r'$f_i(v_\parallel, v_\perp)$', fontsize=16)

im2 = ax2.imshow(f_N, origin='lower',
                 extent=[v_perp[0], v_perp[-1],
                         v_pll[0], v_pll[-1]],
                 aspect=nvperp / nvpll,
                 vmin=vmin, vmax=vmax)
ax2.set_title(r'$f_N(v_\parallel, v_\perp)$', fontsize=16)

im3 = ax3.imshow(S_CX, origin='lower',
                 extent=[v_perp[0], v_perp[-1],
                         v_pll[0], v_pll[-1]],
                 aspect=nvperp / nvpll,
                 vmin=vmin, vmax=vmax)
ax3.set_title(r'$(df_i/dt)_{cx}(v_\parallel, v_\perp)$', fontsize=16)

# labels
for ax in [ax1, ax2, ax3]:
    ax.set_ylabel(r'$v_\parallel$', fontsize=13)
    ax.set_xlabel(r'$v_\perp$', fontsize=13)

# --- single shared colorbar ---
fig.colorbar(im3, ax=[ax1, ax2, ax3])

fig = plt.figure(layout='constrained')
gs = fig.add_gridspec(2, 2, width_ratios=[1, 2])

# axes
ax1 = fig.add_subplot(gs[0, 0])
ax2 = fig.add_subplot(gs[1, 0])
ax3 = fig.add_subplot(gs[:, 1])

ax1.plot(v_pll, f_i[:, 0])
ax1.set_title(r'$f_i(v_\parallel, v_\perp=0)$', fontsize=16)
ax2.plot(v_pll, f_N[:, 0])
ax2.set_title(r'$f_N(v_\parallel, v_\perp=0)$', fontsize=16)
ax3.plot(v_pll, S_CX[:, 0])
ax3.set_title(r'$(df_i/dt)_{cx}(v_\parallel, v_\perp=0)$', fontsize=16)

for ax in [ax1, ax2, ax3]:
    ax.set_xlabel(r'$v_\parallel$', fontsize=13)

plt.show()
