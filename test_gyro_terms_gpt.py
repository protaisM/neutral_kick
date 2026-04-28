#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt

# ------------------ data ------------------
nvpll, nvperp = 128, 64

# g_cx = np.fromfile(
#     "build/G_CX.bin", dtype=np.float64).reshape((nvpll, nvperp, nvperp))
f_i = np.fromfile("build/f_i.bin", dtype=np.float64).reshape((nvpll, nvperp))
f_N = np.fromfile("build/f_N.bin", dtype=np.float64).reshape((nvpll, nvperp))
S_CX = np.fromfile("build/S_CX.bin", dtype=np.float64).reshape((nvpll, nvperp))

v_pll = np.fromfile("build/v_pll.bin", dtype=np.float64)
v_perp = np.fromfile("build/v_perp.bin", dtype=np.float64)

# ------------------ style ------------------
plt.rcParams.update({
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})

# ------------------ figure 1 ------------------
fig = plt.figure(figsize=(6.5, 3.5), layout='constrained')
gs = fig.add_gridspec(2, 3, width_ratios=[1, 0.08, 2])

ax1 = fig.add_subplot(gs[0, 0])
ax2 = fig.add_subplot(gs[1, 0])
ax_colorbar = fig.add_subplot(gs[:, 1])
ax3 = fig.add_subplot(gs[:, 2])

# plots
im1 = ax1.imshow(f_i, origin='lower',
                 extent=[v_perp[0], v_perp[-1], v_pll[0], v_pll[-1]],
                 aspect='auto')
ax1.set_title(r'$f_i$')

im2 = ax2.imshow(f_N, origin='lower',
                 extent=[v_perp[0], v_perp[-1], v_pll[0], v_pll[-1]],
                 aspect='auto')
ax2.set_title(r'$f_N$')

im3 = ax3.imshow(S_CX, origin='lower',
                 extent=[v_perp[0], v_perp[-1], v_pll[0], v_pll[-1]],
                 aspect='auto')
ax3.set_title(r'$(\partial f_i/\partial t)_{\mathrm{cx}}$')

# labels
ax2.set_xlabel(r'$v_\perp$')
ax3.set_xlabel(r'$v_\perp$')

ax1.set_ylabel(r'$v_\parallel$')
ax2.set_ylabel(r'$v_\parallel$')

# remove duplicate x labels
ax1.set_xticklabels([])

# colorbars
fig.colorbar(im1, cax=ax_colorbar)
fig.colorbar(im3, ax=ax3, fraction=0.05, pad=0.02)

# ------------------ figure 2 ------------------
fig2 = plt.figure(figsize=(6.5, 3.0), layout='constrained')
gs2 = fig2.add_gridspec(2, 2, width_ratios=[1, 2])

ax1 = fig2.add_subplot(gs2[0, 0])
ax2 = fig2.add_subplot(gs2[1, 0])
ax3 = fig2.add_subplot(gs2[:, 1])

ax1.plot(v_pll, f_i[:, 0])
ax1.set_title(r'$f_i(v_\parallel, v_\perp=0)$')

ax2.plot(v_pll, f_N[:, 0])
ax2.set_title(r'$f_N(v_\parallel, v_\perp=0)$')

ax3.plot(v_pll, S_CX[:, 0])
ax3.set_title(
    r'$(\partial f_i/\partial t)_{\mathrm{cx}}(v_\parallel, v_\perp=0)$')

for ax in [ax1, ax2, ax3]:
    ax.set_xlabel(r'$v_\parallel$')

plt.show()
