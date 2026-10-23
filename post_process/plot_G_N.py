#!/usr/bin/env python3

from pathlib import Path
import numpy as np
from math import floor
import matplotlib.pyplot as plt
import argparse
import os
from matplotlib.animation import FuncAnimation

import tools.loading_tools as load
import tools.plotting_tools_common as plot


def animate_GN(G_N, v_pll, v_perp, title):

    fig, ax = plt.subplots()
    color_norm = plot._get_norm(norm="log", vmin=1e-14)

    im = ax.imshow(G_N[:, :, 0].T,
                   extent=[v_pll[0], v_pll[-1],
                           v_perp[0], v_perp[-1]],
                   origin="lower", aspect="auto", norm=color_norm)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(r"$G_N$")
    ax.set_xlabel(r"$v_\parallel$")
    ax.set_ylabel(r"$v_\perp$")
    im.set_clim(1e-14, G_N.max())
    ax.set_title(f"{title} : u=0")

    def update(frame):
        im.set_data(G_N[:, :, frame].T)
        ax.set_title(f"{title} : u={frame}")
        return im

    ani = FuncAnimation(fig, update,
                        frames=G_N.shape[2],
                        interval=100, blit=False, repeat=True)
    return ani


def plot_GN_curves(G_N, v_pll, v_perp, title):
    fig, (ax_pll, ax_perp) = plt.subplots(1, 2, figsize=(14, 5))

    k = np.arange(G_N.shape[2])

    i_perp_0 = np.argmin(np.abs(v_perp))
    i_pll_0 = np.argmin(np.abs(v_pll))

    norm_pll = plt.Normalize(v_pll[i_pll_0], v_pll.max())
    norm_perp = plt.Normalize(v_perp.min(), v_perp.max())

    cmap_pll = plt.colormaps["viridis"]
    cmap_perp = plt.colormaps["plasma"]

    for i, vp in enumerate(v_pll):
        ax_pll.plot(k, G_N[i, i_perp_0, :], color=cmap_pll(norm_pll(vp)),
                    linewidth=1.2, alpha=0.8)

    ax_pll.set_xlabel("u index")
    ax_pll.set_ylabel(r"$G_N$")
    ax_pll.set_title(rf"{title}: $v_\perp = {v_perp[i_perp_0]:.3g}$")
    ax_pll.grid(True, alpha=0.3)

    sm_pll = plt.cm.ScalarMappable(cmap=cmap_pll, norm=norm_pll)
    sm_pll.set_array([])
    cbar_pll = fig.colorbar(sm_pll, ax=ax_pll)
    cbar_pll.set_label(r"$v_\parallel$")

    # 2. Curves for every v_perp at v_pll ~= 0
    for j, vp in enumerate(v_perp):
        ax_perp.plot(
            k,
            G_N[i_pll_0, j, :],
            color=cmap_perp(norm_perp(vp)),
            linewidth=1.2,
            alpha=0.8
        )

    ax_perp.set_xlabel("u index")
    ax_perp.set_ylabel(r"$G_N$")
    ax_perp.set_title(rf"{title}: $v_\parallel = {v_pll[i_pll_0]:.3g}$")
    ax_perp.grid(True, alpha=0.3)

    sm_perp = plt.cm.ScalarMappable(cmap=cmap_perp, norm=norm_perp)
    sm_perp.set_array([])
    cbar_perp = fig.colorbar(sm_perp, ax=ax_perp)
    cbar_perp.set_label(r"$v_\perp$")

    plt.tight_layout()
    return fig


if __name__ == '__main__':

    if not os.path.exists("pdf_plots"):
        os.makedirs("pdf_plots")

    parser = argparse.ArgumentParser(
        description="Debugging script for G_N")
    parser.add_argument("location",
                        help="Directory containing simulation results")
    args = parser.parse_args()
    location = Path(args.location)

    common = load.get_common_data(location)
    shape = (common["nvpll"], common["nvperp"]*2, floor(common["nvpll"]/2))
    with open(f"{location}/G_N_sc.bin", "rb") as f:
        G_N_sc = np.fromfile(f, dtype=np.float64,
                             count=np.prod(shape)).reshape(shape)

    ani_sc = animate_GN(G_N_sc, common["v_pll"], common["v_perp"], "GN_sc")
    plot_GN_curves(G_N_sc, common["v_pll"], common["v_perp"], "GN_sc")

    with open(f"{location}/G_N_ej.bin", "rb") as f:
        G_N_ej = np.fromfile(f, dtype=np.float64,
                             count=np.prod(shape)).reshape(shape)

    ani_ej = animate_GN(G_N_ej, common["v_pll"], common["v_perp"], "GN_ej")
    plot_GN_curves(G_N_ej, common["v_pll"], common["v_perp"], "GN_ej")

    plt.show()
