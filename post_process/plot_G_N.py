#!/usr/bin/env python3

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse
import os
from matplotlib.animation import FuncAnimation

import tools.distr_fct as dft
import tools.plotting_tools_paper as paper
import tools.sigma_v as sv
import tools.loading_tools as load
import tools.term as term
import ADAS.dressing_cs as dcs
import ADAS.ADAS_reaction_rates as ADAS


def animate_GN(G_N, v_pll, v_perp):

    fig, ax = plt.subplots()

    im = ax.imshow(G_N[:, :, 0].T,
                   extent=[v_pll[0], v_pll[-1],
                           v_perp[0], v_perp[-1]],
                   origin="lower", aspect="auto")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(r"$G_N$")
    ax.set_xlabel(r"$v_\parallel$")
    ax.set_ylabel(r"$v_\perp$")
    im.set_clim(G_N.min(), G_N.max())
    ax.set_title(0)

    def update(frame):
        im.set_data(G_N[:, :, frame].T)
        ax.set_title(frame)
        return im

    ani = FuncAnimation(fig, update,
                        frames=G_N.shape[2],
                        interval=100, blit=False, repeat=True)
    return ani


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
    shape = (common["nvpll"], common["nvperp"], 128)
    with open(f"{location}/G_N_source.bin", "rb") as f:
        G_N = np.fromfile(f, dtype=np.float64,
                          count=np.prod(shape)).reshape(shape)

    ani = animate_GN(G_N, common["v_pll"], common["v_perp"])
    plt.show()
