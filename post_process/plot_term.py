#!/usr/bin/env python3

from pathlib import Path
import matplotlib.pyplot as plt
import argparse
import numpy as np

import tools.plotting_tools_common as plot

if __name__ == '__main__':

    parser = argparse.ArgumentParser(
        description="Just a plotter")
    parser.add_argument("locations", nargs="+",
                        help="Some files")
    parser.add_argument("--show", action="store_true", help="Display figures")
    parser.add_argument("--npll", action="store",
                        type=int, default=64, help="Nb pts in v_pll")
    parser.add_argument("--nperp", default=32, action="store",
                        type=int, help="Nb pts in v_perp")
    args = parser.parse_args()
    locations = [Path(loc) for loc in args.locations]

    nvpll = args.npll
    nvperp = args.nperp
    SHOW_FIG = args.show

    plot._set_plot_style()
    for location in locations:
        term = np.fromfile(location, dtype=np.float64).reshape((nvpll, nvperp))
        fig = plt.figure(layout="constrained", dpi=400)
        im = plt.imshow(term)
        plt.colorbar()
        plt.savefig(f"{location}.pdf")

    term1 = np.fromfile(
        locations[0], dtype=np.float64).reshape((nvpll, nvperp))
    term2 = np.fromfile(
        locations[1], dtype=np.float64).reshape((nvpll, nvperp))
    fig = plt.figure(layout="constrained", dpi=400)
    im = plt.imshow(term1-term2)
    plt.colorbar()
    plt.savefig(f"{locations[0]}-{locations[1]}.pdf")

    if SHOW_FIG:
        plt.show()
