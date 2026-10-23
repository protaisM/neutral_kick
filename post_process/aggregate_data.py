#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt
import argparse
import os
from pathlib import Path

import tools.plotting_tools_iz as plot_iz

if __name__ == '__main__':

    if not os.path.exists("pdf_plots"):
        os.makedirs("pdf_plots")

    parser = argparse.ArgumentParser(
        description="Aggregate previously computed discrepancy data")
    parser.add_argument("locations", nargs="+",
                        help="Files to aggregate")
    parser.add_argument("--show", action="store_true", help="Display figures")
    args = parser.parse_args()
    locations = [Path(loc) for loc in args.locations]
    SHOW_FIG = args.show

    data = {}
    for location in locations:
        discr = np.load(location, allow_pickle=True)
        for key, value in discr.item().items():
            if key in data:
                data[key].extend(value)
            else:
                data[key] = value.copy()

    plot_iz.plot_data_discr_w_temp(data)
    plot_iz.plot_discr_w_temp(data)
    # plt.savefig("pdf_plots/discr.pdf")

    if SHOW_FIG:
        plt.show()
