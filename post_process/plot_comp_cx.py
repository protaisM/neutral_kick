#!/usr/bin/env python3

from pathlib import Path
import matplotlib.pyplot as plt
import argparse

import tools.plotting_tools_cx as cx_tools

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare CX scan results"
    )
    parser.add_argument(
        "locations", nargs="+",
        help="Directories containing scan results"
    )
    parser.add_argument(
        "--show", action="store_true",
        help="Display figures"
    )
    args = parser.parse_args()

    locations = [Path(loc) for loc in args.locations]

    if len(locations) not in (1, 2):
        parser.error("Provide either one or two locations.")

    scans = [
        (location, cx_tools.load_scan_cx(location))
        for location in locations
    ]

    if len(scans) == 1:
        cx_tools.plot_single_location_cx(*scans[0][1])
    else:
        cx_tools.plot_error_grid(scans)

    if args.show:
        plt.show()
    else:
        plt.close("all")
