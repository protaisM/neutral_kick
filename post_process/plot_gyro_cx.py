#!/usr/bin/env python3

from pathlib import Path
import matplotlib.pyplot as plt
import argparse
import os
import numpy as np

import tools.plotting_tools_common as plt_tools

if __name__ == '__main__':

    if not os.path.exists("pdf_plots"):
        os.makedirs("pdf_plots")

    parser = argparse.ArgumentParser(
        description="Compare gyro term simulation results")
    parser.add_argument("locations", nargs="+",
                        help="Directories containing simulation results")
    parser.add_argument("--show", action="store_true", help="Display figures")
    args = parser.parse_args()
    locations = [Path(loc) for loc in args.locations]

    SHOW_FIG = args.show

    for location in locations:

        v_pll = np.fromfile(f"{location}/v_pll.bin", dtype=np.float64)
        v_perp = np.fromfile(f"{location}/v_perp.bin", dtype=np.float64)

        nvpll = np.size(v_pll)
        nvperp = np.size(v_perp)

        f_i = np.fromfile(f"{location}/f_i.bin",
                          dtype=np.float64).reshape((nvpll, nvperp))
        f_N = np.fromfile(f"{location}/f_N.bin",
                          dtype=np.float64).reshape((nvpll, nvperp))
        S_CX_pos = np.fromfile(f"{location}/S_CX_pos.bin",
                               dtype=np.float64).reshape((nvpll, nvperp))
        S_CX_neg = np.fromfile(f"{location}/S_CX_neg.bin",
                               dtype=np.float64).reshape((nvpll, nvperp))

        plt_tools.plot_heatmaps(f_i, f_N, S_CX_pos, v_pll, v_perp,
                                'i', r'$(\partial f_i/\partial t)_{\mathrm{cx,pos}}$')
        plt_tools.plot_heatmaps(f_i, f_N, S_CX_neg, v_pll, v_perp,
                                'i', r'$(\partial f_i/\partial t)_{\mathrm{cx,neg}}$')
        plt_tools.plot_heatmaps(f_i, f_N, S_CX_pos-S_CX_neg, v_pll, v_perp,
                                'i', r'$(\partial f_i/\partial t)_{\mathrm{cx}}$')
        # plt.savefig("df_di_cx.png")

        plt_tools.plot_graphs(f_i[:, 0], f_N[:, 0], S_CX_pos, v_pll, 'i',
                              r'$(\partial f_i/\partial t)_{\mathrm{cx,pos}}(v_\parallel, v_\perp)$')
        plt_tools.plot_graphs(f_i[:, 0], f_N[:, 0], S_CX_neg, v_pll, 'i',
                              r'$(\partial f_i/\partial t)_{\mathrm{cx,neg}}(v_\parallel, v_\perp)$')
        plt_tools.plot_graphs(f_i[:, 0], f_N[:, 0], S_CX_pos-S_CX_neg, v_pll, 'i',
                              r'$(\partial f_i/\partial t)_{\mathrm{cx}}(v_\parallel, v_\perp)$')
        # plt.savefig("df_di_cx_slice.png")

    if SHOW_FIG:
        plt.show()
