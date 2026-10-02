#!/usr/bin/env python3

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse
import os

import tools.distr_fct as dft
import tools.plotting_tools_paper as paper
import tools.plotting_tools as plot
import tools.sigma_v as sv
import tools.loading_tools as load
import tools.term as term
import ADAS.dressing_cs as dcs
import ADAS.ADAS_reaction_rates as ADAS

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

    parent_dir = locations[0].parent
    common = load.get_common_data(parent_dir)
    T_0 = common["T_0"]
    simulations = [load.get_simulation_data(location, common["nvpll"],
                                            common["nvperp"])
                   for location in locations]
    dressed_simulations = term.dress_kin_terms(common, simulations)
    checked_simulations = term.check_density_kin_terms(
        common, dressed_simulations)

    for sim in checked_simulations:
        norm_T = sim["T_e"]
        norm_u = sim["u_e"]
        f_e = sim["f_e"]

        plot.plot_heatmaps(f_e, common["f_N"], sim["S_i"],
                           common["v_pll"], common["v_perp"], "e", "S_i")

        paper.plot_all_kin_terms_iz(common, sim)

        S_I = term.get_kin_term(common, sim)
        fluid_source_term = term.get_fluid_term(common, sim)
        terms = {"T_e": norm_T * T_0,
                 "u_e": norm_u,
                 "f_e": f_e,
                 "kin": S_I,
                 "fluid": fluid_source_term}

        paper.compare_kin_fluid_2plots(common, terms, linthresh=1e-7)
        paper.compare_kin_fluid_4plots(common, terms, linthresh=1e-7)
        paper.plot_3_regions_vperp(common, terms, linthresh=1e-7)
        paper.plot_3_regions_vpll(common, terms, linthresh=1e-7)

    if SHOW_FIG:
        plt.show()
