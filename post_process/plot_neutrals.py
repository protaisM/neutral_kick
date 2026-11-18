#!/usr/bin/env python3

from pathlib import Path
import matplotlib.pyplot as plt
import argparse
import os

import tools.plotting_tools_iz as plot_iz
import tools.plotting_tools_neutrals as plot_neutrals
import tools.plotting_tools_common as plot
import tools.loading_tools_neutrals as load
import tools.term as term

if __name__ == '__main__':

    if not os.path.exists("pdf_plots"):
        os.makedirs("pdf_plots")

    parser = argparse.ArgumentParser(
        description="Compare neutrals simulation results")
    parser.add_argument("locations", nargs="+",
                        help="Directories containing simulation results")
    parser.add_argument("--show", action="store_true", help="Display figures")
    args = parser.parse_args()
    locations = [Path(loc) for loc in args.locations]

    SHOW_FIG = args.show

    parent_dir = locations[0].parent
    common = load.get_neutrals_common_data(parent_dir)
    T_0 = common["T_0"]
    simulations = [load.get_neutral_loc_data(location, common["N_vpll"],
                                             common["N_mu"])
                   for location in locations]

    v_pll_grid = common["v_pll_grid"]
    mu_grid = common["mu_grid"]
    for sim in simulations:
        norm_T = sim["T_e"]
        norm_u = sim["u_e"]
        f_e = sim["f_e"]
        f_i = sim["f_i"]

        plot.plot_heatmaps(f_e, f_i, sim["S_i"],
                           v_pll_grid, mu_grid, "e", "S_i")
        plot.plot_heatmaps(f_e, f_i, sim["S_e"],
                           v_pll_grid, mu_grid, "e", "S_e")

        plot_neutrals.plot_kinetic_terms_mu(common, sim)
        plot_neutrals.plot_kinetic_terms_vperp(common, sim)

        plot_neutrals.plot_GN_in(
            common["G_N_in"], v_pll_grid, common["v_perp_table"], "lin", 0)
        plot_neutrals.plot_GN_curves(
            common["G_N_sc"], v_pll_grid, common["v_perp_table"], "G_N_sc")
        plot_neutrals.plot_GN_curves(
            common["G_N_ej"], v_pll_grid, common["v_perp_table"], "G_N_ej")
        #
        # S_I = term.get_kin_term(common, sim)
        # fluid_source_term = term.get_fluid_term(common, sim)
        # terms = {"T_e": norm_T * T_0,
        #          "u_e": norm_u,
        #          "f_e": f_e,
        #          "kin": S_I,
        #          "fluid": fluid_source_term}
        #
        # plot_iz.compare_kin_fluid_2plots(common, terms, linthresh=1e-7)
        # plot_iz.compare_kin_fluid_4plots(common, terms, linthresh=1e-7)
        # plot_iz.plot_3_regions_vperp(common, terms, linthresh=1e-7)
        # plot_iz.plot_3_regions_vpll(common, terms, linthresh=1e-7)

    if SHOW_FIG:
        plt.show()
