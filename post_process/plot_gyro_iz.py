#!/usr/bin/env python3

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse
import os

import tools.distr_fct as dft
import tools.plotting_tools_paper as paper
import tools.sigma_v as sv
import tools.loading_tools as load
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

    v_pll = common["v_pll"]
    v_perp = common["v_perp"]
    f_N = common["f_N"]
    B_0 = common["B_0"]
    T_0 = common["T_0"]
    n_0 = common["n_0"]
    sqrt_mi_me = common["sqrt_mi_me"]
    u_N = common["u_N"]
    T_N = common["T_N"]
    print("Common data:")
    print(f"T_0 = {T_0}, T_N = {T_N}, v_N_pll = {u_N}")

    simulations = [load.get_simulation_data(location, common["nvpll"],
                                            common["nvperp"])
                   for location in locations]
    comparison_sim = []

    for sim in simulations:

        norm_T = sim["T_e"]
        norm_u = sim["u_e"]

        paper.plot_all_kin_terms_iz(common, sim)
        plt.savefig(f"pdf_plots/all_kin_terms_{norm_T * T_0}.pdf")

        f_e = sim["f_e"]
        S_sink_e = sim["S_sink_e"]
        S_source_e = sim["S_source_e"]
        S_ejec_e = sim["S_ejec_e"]
        S_rad = sim["S_rad"]

        # dressing of the cross sections
        dressing_iz = dcs.iz_dressing(0.1, norm_T,
                                      T_0=T_0, n_0=n_0,
                                      B_0=B_0, sqrt_mi_me=sqrt_mi_me)
        dressing_rad = dcs.rad_dressing(0.1, norm_T,
                                        T_0=T_0, n_0=n_0,
                                        B_0=B_0, sqrt_mi_me=sqrt_mi_me)
        print(f"Dressing for ionization: {dressing_iz}")
        print(f"Dressing for radiation: {dressing_rad}")
        S_sink_e *= dressing_iz
        S_source_e *= dressing_iz
        S_ejec_e *= dressing_iz
        S_rad *= dressing_rad

        # error
        density_sink = dft.density(S_sink_e, v_pll, v_perp)
        density_err_source = abs(
            density_sink - dft.density(S_source_e, v_pll, v_perp))
        density_err_ejec = abs(
            density_sink - dft.density(S_ejec_e, v_pll, v_perp))

        print(f"Error in density for T_e={norm_T * T_0}:")
        print(f"Source: {100 * density_err_source / density_sink}%")
        print(f"Ejec: {100 * density_err_ejec / density_sink}%")

        # kinetic
        S_I = -S_sink_e+S_source_e+S_ejec_e+S_rad

        # fluid
        sigma_v = dcs.normalized_ADAS_iz(norm_density=1,
                                         norm_temperature=norm_T,
                                         T_0=T_0, n_0=n_0, B_0=B_0)
        sigma_v = sv.norm_sigma_beb(norm_T, T_0, n_0, B_0, sqrt_mi_me)
        S_n = sigma_v
        S_u = 0
        S_t = - dcs.normalized_ADAS_Esv_iz(norm_density=1,
                                           norm_temperature=norm_T,
                                           T_0=T_0, n_0=n_0, B_0=B_0)

        f_e_maxw = dft.fill_drifting_maxwellian(v_pll, v_perp, norm_T, norm_u)
        f_e_maxw_after = (1 + S_n) * dft.fill_drifting_maxwellian(v_pll, v_perp,
                                                                  norm_T + S_t,
                                                                  norm_u + S_u)
        fluid_source_term = f_e_maxw_after - f_e_maxw
        comparison_sim.append({"T_e": norm_T * T_0,
                               "f_e": f_e,
                               "S_I": S_I,
                               "fluid": fluid_source_term})

        paper.compare_kin_fluid_2plots(common, S_I, fluid_source_term,
                                       linthresh=1e-7)
        plt.savefig(f"pdf_plots/comp_fluid_kin_{norm_T * T_0}.pdf")

        # otherwise the colorbar has large range of cst colors
        cmap = plt.get_cmap("RdBu_r", 4096)
        paper.compare_kin_fluid_4plots(common, S_I, fluid_source_term,
                                       linthresh=1e-7, cmap=cmap)
        plt.savefig(f"pdf_plots/comp_fluid_kin_4plots_{norm_T * T_0}.pdf")

        paper.plot_3_regions_vperp(
            common, S_I, fluid_source_term, linthresh=1e-7)
        plt.savefig(f"pdf_plots/comp_vperp_slices_{norm_T * T_0}.pdf")
        paper.plot_3_regions_vpll(
            common, S_I, fluid_source_term, linthresh=1e-7)
        plt.savefig(f"pdf_plots/comp_vpll_slices_{norm_T * T_0}.pdf")

    if len(comparison_sim) > 1:
        paper.compare_two_simulations(common, comparison_sim[0], comparison_sim[1],
                                      cmap='RdBu_r', linthresh=1e-7)
        plt.savefig("pdf_plots/comp_temp.pdf")

    if SHOW_FIG:
        plt.show()
