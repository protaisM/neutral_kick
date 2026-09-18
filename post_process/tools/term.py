import numpy as np

import ADAS.dressing_cs as dcs
import tools.sigma_v as sv
import ADAS.ADAS_reaction_rates as ADAS
import tools.distr_fct as dft


def dress_kin_terms(common, simulations):
    B_0 = common["B_0"]
    T_0 = common["T_0"]
    n_0 = common["n_0"]
    sqrt_mi_me = common["sqrt_mi_me"]
    dressed_sim = []
    for sim in simulations:
        norm_T = sim["T_e"]
        # dressing of the cross sections
        dressing_iz = dcs.iz_dressing(1., norm_T,
                                      T_0=T_0, n_0=n_0,
                                      B_0=B_0, sqrt_mi_me=sqrt_mi_me)
        dressing_rad = dcs.rad_dressing(1., norm_T,
                                        T_0=T_0, n_0=n_0,
                                        B_0=B_0, sqrt_mi_me=sqrt_mi_me)
        print(f"Dressing for ionization: {dressing_iz}")
        print(f"Dressing for radiation: {dressing_rad}")
        new_sim = {"T_e": sim["T_e"],
                   "u_e": sim["u_e"],
                   "f_e": sim["f_e"],
                   "S_sink_e": sim["S_sink_e"] * dressing_iz,
                   "S_source_e": sim["S_source_e"] * dressing_iz,
                   "S_ejec_e": sim["S_ejec_e"] * dressing_iz,
                   "S_rad": sim["S_rad"] * dressing_rad}
        dressed_sim.append(new_sim)
    return dressed_sim


def check_density_kin_terms(common, simulations):
    v_pll = common["v_pll"]
    v_perp = common["v_perp"]
    T_0 = common["T_0"]

    checked_sim = []
    for sim in simulations:
        norm_T = sim["T_e"]
        S_sink_e = sim["S_sink_e"]
        S_source_e = sim["S_source_e"]
        S_ejec_e = sim["S_ejec_e"]
        S_rad = sim["S_rad"]
        density_sink = dft.density(S_sink_e, v_pll, v_perp)
        density_source = dft.density(S_source_e, v_pll, v_perp)
        density_ej = dft.density(S_ejec_e, v_pll, v_perp)
        density_rad = dft.density(S_rad, v_pll, v_perp)

        density_err_source = abs(density_sink - density_source)
        density_err_ejec = abs(density_sink - density_ej)
        print(f"Error in density for T_e={norm_T * T_0}:")
        print(f"Source: {100 * density_err_source / density_sink}%")
        print(f"Ejec: {100 * density_err_ejec / density_sink}%")
        print(f"Rad: {100 * density_rad / density_sink}%")

        new_sim = {"T_e": sim["T_e"],
                   "u_e": sim["u_e"],
                   "f_e": sim["f_e"],
                   "S_sink_e": sim["S_sink_e"],
                   "S_source_e": sim["S_source_e"] * density_sink / density_source,
                   "S_ejec_e": sim["S_ejec_e"] * density_sink / density_ej,
                   "S_rad": sim["S_rad"]}
        checked_sim.append(new_sim)
    return checked_sim


def get_kin_term(common, simulation):
    # careful, simulation should be dressed
    v_pll = common["v_pll"]
    v_perp = common["v_perp"]
    T_0 = common["T_0"]

    norm_T = simulation["T_e"]
    S_sink_e = simulation["S_sink_e"]
    S_source_e = simulation["S_source_e"]
    S_ejec_e = simulation["S_ejec_e"]
    S_rad = simulation["S_rad"]

    # error
    density_sink = dft.density(S_sink_e, v_pll, v_perp)
    density_err_source = abs(
        density_sink - dft.density(S_source_e, v_pll, v_perp))
    density_err_ejec = abs(
        density_sink - dft.density(S_ejec_e, v_pll, v_perp))

    print(f"Error in density (after checking) for T_e={norm_T * T_0}:")
    print(f"Source: {100 * density_err_source / density_sink}%")
    print(f"Ejec: {100 * density_err_ejec / density_sink}%")

    S_I = -S_sink_e+S_source_e+S_ejec_e+S_rad
    return S_I


def get_fluid_term(common, simulation):
    v_pll = common["v_pll"]
    v_perp = common["v_perp"]
    B_0 = common["B_0"]
    T_0 = common["T_0"]
    n_0 = common["n_0"]
    sqrt_mi_me = common["sqrt_mi_me"]
    norm_T = simulation["T_e"]
    norm_u = simulation["u_e"]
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
    return fluid_source_term
