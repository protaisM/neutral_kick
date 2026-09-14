import h5py
import numpy as np
from math import floor, log10
from pathlib import Path

import ADAS.ADAS_reaction_rates as ADAS
import tools.sigma_v as sigma_v


def normalized_ADAS_iz(norm_density, norm_temperature, T_0, n_0, B_0):
    return sigma_v.normalize_sigma_v_iz(
        ADAS.ionisation_reaction_rate(ne=norm_density * n_0,
                                      Te=norm_temperature * T_0),
        n_0=n_0, B_0=B_0)


def normalized_ADAS_Esv_iz(norm_density, norm_temperature, T_0, n_0, B_0):
    return sigma_v.normalize_E_sigma_v_iz(
        ADAS.ionisation_PLT(ne=norm_density * n_0,
                            Te=norm_temperature*T_0),
        T_0=T_0, n_0=n_0, B_0=B_0)


def iz_dressing(norm_density, norm_temperature, T_0, n_0, B_0, sqrt_mi_me):
    svi_adas = normalized_ADAS_iz(norm_density,
                                  norm_temperature,
                                  T_0, n_0, B_0)
    svi_beb = sigma_v.norm_sigma_beb(norm_temperature=norm_temperature,
                                     T_0=T_0,
                                     n_0=n_0,
                                     B_0=B_0,
                                     sqrt_mi_me=sqrt_mi_me)
    return svi_adas / svi_beb


def rad_dressing(norm_density, norm_temperature, T_0, n_0, B_0, sqrt_mi_me):
    Esvi_adas = normalized_ADAS_Esv_iz(norm_density,
                                       norm_temperature,
                                       T_0, n_0, B_0)
    Esvi_rad = sigma_v.Delta_1_3 \
        * sigma_v.norm_sigma_rad(norm_temperature=norm_temperature,
                                 T_0=T_0,
                                 n_0=n_0,
                                 B_0=B_0,
                                 sqrt_mi_me=sqrt_mi_me) \
        / T_0
    return Esvi_adas / Esvi_rad
