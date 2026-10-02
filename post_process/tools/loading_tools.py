from pathlib import Path
import numpy as np
import yaml


def get_common_data(parent_dir):
    """
    Load data common to all terms (neutrals, grid...)
    """

    parent_dir = Path(parent_dir)
    v_pll = np.fromfile(parent_dir / "v_pll.bin", dtype=np.float64)
    v_perp = np.fromfile(parent_dir / "v_perp.bin", dtype=np.float64)
    nvpll = len(v_pll)
    nvperp = len(v_perp)
    normalisation_arr = np.fromfile(parent_dir / "normalisation.bin",
                                    dtype=np.float64)
    B_0, T_0, n_0, sqrt_mi_me = normalisation_arr
    neutrals_arr = np.fromfile(parent_dir / "neutrals.bin", dtype=np.float64)
    u_N, T_N = neutrals_arr
    f_N = np.fromfile(parent_dir / "f_N.bin",
                      dtype=np.float64).reshape((nvpll, nvperp))

    print("Loading common data:")
    print(f"T_0 = {T_0}, T_N = {T_N}, v_N_pll = {u_N}")

    return {"v_pll": v_pll,
            "v_perp": v_perp,
            "nvpll": nvpll,
            "nvperp": nvperp,
            "f_N": f_N,
            "B_0": B_0,
            "T_0": T_0,
            "n_0": n_0,
            "sqrt_mi_me": sqrt_mi_me,
            "u_N": u_N,
            "T_N": T_N}


def get_simulation_data(location, nvpll, nvperp):
    """
    Load data for one f_e (source terms)
    """

    location = Path(location)

    with open(location / "input.yaml") as input:
        params = yaml.safe_load(input)
    T_e = params["T_e"]
    u_e = params["u_e"]

    f_e = np.fromfile(location / "f_e.bin",
                      dtype=np.float64).reshape((nvpll, nvperp))
    S_in_e = np.fromfile(location / "S_in_e.bin",
                         dtype=np.float64).reshape((nvpll, nvperp))
    S_sc_e = np.fromfile(location / "S_sc_e.bin",
                         dtype=np.float64).reshape((nvpll, nvperp))
    S_ej_e = np.fromfile(location / "S_ej_e.bin",
                         dtype=np.float64).reshape((nvpll, nvperp))
    S_rad = np.fromfile(location / "S_rad.bin",
                        dtype=np.float64).reshape((nvpll, nvperp))
    S_i = np.fromfile(location / "S_i.bin",
                      dtype=np.float64).reshape((nvpll, nvperp))
    return {"T_e": T_e,
            "u_e": u_e,
            "f_e": f_e,
            "S_in_e": S_in_e,
            "S_sc_e": S_sc_e,
            "S_ej_e": S_ej_e,
            "S_rad": S_rad,
            "S_i": S_i}
