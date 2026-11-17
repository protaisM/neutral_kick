from pathlib import Path
import numpy as np
import yaml


def get_neutrals_common_data(parent_dir):
    """
    Load common data neutrals
    """

    parent_dir = Path(parent_dir)
    v_pll_grid = np.fromfile(parent_dir / "v_pll_grid.bin", dtype=np.float64)
    mu_grid = np.fromfile(parent_dir / "mu_grid.bin", dtype=np.float64)
    n_vpll = len(v_pll_grid)
    n_mu = len(mu_grid)
    normalisation_arr = np.fromfile(parent_dir / "normalisation.bin",
                                    dtype=np.float64)
    B_0, T_0, n_0, sqrt_mi_me = normalisation_arr
    neutrals_arr = np.fromfile(parent_dir / "neutrals.bin", dtype=np.float64)
    u_N, T_N = neutrals_arr

    print("Loading common data:")
    print(f"T_0 = {T_0}, T_N = {T_N}, v_N_pll = {u_N}")

    return {"v_pll_grid": v_pll_grid,
            "mu_grid": mu_grid,
            "n_vpll": n_vpll,
            "n_mu": n_mu,
            "B_0": B_0,
            "T_0": T_0,
            "n_0": n_0,
            "sqrt_mi_me": sqrt_mi_me,
            "u_N": u_N,
            "T_N": T_N}


def get_neutral_loc_data(location, n_vpll, n_mu):
    """
    Load data for one position
    """

    location = Path(location)

    with open(location / "fields.yaml") as input:
        params = yaml.safe_load(input)
    B = params["B"]
    n_N = params["n_N"]
    T_e = params["T_e"]
    u_e = params["u_e"]
    T_i = params["T_i"]
    u_i = params["u_i"]

    f_e = np.fromfile(location / "f_e.bin",
                      dtype=np.float64).reshape((n_vpll, n_mu))
    f_i = np.fromfile(location / "f_i.bin",
                      dtype=np.float64).reshape((n_vpll, n_mu))
    S_e = np.fromfile(location / "S_e.bin",
                      dtype=np.float64).reshape((n_vpll, n_mu))
    S_i = np.fromfile(location / "S_i.bin",
                      dtype=np.float64).reshape((n_vpll, n_mu))
    return {"T_e": T_e, "T_i": T_i,
            "u_e": u_e, "u_i": u_i,
            "f_e": f_e, "f_i": f_i,
            "S_e": S_e, "S_i": S_i,
            "B": B, "n_N": n_N}
