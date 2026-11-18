from pathlib import Path
import numpy as np
import yaml


def get_neutrals_common_data(parent_dir):
    """
    Load common data neutrals
    """

    parent_dir = Path(parent_dir)
    with open(parent_dir / "input.yaml") as input:
        params = yaml.safe_load(input)
    T_0 = params["T_0"]
    n_0 = params["n_0"]
    B_0 = params["B_0"]
    sqrt_mi_me = params["sqrt_mi_me"]
    T_N = params["T_N"]
    u_N = params["u_N"]
    N_vpll = params["N_vpll"]
    N_mu = params["N_mu"]
    N_u = params["N_u"]
    N_vperp_table = params["N_vperp_table"]

    print("Loading common data:")
    print(f"T_0 = {T_0}, T_N = {T_N}, v_N_pll = {u_N}")

    v_pll_grid = np.fromfile(parent_dir / "v_pll_grid.bin", dtype=np.float64)
    mu_grid = np.fromfile(parent_dir / "mu_grid.bin", dtype=np.float64)
    v_perp_table = np.fromfile(
        parent_dir / "v_perp_table.bin", dtype=np.float64)

    G_N_in = np.fromfile(parent_dir / "G_N_in.bin",
                         dtype=np.float64).reshape((N_vpll, N_vperp_table))
    G_N_sc = np.fromfile(parent_dir / "G_N_sc.bin",
                         dtype=np.float64).reshape((N_vpll, N_vperp_table, N_u))
    G_N_ej = np.fromfile(parent_dir / "G_N_ej.bin",
                         dtype=np.float64).reshape((N_vpll, N_vperp_table, N_u))

    return {"G_N_in": G_N_in, "G_N_sc": G_N_sc, "G_N_ej": G_N_ej,
            "v_pll_grid": v_pll_grid, "mu_grid": mu_grid,
            "v_perp_table": v_perp_table,
            "N_vpll": N_vpll, "N_mu": N_mu, "N_u": N_u,
            "N_vperp_table": N_vperp_table,
            "B_0": B_0, "T_0": T_0, "n_0": n_0, "sqrt_mi_me": sqrt_mi_me,
            "u_N": u_N, "T_N": T_N}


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
