import matplotlib.pyplot as plt
import numpy as np

import tools.plotting_tools_common as plt_tools


def load_scan_cx(location):
    """Load the scan results from a directory."""
    T_arr = np.fromfile(location / "T_arr.bin", dtype=np.float64)
    u_arr = np.fromfile(location / "u_arr.bin", dtype=np.float64)
    n_T, n_u = len(T_arr), len(u_arr)

    normalisation = np.fromfile(location / "normalisation.bin",
                                dtype=np.float64)
    B_0, T_0, n_0, sqrt_mi_me = normalisation

    neutrals = np.fromfile(location / "neutrals.bin", dtype=np.float64)
    v_N_fluid, T_N = neutrals

    print(f"{location}: T_0 = {T_0}, T_N = {T_N}, v_N_pll = {v_N_fluid}")

    data = {}
    for quantity in ("density", "flux", "energy"):
        for model in ("kin", "fluid"):
            filename = location / f"{model}_{quantity}.bin"
            data[f"{model}_{quantity}"] = np.fromfile(
                filename, dtype=np.float64).reshape((n_T, n_u))

    return T_arr, u_arr, T_0, data, T_N


def plot_single_location_cx(T_arr, u_arr, T_0, data):
    """Plot density, momentum, and energy comparisons."""
    plt_tools.discrepency_fluid_kinetic(data["kin_density"],
                                        data["fluid_density"],
                                        T_arr, u_arr, T_0, "Density source")

    # Preserve the existing sign convention.
    plt_tools.discrepency_fluid_kinetic(-data["kin_flux"],
                                        -data["fluid_flux"],
                                        T_arr, u_arr, T_0, "Momentum sink")

    plt_tools.discrepency_fluid_kinetic(-data["kin_energy"],
                                        -data["fluid_energy"],
                                        T_arr, u_arr, T_0, "Energy sink")


def plot_error_grid(scans):
    """Plot momentum and energy errors for two locations with a shared colorbar."""
    fig, axs = plt.subplots(2, 2, figsize=(10, 8),
                            constrained_layout=True, dpi=400)

    plt_tools._set_plot_style()
    errors = []

    # Calculate all errors first to determine a common color scale.
    for location, scan in scans:
        _, _, _, data, _ = scan

        for quantity in ("flux", "energy"):
            kin = -data[f"kin_{quantity}"]
            fluid = -data[f"fluid_{quantity}"]

            error = np.where(np.abs(kin) > 1e-14,
                             100 * (kin - fluid) / fluid, 0.0)
            errors.append(error)

    # Shared color limits across all four plots.
    vmin = min(np.nanmin(error) for error in errors)
    vmax = max(np.nanmax(error) for error in errors)

    # Plot the four error maps.
    for row, (location, scan) in enumerate(scans):
        T_arr, u_arr, T_0, data, TN = scan

        extent = [u_arr[0], u_arr[-1],
                  T_0 * T_arr[0], T_0 * T_arr[-1]]

        for col, quantity in enumerate(("flux", "energy")):
            error = errors[2 * row + col]

            im = axs[row, col].imshow(error, origin="lower", extent=extent,
                                      aspect="auto", cmap="plasma",
                                      vmin=vmin, vmax=vmax,
                                      interpolation="nearest", rasterized=True)
            contours = axs[row, col].contour(error, 5,
                                             colors="black", origin="lower", extent=extent)
            plt.clabel(contours, fmt='%2.2f', inline=True)

            name = "Momentum" if quantity == "flux" else "Energy"
            print(TN)
            if TN == 0.:
                neutrals = r"$T_N=T_i$"
            else:
                neutrals = rf"$T_N={TN}$eV"
            axs[row, col].set_title(f"{name} error [%] ({neutrals})")
            axs[row, col].set_xlabel(r"$u_i[v_{T_0}]$")
            axs[row, col].set_ylabel(r"$T_i[eV]$")
            axs[row, col].tick_params(direction="in", top=True, right=True)

    # One colorbar shared by all four subplots.
    fig.colorbar(im, ax=axs, location="right", pad=0.02)
    # cbar.set_label("Discrepancy [%]")

    fig.savefig("momentum_energy_errors.pdf", bbox_inches="tight")
    return fig
