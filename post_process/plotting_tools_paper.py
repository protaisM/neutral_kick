import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, Normalize, SymLogNorm, TwoSlopeNorm

import plotting_tools as tools
from linear_log_norm import LinearLogNorm


def plot_kin_terms_iz(common, simulation,
                      title=None, cmap="RdBu_r"):
    """Plot distribution functions and kinetic source terms."""
    f_N = common["f_N"]
    v_pll = common["v_pll"]
    v_perp = common["v_perp"]

    S_sink = simulation["S_sink_e"]
    S_source = simulation["S_source_e"]
    S_ejec = simulation["S_ejec_e"]
    S_rad = simulation["S_rad"]
    f = simulation["f_e"]

    tools._set_plot_style()

    fig, axd = plt.subplot_mosaic([["f_e", "sink", "source", "ejec", "rad"],
                                   ["f_N", "sink", "source", "ejec", "rad"]],
                                  figsize=(10.5, 4.5),
                                  layout="constrained", dpi=400,
                                  gridspec_kw={"width_ratios": [0.8, 1, 1, 1, 1]})
    ax_fe = axd["f_e"]
    ax_fN = axd["f_N"]
    ax_sink = axd["sink"]
    ax_source = axd["source"]
    ax_ejec = axd["ejec"]
    ax_rad = axd["rad"]

    axs = (ax_fe, ax_fN, ax_sink, ax_source, ax_ejec)
    for ax in axs:
        ax.set_box_aspect(2)

    # Distribution functions
    im_fe = tools._plot_heatmap(ax_fe, f, v_pll, v_perp,
                                cmap=cmap, norm="lin")
    im_fN = tools._plot_heatmap(ax_fN, f_N, v_pll, v_perp,
                                cmap=cmap, norm="lin")
    # Kinetic terms
    im_sink = tools._plot_heatmap(ax_sink, S_sink, v_pll, v_perp,
                                  cmap=cmap, norm="lin")
    im_source = tools._plot_heatmap(ax_source, S_source, v_pll, v_perp,
                                    cmap=cmap, norm="lin")
    im_ejec = tools._plot_heatmap(ax_ejec, S_ejec, v_pll, v_perp,
                                  cmap=cmap, norm="symlog", linthresh=1e-6)
    im_rad = tools._plot_heatmap(ax_rad, S_rad, v_pll, v_perp,
                                 cmap=cmap, norm="symlog_centered", linthresh=1e-6)

    # Titles
    ax_fe.set_title(r"$f_e$")
    ax_fN.set_title(r"$f_N$")
    ax_sink.set_title(r"$(\partial f_e/\partial t)_{\mathrm{sink}}$")
    ax_source.set_title(r"$(\partial f_e/\partial t)_{\mathrm{source}}$")
    ax_ejec.set_title(r"$(\partial f_e/\partial t)_{\mathrm{ejec}}$")
    ax_rad.set_title(r"$(\partial f_e/\partial t)_{\mathrm{rad}}$")

    # Labels
    ax_fe.set_ylabel(r"$v_\parallel[v_{T_0}]$")
    ax_fN.set_ylabel(r"$v_\parallel[v_{T_0}]$")
    ax_fN.set_xlabel(r"$v_\perp[v_{T_0}]$")
    ax_sink.set_xlabel(r"$v_\perp[v_{T_0}]$")
    ax_source.set_xlabel(r"$v_\perp[v_{T_0}]$")
    ax_ejec.set_xlabel(r"$v_\perp[v_{T_0}]$")
    ax_rad.set_xlabel(r"$v_\perp[v_{T_0}]$")

    # Zero velocity
    tools._add_zero_line(ax_fe, v_perp)
    tools._add_zero_line(ax_fN, v_perp)

    # Colorbars
    fig.colorbar(im_fe, ax=ax_fe, fraction=0.046, pad=0.04)
    fig.colorbar(im_fN, ax=ax_fN, fraction=0.046, pad=0.04)
    fig.colorbar(im_sink, ax=ax_sink, orientation="horizontal",
                 pad=0.02, fraction=0.03)
    fig.colorbar(im_source, ax=ax_source,
                 orientation="horizontal", pad=0.02, fraction=0.03)
    fig.colorbar(im_ejec, ax=ax_ejec, orientation="horizontal",
                 pad=0.02, fraction=0.03)
    fig.colorbar(im_rad, ax=ax_rad, orientation="horizontal",
                 pad=0.02, fraction=0.03)
    if title is not None:
        fig.suptitle(title)

    return fig


def compare_kin_fluid_log(common, kin, fluid,
                          title=None, linthresh=1e-6, cmap="RdBu_r",):
    """Compare two signed kinetic/fluid source terms in symlog scale"""

    v_pll = common["v_pll"]
    v_perp = common["v_perp"]

    tools._set_plot_style()
    extent = tools._heatmap_extent(v_pll, v_perp)

    vmax = max(np.nanmax(np.abs(kin)), np.nanmax(np.abs(fluid)))
    color_norm = SymLogNorm(linthresh=linthresh, vmin=-vmax, vmax=vmax)

    fig, axd = plt.subplot_mosaic([["kin", "fluid", "perp"],
                                   ["kin", "fluid", "pll"]],
                                  figsize=(8.5, 5.5),
                                  layout="constrained", dpi=400,
                                  gridspec_kw={"width_ratios": [1, 1, 0.9]})
    ax_kin = axd["kin"]
    ax_fluid = axd["fluid"]
    ax_perp = axd["perp"]
    ax_pll = axd["pll"]

    # Heatmaps
    for ax, data, label in ((ax_kin, kin, "Kinetic"),
                            (ax_fluid, fluid, "Fluid")):
        im = ax.imshow(data, origin="lower", extent=extent, aspect="auto",
                       cmap=cmap, norm=color_norm, rasterized=True)
        ax.set_title(label)
        ax.set_xlabel(r"$v_\perp[v_{T_0}]$")
        ax.tick_params(direction="in", top=True, right=True)
        ax.set_box_aspect(2)

    ax_kin.set_ylabel(r"$v_\parallel[v_{T_0}]$")

    # find slices
    i_pll0 = np.argmin(np.abs(v_pll))
    i_perp0 = np.argmin(np.abs(v_perp))

    # v_pll = 0 slice
    ax_perp.plot(v_perp, kin[i_pll0, :], color="tab:blue",
                 lw=1.5, label="Kinetic", zorder=0)
    ax_perp.plot(v_perp, fluid[i_pll0, :], color="tab:red",
                 lw=1.5, label="Fluid", zorder=0)
    ax_perp.axhline(0, color="black", lw=0.7, alpha=0.6, zorder=2)
    ax_perp.set_yscale("symlog", linthresh=linthresh)
    ax_perp.set_title(r"$v_\parallel = 0$")
    ax_perp.set_xlabel(r"$v_\perp[v_{T_0}]$")
    ax_perp.set_ylabel(r"$\partial f/\partial t$")
    ax_perp.axhspan(-linthresh, linthresh, color="0.85", alpha=0.5, zorder=2)
    ax_perp.legend(frameon=False, fontsize=8)

    # v_perp = 0 slice
    ax_pll.plot(v_pll, kin[:, i_perp0], color="tab:blue", lw=1.5, zorder=0)
    ax_pll.plot(v_pll, fluid[:, i_perp0], color="tab:red", lw=1.5, zorder=0)
    ax_pll.axhline(0, color="black", lw=0.7, alpha=0.6, zorder=2)
    ax_pll.set_yscale("symlog", linthresh=linthresh)
    ax_pll.set_title(r"$v_\perp = 0$")
    ax_pll.set_xlabel(r"$v_\parallel[v_{T_0}]$")
    ax_pll.set_ylabel(r"$\partial f/\partial t$")
    ax_pll.axhspan(-linthresh, linthresh, color="0.85", alpha=0.5, zorder=0)

    cbar = fig.colorbar(im, ax=[ax_kin, ax_fluid], location="bottom", pad=0.02)
    if title is not None:
        cbar.set_label(title)

    return fig


def compare_kin_fluid_linear_lin_log_4plots(common, kin, fluid,
                                            title=None, linthresh=1e-6,
                                            linthresh_0=1e-3, cmap="RdBu_r",):
    """Compare signed kinetic/fluid terms using two different scales."""

    v_pll = common["v_pll"]
    v_perp = common["v_perp"]

    tools._set_plot_style()
    extent = tools._heatmap_extent(v_pll, v_perp)

    vmax = max(np.nanmax(np.abs(kin)), np.nanmax(np.abs(fluid)))
    vmin_around_0 = min(np.nanmin(kin), np.nanmin(fluid))
    color_norm_around_0 = LinearLogNorm(threshold=linthresh_0,
                                        vmin=vmin_around_0, vmax=vmax)
    color_norm_log = SymLogNorm(linthresh=linthresh, vmin=-vmax, vmax=vmax)

    # Figure layout
    fig, axd = plt.subplot_mosaic(
        [["kin_log", "fluid_log", "cbar_log", "perp"],
         ["kin_around0", "fluid_around0", "cbar_around0", "pll"]],
        figsize=(7, 7), layout="constrained", dpi=400,
        gridspec_kw={"width_ratios": [1, 1, 0.05, 1.2]})
    ax_kin_around0 = axd["kin_around0"]
    ax_fluid_around0 = axd["fluid_around0"]
    ax_kin_log = axd["kin_log"]
    ax_fluid_log = axd["fluid_log"]
    ax_cbar_around0 = axd["cbar_around0"]
    ax_cbar_log = axd["cbar_log"]
    ax_perp = axd["perp"]
    ax_pll = axd["pll"]

    # Heatmaps
    heatmaps = [(ax_kin_around0,   kin,   color_norm_around_0, "Kinetic"),
                (ax_fluid_around0, fluid, color_norm_around_0, "Fluid"),
                (ax_kin_log,       kin,   color_norm_log,      "Kinetic"),
                (ax_fluid_log,     fluid, color_norm_log,      "Fluid")]
    images = {}
    for name, (ax, data, norm, label) in zip(
            ["kin_around0", "fluid_around0", "kin_log", "fluid_log"],
            heatmaps):
        images[name] = ax.imshow(data, origin="lower", extent=extent,
                                 aspect="auto", cmap=cmap, norm=norm,
                                 rasterized=True)
        ax.set_title(label)
        ax.set_xlabel(r"$v_\perp[v_{T_0}]$")
        ax.tick_params(direction="in", top=True, right=True)
        ax.set_box_aspect(2)

    ax_kin_around0.set_ylabel(r"$v_\parallel[v_{T_0}]$")
    ax_kin_log.set_ylabel(r"$v_\parallel[v_{T_0}]$")

    # Colorbars
    cbar_around0 = fig.colorbar(images["kin_around0"], cax=ax_cbar_around0,
                                orientation="vertical")
    cbar_log = fig.colorbar(images["kin_log"], cax=ax_cbar_log,
                            orientation="vertical")
    if title is not None:
        cbar_around0.set_label(title, rotation=90)
        cbar_log.set_label(title, rotation=90)

    # contour to compare the two
    ax_fluid_log.contour(kin, levels=[0], colors="black",
                         linewidths=1.2, linestyles="dashed",
                         origin="lower", extent=extent)

    # Find slices
    i_pll0 = np.argmin(np.abs(v_pll))
    i_perp0 = np.argmin(np.abs(v_perp))

    # v_parallel = 0 slice
    ax_perp.plot(v_perp, kin[i_pll0, :], color="tab:blue",
                 lw=1.5, label="Kinetic", zorder=0)
    ax_perp.plot(v_perp, fluid[i_pll0, :],
                 color="tab:red", lw=1.5, label="Fluid", zorder=0)
    ax_perp.axhline(0, color="black", lw=0.7, alpha=0.6, zorder=2)
    ax_perp.set_yscale("symlog", linthresh=linthresh)
    ax_perp.set_title(r"$\partial f/\partial t(v_\parallel = 0)$")
    ax_perp.set_xlabel(r"$v_\perp[v_{T_0}]$")
    ax_perp.axhspan(-linthresh, linthresh, color="0.85", alpha=0.5, zorder=2)
    ax_perp.legend(frameon=False, fontsize=8)
    ax_perp.set_box_aspect(1)

    # v_perp = 0 slice
    ax_pll.plot(v_pll, kin[:, i_perp0], color="tab:blue", lw=1.5, zorder=0)
    ax_pll.plot(v_pll, fluid[:, i_perp0], color="tab:red", lw=1.5, zorder=0)
    ax_pll.axhline(0, color="black", lw=0.7, alpha=0.6, zorder=2)
    ax_pll.set_yscale("symlog", linthresh=linthresh)
    ax_pll.set_title(r"$\partial f/\partial t(v_\perp = 0)$")
    ax_pll.set_xlabel(r"$v_\parallel[v_{T_0}]$")
    ax_pll.axhspan(-linthresh, linthresh, color="0.85", alpha=0.5, zorder=0)
    ax_pll.set_box_aspect(1)

    return fig


def compare_two_simulations(common, sim1, sim2, title=None,
                            linthresh=1e-6, cmap="RdBu_r",):
    """Compare two simulations for the source term"""

    v_pll = common["v_pll"]
    v_perp = common["v_perp"]

    tools._set_plot_style()

    extent = tools._heatmap_extent(v_pll, v_perp)

    data1 = sim1["S_I"] - sim1["fluid"]
    data2 = sim2["S_I"] - sim2["fluid"]
    vmax = max(np.nanmax(np.abs(data1)), np.nanmax(np.abs(data2)))
    color_norm = SymLogNorm(linthresh=linthresh, vmin=-vmax, vmax=vmax)

    fig, axd = plt.subplot_mosaic([["f_e_pll", "data1", "data2"],
                                   ["f_e_perp", "data1", "data2"], ],
                                  figsize=(8.5, 5.5),
                                  layout="constrained", dpi=400,
                                  gridspec_kw={"width_ratios": [0.9, 1, 1]})
    ax1 = axd["data1"]
    ax2 = axd["data2"]
    ax_perp = axd["f_e_perp"]
    ax_pll = axd["f_e_pll"]

    # Heatmaps
    for ax, sim in ((ax1, sim1), (ax2, sim2)):
        data = sim["S_I"] - sim["fluid"]
        im = ax.imshow(data, origin="lower", extent=extent, aspect="auto",
                       cmap=cmap, norm=color_norm, interpolation="bicubic",
                       rasterized=True)
        ax.set_title(rf"$T_e=${sim['T_e']}eV")
        ax.set_xlabel(r"$v_\perp[v_{T_0}]$")
        ax.tick_params(direction="in", top=True, right=True)
        ax.set_box_aspect(2)

    ax1.set_ylabel(r"$v_\parallel[v_{T_0}]$")

    # find slices
    i_pll0 = np.argmin(np.abs(v_pll))
    i_perp0 = np.argmin(np.abs(v_perp))

    # graphs
    for sim, color in ((sim1, "tab:blue"), (sim2, "tab:red")):
        f_e = sim["f_e"]
        ax_pll.plot(v_pll, f_e[:, i_perp0],
                    label=f"{sim['T_e']}eV", color=color,
                    lw=1.5, zorder=0)
        ax_perp.plot(v_perp, f_e[i_pll0, :],
                     color=color, lw=1.5,  zorder=0)

    ax_pll.axhline(0, color="black", lw=0.7, alpha=0.6, zorder=2)
    ax_pll.set_title(r"$f_e(v_\perp = 0)$")
    ax_pll.set_xlabel(r"$v_\parallel[v_{T_0}]$")
    ax_pll.legend(frameon=False, fontsize=8)

    ax_perp.axhline(0, color="black", lw=0.7, alpha=0.6, zorder=2)
    ax_perp.set_title(r"$f_e(v_\parallel = 0)$")
    ax_perp.set_xlabel(r"$v_\perp[v_{T_0}]$")

    # Colorbar
    cbar = fig.colorbar(im, ax=[ax1, ax2], location="bottom", pad=0.02)
    if title is not None:
        cbar.set_label(title)

    return fig
