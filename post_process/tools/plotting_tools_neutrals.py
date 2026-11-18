import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, Normalize, SymLogNorm
from math import pi

import tools.plotting_tools_common as tools


def plot_kinetic_terms_mu(common, simulation,
                          title=None, cmap="RdBu_r", save=True):
    """Plot distribution functions and kinetic source terms."""
    v_pll_grid = common["v_pll_grid"]
    mu_grid = common["mu_grid"]

    S_e = simulation["S_e"]
    S_i = simulation["S_i"]
    f_e = simulation["f_e"]
    f_i = simulation["f_i"]

    tools._set_plot_style()

    fig, axd = plt.subplot_mosaic([["f_e", "f_i", "S_e", "S_i", "S_e_log", "S_i_log"],
                                   ["f_e_1d", "f_i_1d", "S_e_1d", "S_i_1d", "S_e_log_1d", "S_i_log_1d"]],
                                  figsize=(10, 8),
                                  layout=None, dpi=400,
                                  gridspec_kw={"width_ratios": [1, 1, 1, 1, 1, 1],
                                               "height_ratios": [4, 1],
                                               "wspace": 0.05,
                                               "hspace": 0.1})
    ax_fe = axd["f_e"]
    ax_fi = axd["f_i"]
    ax_Se = axd["S_e"]
    ax_Si = axd["S_i"]
    ax_Selog = axd["S_e_log"]
    ax_Silog = axd["S_i_log"]

    ax_fe_1d = axd["f_e_1d"]
    ax_fi_1d = axd["f_i_1d"]
    ax_Se_1d = axd["S_e_1d"]
    ax_Si_1d = axd["S_i_1d"]
    ax_Selog_1d = axd["S_e_log_1d"]
    ax_Silog_1d = axd["S_i_log_1d"]

    axs = (ax_fe, ax_fi, ax_Se, ax_Si, ax_Selog, ax_Silog)
    for ax in axs:
        ax.set_box_aspect(2)

    # Distribution functions
    im_fe = tools._plot_heatmap(ax_fe, f_e, v_pll_grid, mu_grid,
                                cmap=cmap, norm="lin")
    ax_fe.set_title(r"$f_e$")
    ax_fe.set_ylabel(r"$v_\parallel[v_{T_0}]$")
    im_fi = tools._plot_heatmap(ax_fi, f_i, v_pll_grid, mu_grid,
                                cmap=cmap, norm="lin")
    ax_fi.set_title(r"$f_i$")

    # Kinetic terms
    im_Se = tools._plot_heatmap(ax_Se, S_e, v_pll_grid, mu_grid,
                                cmap=cmap, norm="lin")
    ax_Se.set_title(r"$\partial f_e/\partial t$")
    im_Si = tools._plot_heatmap(ax_Si, S_i, v_pll_grid, mu_grid,
                                cmap=cmap, norm="lin")
    ax_Si.set_title(r"$\partial f_i/\partial t$")
    im_Selog = tools._plot_heatmap(ax_Selog, S_e, v_pll_grid, mu_grid,
                                   cmap=cmap, norm="symlog_centered", linthresh=1e-6)
    ax_Selog.set_title(r"$\partial f_e/\partial t$")
    im_Silog = tools._plot_heatmap(ax_Silog, S_i, v_pll_grid, mu_grid,
                                   cmap=cmap, norm="symlog_centered",
                                   linthresh=1e-6)
    ax_Silog.set_title(r"$\partial f_i/\partial t$")

    # Remove y ticks/labels from all but the first plot
    for ax in axs[1:]:
        # ax.set_xticks([0, 2, 4])
        ax.set_yticks([])

    # Colorbars
    ims = (im_fe, im_fi, im_Se, im_Si, im_Selog, im_Silog)
    for im, ax in zip(ims, axs):
        ax.set_xlabel(r"$\mu[\mu_0]$")
        tools._add_zero_line(ax)
        cbar = fig.colorbar(im, ax=ax, fraction=0.03,
                            pad=0.09, shrink=0.9, aspect=9,
                            orientation="horizontal")
        if im == im_Selog:
            cbar_Selog = cbar
        if im == im_Silog:
            cbar_Silog = cbar
        cbar.ax.tick_params(labelsize=7)
    cbar_Selog.set_ticks([-1e-5, -1e-3, 0, 1e-3, 1e-5])
    cbar_Silog.set_ticks([-1e-5, -1e-3, 0, 1e-3, 1e-5])

    axs_1d = (ax_fe_1d, ax_fi_1d, ax_Se_1d, ax_Si_1d)
    datas = (f_e, f_i, S_e, S_i)
    i_mu_0 = np.argmin(np.abs(mu_grid))
    i_mu_th = np.argmin(np.abs(mu_grid - 1))
    for ax, data in zip(axs_1d, datas):
        ax.set_box_aspect(1)
        ax.axhline(0, color="black", linewidth=0.5, alpha=0.5)

        norm = np.max(np.abs(data))
        ax.plot(v_pll_grid, data[:, i_mu_0] / norm,
                color="tab:blue", linewidth=1.0,
                label=r"$\mu=0$")
        ax.plot(v_pll_grid, data[:, i_mu_th] / norm,
                color="tab:red", linewidth=1.0,
                label=r"$\mu=\mu_0$")
        ax.set_xlabel(r"$v_\parallel[v_{T_0}]$")
    for ax in axs_1d[1:]:
        ax.set_yticks([])
    ax_fe_1d.legend(frameon=True, fontsize=8, loc="upper left")

    axs_1d_log = (ax_Selog_1d, ax_Silog_1d)
    datas = (S_e, S_i)
    for ax, data in zip(axs_1d_log, datas):
        ax.set_box_aspect(1)
        ax.axhline(0, color="black", linewidth=0.5, alpha=0.5)

        norm = np.max(np.abs(data))
        ax.set_yscale('symlog', linthresh=1e-6)
        ax.plot(v_pll_grid, data[:, i_mu_0] / norm,
                color="tab:blue", linewidth=1.0,
                label=r"$\mu=0$")
        ax.plot(v_pll_grid, data[:, i_mu_th] / norm,
                color="tab:red", linewidth=1.0,
                label=r"$\mu=\mu_0$")
        ax.set_xlabel(r"$v_\parallel[v_{T_0}]$")
    ax_fe_1d.legend(frameon=True, fontsize=8, loc="upper left")
    ax_Silog_1d.yaxis.tick_right()
    ax_Selog_1d.set_yticks([])
    ax_Silog_1d.set_yticks([-1e-1, -1e-3, -1e-5, 0, 1e-5, 1e-3, 1e-1])

    if save:
        plt.savefig(f"pdf_plots/kin_terms_mu.pdf")

    return fig


def plot_kinetic_terms_vperp(common, simulation,
                             title=None, cmap="RdBu_r", save=True):
    """Plot distribution functions and kinetic source terms."""
    v_pll_grid = common["v_pll_grid"]
    mu_grid = common["mu_grid"]
    vperp_grid = np.sqrt(2 * mu_grid * simulation["B"])

    S_e = simulation["S_e"]
    S_i = simulation["S_i"]
    f_e = simulation["f_e"]
    f_i = simulation["f_i"]

    tools._set_plot_style()

    fig, axd = plt.subplot_mosaic([["f_e", "f_i", "S_e", "S_i", "S_e_log", "S_i_log"],
                                   ["f_e_1d", "f_i_1d", "S_e_1d", "S_i_1d", "S_e_log_1d", "S_i_log_1d"]],
                                  figsize=(10, 8),
                                  layout=None, dpi=400,
                                  gridspec_kw={"width_ratios": [1, 1, 1, 1, 1, 1],
                                               "height_ratios": [4, 1],
                                               "wspace": 0.05,
                                               "hspace": 0.1})
    ax_fe = axd["f_e"]
    ax_fi = axd["f_i"]
    ax_Se = axd["S_e"]
    ax_Si = axd["S_i"]
    ax_Selog = axd["S_e_log"]
    ax_Silog = axd["S_i_log"]

    ax_fe_1d = axd["f_e_1d"]
    ax_fi_1d = axd["f_i_1d"]
    ax_Se_1d = axd["S_e_1d"]
    ax_Si_1d = axd["S_i_1d"]
    ax_Selog_1d = axd["S_e_log_1d"]
    ax_Silog_1d = axd["S_i_log_1d"]

    aspect_ratio = 2 * v_pll_grid[-1] / vperp_grid[-1]
    axs = (ax_fe, ax_fi, ax_Se, ax_Si, ax_Selog, ax_Silog)
    for ax in axs:
        ax.set_box_aspect(aspect_ratio)

    # Distribution functions
    im_fe = tools._plot_heatmap(ax_fe, f_e, v_pll_grid, vperp_grid,
                                cmap=cmap, norm="lin")
    ax_fe.set_title(r"$f_e$")
    ax_fe.set_ylabel(r"$v_\parallel[v_{T_0}]$")
    im_fi = tools._plot_heatmap(ax_fi, f_i, v_pll_grid, vperp_grid,
                                cmap=cmap, norm="lin")
    ax_fi.set_title(r"$f_i$")

    # Kinetic terms
    im_Se = tools._plot_heatmap(ax_Se, S_e, v_pll_grid, vperp_grid,
                                cmap=cmap, norm="lin")
    ax_Se.set_title(r"$\partial f_e/\partial t$")
    im_Si = tools._plot_heatmap(ax_Si, S_i, v_pll_grid, vperp_grid,
                                cmap=cmap, norm="lin")
    ax_Si.set_title(r"$\partial f_i/\partial t$")
    im_Selog = tools._plot_heatmap(ax_Selog, S_e, v_pll_grid, vperp_grid,
                                   cmap=cmap, norm="symlog_centered",
                                   linthresh=1e-6)
    ax_Selog.set_title(r"$\partial f_e/\partial t$")
    im_Silog = tools._plot_heatmap(ax_Silog, S_i, v_pll_grid, vperp_grid,
                                   cmap=cmap, norm="symlog_centered",
                                   linthresh=1e-6)
    ax_Silog.set_title(r"$\partial f_i/\partial t$")

    # Remove y ticks/labels from all but the and the first plot
    for ax in axs[1:]:
        # ax.set_xticks([0, 2, 4])
        ax.set_yticks([])

    # Colorbars
    ims = (im_fe, im_fi, im_Se, im_Si, im_Selog, im_Silog)
    for im, ax in zip(ims, axs):
        ax.set_xlabel(r"$v_\perp[v_{T_0}]$")
        tools._add_zero_line(ax)
        cbar = fig.colorbar(im, ax=ax, fraction=0.03,
                            pad=0.09, shrink=0.9, aspect=9,
                            orientation="horizontal")
        if im == im_Selog:
            cbar_Selog = cbar
        if im == im_Silog:
            cbar_Silog = cbar
        cbar.ax.tick_params(labelsize=7)
    cbar_Selog.set_ticks([-1e-5, -1e-3, 0, 1e-3, 1e-5])
    cbar_Silog.set_ticks([-1e-5, -1e-3, 0, 1e-3, 1e-5])

    axs_1d = (ax_fe_1d, ax_fi_1d, ax_Se_1d,
              ax_Si_1d)
    datas = (f_e, f_i, S_e, S_i)
    i_vperp_0 = np.argmin(np.abs(vperp_grid))
    i_vperp_th = np.argmin(np.abs(vperp_grid - 1))
    for ax, data in zip(axs_1d, datas):
        ax.set_box_aspect(1)
        ax.axhline(0, color="black", linewidth=0.5, alpha=0.5)

        norm = np.max(np.abs(data))
        ax.plot(v_pll_grid, data[:, i_vperp_0] / norm,
                color="tab:blue", linewidth=1.0,
                label=r"$v_\perp=0$")
        ax.plot(v_pll_grid, data[:, i_vperp_th] / norm,
                color="tab:red", linewidth=1.0,
                label=r"$v_\perp=v_{T_0}$")
        ax.set_xlabel(r"$v_\parallel[v_{T_0}]$")
    for ax in axs_1d[1:]:
        ax.set_yticks([])
    ax_fe_1d.legend(frameon=True, fontsize=8, loc="upper left")

    axs_1d_log = (ax_Selog_1d, ax_Silog_1d)
    datas = (S_e, S_i)
    for ax, data in zip(axs_1d_log, datas):
        ax.set_box_aspect(1)
        ax.axhline(0, color="black", linewidth=0.5, alpha=0.5)

        norm = np.max(np.abs(data))
        ax.set_yscale('symlog', linthresh=1e-6)
        ax.plot(v_pll_grid, data[:, i_vperp_0] / norm,
                color="tab:blue", linewidth=1.0,
                label=r"$v_\perp=0$")
        ax.plot(v_pll_grid, data[:, i_vperp_th] / norm,
                color="tab:red", linewidth=1.0,
                label=r"$v_\perp=v_{T_0}$")
        ax.set_xlabel(r"$v_\parallel[v_{T_0}]$")
    ax_Selog_1d.set_yticks([])
    ax_Silog_1d.yaxis.tick_right()
    ax_Silog_1d.set_yticks([-1e-1, -1e-3, -1e-5, 0, 1e-5, 1e-3, 1e-1])

    if save:
        plt.savefig(f"pdf_plots/kin_terms_vperp.pdf")

    return fig


def compare_kin_fluid_2plots(common, terms, title=None,
                             linthresh=1e-6, cmap="RdBu_r", save=True):
    """Compare two signed kinetic/fluid source terms in symlog scale"""

    v_pll = common["v_pll"]
    v_perp = common["v_perp"]
    kin = terms["kin"]
    fluid = terms["fluid"]
    T_e = terms["T_e"]
    u_e = terms["u_e"]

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
                       cmap=cmap, norm=color_norm, rasterized=True,
                       interpolation="nearest")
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

    fig.colorbar(im, ax=[ax_kin, ax_fluid], location="bottom", pad=0.02)

    if save:
        plt.savefig(
            f"pdf_plots/comp_fluid_kin_Te{T_e}_ue{u_e}.pdf")
    return fig


def compare_kin_fluid_4plots(common, terms, linthresh=1e-6,
                             cmap="RdBu_r", save=True):
    """Compare signed kinetic/fluid terms using two different scales."""

    v_pll = common["v_pll"]
    v_perp = common["v_perp"]
    kin = terms["kin"]
    fluid = terms["fluid"]
    T_e = terms["T_e"]
    u_e = terms["u_e"]

    tools._set_plot_style()
    extent = tools._heatmap_extent(v_pll, v_perp)

    vmax = max(np.nanmax(np.abs(kin)), np.nanmax(np.abs(fluid)))
    color_norm_log = SymLogNorm(linthresh=linthresh, vmin=-vmax, vmax=vmax)
    vmin_around_0 = 1e-4
    color_norm_around_0 = LogNorm(vmin=vmin_around_0, vmax=vmax)

    # Figure layout
    fig, axd = plt.subplot_mosaic(
        [["kin_log", "fluid_log", "cbar_log", "perp", "diff_ratio"],
         ["kin_around0", "fluid_around0", "cbar_around0", "pll", "diff_ratio"]],
        figsize=(9.5, 7), layout="constrained", dpi=400,
        gridspec_kw={"width_ratios": [1, 1, 0.05, 1.2, 1]})
    ax_kin_around0 = axd["kin_around0"]
    ax_fluid_around0 = axd["fluid_around0"]
    ax_kin_log = axd["kin_log"]
    ax_fluid_log = axd["fluid_log"]
    ax_cbar_around0 = axd["cbar_around0"]
    ax_cbar_log = axd["cbar_log"]
    ax_perp = axd["perp"]
    ax_pll = axd["pll"]
    ax_diff = axd["diff_ratio"]

    axs = (ax_kin_around0, ax_fluid_around0, ax_kin_log, ax_fluid_log)

    ax_kin_around0.imshow(kin, origin="lower", extent=extent, aspect="auto",
                          cmap=cmap, norm=color_norm_around_0, rasterized=True)
    fl_around0 = ax_fluid_around0.imshow(fluid, origin="lower", extent=extent,
                                         aspect="auto", cmap=cmap,
                                         norm=color_norm_around_0, rasterized=True)
    ax_kin_log.imshow(kin, origin="lower", extent=extent, aspect="auto",
                      cmap=cmap, norm=color_norm_log, rasterized=True)
    fl_log = ax_fluid_log.imshow(fluid, origin="lower", extent=extent,
                                 aspect="auto", cmap=cmap,
                                 norm=color_norm_log, rasterized=True)

    ax_kin_log.set_title("Kinetic")
    ax_fluid_log.set_title("Fluid")
    for ax in axs:
        ax.set_box_aspect(2)
        ax.set_xlabel(r"$v_\perp[v_{T_0}]$")
        ax.tick_params(direction="in", top=True, right=True)
        ax.contour(kin, levels=[0], colors="black",
                   linewidths=1.2, linestyles="dashed",
                   origin="lower", extent=extent)

    for ax in (ax_kin_log, ax_kin_around0):
        ax.set_ylabel(r"$v_\parallel[v_{T_0}]$")
    for ax in (ax_fluid_log, ax_fluid_around0):
        ax.set_yticks([])
    for ax in (ax_kin_around0, ax_fluid_around0):
        ax.set_xlim(0, 2)
        ax.set_ylim(-2, 2)

    # Colorbars
    fig.colorbar(fl_around0, cax=ax_cbar_around0, orientation="vertical")
    fig.colorbar(fl_log, cax=ax_cbar_log, orientation="vertical")

    # Find slices
    i_pll0 = np.argmin(np.abs(v_pll))
    i_perp0 = np.argmin(np.abs(v_perp))

    _plot_slices_removed_zero(
        ax_perp, kin[i_pll0, :], fluid[i_pll0, :], v_perp)
    ax_perp.set_title(r"$\partial f/\partial t(v_\parallel = 0)$")
    _plot_slices_removed_zero(
        ax_pll, kin[:, i_perp0], fluid[:, i_perp0], v_pll)
    ax_pll.set_xlabel(r"$v_\parallel[v_{T_0}]$")
    ax_pll.set_title(r"$\partial f/\partial t(v_\perp = 0)$")

    im = _plot_diff_ratio(ax_diff, common, terms)
    ax_diff.set_title("Discrepancy")
    fig.colorbar(im, ax=ax_diff, pad=0.02, fraction=0.05, shrink=0.5)

    if save:
        plt.savefig(
            f"pdf_plots/comp_fluid_kin_4plots_Te{T_e}_ue{u_e}.pdf")

    return fig


def _plot_slices_shaded_zero(ax, data_kin, data_fluid, v, linthresh=1e-7):
    """Plot kinetic and fluid curves with the linear symlog region shaded."""

    ax.plot(v, data_kin, color="tab:blue",
            lw=1.5, label="Kinetic", zorder=0)
    ax.plot(v, data_fluid,
            color="tab:red", lw=1.5, label="Fluid", zorder=0)
    ax.axhline(0, color="black", lw=0.7, alpha=0.6, zorder=2)
    ax.set_yscale("symlog", linthresh=linthresh, linscale=1)
    ax.set_title(r"$\partial f/\partial t(v_\parallel = 0)$")
    ax.set_xlabel(r"$v_\perp[v_{T_0}]$")
    ax.axhspan(-linthresh, linthresh, color="0.85", alpha=0.5, zorder=2)
    ax.legend(frameon=False, fontsize=8)
    ax.set_box_aspect(1)


def _plot_slices_removed_zero(ax, data_kin, data_fluid, v, linthresh=1e-7,
                              show_legend=True):
    """Plot kinetic and fluid curves with the linear symlog region removed."""

    ax.plot(v, data_kin, color="tab:blue",
            lw=1.5, label="Kinetic", zorder=0)
    ax.plot(v, data_fluid,
            color="tab:red", lw=1.5, label="Fluid", zorder=0)
    ax.axhline(0, color="black", lw=0.7, alpha=0.6, zorder=2)
    ax.set_yscale("symlog", linthresh=linthresh, linscale=0.01)
    ax.set_yticks([-1e-4, -1e-5, -1e-6, 0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2])
    ax.set_xlabel(r"$v_\perp[v_{T_0}]$")
    ax.axhspan(-linthresh, linthresh, color="0.85", alpha=0.5, zorder=2)
    if show_legend:
        ax.legend(frameon=True, fontsize=8)
    ax.set_box_aspect(1)


def plot_3_regions_vperp(common, terms, linthresh=1e-6,
                         cmap="RdBu_r", save=True):
    """Plot all the regions for the vperp slice"""
    v_pll = common["v_pll"]
    v_perp = common["v_perp"]
    kin = terms["kin"]
    fluid = terms["fluid"]
    T_e = terms["T_e"]
    u_e = terms["u_e"]
    tools._set_plot_style()

    # Figure layout
    fig, axd = plt.subplot_mosaic(
        [["terms", "region1", "region2", "region3"]],
        figsize=(7, 3), layout="constrained", dpi=400,
        gridspec_kw={"width_ratios": [1, 1, 1, 1]})
    ax_term = axd["terms"]
    ax_region1 = axd["region1"]
    ax_region2 = axd["region2"]
    ax_region3 = axd["region3"]

    # plot_slice
    i_pll0 = np.argmin(np.abs(v_pll))
    data_kin = kin[i_pll0, :]
    data_fluid = fluid[i_pll0, :]
    _plot_slices_removed_zero(ax_term, data_kin, data_fluid, v_perp,
                              show_legend=False)

    # regions plotting
    zeros_kin = _find_zero_crossings(data_kin, v_perp)
    zeros_fluid = _find_zero_crossings(data_fluid, v_perp)
    zeros = np.sort(np.concatenate([zeros_kin, zeros_fluid]))
    zeros = np.unique(np.round(zeros, decimals=12))
    if len(zeros) < 2:
        raise ValueError(
            "At least two zero crossings are required to define three regions.")
    if len(zeros) > 2:
        raise ValueError(
            "These terms are interesting... Too many zeros.")

    indices = [np.searchsorted(v_perp, zero) for zero in zeros]
    regions = ((0, indices[0]),
               (indices[0] - 1, indices[1] + 2),
               (indices[1], len(v_perp)))
    axs_region = (ax_region1, ax_region2, ax_region3)

    # plot regions on the first graph
    colors = ["tab:orange", "tab:green", "tab:purple"]
    region_edges = np.r_[v_perp[0], zeros, v_perp[-1]]
    for i in range(3):
        ax_term.axvspan(region_edges[i], region_edges[i + 1],
                        color=colors[i], alpha=0.08, zorder=-1)
        x_center = 0.5 * (region_edges[i] + region_edges[i + 1])
        ax_term.text(x_center, 0.5, f"({i + 1})",
                     transform=ax_term.get_xaxis_transform(),
                     ha="center", va="top", fontsize=9)

    for zero in zeros:
        ax_term.axvline(zero, color="black", linestyle="--",
                        linewidth=0.8, alpha=0.7)

    for ax, (i0, i1) in zip(axs_region, regions):
        ax.plot(v_perp[i0: i1], data_kin[i0: i1],
                color="tab:blue", lw=1.5, label="Kinetic")
        ax.plot(v_perp[i0:i1], data_fluid[i0:i1],
                color="tab:red", lw=1.5, label="Fluid")
        ax.axhline(0, color="black", lw=0.7, alpha=0.6)
        ax.set_xlabel(r"$v_\perp[v_{T_0}]$")
        ax.set_box_aspect(1)

    ax_region3.legend(frameon=True, fontsize=8, loc="lower right")
    ax_region1.set_title("Region (1)")
    ax_region2.set_title("Region (2)")
    ax_region3.set_title("Region (3)")

    # and now, some infos on the graphs
    i_v0 = np.argmin(np.abs(v_perp))
    y_kin = data_kin[i_v0]
    y_fluid = data_fluid[i_v0]
    ax_region1.hlines(y_kin, v_perp[0], v_perp[indices[1] - 1],
                      color="tab:blue", linestyles="--", linewidth=0.5)
    ax_region1.hlines(y_fluid, v_perp[0], v_perp[indices[1] - 1],
                      color="tab:red", linestyles="--", linewidth=0.5)
    ax_region1.annotate("", xy=(v_perp[indices[1] - 2], y_kin),
                        xytext=(v_perp[indices[1] - 2], y_fluid),
                        arrowprops=dict(arrowstyle="<->", color="black",
                                        lw=1.2))

    ax_region2.axvline(v_perp[indices[0]], color="tab:blue",
                       linestyle="--", lw=0.7)
    ax_region2.axvline(v_perp[indices[1]], color="tab:red",
                       linestyle="--", lw=0.7)
    if save:
        plt.savefig(f"pdf_plots/comp_vperp_slices_Te{T_e}_ue{u_e}.pdf")

    return


def plot_3_regions_vpll(common, terms, linthresh=1e-6,
                        cmap="RdBu_r", save=True):
    """Plot the three main regions for the vpll slice"""
    v_pll = common["v_pll"]
    v_perp = common["v_perp"]
    kin = terms["kin"]
    fluid = terms["fluid"]
    T_e = terms["T_e"]
    u_e = terms["u_e"]
    tools._set_plot_style()

    # Figure layout
    fig, axd = plt.subplot_mosaic(
        [["terms", "region1", "region2", "region3"]],
        figsize=(7, 4), dpi=400,
        layout="constrained",
        gridspec_kw={"width_ratios": [1, 1, 1, 1]})
    ax_term = axd["terms"]
    ax_region1 = axd["region1"]
    ax_region2 = axd["region2"]
    ax_region3 = axd["region3"]

    # plot_slice
    i_perp0 = np.argmin(np.abs(v_perp))
    data_kin = kin[:, i_perp0]
    data_fluid = fluid[:, i_perp0]
    _plot_slices_removed_zero(ax_term, data_kin, data_fluid, v_pll,
                              show_legend=False)
    ax_term.set_xlabel(r"$v_\parallel[v_{T_0}]$")

    # regions plotting
    zeros_kin = _find_zero_crossings(data_kin, v_pll)
    zeros_fluid = _find_zero_crossings(data_fluid, v_pll)
    zeros = np.sort(np.concatenate([zeros_kin, zeros_fluid]))
    zeros = np.unique(np.round(zeros, decimals=12))
    if len(zeros) < 4:
        raise ValueError(
            "At least four zero crossings are required to define five regions.")
    if len(zeros) > 4:
        raise ValueError(
            "These terms are interesting... Too many zeros.")

    indices = [np.searchsorted(v_pll, zero) for zero in zeros]
    regions = ((indices[1], indices[2]),
               (indices[2] - 1, indices[3] + 2),
               (indices[3], len(v_pll)))
    axs_region = (ax_region1, ax_region2, ax_region3)

    # plot regions on the first graph
    colors = ["tab:orange", "tab:green", "tab:purple"]
    region_edges = np.r_[v_pll[0], zeros, v_pll[-1]]
    for i in range(3):
        edge = i + 2
        ax_term.axvspan(region_edges[edge], region_edges[edge + 1],
                        color=colors[i], alpha=0.08, zorder=-1)
        x_center = 0.5 * (region_edges[edge] + region_edges[edge + 1])
        ax_term.text(x_center, 0.5, f"({i + 1})",
                     transform=ax_term.get_xaxis_transform(),
                     ha="center", va="top", fontsize=9)
    for zero in zeros:
        ax_term.axvline(zero, color="black", linestyle="--",
                        linewidth=0.8, alpha=0.7)

    for ax, (i0, i1) in zip(axs_region, regions):
        ax.plot(v_pll[i0: i1], data_kin[i0: i1],
                color="tab:blue", lw=1.5, label="Kinetic")
        ax.plot(v_pll[i0:i1], data_fluid[i0:i1],
                color="tab:red", lw=1.5, label="Fluid")
        ax.axhline(0, color="black", lw=0.7, alpha=0.6)
        ax.set_xlabel(r"$v_\parallel[v_{T_0}]$")
        ax.set_box_aspect(1)

    ax_region3.legend(frameon=True, fontsize=8, loc="lower right")
    ax_region1.set_title("Region (1)")
    ax_region2.set_title("Region (2)")
    ax_region3.set_title("Region (3)")

    # and now, some infos on the graphs
    i_v0 = np.argmin(np.abs(v_pll))
    y_kin = data_kin[i_v0]
    y_fluid = data_fluid[i_v0]
    ax_region1.hlines(y_kin, v_pll[indices[1]], 0,
                      color="tab:blue", linestyles="--", linewidth=0.5)
    ax_region1.hlines(y_fluid, v_pll[indices[1]], 0,
                      color="tab:red", linestyles="--", linewidth=0.5)
    ax_region1.annotate("", xy=(v_pll[indices[1] + 2], y_kin),
                        xytext=(v_pll[indices[1] + 2], y_fluid),
                        arrowprops=dict(arrowstyle="<->", color="black",
                                        lw=1.2))

    ax_region2.axvline(v_pll[indices[2]], color="tab:blue",
                       linestyle="--", lw=0.7)
    ax_region2.axvline(v_pll[indices[3]], color="tab:red",
                       linestyle="--", lw=0.7)

    if save:
        plt.savefig(f"pdf_plots/comp_vpll_slices_Te{T_e}_ue{u_e}.pdf")

    return


def _find_zero_crossings(data_1d, v):
    crossings = []
    for i in range(len(data_1d) - 1):
        y1 = data_1d[i]
        y2 = data_1d[i + 1]
        if y1 == 0:
            crossings.append(v[i])
        elif y1 * y2 < 0:
            x0 = v[i] - y1 * (v[i + 1] - v[i]) / (y2 - y1)
            crossings.append(x0)
    return np.asarray(crossings)


def _plot_diff_ratio(ax, common, sim, cmap="RdBu_r"):
    v_pll = common["v_pll"]
    v_perp = common["v_perp"]
    extent = tools._heatmap_extent(v_pll, v_perp)
    color_norm = Normalize(vmin=-2, vmax=2)

    mask_agree = (sim["kin"] * sim["fluid"] > 0)
    data = 2 * np.abs(sim["kin"] - sim["fluid"]) / \
        (np.abs(sim["kin"]) + np.abs(sim["fluid"]))
    signed_data = np.where(mask_agree, data, -data)

    im = ax.imshow(signed_data, origin="lower", extent=extent, aspect="auto",
                   cmap=cmap, norm=color_norm, interpolation="bicubic",
                   rasterized=True)
    ax.set_title(rf"$T_e={sim['T_e']}eV, u_e={sim['u_e']}$" r"$[v_{T_0}]$")
    ax.set_xlabel(r"$v_\perp[v_{T_0}]$")
    ax.tick_params(direction="in", top=True, right=True)
    ax.set_box_aspect(2)
    return im


def get_discr_w_temp(common, terms_arr):
    v_pll = common["v_pll"]
    v_perp = common["v_perp"]

    temperatures = []
    fluid_ej = []
    kin_ej = []
    fluid_diff = []
    kin_diff = []
    fluid_tails = []
    kin_tails = []
    fluid_total = []
    kin_total = []

    for terms in terms_arr:
        kin = terms["kin"]
        fluid = terms["fluid"]
        temperatures.append(terms["T_e"])

        # disagree zone
        mask_disagree = (kin * fluid < 0)
        kin_masked = np.where(mask_disagree, kin, 0)
        fluid_masked = np.where(mask_disagree, fluid, 0)
        kin_integral = 2 * pi * np.trapz(
            np.trapz(kin_masked * v_perp, v_perp, axis=1), v_pll)
        kin_diff.append(kin_integral)
        fluid_integral = 2 * pi * np.trapz(
            np.trapz(fluid_masked * v_perp, v_perp, axis=1), v_pll)
        fluid_diff.append(fluid_integral)

        # ejection zone
        mask_ej = (kin > 0) & (fluid > 0)
        kin_masked = np.where(mask_ej, kin, 0)
        fluid_masked = np.where(mask_ej, fluid, 0)
        kin_integral = 2 * pi * np.trapz(
            np.trapz(kin_masked * v_perp, v_perp, axis=1), v_pll)
        kin_ej.append(kin_integral)
        fluid_integral = 2 * pi * np.trapz(
            np.trapz(fluid_masked * v_perp, v_perp, axis=1), v_pll)
        fluid_ej.append(fluid_integral)

        # tails
        mask_tails = (kin < 0) & (fluid < 0)
        kin_masked = np.where(mask_tails, kin, 0)
        fluid_masked = np.where(mask_tails, fluid, 0)
        kin_integral = 2 * pi * np.trapz(
            np.trapz(kin_masked * v_perp, v_perp, axis=1), v_pll)
        kin_tails.append(kin_integral)
        fluid_integral = 2 * pi * np.trapz(
            np.trapz(fluid_masked * v_perp, v_perp, axis=1), v_pll)
        fluid_tails.append(fluid_integral)

        # total
        kin_integral = 2 * pi * np.trapz(
            np.trapz(kin * v_perp, v_perp, axis=1), v_pll)
        kin_total.append(kin_integral)
        fluid_integral = 2 * pi * np.trapz(
            np.trapz(fluid * v_perp, v_perp, axis=1), v_pll)
        fluid_total.append(fluid_integral)

    M_PREC = 1e-14
    PREC = 1e-5
    assert (np.max(np.abs(np.array(fluid_ej) + np.array(fluid_diff) +
            np.array(fluid_tails) - np.array(fluid_total))) < M_PREC)
    assert (np.max(np.abs(np.array(kin_ej) + np.array(kin_diff) +
            np.array(kin_tails) - np.array(kin_total))) < M_PREC)
    assert (np.max(np.abs(np.array(kin_total) - np.array(fluid_total))) < PREC)

    out = {"temperatures": temperatures,
           "fluid_ej": fluid_ej,
           "kin_ej": kin_ej,
           "fluid_diff": fluid_diff,
           "kin_diff": kin_diff,
           "fluid_tails": fluid_tails,
           "kin_tails": kin_tails,
           "fluid_total": fluid_total,
           "kin_total": kin_total
           }
    return out


def plot_data_discr_w_temp(to_plot):
    temperatures = to_plot["temperatures"]
    fluid_ej = to_plot["fluid_ej"]
    kin_ej = to_plot["kin_ej"]
    fluid_diff = to_plot["fluid_diff"]
    kin_diff = to_plot["kin_diff"]
    fluid_tails = to_plot["fluid_tails"]
    kin_tails = to_plot["kin_tails"]

    fluid_total = np.array(to_plot["fluid_total"])
    kin_total = np.array(to_plot["kin_total"])

    tools._set_plot_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4), dpi=400)

    quantities = [(fluid_ej, kin_ej, "o", "-", "(1)"),
                  (fluid_diff, kin_diff, "x", "-", "(2)"),
                  (fluid_tails, kin_tails, "", "--", "(3)")]

    for fluid, kin, marker, line, label in quantities:
        style = dict(linestyle=line, linewidth=1.5,
                     marker=marker, markersize=5,
                     markeredgewidth=1.2)
        fluid = np.array(fluid)
        kin = np.array(kin)

        # Left: original quantities
        ax1.plot(temperatures, fluid, color="tab:red",
                 mfc="white", mec="tab:red",
                 label=f"Fluid {label}", **style)
        ax1.plot(temperatures, kin, color="tab:blue",
                 mfc="white", mec="tab:blue",
                 label=f"Kin {label}", **style)

        # Right: normalised quantities
        ax2.plot(temperatures, fluid / fluid_total, color="tab:red",
                 mfc="white", mec="tab:red",
                 label=f"Fluid {label}", **style)
        ax2.plot(temperatures, kin / kin_total, color="tab:blue",
                 mfc="white", mec="tab:blue",
                 label=f"Kin {label}", **style)

    crossing_pt = np.argmin(np.abs(kin_diff) + np.abs(fluid_diff))
    x_cross = temperatures[crossing_pt]
    for ax in (ax1, ax2):
        ax.axhline(0, color="tab:green", linewidth=1)
        ax.axvline(x_cross, color="black", linestyle="dashed", linewidth=1)
        ticks = sorted([*ax.get_xticks(), x_cross])
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{tick:.2f}" if np.isclose(
            tick, x_cross) else f"{tick:g}" for tick in ticks])
        ax.grid(visible=True, which="both", linewidth=0.5)
        ax.set_xlabel(r"$T_e[eV]$")
        ax.tick_params(direction="in", top=True, right=True)

    ax1.legend(frameon=True, loc="upper left")
    ax1.set_ylabel(r"$S^{(r)}_{n,e}\ [n_0\Omega_{c,i}]$")
    ax2.set_ylabel(r"$S^{(r)}_{n,e}/S_{n,e}^\mathrm{iz}\ [/]$")

    fig.tight_layout()
    fig.savefig("pdf_plots/discr.pdf")


def plot_discr_w_temp(to_plot):
    temperatures = to_plot["temperatures"]
    fluid_ej = to_plot["fluid_ej"]
    kin_ej = to_plot["kin_ej"]
    fluid_diff = to_plot["fluid_diff"]
    kin_diff = to_plot["kin_diff"]
    fluid_tails = to_plot["fluid_tails"]
    kin_tails = to_plot["kin_tails"]

    tools._set_plot_style()
    fig, (ax1) = plt.subplots(1, 1, figsize=(6, 4), dpi=400)

    quantities = [(fluid_ej, kin_ej, "o", "-", "(1)"),
                  (fluid_diff, kin_diff, "x", "-", "(2)"),
                  (fluid_tails, kin_tails, "", "--", "(3)")]

    for fluid, kin, marker, line, label in quantities:
        style = dict(linestyle=line, linewidth=1.5,
                     marker=marker, markersize=5,
                     markeredgewidth=1.2)
        fluid = np.array(fluid)
        kin = np.array(kin)

        ax1.plot(temperatures, np.abs(kin - fluid), color="black",
                 mfc="white", mec="black",
                 label=f"Difference {label}", **style)

    crossing_pt = np.argmin(np.abs(kin_diff) + np.abs(fluid_diff))
    x_cross = temperatures[crossing_pt]
    ax1.axhline(0, color="tab:green", linewidth=1)
    ax1.axvline(x_cross, color="black", linestyle="dashed", linewidth=1)
    ticks = sorted([*ax1.get_xticks(), x_cross])
    ax1.set_xticks(ticks)
    ax1.set_xticklabels([f"{tick:.2f}" if np.isclose(
        tick, x_cross) else f"{tick:g}" for tick in ticks])
    ax1.grid(visible=True, which="both", linewidth=0.5)
    ax1.set_xlabel(r"$T_e[eV]$")
    ax1.tick_params(direction="in", top=True, right=True)

    ax1.legend(frameon=True, loc="upper left")
    ax1.set_ylabel(r"$S^{(r)}_{n,e}\ [n_0\Omega_{c,i}]$")

    fig.tight_layout()
    fig.savefig("pdf_plots/discr_diff.pdf")
