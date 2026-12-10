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


def plot_GN_in(G_N_in, v_pll, v_perp, norm, linthresh):
    tools._set_plot_style()
    fig, ax = plt.subplots(figsize=(6.5, 6.5), layout="constrained", dpi=400)
    tools._plot_heatmap(ax, G_N_in, v_pll, v_perp,
                        norm=norm, linthresh=linthresh)
    ax.set_xlabel(r"$v_\perp$")
    ax.set_ylabel(r"$v_\parallel$")
    return ax


def plot_GN_curves(G_N, v_pll, v_perp, title):
    fig, (ax_pll, ax_perp) = plt.subplots(1, 2, figsize=(14, 5))

    k = np.arange(G_N.shape[2])

    i_perp_0 = np.argmin(np.abs(v_perp))
    i_pll_0 = np.argmin(np.abs(v_pll))

    norm_pll = plt.Normalize(v_pll[i_pll_0], v_pll.max())
    norm_perp = plt.Normalize(v_perp.min(), v_perp.max())

    cmap_pll = plt.colormaps["viridis"]
    cmap_perp = plt.colormaps["plasma"]

    for i, vp in enumerate(v_pll):
        ax_pll.plot(k, G_N[i, i_perp_0, :], color=cmap_pll(norm_pll(vp)),
                    linewidth=1.2, alpha=0.8)

    ax_pll.set_xlabel("u index")
    ax_pll.set_ylabel(r"$G_N$")
    ax_pll.set_title(rf"{title}: $v_\perp = {v_perp[i_perp_0]:.3g}$")
    ax_pll.grid(True, alpha=0.3)

    sm_pll = plt.cm.ScalarMappable(cmap=cmap_pll, norm=norm_pll)
    sm_pll.set_array([])
    cbar_pll = fig.colorbar(sm_pll, ax=ax_pll)
    cbar_pll.set_label(r"$v_\parallel$")

    for j, vp in enumerate(v_perp):
        ax_perp.plot(k, G_N[i_pll_0, j, :], color=cmap_perp(
            norm_perp(vp)), linewidth=1.2, alpha=0.8)

    ax_perp.set_xlabel("u index")
    ax_perp.set_ylabel(r"$G_N$")
    ax_perp.set_title(rf"{title}: $v_\parallel = {v_pll[i_pll_0]:.3g}$")
    ax_perp.grid(True, alpha=0.3)

    sm_perp = plt.cm.ScalarMappable(cmap=cmap_perp, norm=norm_perp)
    sm_perp.set_array([])
    cbar_perp = fig.colorbar(sm_perp, ax=ax_perp)
    cbar_perp.set_label(r"$v_\perp$")

    plt.tight_layout()
    return fig


def plot_source_term_scan(ax, source_terms, T_N_arr, v_arr,
                          xlabel=r"$v_\parallel [v_{T_0}]$",
                          ylabel="Source term",
                          log_scale=False,
                          linthresh=1e-6,
                          cmap="viridis",
                          norm=None):
    if norm == None:
        norm = plt.Normalize(vmin=np.min(T_N_arr), vmax=np.max(T_N_arr))
    colors = plt.get_cmap(cmap)(norm(T_N_arr))

    idx = np.argsort(T_N_arr)
    source_terms = np.asarray(source_terms)
    source_terms_sorted = source_terms[idx]
    colors_sorted = colors[idx]

    for source_term, color in zip(source_terms_sorted, colors_sorted):
        ax.plot(v_arr, source_term, lw=2, color=color)

    if log_scale:
        ax.set_yscale("symlog", linthresh=linthresh, linscale=0.01)

    ax.axhline(0, color="black", lw=0.8, ls="--")

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    ax.grid(True, alpha=0.25)


def plot_comparison_source_terms(source_terms_0, source_terms_th, T_N_arr, v_arr, title="S_e"):
    tools._set_plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(16, 10),
                             sharex=True, constrained_layout=True)
    cmap = "viridis"
    norm = plt.Normalize(vmin=np.min(T_N_arr), vmax=np.max(T_N_arr))

    plot_source_term_scan(axes[0, 0], source_terms_0, T_N_arr, v_arr=v_arr,
                          ylabel=rf"${title}(v_\perp=0)$",
                          cmap=cmap, norm=norm)
    plot_source_term_scan(axes[0, 1], source_terms_th, T_N_arr, v_arr=v_arr,
                          ylabel=f"{title}"+r"$(v_\perp=v_{T_0})$",
                          cmap=cmap, norm=norm)

    plot_source_term_scan(axes[1, 0], source_terms_0, T_N_arr, v_arr=v_arr,
                          ylabel=rf"${title}(v_\perp=0)$", log_scale=True,
                          cmap=cmap, norm=norm)
    plot_source_term_scan(axes[1, 1], source_terms_th, T_N_arr, v_arr=v_arr,
                          ylabel=f"{title}"+r"$(v_\perp=v_{T_0})$",
                          log_scale=True, cmap=cmap, norm=norm)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, location="right", pad=0.02, fraction=0.04)
    cbar.set_label(r"$T_N$", rotation=90)
