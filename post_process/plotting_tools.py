import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, Normalize, SymLogNorm, TwoSlopeNorm

SMALL_SIZE = 9
MEDIUM_SIZE = 11
TITLE_SIZE = 11

PLOT_STYLE = {
    "font.size": SMALL_SIZE,
    "axes.titlesize": MEDIUM_SIZE,
    "axes.labelsize": MEDIUM_SIZE,
    "xtick.labelsize": SMALL_SIZE,
    "ytick.labelsize": SMALL_SIZE,
    "legend.fontsize": SMALL_SIZE,
    "figure.titlesize": TITLE_SIZE,

    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",

    "axes.linewidth": 0.8,

    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,

    "savefig.bbox": "tight",
}


# SMALL_SIZE = 13
# MEDIUM_SIZE = 20
# TITLE_SIZE = 22
#
# PLOT_STYLE = {
#     "font.size": SMALL_SIZE,
#     "axes.titlesize": MEDIUM_SIZE,
#     "axes.labelsize": MEDIUM_SIZE,
#     "xtick.labelsize": SMALL_SIZE,
#     "ytick.labelsize": SMALL_SIZE,
#     "legend.fontsize": SMALL_SIZE,
#     "figure.titlesize": TITLE_SIZE,
# }


def _set_plot_style():
    plt.rcParams.update(PLOT_STYLE)


def _get_norm(
    norm="lin",
    vmin=None,
    vmax=None,
    linthresh=1e-6,
    data=None,
):
    """Return a matplotlib normalization from a simple string selector."""
    norm = norm.lower()

    if norm == "lin":
        return Normalize(vmin=vmin, vmax=vmax)

    if norm == "lin_centered":
        if data is None:
            raise ValueError(
                "'lin_centered' requires data."
            )

        vmax_abs = np.nanmax(np.abs(data))

        return TwoSlopeNorm(
            vmin=-vmax_abs,
            vcenter=0,
            vmax=vmax_abs,
        )

    if norm == "log":
        if vmin is not None and vmin <= 0:
            raise ValueError(
                "Log normalization requires vmin > 0."
            )

        return LogNorm(
            vmin=vmin,
            vmax=vmax,
        )

    if norm == "symlog":
        return SymLogNorm(
            linthresh=linthresh,
            vmin=vmin,
            vmax=vmax,
        )

    if norm == "symlog_centered":
        if data is None:
            raise ValueError(
                "'symlog_centered' requires data."
            )

        vmax_abs = np.nanmax(np.abs(data))

        return SymLogNorm(
            linthresh=linthresh,
            vmin=-vmax_abs,
            vmax=vmax_abs,
        )

    raise ValueError(
        f"Unknown normalization '{norm}'. "
        "Choose from: 'lin', 'lin_centered', "
        "'log', 'symlog', 'symlog_centered'."
    )


def _heatmap_extent(v_pll, v_perp):
    return [v_perp[0], v_perp[-1], v_pll[0], v_pll[-1]]


def _plot_heatmap(
    ax,
    data,
    v_pll,
    v_perp,
    cmap="viridis",
    norm="lin",
    vmin=None,
    vmax=None,
    linthresh=1e-6,
):
    color_norm = _get_norm(
        norm=norm,
        vmin=vmin,
        vmax=vmax,
        linthresh=linthresh,
        data=data
    )

    return ax.imshow(
        data,
        origin="lower",
        extent=_heatmap_extent(v_pll, v_perp),
        aspect="auto",
        cmap=cmap,
        norm=color_norm,
        interpolation="nearest",
        rasterized=True,
    )


def _add_zero_line(ax, v_perp):
    ax.plot(
        v_perp,
        np.zeros_like(v_perp),
        color="red",
        lw=1,
    )


def plot_heatmaps(
    f,
    f_N,
    Source_term,
    v_pll,
    v_perp,
    species_in,
    title,
    show_legend=True,
    norm="lin",
    cmap="RdBu_r",
    linthresh=1e-6,
):
    _set_plot_style()

    fig = plt.figure(
        figsize=(6.5, 3.5),
        layout="constrained",
        dpi=400,
    )

    colorbar_width = 0.08 if show_legend else 0.01

    gs = fig.add_gridspec(
        2,
        3,
        width_ratios=[1, colorbar_width, 2],
    )

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0])
    ax3 = fig.add_subplot(gs[:, 2])

    if show_legend:
        ax_colorbar = fig.add_subplot(gs[:, 1])

    im1 = _plot_heatmap(
        ax1,
        f,
        v_pll,
        v_perp,
        cmap,
        norm="lin",
        linthresh=linthresh,
    )

    im2 = _plot_heatmap(
        ax2,
        f_N,
        v_pll,
        v_perp,
        cmap,
        norm="lin",
        linthresh=linthresh,
    )

    im3 = _plot_heatmap(
        ax3,
        Source_term,
        v_pll,
        v_perp,
        cmap,
        norm=norm,
        linthresh=linthresh,
    )

    ax1.set_title(rf"$f_{species_in}$")
    ax2.set_title(r"$f_N$")
    ax3.set_title(title)

    _add_zero_line(ax1, v_perp)
    _add_zero_line(ax2, v_perp)

    ax1.set_ylabel(r"$v_\parallel$")
    ax2.set_ylabel(r"$v_\parallel$")
    ax2.set_xlabel(r"$v_\perp$")
    ax3.set_xlabel(r"$v_\perp$")

    ax1.tick_params(labelbottom=False)

    if show_legend:
        fig.colorbar(im1, cax=ax_colorbar)
        fig.colorbar(im3, ax=ax3, fraction=0.05, pad=0.02)

    return ax3


def plot_only_heatmaps(
    f,
    f_N,
    Source_term,
    v_pll,
    v_perp,
    species_in,
    title,
    norm="lin",
    linthresh=1e-6,
):
    _set_plot_style()

    fig, ax = plt.subplots(
        figsize=(6.5, 6.5),
        layout="constrained",
        dpi=400,
    )

    _plot_heatmap(
        ax,
        Source_term,
        v_pll,
        v_perp,
        norm=norm,
        linthresh=linthresh,
    )

    ax.set_xlabel(r"$v_\perp$")
    ax.set_ylabel(r"$v_\parallel$")

    return ax


def plot_graphs(
    f,
    f_N,
    Source_term,
    v_arr,
    species_in,
    title,
):
    _set_plot_style()

    fig = plt.figure(
        figsize=(6.5, 3.0),
        layout="constrained",
    )

    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=[1, 2],
    )

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0])
    ax3 = fig.add_subplot(gs[:, 1])

    plots = [
        (ax1, f, rf"$f_{species_in}(v_\parallel, v_\perp=0)$"),
        (ax2, f_N, r"$f_N(v_\parallel, v_\perp=0)$"),
        (ax3, Source_term, title),
    ]

    for ax, data, plot_title in plots:
        ax.plot(v_arr, data)
        ax.set_title(plot_title, fontsize=16)
        ax.set_xlabel(r"$v_\parallel$", fontsize=16)
        ax.axvline(x=0, color="red", lw=1)

    ax3.grid(
        visible=True,
        which="both",
        linewidth=0.5,
    )

    return fig


def _comparison_extent(T_arr, u_arr, T_0):
    return [
        u_arr[0],
        u_arr[-1],
        T_0 * T_arr[0],
        T_0 * T_arr[-1],
    ]


def _plot_comparison_heatmaps(
    kin,
    fluid,
    extent,
    title,
    norm="lin",
    linthresh=1e-6,
):
    fig, axs = plt.subplots(
        1,
        2,
        figsize=(8, 3.5),
        constrained_layout=True,
        dpi=400,
        sharex=True,
        sharey=True,
    )

    vmin = min(np.min(kin), np.min(fluid))
    vmax = max(np.max(kin), np.max(fluid))

    color_norm = _get_norm(
        norm=norm,
        vmin=vmin,
        vmax=vmax,
        linthresh=linthresh,
    )

    for ax, data, label in zip(
        axs,
        (kin, fluid),
        ("Kinetic", "Fluid"),
    ):
        im = ax.imshow(
            data,
            origin="lower",
            extent=extent,
            aspect="auto",
            cmap="plasma",
            norm=color_norm,
            interpolation="nearest",
            rasterized=True,
        )

        ax.set_title(label)
        ax.set_xlabel(r"$u_e[v_{T_e}]$")
        ax.tick_params(
            direction="in",
            top=True,
            right=True,
        )

    axs[0].set_ylabel(r"$T_e[eV]$")

    cbar = fig.colorbar(
        im,
        ax=axs,
        location="right",
        pad=0.02,
    )
    cbar.set_label(title)

    return fig


def _plot_error(kin, fluid, extent, title, norm="lin", linthresh=1e-6):
    fig, ax = plt.subplots(
        dpi=400,
        layout="constrained",
        figsize=(6.5, 6.5),
    )

    error = 100 * (kin - fluid) / kin

    color_norm = _get_norm(
        norm=norm,
        vmin=np.nanmin(error),
        vmax=np.nanmax(error),
        linthresh=linthresh,
    )

    im = ax.imshow(
        error,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap="plasma",
        norm=color_norm,
        interpolation="nearest",
        rasterized=True,
    )

    fig.colorbar(im, ax=ax)
    ax.set_title(f"{title} discrepancy [%]")
    ax.set_ylabel(r"$T_e[eV]$")
    ax.set_xlabel(r"$u_e[v_{T_e}]$")

    fig.savefig(f"{title}_error.pdf")

    return fig


def _plot_kinetic(kin, extent, title, norm="lin", linthresh=1e-6):
    fig, ax = plt.subplots(
        dpi=400,
        layout="constrained",
        figsize=(6.5, 6.5),
    )

    color_norm = _get_norm(
        norm=norm,
        vmin=np.min(kin),
        vmax=np.max(kin),
        linthresh=linthresh,
    )

    im = ax.imshow(
        kin,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap="plasma",
        norm=color_norm,
        interpolation="nearest",
        rasterized=True,
    )

    fig.colorbar(im, ax=ax)
    ax.set_title(title)
    ax.set_ylabel(r"$T_e[eV]$")
    ax.set_xlabel(r"$u_e[v_{T_e}]$")

    fig.savefig(f"{title}_kin.pdf")

    return fig


def compare_fluid_kinetic(
    kin,
    fluid,
    T_arr,
    u_arr,
    T_0,
    title,
    norm="lin",
    linthresh=1e-6,
):
    _set_plot_style()

    extent = _comparison_extent(
        T_arr,
        u_arr,
        T_0,
    )

    comparison_fig = _plot_comparison_heatmaps(
        kin,
        fluid,
        extent,
        title,
        norm=norm,
        linthresh=linthresh,
    )

    error_fig = _plot_error(
        kin,
        fluid,
        extent,
        title,
        norm=norm,
        linthresh=linthresh,
    )

    kinetic_fig = _plot_kinetic(
        kin,
        extent,
        title,
        norm=norm,
        linthresh=linthresh,
    )

    return comparison_fig, error_fig, kinetic_fig
