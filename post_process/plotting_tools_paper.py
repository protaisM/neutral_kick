import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, Normalize, SymLogNorm, TwoSlopeNorm

import plotting_tools as tools


def plot_kin_terms(
    f,
    f_N,
    S_sink,
    S_source,
    S_ejec,
    v_pll,
    v_perp,
    species_in,
    title=None,
    cmap="viridis",
):
    """Plot distribution functions and kinetic source terms."""

    tools._set_plot_style()

    fig = plt.figure(
        figsize=(8.5, 4.5),
        layout="constrained",
        dpi=400,
    )

    gs = fig.add_gridspec(
        2,
        4,
        width_ratios=[0.8, 1, 1, 1],
    )

    ax_fe = fig.add_subplot(gs[0, 0])
    ax_fN = fig.add_subplot(gs[1, 0])

    ax_sink = fig.add_subplot(gs[:, 1])
    ax_source = fig.add_subplot(gs[:, 2])
    ax_ejec = fig.add_subplot(gs[:, 3])

    # aspect ratio
    ax_fe.set_box_aspect(2)
    ax_fN.set_box_aspect(2)
    ax_sink.set_box_aspect(2)
    ax_source.set_box_aspect(2)
    ax_ejec.set_box_aspect(2)

    # Distribution functions
    im_fe = tools._plot_heatmap(
        ax_fe,
        f,
        v_pll,
        v_perp,
        cmap=cmap,
        norm="lin",
    )

    im_fN = tools._plot_heatmap(
        ax_fN,
        f_N,
        v_pll,
        v_perp,
        cmap=cmap,
        norm="lin",
    )

    # Kinetic terms
    im_sink = tools._plot_heatmap(
        ax_sink,
        S_sink,
        v_pll,
        v_perp,
        cmap=cmap,
        norm="lin",
    )

    im_source = tools._plot_heatmap(
        ax_source,
        S_source,
        v_pll,
        v_perp,
        cmap=cmap,
        norm="lin",
    )

    im_ejec = tools._plot_heatmap(
        ax_ejec,
        S_ejec,
        v_pll,
        v_perp,
        cmap=cmap,
        norm="symlog",
        linthresh=1e-6,
    )

    # Titles
    ax_fe.set_title(rf"$f_{species_in}$")
    ax_fN.set_title(r"$f_N$")
    ax_sink.set_title(r"$(\partial f_e/\partial t)_{\mathrm{sink}}$")
    ax_source.set_title(r"$(\partial f_e/\partial t)_{\mathrm{source}}$")
    ax_ejec.set_title(r"$(\partial f_e/\partial t)_{\mathrm{ejec}}$")

    # Labels
    ax_fe.set_ylabel(r"$v_\parallel$")
    ax_fN.set_ylabel(r"$v_\parallel$")

    ax_fN.set_xlabel(r"$v_\perp$")
    ax_sink.set_xlabel(r"$v_\perp$")
    ax_source.set_xlabel(r"$v_\perp$")
    ax_ejec.set_xlabel(r"$v_\perp$")

    # Zero velocity
    tools._add_zero_line(ax_fe, v_perp)
    tools._add_zero_line(ax_fN, v_perp)

    # Colorbars
    fig.colorbar(
        im_fe,
        ax=ax_fe,
        fraction=0.046,
        pad=0.04,
    )

    fig.colorbar(
        im_fN,
        ax=ax_fN,
        fraction=0.046,
        pad=0.04,
    )

    fig.colorbar(
        im_sink,
        ax=ax_sink,
        orientation="horizontal",
        pad=0.08,
        fraction=0.03,
    )

    fig.colorbar(
        im_source,
        ax=ax_source,
        orientation="horizontal",
        pad=0.08,
        fraction=0.03,
    )

    fig.colorbar(
        im_ejec,
        ax=ax_ejec,
        orientation="horizontal",
        pad=0.08,
        fraction=0.03,
    )

    if title is not None:
        fig.suptitle(title)

    return fig


def compare_kin_fluid_dfunc(
    kin,
    fluid,
    v_pll,
    v_perp,
    title=None,
    linthresh=1e-6,
    cmap="RdBu_r",
):
    """Compare two signed kinetic/fluid distribution-function terms."""

    tools._set_plot_style()

    extent = tools._heatmap_extent(v_pll, v_perp)

    vmax = max(
        np.nanmax(np.abs(kin)),
        np.nanmax(np.abs(fluid)),
    )

    color_norm = SymLogNorm(
        linthresh=linthresh,
        vmin=-vmax,
        vmax=vmax,
    )

    fig, axs = plt.subplots(
        1,
        2,
        figsize=(6.5, 5.5),
        layout="constrained",
        dpi=400,
        sharex=True,
        sharey=True,
    )
    axs[0].set_box_aspect(2)
    axs[1].set_box_aspect(2)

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
            cmap=cmap,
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

    if title is not None:
        cbar.set_label(title)

    return fig


def compare_kin_fluid_dfunc_lin(
    kin,
    fluid,
    v_pll,
    v_perp,
    title=None,
    linthresh=1e-6,
    cmap="RdBu_r",
):
    """Compare two unsigned kinetic/fluid distribution-function terms."""

    tools._set_plot_style()

    extent = tools._heatmap_extent(v_pll, v_perp)

    vmax = max(
        np.nanmax(np.abs(kin)),
        np.nanmax(np.abs(fluid)),
    )

    color_norm = Normalize(
        vmin=-vmax,
        vmax=vmax,
    )

    fig, axs = plt.subplots(
        1,
        2,
        figsize=(6.5, 5.5),
        layout="constrained",
        dpi=400,
        sharex=True,
        sharey=True,
    )
    axs[0].set_box_aspect(2)
    axs[1].set_box_aspect(2)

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
            cmap=cmap,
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

    if title is not None:
        cbar.set_label(title)

    return fig
