import matplotlib.pyplot as plt
import numpy as np


def plot_heatmaps(f, f_N, Source_term, v_pll, v_perp,
                  species_in, title):
    plt.rcParams.update({
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    })

    fig = plt.figure(figsize=(6.5, 3.5), layout='constrained')
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 0.08, 2])

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0])
    ax_colorbar = fig.add_subplot(gs[:, 1])
    ax3 = fig.add_subplot(gs[:, 2])

    # plots
    im1 = ax1.imshow(f, origin='lower',
                     extent=[v_perp[0], v_perp[-1], v_pll[0], v_pll[-1]],
                     aspect='auto')
    ax1.set_title(rf'$f_{species_in}$')

    im2 = ax2.imshow(f_N, origin='lower',
                     extent=[v_perp[0], v_perp[-1], v_pll[0], v_pll[-1]],
                     aspect='auto')
    ax2.set_title(r'$f_N$')

    im3 = ax3.imshow(Source_term, origin='lower',
                     extent=[v_perp[0], v_perp[-1], v_pll[0], v_pll[-1]],
                     aspect='auto')
    ax3.set_title(title)

    # labels
    ax2.set_xlabel(r'$v_\perp$')
    ax3.set_xlabel(r'$v_\perp$')

    ax1.set_ylabel(r'$v_\parallel$')
    ax2.set_ylabel(r'$v_\parallel$')

    # remove duplicate x labels
    ax1.set_xticklabels([])

    # colorbars
    fig.colorbar(im1, cax=ax_colorbar)
    fig.colorbar(im3, ax=ax3, fraction=0.05, pad=0.02)


def plot_graphs(f, f_N, Source_term, v_pll, species_in, title):

    fig2 = plt.figure(figsize=(6.5, 3.0), layout='constrained')
    gs2 = fig2.add_gridspec(2, 2, width_ratios=[1, 2])

    ax1 = fig2.add_subplot(gs2[0, 0])
    ax2 = fig2.add_subplot(gs2[1, 0])
    ax3 = fig2.add_subplot(gs2[:, 1])

    ax1.plot(v_pll, f[:, 0])
    ax1.set_title(rf'$f_{species_in}(v_\parallel, v_\perp=0)$')

    ax2.plot(v_pll, f_N[:, 0])
    ax2.set_title(r'$f_N(v_\parallel, v_\perp=0)$')

    ax3.plot(v_pll, Source_term[:, 0])
    ax3.set_title(title)

    for ax in [ax1, ax2, ax3]:
        ax.set_xlabel(r'$v_\parallel$')
