import matplotlib.pyplot as plt
import numpy as np

from matplotlib.colors import LogNorm


def plot_heatmaps(f, f_N, Source_term, v_pll, v_perp,
                  species_in, title, show_legend=True):
    # param plotting
    SMALL_SIZE = 13   # tiks
    MEDIUM_SIZE = 20  # labels
    BIGGER_SIZE = 22  # title

    plt.rc('font', size=SMALL_SIZE)          # controls default text sizes
    plt.rc('axes', titlesize=MEDIUM_SIZE)    # fontsize of the axes title
    plt.rc('axes', labelsize=MEDIUM_SIZE)    # fontsize of the x and y labels
    plt.rc('xtick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
    plt.rc('ytick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
    plt.rc('legend', fontsize=SMALL_SIZE)    # legend fontsize
    plt.rc('figure', titlesize=BIGGER_SIZE)  # fontsize of the figure title

    fig = plt.figure(figsize=(6.5, 3.5), layout='constrained', dpi=400)
    if show_legend:
        gs = fig.add_gridspec(2, 3, width_ratios=[1, 0.08, 2])
    else:
        gs = fig.add_gridspec(2, 3, width_ratios=[1, 0.01, 2])

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0])
    if show_legend:
        ax_colorbar = fig.add_subplot(gs[:, 1])
    ax3 = fig.add_subplot(gs[:, 2])

    # plots
    im1 = ax1.imshow(f, origin='lower',
                     extent=[v_perp[0], v_perp[-1], v_pll[0], v_pll[-1]],
                     aspect='auto',
                     cmap='viridis')
    ax1.set_title(rf'$f_{species_in}$')
    ax1.plot(v_perp, np.zeros_like(v_perp),
             color='red', lw=1)

    ax2.imshow(f_N, origin='lower',
               extent=[v_perp[0], v_perp[-1], v_pll[0], v_pll[-1]],
               aspect='auto',
               cmap='viridis')
    ax2.set_title(r'$f_N$')
    ax2.plot(v_perp, np.zeros_like(v_perp),
             color='red', lw=1)

    im3 = ax3.imshow(Source_term, origin='lower',
                     extent=[v_perp[0], v_perp[-1], v_pll[0], v_pll[-1]],
                     aspect='auto',
                     cmap='viridis',
                     # norm=LogNorm()
                     )
    ax3.set_title(title)

    # labels
    ax2.set_xlabel(r'$v_\perp$')
    ax3.set_xlabel(r'$v_\perp$')

    ax1.set_ylabel(r'$v_\parallel$')
    ax2.set_ylabel(r'$v_\parallel$')

    # remove duplicate x labels
    ax1.set_xticklabels([])

    # colorbars
    if show_legend:
        fig.colorbar(im1, cax=ax_colorbar)
        fig.colorbar(im3, ax=ax3, fraction=0.05, pad=0.02)

    return ax3


def plot_only_heatmaps(f, f_N, Source_term, v_pll, v_perp,
                       species_in, title):
    # param plotting
    SMALL_SIZE = 13   # tiks
    MEDIUM_SIZE = 20  # labels
    BIGGER_SIZE = 22  # title

    plt.rc('font', size=SMALL_SIZE)          # controls default text sizes
    plt.rc('axes', titlesize=BIGGER_SIZE)    # fontsize of the axes title
    plt.rc('axes', labelsize=MEDIUM_SIZE)    # fontsize of the x and y labels
    plt.rc('xtick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
    plt.rc('ytick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
    plt.rc('legend', fontsize=SMALL_SIZE)    # legend fontsize
    plt.rc('figure', titlesize=BIGGER_SIZE)  # fontsize of the figure title

    plt.figure(figsize=(6.5, 6.5), layout='constrained', dpi=400)
    ax = plt.gca()

    # plot
    ax.imshow(Source_term, origin='lower',
              extent=[v_perp[0], v_perp[-1], v_pll[0], v_pll[-1]],
              aspect='auto',
              cmap='viridis',
              # norm=LogNorm()
              )
    ax.set_title(title)

    # labels
    ax.set_xlabel(r'$v_\perp$')
    ax.set_ylabel(r'$v_\parallel$')

    return ax


def plot_graphs(f, f_N, Source_term, v_pll, species_in, title):

    fig2 = plt.figure(figsize=(6.5, 3.0), layout='constrained')
    gs2 = fig2.add_gridspec(2, 2, width_ratios=[1, 2])

    ax1 = fig2.add_subplot(gs2[0, 0])
    ax2 = fig2.add_subplot(gs2[1, 0])
    ax3 = fig2.add_subplot(gs2[:, 1])

    ax1.plot(v_pll, f[:, 0])
    ax1.set_title(rf'$f_{species_in}(v_\parallel, v_\perp=0)$', fontsize=16)
    ax1.axvline(x=0, color='red', lw=1)

    ax2.plot(v_pll, f_N[:, 0])
    ax2.set_title(r'$f_N(v_\parallel, v_\perp=0)$', fontsize=16)
    ax2.axvline(x=0, color='red', lw=1)

    ax3.plot(v_pll, Source_term[:, 0])
    ax3.set_title(title, fontsize=16)
    plt.grid(visible=True, which='both', linewidth=0.5)

    for ax in [ax1, ax2, ax3]:
        ax.set_xlabel(r'$v_\parallel$', fontsize=16)
