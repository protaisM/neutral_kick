#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt
from math import pi
from matplotlib.animation import FuncAnimation

import distr_fct as dft
import plotting_tools as plt_tools


def load_precomputable_source(filename,
                              N_pt_vpll,
                              N_pt_vperp,
                              lambda_precision):
    shape = (N_pt_vpll, N_pt_vperp, lambda_precision)
    n = np.prod(shape)

    with open(filename, "rb") as f:
        G_N = np.fromfile(
            f,
            dtype=np.float64,
            count=n
        ).reshape(shape)

        lambda_sd_grid = np.fromfile(
            f,
            dtype=np.float64,
            count=n
        ).reshape(shape)

    return G_N, lambda_sd_grid


def animate_slices_pll(arr, lambda_arr, vperp_idx=0):
    fig, ax = plt.subplots()

    line, = ax.plot(lambda_arr[0, vperp_idx, :], arr[0, vperp_idx, :])

    ax.set_xlabel(r"$\lambda_{sd}$")
    ax.set_ylabel(r"$G_N$")

    ax.set_ylim(
        arr[:, vperp_idx, :].min(),
        arr[:, vperp_idx, :].max()
    )
    ax.set_xlim(
        lambda_arr[:, vperp_idx, :].min(),
        lambda_arr[:, vperp_idx, :].max()
    )
    begin = plt.axvline(lambda_arr[0, vperp_idx, 0], color='blue')
    end = plt.axvline(lambda_arr[0, vperp_idx, -1], color='red')

    def update(frame):
        line.set_ydata(arr[frame, vperp_idx, :])
        line.set_xdata(lambda_arr[frame, vperp_idx, :])
        begin.set_xdata(lambda_arr[frame, vperp_idx, 0])
        # plt.axvline(lambda_arr[frame, vperp_idx, 0], color='blue')
        end.set_xdata(lambda_arr[frame, vperp_idx, -1])
        ax.set_title(f"vpll index = {frame}")
        return (line,)

    ani = FuncAnimation(
        fig,
        update,
        frames=arr.shape[0],
        interval=500,
        blit=False,
    )

    plt.show()

    return ani


def animate_slices_perp(arr, lambda_arr, vpll_idx=0):
    fig, ax = plt.subplots()

    line, = ax.plot(
        lambda_arr[vpll_idx, 0, :],
        arr[vpll_idx, 0, :]
    )

    ax.set_xlabel(r"$\lambda_{sd}$")
    ax.set_ylabel(r"$G_N$")

    ax.set_ylim(
        arr[vpll_idx, :, :].min(),
        arr[vpll_idx, :, :].max()
    )

    ax.set_xlim(
        lambda_arr[vpll_idx, :, :].min(),
        lambda_arr[vpll_idx, :, :].max()
    )

    begin = ax.axvline(
        lambda_arr[vpll_idx, 0, 0],
        color="blue"
    )

    end = ax.axvline(
        lambda_arr[vpll_idx, 0, -1],
        color="red"
    )

    def update(frame):

        line.set_xdata(
            lambda_arr[vpll_idx, frame, :]
        )

        line.set_ydata(
            arr[vpll_idx, frame, :]
        )

        begin.set_xdata([
            lambda_arr[vpll_idx, frame, 0],
            lambda_arr[vpll_idx, frame, 0]
        ])

        end.set_xdata([
            lambda_arr[vpll_idx, frame, -1],
            lambda_arr[vpll_idx, frame, -1]
        ])

        ax.set_title(f"vperp index = {frame}")

        return line, begin, end

    ani = FuncAnimation(
        fig,
        update,
        frames=arr.shape[1],
        interval=500,
        blit=False,
    )

    plt.show()

    return ani


location = "/home/mp281228/Documents/scripts/gyro_terms/bin/IZ"

v_pll = np.fromfile(f"{location}/v_pll.bin", dtype=np.float64)
v_perp = np.fromfile(f"{location}/v_perp.bin", dtype=np.float64)

nvpll = np.size(v_pll)
nvperp = np.size(v_perp)

f_e = np.fromfile(f"{location}/f_e.bin",
                  dtype=np.float64).reshape((nvpll, nvperp))
f_N = np.fromfile(f"{location}/f_N.bin",
                  dtype=np.float64).reshape((nvpll, nvperp))
# S_I_i = np.fromfile("build/S_I_i.bin",
#                     dtype=np.float64).reshape((nvpll, nvperp))
S_sink_e = np.fromfile(f"{location}/S_sink_e.bin",
                       dtype=np.float64).reshape((nvpll, nvperp))
S_source_e = np.fromfile(f"{location}/S_source_e.bin",
                         dtype=np.float64).reshape((nvpll, nvperp))
S_ejec_e = np.fromfile(f"{location}/S_ejec_e.bin",
                       dtype=np.float64).reshape((nvpll, nvperp))

N_lambda = 128
GN_source, lambda_sd_grid = load_precomputable_source(f"{location}/G_N_source.bin",
                                                      nvpll,
                                                      nvperp,
                                                      N_lambda)

animate_slices_pll(GN_source, lambda_sd_grid, 0)
animate_slices_perp(GN_source, lambda_sd_grid, 16)
plt.figure()
plt.plot(lambda_sd_grid[10, 0, :], GN_source[10, 0, :])
plt.title(rf"$v={v_pll[10]},{v_perp[0]})$")

plt.show()
