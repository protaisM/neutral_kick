#!/usr/bin/env python3

import os
import re
import yaml
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.animation import FuncAnimation, FFMpegWriter

# --------------------------------------------------
# Configuration
# --------------------------------------------------

DATA_DIR = "."
OUTPUT_DIR = "videos"

FPS = 10
INTERVAL = 100

V_MAX = 8

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------------------------------------
# Read dimensions from input.yaml
# --------------------------------------------------

with open(os.path.join(DATA_DIR, "input.yaml"), "r") as f:
    config = yaml.safe_load(f)

N_pll = config["N_vpll"]
N_mu = config["N_mu"]

v_pll = np.linspace(-V_MAX, V_MAX, N_pll)

print(f"Grid dimensions: N_pll={N_pll}, N_mu={N_mu}")

# --------------------------------------------------
# Find and sort time directories
# --------------------------------------------------

time_dirs = []

for name in os.listdir(DATA_DIR):
    match = re.fullmatch(r"time_([0-9]+\.[0-9]+)", name)

    if match and os.path.isdir(os.path.join(DATA_DIR, name)):
        time_dirs.append((float(match.group(1)), name))

time_dirs.sort()
times = [t for t, _ in time_dirs]

print(f"Found {len(time_dirs)} time frames.")

# --------------------------------------------------
# Load data
# --------------------------------------------------

data_e = []
data_i = []

for t, directory in time_dirs:

    path_e = os.path.join(DATA_DIR, directory, "f_e.bin")
    path_i = os.path.join(DATA_DIR, directory, "f_i.bin")

    f_e = np.fromfile(path_e, dtype=np.float64).reshape(N_pll, N_mu)
    f_i = np.fromfile(path_i, dtype=np.float64).reshape(N_pll, N_mu)

    data_e.append(f_e)
    data_i.append(f_i)

data_e = np.array(data_e)
data_i = np.array(data_i)

print("Data loaded successfully.")

# --------------------------------------------------
# 2D animation: (v_pll, mu)
# --------------------------------------------------


def create_animation_2d(data, filename, title):

    fig, ax = plt.subplots(figsize=(8, 6))

    vmin = np.min(data)
    vmax = np.max(data)

    im = ax.imshow(
        data[0].T,
        origin="lower",
        aspect="auto",
        extent=[0, N_pll, 0, N_mu],
        cmap="inferno",
        vmin=vmin,
        vmax=vmax
    )

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Distribution function")

    ax.set_xlabel(r"$v_\parallel$ index")
    ax.set_ylabel(r"$\mu$ index")

    time_text = ax.text(
        0.03, 0.95, "",
        transform=ax.transAxes,
        color="white",
        fontsize=13
    )

    def update(frame):
        im.set_data(data[frame].T)
        time_text.set_text(f"t = {times[frame]:.3f}")
        return im, time_text

    ax.set_title(title)

    animation = FuncAnimation(
        fig, update,
        frames=len(times),
        interval=INTERVAL,
        blit=True
    )

    writer = FFMpegWriter(fps=FPS, bitrate=2000)

    animation.save(
        os.path.join(OUTPUT_DIR, filename),
        writer=writer
    )

    plt.close(fig)
    print(f"Saved {filename}")


# --------------------------------------------------
# 1D animation: v_pll slice at mu = 0
# --------------------------------------------------

def create_animation_1d(data, filename, title):

    fig, ax = plt.subplots(figsize=(8, 6))

    # Extract mu = 0
    slice_data = data[:, :, 0]

    ymin = np.min(slice_data)
    ymax = np.max(slice_data)

    line, = ax.plot(
        v_pll,
        slice_data[0],
        color="tab:blue",
        linewidth=2
    )

    ax.set_xlim(v_pll[0], v_pll[-1])
    ax.set_ylim(ymin, ymax * 1.05)

    ax.set_xlabel(r"$v_\parallel$")
    ax.set_ylabel(r"$f(v_\parallel,\mu=0)$")

    ax.grid(True, alpha=0.3)

    time_text = ax.text(
        0.03, 0.95, "",
        transform=ax.transAxes,
        fontsize=13
    )

    def update(frame):
        line.set_ydata(slice_data[frame])
        time_text.set_text(f"t = {times[frame]:.3f}")
        return line, time_text

    ax.set_title(title)

    animation = FuncAnimation(
        fig, update,
        frames=len(times),
        interval=INTERVAL,
        blit=True
    )

    writer = FFMpegWriter(fps=FPS, bitrate=2000)

    animation.save(
        os.path.join(OUTPUT_DIR, filename),
        writer=writer
    )

    plt.close(fig)
    print(f"Saved {filename}")


# --------------------------------------------------
# Generate videos
# --------------------------------------------------

# 2D distributions
create_animation_2d(
    data_e,
    "f_e.mp4",
    r"Electron distribution $f_e(v_\parallel,\mu)$"
)

create_animation_2d(
    data_i,
    "f_i.mp4",
    r"Ion distribution $f_i(v_\parallel,\mu)$"
)

# 1D slices at mu = 0
create_animation_1d(
    data_e,
    "f_e_vpll_mu0.mp4",
    r"Electron distribution $f_e(v_\parallel,\mu=0)$"
)

create_animation_1d(
    data_i,
    "f_i_vpll_mu0.mp4",
    r"Ion distribution $f_i(v_\parallel,\mu=0)$"
)

print("Done!")
