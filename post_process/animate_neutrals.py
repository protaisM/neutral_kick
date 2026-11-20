#!/usr/bin/env python3

from pathlib import Path
import matplotlib.pyplot as plt
import argparse
import os

import tools.plotting_tools_iz as plot_iz
import tools.plotting_tools_neutrals as plot_neutrals
import tools.plotting_tools_common as plot
import tools.loading_tools_neutrals as load
import tools.term as term

import re
import yaml
import numpy as np
from matplotlib.animation import FuncAnimation, FFMpegWriter

# --------------------------------------------------
# Configuration
# --------------------------------------------------

DATA_DIR = "."
OUTPUT_DIR = "videos"

FPS = 10
INTERVAL = 100  # ms between frames

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------------------------------------
# Read dimensions from input.yaml
# --------------------------------------------------

with open(os.path.join(DATA_DIR, "input.yaml"), "r") as f:
    config = yaml.safe_load(f)

N_pll = config["N_vpll"]
N_mu = config["N_mu"]

print(f"Grid dimensions: N_pll={N_pll}, N_perp={N_mu}")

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
# Animation function
# --------------------------------------------------


def create_animation(data, filename, title):

    fig, ax = plt.subplots(figsize=(8, 6))

    # Fixed color scale throughout the animation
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

    ax.set_xlabel(r"$N_{\parallel}$")
    ax.set_ylabel(r"$N_{\perp}$")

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
        fig,
        update,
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

create_animation(
    data_e,
    "f_e.mp4",
    r"Electron distribution $f_e$"
)

create_animation(
    data_i,
    "f_i.mp4",
    r"Ion distribution $f_i$"
)

print("Done!")
