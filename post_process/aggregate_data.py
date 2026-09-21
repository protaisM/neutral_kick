#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt

datasets = [8.0, 32.0, 128.0]
data = {}
for dataset in datasets:
    data[dataset] = {"temp": np.load(f"temp_{dataset}.npy"),
                     "ej": np.load(f"ej_discr_{dataset}.npy"),
                     "discr": np.load(f"discr_{dataset}.npy")}

plt.figure()
for dataset in datasets:
    d = data[dataset]
    plt.plot(d["temp"], d["discr"], color="tab:blue",
             linestyle="-", linewidth=1.5,
             marker="o", markersize=5,
             mfc="white", mec="tab:blue",
             markeredgewidth=1.2, label=str(dataset))
plt.axhline(0, color="black", linewidth=1, linestyle="-")
plt.grid(visible=True, which="both", linewidth=0.5)
plt.xlabel(r"$T_e$")
plt.ylabel("Discrepancy")
plt.tight_layout()
plt.savefig("increase_discr.pdf")
plt.close()

plt.figure()
for dataset in datasets:
    d = data[dataset]
    plt.plot(d["temp"], d["ej"], color="tab:blue",
             linestyle="-", linewidth=1.5,
             marker="o", markersize=5,
             mfc="white", mec="tab:blue",
             markeredgewidth=1.2, label=str(dataset))
plt.grid(visible=True, which="both", linewidth=0.5)
plt.xlabel(r"$T_e$")
plt.ylabel("Ejection discrepancy")
plt.tight_layout()
plt.savefig("ej_discr.pdf")
plt.close()
