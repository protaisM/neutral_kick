#!/usr/bin/python3

import matplotlib.pyplot as plt
import numpy as np

location = "/home/mp281228/Documents/scripts/gyro_terms/build/tests"

E_arr = np.fromfile(f"{location}/E_arr.bin", dtype=np.float64)
sigma_beb = np.fromfile(f"{location}/sigma_beb.bin", dtype=np.float64)
sigma_beb_comp = np.fromfile(
    f"{location}/sigma_beb_comp.bin", dtype=np.float64)

plt.figure()

plt.plot(E_arr, sigma_beb)
plt.plot(E_arr, sigma_beb_comp)

plt.show()
