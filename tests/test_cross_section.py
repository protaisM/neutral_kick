#!/usr/bin/python3

import matplotlib.pyplot as plt
import numpy as np

location = "/home/mp281228/Documents/scripts/gyro_terms/build/tests"

E_arr = np.fromfile(f"{location}/E_arr.bin", dtype=np.float64)
sigma_beb = np.fromfile(f"{location}/sigma_beb.bin", dtype=np.float64)
sigma_beb_comp = np.fromfile(
    f"{location}/sigma_beb_comp.bin", dtype=np.float64)

dsde = np.fromfile(f"{location}/dsde.bin", dtype=np.float64).reshape(256, 256)

plt.figure()

plt.plot(E_arr, sigma_beb)
plt.plot(E_arr, sigma_beb_comp)

plt.figure()
plt.imshow(dsde, origin='lower',
           extent=[E_arr[0], E_arr[-1], E_arr[0], E_arr[-1]])
plt.xlabel(r'$E_0$')
plt.ylabel(r'$E_{ej}$')

plt.show()
