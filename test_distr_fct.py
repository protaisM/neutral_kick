#!/usr/bin/python3

import numpy as np

nvpll, nvperp = 5, 3

f_i = np.fromfile("build/f_i.bin", dtype=np.float64)
f_i = f_i.reshape((nvpll, nvperp))

v_pll = np.fromfile("build/v_pll.bin", dtype=np.float64)
v_perp = np.fromfile("build/v_perp.bin", dtype=np.float64)

print(f_i)
print(v_pll)
print(v_perp)
