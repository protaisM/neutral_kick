import numpy as np

nx, ny, nz = 5, 5, 5
f_i = np.fromfile("build/f_i.bin", dtype=np.float64)
f_i = f_i.reshape((nx, ny, nz))

cx = np.fromfile("build/CX_source.bin", dtype=np.float64)
cx = cx.reshape((nx, ny, nz))

v_arr = np.fromfile("build/v_arr.bin", dtype=np.float64)

print(f_i)
print(cx)
print(v_arr)
