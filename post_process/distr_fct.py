import numpy as np
import matplotlib.pyplot as plt
from math import pi


def density(f, v_pll, v_perp):
    return 2 * pi * np.trapz(np.trapz(v_perp * f, v_perp), v_pll)
