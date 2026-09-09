import numpy as np
from matplotlib.colors import Normalize


class LinearLogNorm(Normalize):
    def __init__(self, threshold, vmin=None, vmax=None, clip=False):
        self.threshold = threshold
        super().__init__(vmin, vmax, clip)

    def __call__(self, value, clip=None):
        value = np.asarray(value)

        # Normalized position of the threshold
        t = (self.threshold - self.vmin) / (self.vmax - self.vmin)
        result = np.empty_like(value, dtype=float)

        # Linear below threshold
        mask = value <= self.threshold
        result[mask] = ((value[mask] - self.vmin) /
                        (self.threshold - self.vmin) * t)

        # Logarithmic above threshold
        mask = value > self.threshold
        result[mask] = t + (1 - t) *\
            (np.log(value[mask] / self.threshold) /
             np.log(self.vmax / self.threshold))

        return result
