# speed.py — simple moving-average speed estimator

from collections import deque
import numpy as np

class SpeedEstimator:
    def __init__(self, N=8):
        self.samples = deque(maxlen=N)

    def add(self, v: float):
        """Add a new velocity sample (in m/s)."""
        self.samples.append(float(v))

    def avg(self):
        """Return average velocity (m/s) or None if no samples yet."""
        if not self.samples:
            return None
        return float(np.mean(self.samples))
