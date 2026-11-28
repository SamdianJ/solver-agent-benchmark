"""Positive control for the S02 holding-jitter metric. See the reproduction commands in README.md."""
import os

import numpy as np

from ref_impl import Coupler as Reference


class Coupler(Reference):
    elapsed = 0.

    def step(self, table, centers, rotations, com, twist, halves, dt):
        wrench, counts, force = super().step(table, centers, rotations, com, twist, halves, dt)
        t = self.elapsed
        self.elapsed += dt
        if 2.32 <= t < 3.50:
            axis = centers[0] - centers[1]
            amplitude = float(os.environ["S02_SHAKER_N"])
            pair = amplitude * np.sin(2 * np.pi * 60 * (t - 2.32)) * axis / np.linalg.norm(axis)
            wrench[0, :3] += pair
            wrench[1, :3] -= pair
        return wrench, counts, force
