"""Fixed SI-unit contact law. An advance ALWAYS writes the trial, even on rejection."""
from dataclasses import dataclass

import numpy as np


@dataclass
class State:
    q: np.ndarray       # x, y; y=0 is the ground
    v: np.ndarray       # vx, vy
    slip: np.ndarray    # signed tangential spring extension, metres
    time: float


@dataclass(frozen=True)
class Contact:
    mass: float = 0.5
    kn: float = 1000.0
    cn: float = 2.0
    kt: float = 150.0
    mu: float = 0.65
    depth_budget: float = 0.00065


def advance(state, dt, contact):
    """One semi-implicit Euler trial with penalty contact and Coulomb projection."""
    depth = max(0.0, -state.q[1])
    normal = 0.0
    tangent = 0.0
    if depth > 0.0:
        normal = max(0.0, contact.kn * depth - contact.cn * state.v[1])
        trial_slip = state.slip[0] + dt * state.v[0]
        limit = contact.mu * normal
        tangent = np.clip(-contact.kt * trial_slip, -limit, limit)
        state.slip[0] = -tangent / contact.kt
    else:
        state.slip[0] = 0.0

    state.v[0] += dt * tangent / contact.mass
    state.v[1] += dt * (normal / contact.mass - 9.81)
    state.q[:] += dt * state.v
    state.time += dt
    return bool(max(0.0, -state.q[1]) - depth <= contact.depth_budget)
