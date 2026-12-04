"""S06 rigid-body solver: replace this stub with your implementation.

The scene driver constructs ``Solver(scene, device)``, then calls ``step(dt)`` once per frame and
``state()`` after every step (and once before the first step), and evaluates ``potential(pos, quat)``
at some steps. See the task instructions for the
required method and the meaning, frame and units of every array that ``state()`` returns.
"""
import numpy as np

from scene import Scene


class Solver:
    def __init__(self, scene: Scene, device: str):
        self.scene = scene
        self.device = device

    def step(self, dt: float) -> None:
        raise NotImplementedError("Implement the incremental-potential rigid-body step")

    def state(self) -> dict[str, np.ndarray]:
        raise NotImplementedError("Return pos, quat, lin_vel, ang_vel, contact_force, contact_torque, pair_force")

    def potential(self, pos: np.ndarray, quat: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        raise NotImplementedError("Return the incremental potential of the last step, its gradient (N, 6) and Hessian (6N, 6N)")
