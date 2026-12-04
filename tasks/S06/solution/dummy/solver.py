"""Smoke-test solver: free flight only (no contact), backward Euler. Not a solution."""
import math
import numpy as np
from scene import Scene, prism_mesh


def _mesh_com(v, t):
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    d = np.einsum("ij,ij->i", a, np.cross(b, c))
    return (d[:, None] * (a + b + c)).sum(0) / (4.0 * d.sum())


def _quat_mul(a, b):
    ax, ay, az, aw = a; bx, by, bz, bw = b
    return np.array([aw*bx+ax*bw+ay*bz-az*by, aw*by-ax*bz+ay*bw+az*bx, aw*bz+ax*by-ay*bx+az*bw, aw*bw-ax*bx-ay*by-az*bz])


def _rot(q):
    x, y, z, w = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


class Solver:
    def __init__(self, scene: Scene, device: str):
        self.scene = scene
        n = len(scene.bodies)
        self.pos = np.zeros((n, 3)); self.quat = np.zeros((n, 4)); self.v = np.zeros((n, 3)); self.w = np.zeros((n, 3))
        self.static = np.array([b.static for b in scene.bodies])
        for i, b in enumerate(scene.bodies):
            s = b.shape
            com = np.zeros(3)
            if s.kind == "mesh":
                com = _mesh_com(s.vertices, s.triangles)
            elif s.kind == "prism":
                com = _mesh_com(*prism_mesh(s.sides, s.radius, s.half_height))
            self.pos[i] = b.pos + _rot(b.quat) @ com
            self.quat[i] = b.quat
            if not b.static:
                self.v[i] = b.lin_vel; self.w[i] = b.ang_vel

    def step(self, dt):
        for i in range(len(self.pos)):
            if self.static[i]:
                continue
            self.v[i] = self.v[i] + dt * self.scene.gravity
            self.pos[i] = self.pos[i] + dt * self.v[i]
            angle = np.linalg.norm(self.w[i]) * dt
            if angle > 0:
                axis = self.w[i] / np.linalg.norm(self.w[i])
                dq = np.array([*(axis * math.sin(angle / 2)), math.cos(angle / 2)])
                self.quat[i] = _quat_mul(dq, self.quat[i]); self.quat[i] /= np.linalg.norm(self.quat[i])

    def state(self):
        n = len(self.pos)
        return {"pos": self.pos.copy(), "quat": self.quat.copy(), "lin_vel": self.v.copy(), "ang_vel": self.w.copy(),
                "contact_force": np.zeros((n, 3)), "contact_torque": np.zeros((n, 3)),
                "pair_force": np.zeros((n + 1, n + 1, 3)), "converged": np.asarray(True),
                "solve_error": np.asarray(0.0)}
