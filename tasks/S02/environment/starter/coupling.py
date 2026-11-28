"""Starter: gravity, XPBD internal constraints and a supporting table."""
import numpy as np
from numba import njit
from cloud import neighborhood, project_edges


@njit(cache=True)
def free_step(x, v, radius, edges, rest, mass, compliance, table, dt):
    old = x.copy()
    v[:,2] -= 9.81*dt
    x += dt*v
    lambdas = np.zeros(len(edges))
    for sweep in range(5):
        project_edges(x,edges,rest,lambdas,compliance/(dt*dt),len(x)/mass,sweep)
        x[:,2] = np.maximum(x[:,2],table+radius)
    v[:] = (x-old)/dt


class Coupler:
    def __init__(self, points, mass, compliance, friction):
        self.x, self.v = points.copy(), np.zeros_like(points)
        self.edges, self.rest, self.radius = neighborhood(points)
        self.mass, self.compliance, self.friction = mass, compliance, friction

    def step(self, table, centers, rotations, com, twist, halves, dt):
        free_step(self.x,self.v,self.radius,self.edges,self.rest,self.mass,self.compliance,table,dt)
        return np.zeros((2,6)), np.zeros(2,dtype=np.int64), np.zeros(3)
