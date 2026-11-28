"""Distance-constrained XPBD volume cloud, unilateral box SDF contact and Coulomb friction."""
import numpy as np
from numba import njit
from cloud import neighborhood, project_edges


@njit(cache=True)
def box_sdf(local, half):
    d = np.abs(local)-half
    outside = np.maximum(d, 0.)
    distance = np.sqrt(np.dot(outside, outside))
    if distance > 1.e-12:
        normal = np.sign(local)*outside/distance
    else:
        k = np.argmax(d)
        normal = np.zeros(3)
        normal[k] = 1. if local[k] >= 0 else -1.
    return distance + min(max(d), 0.), normal


@njit(cache=True)
def project_contact(x, previous, i, normal, gap, surface_delta, inv_m, alpha, friction, ln, lt, j):
    change = (-gap-alpha*ln[i,j])/(inv_m+alpha)
    new_n = max(0., ln[i,j]+change)
    dn = new_n-ln[i,j]
    ln[i,j] = new_n
    slip = x[i]-previous[i]-surface_delta
    old_t = lt[i,j].copy()
    trial = old_t - (slip - normal*np.dot(slip,normal))/inv_m
    trial -= normal*np.dot(trial,normal)
    mag = np.sqrt(np.dot(trial,trial))
    if mag > friction*new_n:
        trial *= friction*new_n / mag
    lt[i,j] = trial
    impulse_dt = dn*normal + trial-old_t
    x[i] += inv_m*impulse_dt
    return impulse_dt


@njit(cache=True)
def integrate(x, v, edges, rest, radius, mass, table, centers, rotations, com, twist, halves,
              dt, compliance, mu, iterations):
    old = x.copy()
    inv_m = len(x)/mass
    v[:,2] -= 9.81*dt
    x += dt*v
    le = np.zeros(len(edges))
    ln = np.zeros((len(x),3))
    lt = np.zeros((len(x),3,3))
    wrench = np.zeros((2,6))
    particle_impulse_dt = np.zeros(3)
    alpha = compliance/(dt*dt)
    contact_alpha = .00003/(dt*dt)
    floor_normal = np.array([0.,0.,1.])
    for sweep in range(iterations):
        project_edges(x, edges, rest, le, alpha, inv_m, sweep)
        for i in range(len(x)):
            gap = x[i,2]-radius-table
            if gap < 0. or ln[i,2] > 0.:
                project_contact(x,old,i,floor_normal,gap,np.zeros(3),inv_m,0.,.35,ln,lt,2)
            for j in range(2):
                # Query the box at its predicted center; use local surface velocity for friction.
                linear = twist[j,:3]
                omega = twist[j,3:]
                center = centers[j] + dt*(linear+np.cross(omega, centers[j]-com[j]))
                local = rotations[j].T @ (x[i]-center)
                if np.any(np.abs(local) > halves[j]+radius) and ln[i,j] == 0.:
                    continue
                phi, local_n = box_sdf(local, halves[j])
                gap = phi-radius
                if gap >= 0. and ln[i,j] == 0.:
                    continue
                normal = rotations[j] @ local_n
                surface = x[i]-phi*normal
                lever = surface-com[j]
                displacement = dt*(linear+np.cross(omega,lever))
                dp = project_contact(x,old,i,normal,gap,displacement,inv_m,contact_alpha,mu,ln,lt,j)
                particle_impulse_dt += dp
                force = -dp/(dt*dt)
                wrench[j,:3] += force
                wrench[j,3:] += np.cross(lever,force)
    v[:] = (x-old)/dt
    return wrench, np.sum(ln[:,:2]>0.,axis=0), particle_impulse_dt/(dt*dt)


class Coupler:
    def __init__(self, points, mass, compliance, friction):
        self.x = points.copy()
        self.v = np.zeros_like(points)
        self.edges, self.rest, self.radius = neighborhood(points)
        self.mass, self.compliance, self.friction = mass, compliance, friction

    def step(self, table, centers, rotations, com, twist, halves, dt):
        return integrate(self.x, self.v, self.edges, self.rest, self.radius, self.mass, table,
                         centers, rotations, com, twist, halves, dt, self.compliance, self.friction, 5)
