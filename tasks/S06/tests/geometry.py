"""Exact float64 geometry for the S06 verifier: mass properties, signed distances, surface samples.

Independent of any submitted code and of Newton. Signed distances are negative inside. Mesh
distances are exact (closest point over all triangles) and signed by the generalized winding number.
"""
import math

import numpy as np

from scene import Shape, prism_mesh


# ----------------------------------------------------------------- rotations

def quat_to_matrix(q):
    """Rotation matrices of (..., 4) xyzw quaternions (normalised first)."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


# ----------------------------------------------------------------- mass properties

def mesh_mass_properties(vertices, triangles, density):
    """Mass, centre of mass and inertia about the centre of mass of a closed outward mesh."""
    v0, v1, v2 = (vertices[triangles[:, k]] for k in range(3))
    d = np.einsum("ij,ij->i", v0, np.cross(v1, v2))  # 6 * signed tetra volumes with the origin
    volume = d.sum() / 6.0
    if volume <= 0.0:
        raise ValueError("Mesh volume is not positive: open or inward-oriented mesh")
    com = (d[:, None] * (v0 + v1 + v2)).sum(0) / (24.0 * volume)
    # Second moments of each tetra (origin, v0, v1, v2): integral of x_i x_j over the tetra.
    s = v0 + v1 + v2
    second = (d[:, None, None] / 120.0) * (np.einsum("ti,tj->tij", s, s)
                                           + np.einsum("ti,tj->tij", v0, v0) + np.einsum("ti,tj->tij", v1, v1)
                                           + np.einsum("ti,tj->tij", v2, v2))
    moment = density * second.sum(0)  # integral of rho x x^T about the origin
    mass = density * volume
    moment_com = moment - mass * np.outer(com, com)
    inertia = np.trace(moment_com) * np.eye(3) - moment_com
    return mass, com, inertia


def mass_properties(shape: Shape, density):
    """Mass [kg], centre of mass in the shape frame [m], inertia about the centre of mass [kg m^2]."""
    if shape.kind == "box":
        hx, hy, hz = shape.half_extents
        mass = density * 8.0 * hx * hy * hz
        inertia = mass / 3.0 * np.diag([hy * hy + hz * hz, hx * hx + hz * hz, hx * hx + hy * hy])
        return mass, np.zeros(3), inertia
    if shape.kind == "ball":
        r = shape.radius
        mass = density * 4.0 / 3.0 * math.pi * r ** 3
        return mass, np.zeros(3), 0.4 * mass * r * r * np.eye(3)
    if shape.kind == "capsule":
        r, h = shape.radius, shape.half_height
        mc = density * math.pi * r * r * 2.0 * h  # cylinder
        mh = density * 2.0 / 3.0 * math.pi * r ** 3  # each hemisphere
        izz = mc * r * r / 2.0 + 2.0 * mh * 0.4 * r * r
        # hemisphere about its own centroid (3r/8 from the flat face), shifted to the capsule centre
        ih = mh * (0.4 * r * r - (3.0 * r / 8.0) ** 2) + mh * (h + 3.0 * r / 8.0) ** 2
        ixx = mc * (3.0 * r * r + 4.0 * h * h) / 12.0 + 2.0 * ih
        return mc + 2.0 * mh, np.zeros(3), np.diag([ixx, ixx, izz])
    if shape.kind == "prism":
        return mesh_mass_properties(*prism_mesh(shape.sides, shape.radius, shape.half_height), density)
    if shape.kind == "mesh":
        return mesh_mass_properties(shape.vertices, shape.triangles, density)
    raise ValueError(shape.kind)


# ----------------------------------------------------------------- signed distances (shape frame)

def _segment_distance(p, a, b):
    ab = b - a
    t = np.clip(((p - a) @ ab) / (ab @ ab), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


def _polygon_sdf_2d(p, ring):
    """Signed distance of 2-D points to a convex counter-clockwise polygon."""
    n = len(ring)
    dist = np.full(len(p), np.inf)
    inside = np.ones(len(p), dtype=bool)
    for i in range(n):
        a, b = ring[i], ring[(i + 1) % n]
        e = b - a
        t = np.clip(((p - a) @ e) / (e @ e), 0.0, 1.0)
        dist = np.minimum(dist, np.linalg.norm(p - (a + t[:, None] * e), axis=1))
        inside &= (e[0] * (p[:, 1] - a[1]) - e[1] * (p[:, 0] - a[0])) >= 0.0
    return np.where(inside, -dist, dist)


def _triangle_distance(p, a, b, c):
    """Unsigned distance from points p (P, 3) to one triangle (Ericson's closest-point regions)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = ap @ ab, ap @ ac
    bp = p - b
    d3, d4 = bp @ ab, bp @ ac
    cp = p - c
    d5, d6 = cp @ ab, cp @ ac
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    denom = va + vb + vc
    with np.errstate(divide="ignore", invalid="ignore"):
        v = vb / denom
        w = vc / denom
    closest = a + v[:, None] * ab + w[:, None] * ac
    # region tests in priority order
    region_a = (d1 <= 0) & (d2 <= 0)
    region_b = (d3 >= 0) & (d4 <= d3)
    region_c = (d6 >= 0) & (d5 <= d6)
    region_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    region_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    region_bc = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_ab = d1 / (d1 - d3)
        t_ac = d2 / (d2 - d6)
        t_bc = (d4 - d3) / ((d4 - d3) + (d5 - d6))
    closest = np.where(region_bc[:, None], b + t_bc[:, None] * (c - b), closest)
    closest = np.where(region_ac[:, None], a + t_ac[:, None] * ac, closest)
    closest = np.where(region_ab[:, None], a + t_ab[:, None] * ab, closest)
    closest = np.where(region_c[:, None], c, closest)
    closest = np.where(region_b[:, None], b, closest)
    closest = np.where(region_a[:, None], a, closest)
    return np.linalg.norm(p - closest, axis=1)


def mesh_sdf(p, vertices, triangles):
    dist = np.full(len(p), np.inf)
    winding = np.zeros(len(p))
    for a, b, c in vertices[triangles]:
        dist = np.minimum(dist, _triangle_distance(p, a, b, c))
        ra, rb, rc = a - p, b - p, c - p
        la, lb, lc = (np.linalg.norm(r, axis=1) for r in (ra, rb, rc))
        num = np.einsum("ij,ij->i", ra, np.cross(rb, rc))
        den = la * lb * lc + np.einsum("ij,ij->i", ra, rb) * lc + np.einsum("ij,ij->i", rb, rc) * la \
            + np.einsum("ij,ij->i", rc, ra) * lb
        winding += 2.0 * np.arctan2(num, den)
    inside = winding / (4.0 * math.pi) > 0.5
    return np.where(inside, -dist, dist)


def shape_sdf(shape: Shape, p):
    """Signed distance [m] of shape-frame points p (P, 3) to the shape surface."""
    p = np.asarray(p, dtype=np.float64)
    if shape.kind == "box":
        q = np.abs(p) - shape.half_extents
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
        return outside + np.minimum(q.max(axis=1), 0.0)
    if shape.kind == "ball":
        return np.linalg.norm(p, axis=1) - shape.radius
    if shape.kind == "capsule":
        h = shape.half_height
        return _segment_distance(p, np.array([0.0, 0.0, -h]), np.array([0.0, 0.0, h])) - shape.radius
    if shape.kind == "prism":
        ring = np.array([[shape.radius * math.cos(2 * math.pi * k / shape.sides),
                          shape.radius * math.sin(2 * math.pi * k / shape.sides)] for k in range(shape.sides)])
        d2 = _polygon_sdf_2d(p[:, :2], ring)
        dz = np.abs(p[:, 2]) - shape.half_height
        q = np.stack([d2, dz], axis=1)
        return np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(axis=1), 0.0)
    if shape.kind == "mesh":
        return mesh_sdf(p, shape.vertices, shape.triangles)
    raise ValueError(shape.kind)


# ----------------------------------------------------------------- surface samples (shape frame)

def _fibonacci_sphere(n):
    k = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * k / n)
    theta = math.pi * (1 + 5 ** 0.5) * k
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)


def _mesh_samples(vertices, triangles, per_edge=6, per_face=6):
    edges = {tuple(sorted((int(t[i]), int(t[(i + 1) % 3])))) for t in triangles for i in range(3)}
    s = np.linspace(0.0, 1.0, per_edge + 2)[1:-1]
    points = [vertices]
    points += [vertices[a] + s[:, None] * (vertices[b] - vertices[a]) for a, b in edges]
    u, v = np.meshgrid(np.linspace(0, 1, per_face + 2)[1:-1], np.linspace(0, 1, per_face + 2)[1:-1])
    mask = (u + v) < 1.0
    u, v = u[mask], v[mask]
    for a, b, c in vertices[triangles]:
        points.append(a + u[:, None] * (b - a) + v[:, None] * (c - a))
    return np.concatenate(points)


def surface_samples(shape: Shape):
    """Dense surface points (with every corner and edge) used to measure penetration."""
    if shape.kind == "box":
        hx, hy, hz = shape.half_extents
        verts = np.array([[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
                 (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
        return _mesh_samples(verts, np.array(faces), per_edge=12, per_face=10)
    if shape.kind == "ball":
        return shape.radius * _fibonacci_sphere(2000)
    if shape.kind == "capsule":
        r, h = shape.radius, shape.half_height
        dirs = _fibonacci_sphere(2000)
        pts = r * dirs + np.where(dirs[:, 2:3] >= 0, [[0, 0, h]], [[0, 0, -h]])
        ang = np.linspace(0, 2 * math.pi, 48, endpoint=False)
        zs = np.linspace(-h, h, 24)
        side = np.stack([r * np.cos(ang)[None, :].repeat(len(zs), 0), r * np.sin(ang)[None, :].repeat(len(zs), 0),
                         zs[:, None].repeat(len(ang), 1)], axis=-1).reshape(-1, 3)
        return np.concatenate([pts, side])
    if shape.kind == "prism":
        return _mesh_samples(*prism_mesh(shape.sides, shape.radius, shape.half_height), per_edge=12, per_face=10)
    if shape.kind == "mesh":
        return _mesh_samples(shape.vertices, shape.triangles)
    raise ValueError(shape.kind)


def bounding_radius(shape: Shape):
    return float(np.linalg.norm(surface_samples(shape), axis=1).max())
