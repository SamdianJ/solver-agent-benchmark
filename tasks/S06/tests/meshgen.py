"""Procedural closed meshes for the S06 holdout: extruded polygons and surfaces of revolution.

All meshes are closed and outward oriented (positive signed volume), written as OBJ text.
"""
import math

import numpy as np


def _ear_clip(poly):
    """Triangles of a simple counter-clockwise polygon (list of (x, y))."""
    idx = list(range(len(poly)))
    tris = []

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    guard = 0
    while len(idx) > 3 and guard < 10000:
        guard += 1
        for k in range(len(idx)):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            a, b, c = poly[i0], poly[i1], poly[i2]
            if cross(a, b, c) <= 1e-15:
                continue
            if any(cross(a, b, poly[j]) >= 0 and cross(b, c, poly[j]) >= 0 and cross(c, a, poly[j]) >= 0
                   for j in idx if j not in (i0, i1, i2)):
                continue
            tris.append((i0, i1, i2))
            idx.pop(k)
            break
        else:
            raise ValueError("Polygon is not simple or not counter-clockwise")
    tris.append(tuple(idx))
    return tris


def orient(vertices, faces):
    v = np.asarray(vertices, dtype=float)
    f = np.asarray(faces, dtype=int)
    volume = np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum() / 6.0
    return v, (f if volume > 0 else f[:, [0, 2, 1]])


def extrude(profile, half_width):
    """Prism over a simple polygon in the x-z plane (counter-clockwise seen from -y), along y."""
    n = len(profile)
    v = [(x, -half_width, z) for x, z in profile] + [(x, half_width, z) for x, z in profile]
    f = []
    for a, b, c in _ear_clip(profile):
        f += [(a, b, c), (n + a, n + c, n + b)]
    for i in range(n):
        j = (i + 1) % n
        f += [(i, n + i, n + j), (i, n + j, j)]
    return orient(v, f)


def revolve(profile, segments):
    """Surface of revolution about z of a closed (r, z) profile; points with r = 0 become poles."""
    vertices, ring_index = [], []
    for r, z in profile:
        if r <= 1e-12:
            ring_index.append([len(vertices)] * segments)
            vertices.append((0.0, 0.0, z))
        else:
            ring_index.append(list(range(len(vertices), len(vertices) + segments)))
            vertices += [(r * math.cos(2 * math.pi * k / segments), r * math.sin(2 * math.pi * k / segments), z)
                         for k in range(segments)]
    faces = []
    m = len(profile)
    for i in range(m):
        a, b = ring_index[i], ring_index[(i + 1) % m]
        for k in range(segments):
            k1 = (k + 1) % segments
            quad = [a[k], a[k1], b[k1], b[k]]
            for tri in ((quad[0], quad[1], quad[2]), (quad[0], quad[2], quad[3])):
                if len(set(tri)) == 3:
                    faces.append(tri)
    return orient(vertices, faces)


def to_obj(vertices, faces, comment=""):
    lines = [f"# {comment}"] if comment else []
    lines += [f"v {x:.9f} {y:.9f} {z:.9f}" for x, y, z in vertices]
    lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in faces]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ catalogue

def lbracket(s):
    return extrude([(0, 0), (0.16 * s, 0), (0.16 * s, 0.04 * s), (0.04 * s, 0.04 * s), (0.04 * s, 0.12 * s),
                    (0, 0.12 * s)], 0.05 * s)


def tee(s):
    return extrude([(-0.03 * s, 0), (0.03 * s, 0), (0.03 * s, 0.08 * s), (0.08 * s, 0.08 * s), (0.08 * s, 0.12 * s),
                    (-0.08 * s, 0.12 * s), (-0.08 * s, 0.08 * s), (-0.03 * s, 0.08 * s)], 0.04 * s)


def cross_shape(s):
    a, b = 0.02 * s, 0.07 * s
    return extrude([(-a, -b), (a, -b), (a, -a), (b, -a), (b, a), (a, a), (a, b), (-a, b), (-a, a), (-b, a), (-b, -a),
                    (-a, -a)], 0.025 * s)


def groove(width=0.3, depth=0.09, half_length=0.25):
    return extrude([(-width, 0), (width, 0), (width, depth + 0.03), (0.06, 0.03), (-0.06, 0.03),
                    (-width, depth + 0.03)], half_length)


def steps(count=3, rise=0.04, run=0.12, half_width=0.3):
    profile = [(0.0, 0.0), (count * run, 0.0)]
    for k in range(count, 0, -1):
        profile += [(k * run, k * rise), ((k - 1) * run, k * rise)] if k > 1 else [(run, rise), (0.0, rise)]
    cleaned = []
    for p in profile:
        if not cleaned or (abs(cleaned[-1][0] - p[0]) > 1e-12 or abs(cleaned[-1][1] - p[1]) > 1e-12):
            cleaned.append(p)
    return extrude(cleaned, half_width)


def bowl(radius=0.25, depth=0.12, wall=0.03, segments=48, rings=10):
    """A thick spherical-cap bowl standing on the plane z = 0, open at the top."""
    inner_r = (radius ** 2 + depth ** 2) / (2 * depth)  # sphere through the rim and the bottom point
    outer = [(0.0, 0.0)]
    inner = []
    for k in range(rings + 1):
        ang = math.asin(radius / inner_r) * k / rings
        inner.append((inner_r * math.sin(ang), wall + inner_r - inner_r * math.cos(ang)))
    top = inner[-1][1]
    outer_profile = [(0.0, 0.0), (radius + wall, 0.0), (radius + wall, top)]
    profile = outer_profile + list(reversed(inner))  # bottom pole, outer foot, rim, down the inside to the pole
    return revolve(profile[:-1] + [(0.0, inner[0][1])], segments)
