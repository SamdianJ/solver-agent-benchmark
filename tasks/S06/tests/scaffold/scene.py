"""S06 scene format: rigid bodies on an optional ground plane, loaded from JSON.

All quantities are SI. Quaternions are (x, y, z, w) and rotate body-frame vectors into the world
frame. A body's "pos" and "quat" give the pose of its shape frame at t = 0; "lin_vel" is the
initial velocity of its centre of mass and "ang_vel" its initial angular velocity, both in the
world frame. The centre of mass and the inertia follow from the shape and the uniform density;
the solver computes them.

Shapes, in their own frame:

- box:     {"kind": "box", "half_extents": [hx, hy, hz]}, centred at the origin.
- ball:    {"kind": "ball", "radius": r}, centred at the origin.
- capsule: {"kind": "capsule", "radius": r, "half_height": h}: the segment from (0, 0, -h) to
           (0, 0, h) swept by a ball of radius r.
- prism:   {"kind": "prism", "sides": n, "radius": r, "half_height": h}: a right prism whose cross
           section is the regular n-gon with circumradius r and a vertex at angle 0 in the x-y
           plane, extruded from z = -h to z = h.
- mesh:    {"kind": "mesh", "file": "name.obj"}: a closed, consistently oriented triangle mesh
           (outward normals by the right-hand rule) whose vertices are in the shape frame. It need
           not be convex, and its centre of mass need not be at the origin.

Scene keys: "gravity" (3,), "dt", "duration", "mu" (Coulomb friction coefficient of every
contact), "ground" (true for a static plane z = 0 with outward normal +z) and "bodies". A body
with "static": true never moves; it is an obstacle with infinite mass.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

KINDS = ("box", "ball", "capsule", "prism", "mesh")


@dataclass
class Shape:
    kind: str
    half_extents: np.ndarray | None = None
    radius: float | None = None
    half_height: float | None = None
    sides: int | None = None
    vertices: np.ndarray | None = None  # mesh only, (V, 3) float64
    triangles: np.ndarray | None = None  # mesh only, (T, 3) int32


@dataclass
class Body:
    id: str
    shape: Shape
    density: float
    pos: np.ndarray
    quat: np.ndarray
    lin_vel: np.ndarray
    ang_vel: np.ndarray
    static: bool = False


@dataclass
class Scene:
    name: str
    gravity: np.ndarray
    dt: float
    duration: float
    mu: float
    ground: bool
    bodies: list[Body] = field(default_factory=list)

    @property
    def steps(self) -> int:
        return int(round(self.duration / self.dt))


def read_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Vertices and fan-triangulated faces of a Wavefront OBJ file (positions only)."""
    vertices, triangles = [], []
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "v":
            vertices.append([float(c) for c in parts[1:4]])
        elif parts[0] == "f":
            ids = [int(p.split("/")[0]) - 1 for p in parts[1:]]
            triangles += [[ids[0], ids[k], ids[k + 1]] for k in range(1, len(ids) - 1)]
    return np.asarray(vertices, dtype=np.float64), np.asarray(triangles, dtype=np.int32)


def prism_mesh(sides: int, radius: float, half_height: float) -> tuple[np.ndarray, np.ndarray]:
    """Triangle mesh of a prism shape (caps fan-triangulated from their centres)."""
    ring = [(radius * math.cos(2.0 * math.pi * k / sides), radius * math.sin(2.0 * math.pi * k / sides))
            for k in range(sides)]
    vertices = [(x, y, -half_height) for x, y in ring] + [(x, y, half_height) for x, y in ring]
    vertices += [(0.0, 0.0, -half_height), (0.0, 0.0, half_height)]
    bottom, top = 2 * sides, 2 * sides + 1
    triangles = []
    for i in range(sides):
        j = (i + 1) % sides
        triangles += [(bottom, j, i), (top, sides + i, sides + j), (i, j, sides + j), (i, sides + j, sides + i)]
    return np.asarray(vertices, dtype=np.float64), np.asarray(triangles, dtype=np.int32)


def _vec(value, n) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (n,) or not np.isfinite(array).all():
        raise ValueError(f"Expected {n} finite numbers, got {value!r}")
    return array


def parse_shape(spec: dict, mesh_dir: Path) -> Shape:
    kind = spec["kind"]
    if kind == "box":
        return Shape(kind, half_extents=_vec(spec["half_extents"], 3))
    if kind == "ball":
        return Shape(kind, radius=float(spec["radius"]))
    if kind == "capsule":
        return Shape(kind, radius=float(spec["radius"]), half_height=float(spec["half_height"]))
    if kind == "prism":
        return Shape(kind, radius=float(spec["radius"]), half_height=float(spec["half_height"]),
                     sides=int(spec["sides"]))
    if kind == "mesh":
        vertices, triangles = read_obj(mesh_dir / spec["file"])
        return Shape(kind, vertices=vertices, triangles=triangles)
    raise ValueError(f"Unknown shape kind {kind!r}; expected one of {KINDS}")


def parse_scene(data: dict, name: str, mesh_dir: Path) -> Scene:
    bodies = []
    for item in data["bodies"]:
        quat = _vec(item.get("quat", [0.0, 0.0, 0.0, 1.0]), 4)
        bodies.append(Body(id=str(item["id"]), shape=parse_shape(item["shape"], mesh_dir),
                           density=float(item.get("density", 1000.0)), pos=_vec(item["pos"], 3),
                           quat=quat / np.linalg.norm(quat), lin_vel=_vec(item.get("lin_vel", [0, 0, 0]), 3),
                           ang_vel=_vec(item.get("ang_vel", [0, 0, 0]), 3), static=bool(item.get("static", False))))
    return Scene(name=name, gravity=_vec(data.get("gravity", [0.0, 0.0, -9.81]), 3), dt=float(data["dt"]),
                 duration=float(data["duration"]), mu=float(data.get("mu", 0.5)), ground=bool(data.get("ground", True)),
                 bodies=bodies)


def load_scene(path: Path, mesh_dir: Path | None = None) -> Scene:
    """Load a scene file. Mesh files are looked up in ``mesh_dir``, else in a "meshes" directory next
    to the scene file, else in the meshes shipped with the scaffold."""
    path = Path(path)
    if mesh_dir is None:
        local = path.parent / "meshes"
        mesh_dir = local if local.is_dir() else Path(__file__).with_name("meshes")
    return parse_scene(json.loads(path.read_text()), path.stem, Path(mesh_dir))
