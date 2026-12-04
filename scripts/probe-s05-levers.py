"""Probe S05 levers: plate SDF grid skewed against the plate face, and sliders free to rotate.

Usage: PYTHONPATH=<newton parent> python scripts/probe-s05-levers.py <variant> <out.json> [scene ids...]
variant: "locked", "skew", "free" or "free-skew".
The physical plate is the same as in the scene; only the plate mesh frame (and so its SDF grid)
is turned by SKEW_DEG about a horizontal axis, and the plate body is turned back by the same
rotation. "free" gives the slider its physical inertia instead of the locked one.
"""
import json
import math
import sys
import types
from pathlib import Path

import numpy as np

TASK = Path(__file__).resolve().parents[1] / "tasks/S05"
SKEW_DEG, SKEW_AXIS_DEG = 7.0, 35.0

variant, out = sys.argv[1], Path(sys.argv[2])
only = set(sys.argv[3:])
skew = "skew" in variant
free = "free" in variant

text = (TASK / "environment/scenes.py").read_text()


def sub(old, new):
    global text
    assert text.count(old) == 1, old
    text = text.replace(old, new)


sub("plate_body = builder.add_body(xform=wp.transform(wp.vec3(*origin), wp.quat(*rot)), is_kinematic=True,",
    "plate_body = builder.add_body(xform=wp.transform(wp.vec3(*origin), wp.quat(*body_rotation(rot))), is_kinematic=True,")
sub("q[0, :3], q[0, 3:] = start, rot", "q[0, :3], q[0, 3:] = start, body_rotation(rot)")
sub("        return newton.Mesh(vertices.astype(np.float32), np.asarray(box.indices, dtype=np.int32))",
    "        return newton.Mesh(skewed(vertices).astype(np.float32), np.asarray(box.indices, dtype=np.int32))")
sub("    return newton.Mesh(vertices.astype(np.float32), np.asarray(faces, dtype=np.int32).ravel())",
    "    return newton.Mesh(skewed(vertices).astype(np.float32), np.asarray(faces, dtype=np.int32).ravel())")
sub("    builder.body_inertia[slider_body] = wp.mat33(*(np.eye(3) * LOCKED_INERTIA).ravel())",
    "    if not FREE:\n        builder.body_inertia[slider_body] = wp.mat33(*(np.eye(3) * LOCKED_INERTIA).ravel())")
text += f'''

SKEW = {skew!r}
FREE = {free!r}
SKEW_Q = quat_axis_angle([math.cos(math.radians({SKEW_AXIS_DEG})), math.sin(math.radians({SKEW_AXIS_DEG})), 0.0],
                         math.radians({SKEW_DEG})) if SKEW else np.array([0.0, 0.0, 0.0, 1.0])


def skewed(vertices):
    return quat_rotate(SKEW_Q, np.asarray(vertices, dtype=np.float64))


def body_rotation(rot):
    inv = np.array([-SKEW_Q[0], -SKEW_Q[1], -SKEW_Q[2], SKEW_Q[3]])
    q = quat_multiply(np.asarray(rot, dtype=float), inv)
    return q / np.linalg.norm(q)
'''
scenes = types.ModuleType("scenes")
scenes.__file__ = str(TASK / "environment/scenes.py")
exec(compile(text, "scenes_probe.py", "exec"), scenes.__dict__)
sys.modules["scenes"] = scenes
sys.path.insert(0, str(TASK / "tests"))
from score import SETTLE_S, tangential_error  # noqa: E402


def quat_angle(q, q0):
    dot = np.abs(np.sum(q * q0, axis=-1)).clip(0.0, 1.0)
    return 2.0 * np.arccos(dot)


rows = []
for scene in scenes.public_case()["scenes"]:
    if only and scene["id"] not in only:
        continue
    trace = scenes.run(scene)
    q, qd = trace["body_q"], trace["body_qd"]
    offset = scenes.normal_offset(scene, q)
    first = int(round(SETTLE_S / scene["dt"]))
    rate = np.diff(offset) / scene["dt"]
    _, srot, _ = scenes.layout(scene)
    tilt = quat_angle(q[:, 1, 3:], srot)
    row = {"id": scene["id"], "variant": variant,
           "offset_mean_um": 1e6 * float(offset[first:].mean()), "offset_p2p_um": 1e6 * float(np.ptp(offset[first:])),
           "normal_speed_rms_mm_s": 1e3 * float(np.sqrt(np.mean(rate[first:] ** 2))),
           "tangent_error_um": 1e6 * tangential_error({"body_q": q}, scene),
           "tilt_max_mrad": 1e3 * float(tilt.max()), "tilt_late_p2p_mrad": 1e3 * float(np.ptp(tilt[first:])),
           "omega_rms_rad_s": float(np.sqrt(np.mean(np.sum(qd[first:, 1, 3:] ** 2, axis=-1)))),
           "contacts": [int(min(trace["contact_count"])), int(max(trace["contact_count"]))]}
    rows.append(row)
    print(json.dumps(row), flush=True)
out.write_text(json.dumps(rows, indent=1))
