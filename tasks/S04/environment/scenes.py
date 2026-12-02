"""S04 scenes: particles pressed onto rotating and curved rigid shapes with SolverVBD.

All quantities are SI. Gravity is off and contact is frictionless. Every particle carries an
external force of fixed magnitude that points at the centre of the sphere it rests on, or at
the axis of the capsule or cylinder it rests on, so in every scene the exact particle motion
is known:

- spin:  a heavy drum spins about the scene axis. Shapes on the axis only slide under the
         particles, which stay where they are. Shapes beside the axis (the two spheres of a
         dumbbell) carry their particles around the axis: the driver adds the force that moves
         each particle along with its sphere centre over the step, predicted from the turn
         the drum made in the previous step, so the contact still carries the pressing force.
- orbit: particles circle a static shape at constant speed; the contact supplies the
         part of the force that the centripetal acceleration does not use.
- rest:  the drum does not move.
- glide: the drum translates at constant velocity and the particles move with it.

Newton and Warp are imported where they are used, so the verifier can reuse the geometry
and the force protocol below without loading the solver code under test.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

RADIUS = 0.01  # particle radius
MASS = 0.01  # particle mass
KE = 1.0e3  # contact stiffness, particle and shape side
GAP = 0.05  # soft contact detection gap
DENSITY = 1.0e5  # drum material: a heavy flywheel on an ideal bearing
ITERATIONS = 10
SAVE = np.savez_compressed  # bound before any solver code is loaded


def public_case():
    common = {"axis": [0.0, 1.0, 0.0], "center": [0.0, 0.0, 0.0], "duration": 2.0, "n": 16, "force": 0.1}
    sphere = [{"type": "sphere", "radius": 0.3}]
    dumbbell = [{"type": "sphere", "radius": 0.1, "lateral": 0.25}, {"type": "sphere", "radius": 0.1, "lateral": -0.25}]
    scenes = []
    for dt in (1 / 60, 1 / 120):
        tag = f"{round(1 / dt)}hz"
        scenes.append({**common, "id": f"spin-sphere-{tag}", "kind": "spin", "shapes": sphere, "omega": 15.0, "dt": dt})
        scenes.append({**common, "id": f"orbit-sphere-{tag}", "kind": "orbit", "shapes": sphere, "dt": dt})
        scenes.append({**common, "id": f"rest-sphere-{tag}", "kind": "rest", "shapes": sphere, "dt": dt})
    scenes.append({**common, "id": "arm-dumbbell-60hz", "kind": "spin", "shapes": dumbbell, "omega": 12.0, "dt": 1 / 60})
    scenes.append({**common, "id": "glide-sphere-60hz", "kind": "glide", "shapes": sphere, "dt": 1 / 60,
                   "velocity": [0.6, 0.0, 0.8]})
    return {"name": "public", "scenes": scenes}


# ----------------------------------------------------------------------------- geometry


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def frame(axis):
    """Two unit vectors that complete ``axis`` to a right-handed orthonormal frame."""
    a = unit(axis)
    helper = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = unit(np.cross(a, helper))
    return e1, np.cross(a, e1)


def quat_z_to(axis):
    """Quaternion (x, y, z, w) that rotates +Z onto ``axis``."""
    a = unit(axis)
    if a[2] < -1.0 + 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    q = np.array([-a[1], a[0], 0.0, 1.0 + a[2]])
    return q / np.linalg.norm(q)


def quat_rotate(q, v):
    """Rotate vectors v (..., 3) by unit quaternions q (..., 4) = (x, y, z, w), broadcasting."""
    q = np.asarray(q, dtype=float)
    u, w = q[..., :3], q[..., 3:4]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def quat_rotate_inv(q, v):
    q = np.asarray(q, dtype=float)
    return quat_rotate(np.concatenate([-q[..., :3], q[..., 3:4]], axis=-1), v)


def quat_multiply(a, b):
    """Hamilton product a * b of quaternions (x, y, z, w)."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])


def twist(q, axis):
    """The rotation of q about ``axis``, with the swing part removed."""
    q = np.asarray(q, dtype=float)
    t = np.array([*(axis * (q[:3] @ axis)), q[3]])
    return t / np.linalg.norm(t)


def shape_gap(points, shape):
    """Signed distance from points in the shape frame (+Z symmetry axis) to the surface."""
    r = shape["radius"]
    if shape["type"] == "sphere":
        return np.linalg.norm(points, axis=-1) - r
    radial = np.linalg.norm(points[..., :2], axis=-1)
    z = points[..., 2]
    h = shape["half_height"]
    if shape["type"] == "capsule":
        return np.hypot(radial, np.maximum(np.abs(z) - h, 0.0)) - r
    if shape["type"] == "cylinder":
        dx, dz = radial - r, np.abs(z) - h
        return np.minimum(np.maximum(dx, dz), 0.0) + np.hypot(np.maximum(dx, 0.0), np.maximum(dz, 0.0))
    raise ValueError(f"Unsupported shape type {shape['type']!r}")


def shape_normal(points, shape):
    """Outward unit normal of the closest surface feature, in the shape frame."""
    if shape["type"] == "sphere":
        n = points
    elif shape["type"] == "capsule":
        h = shape["half_height"]
        n = points - np.stack([0.0 * points[..., 0], 0.0 * points[..., 1], np.clip(points[..., 2], -h, h)], axis=-1)
    elif shape["type"] == "cylinder":
        r, h = shape["radius"], shape["half_height"]
        radial = np.linalg.norm(points[..., :2], axis=-1, keepdims=True)
        side = np.concatenate([points[..., :2] / radial, 0.0 * radial], axis=-1)
        cap = np.concatenate([0.0 * points[..., :2], np.sign(points[..., 2:3])], axis=-1)
        dx, dz = radial[..., 0] - r, np.abs(points[..., 2]) - h
        outside = np.stack([np.maximum(dx, 0.0), np.maximum(dz, 0.0)], axis=-1)
        corner = outside[..., :1] * side + outside[..., 1:] * cap
        n = np.where((np.maximum(dx, dz) <= 0.0)[..., None], np.where((dx >= dz)[..., None], side, cap), corner)
    else:
        raise ValueError(f"Unsupported shape type {shape['type']!r}")
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


# ----------------------------------------------------------------------------- protocol


def layout(scene):
    """Shapes and particle rings of a scene, in the drum frame (or the world for orbit scenes)."""
    axis = unit(scene["axis"])
    center = np.asarray(scene["center"], dtype=float)
    e1, e2 = frame(axis)
    omega = scene.get("omega", 0.0) if scene["kind"] == "spin" else 0.0
    velocity = np.asarray(scene.get("velocity", [0.0, 0.0, 0.0]), dtype=float)
    static = scene["kind"] == "orbit"
    rings, q0, qd0 = [], [], []
    for shape in scene["shapes"]:
        local = axis * shape.get("offset", 0.0) + e1 * shape.get("lateral", 0.0)
        ring = local + axis * shape.get("ring", 0.0)  # ring centre relative to the drum origin
        rho = shape["radius"] + RADIUS
        speed = math.sqrt(0.5 * scene["force"] * rho / MASS) if static else 0.0  # contact keeps half the force
        carry = velocity + omega * np.cross(axis, ring)
        for k in range(scene["n"]):
            angle = 2.0 * math.pi * (k + 0.25) / scene["n"]
            radial = math.cos(angle) * e1 + math.sin(angle) * e2
            q0.append(center + ring + rho * radial)
            qd0.append(carry + speed * np.cross(axis, radial))
        rings.append({"shape": shape, "local": local, "ring": ring, "sphere": shape["type"] == "sphere",
                      "slice": slice(len(q0) - scene["n"], len(q0))})
    return rings, np.asarray(q0), np.asarray(qd0)


def drum_pose(scene, step, pose):
    """Pose the ideal bearing imposes at the start of ``step``, given the pose the solver left."""
    axis = unit(scene["axis"])
    velocity = np.asarray(scene.get("velocity", [0.0, 0.0, 0.0]), dtype=float)
    origin = np.asarray(scene["center"], dtype=float) + velocity * (step * scene["dt"])
    return origin, twist(pose[3:7], axis)


def predicted_turn(scene, rot, previous):
    """Rotation the drum is expected to make over the coming step.

    It repeats the turn of the previous step, from the pose imposed at its start (``previous``)
    to the pose the solver returned (``rot``, already reduced to its twist). The first step
    assumes the exact turn omega * dt.
    """
    axis = unit(scene["axis"])
    if previous is None:
        half = 0.5 * scene.get("omega", 0.0) * scene["dt"]
        return np.array([*(axis * math.sin(half)), math.cos(half)])
    return quat_multiply(rot, np.array([*-previous[:3], previous[3]]))


def external_force(scene, rings, p, v, origin, rot, turn):
    """Driver force on every particle for one step, from the step-start state.

    Particles on a shape that sits on the axis are pressed at the centre or axis from their
    predicted mid-step positions, so the force does no work on a circular path. Particles on a
    shape beside the axis are pressed at its centre and get the extra force that makes their
    backward-Euler step translate them with the centre, over the turn ``turn``.
    """
    axis = unit(scene["axis"])
    dt = scene["dt"]
    velocity = np.asarray(scene.get("velocity", [0.0, 0.0, 0.0]), dtype=float)
    force = np.zeros_like(p)
    for ring in rings:
        sl = ring["slice"]
        if scene["kind"] == "orbit":
            d = p[sl] + 0.5 * dt * v[sl] - (np.asarray(scene["center"], dtype=float) + ring["ring"])
            carry = 0.0
        elif not np.any(ring["local"] - axis * (ring["local"] @ axis)):
            d = p[sl] + 0.5 * dt * v[sl] - (origin + 0.5 * dt * velocity + quat_rotate(rot, ring["ring"]))
            carry = 0.0
        else:
            arm = quat_rotate(rot, ring["ring"])
            shift = velocity * dt + quat_rotate(turn, arm) - arm  # displacement of the centre over the step
            d = p[sl] - (origin + arm)
            carry = MASS * (shift - dt * v[sl]) / (dt * dt)
        if not ring["sphere"]:  # capsules and cylinders: aim at the axis line
            d -= np.outer(d @ axis, axis)
        force[sl] = -scene["force"] * d / np.linalg.norm(d, axis=1, keepdims=True) + carry
    return force


# ----------------------------------------------------------------------------- simulation


def build(scene):
    import newton  # noqa: PLC0415
    import warp as wp  # noqa: PLC0415

    axis = unit(scene["axis"])
    center = np.asarray(scene["center"], dtype=float)
    q_axis = quat_z_to(axis)
    static = scene["kind"] == "orbit"
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, 0.0))
    cfg = newton.ModelBuilder.ShapeConfig(ke=KE, kd=0.0, mu=0.0, density=DENSITY)
    body = -1 if static else builder.add_body(xform=wp.transform(wp.vec3(*center), wp.quat_identity()), label="drum")
    rings, q0, qd0 = layout(scene)
    for ring in rings:
        shape = ring["shape"]
        xform = wp.transform(wp.vec3(*(center + ring["local"] if static else ring["local"])), wp.quat(*q_axis))
        if shape["type"] == "sphere":
            builder.add_shape_sphere(body, xform=xform, radius=shape["radius"], cfg=cfg)
        elif shape["type"] == "capsule":
            builder.add_shape_capsule(body, xform=xform, radius=shape["radius"], half_height=shape["half_height"], cfg=cfg)
        elif shape["type"] == "cylinder":
            builder.add_shape_cylinder(body, xform=xform, radius=shape["radius"], half_height=shape["half_height"], cfg=cfg)
        else:
            raise ValueError(f"Unsupported shape type {shape['type']!r}")
    for pos, vel in zip(q0, qd0):
        builder.add_particle(pos=wp.vec3(*pos), vel=wp.vec3(*vel), mass=MASS, radius=RADIUS)
    builder.color()
    model = builder.finalize(device="cpu")
    model.soft_contact_ke = KE
    model.soft_contact_kd = 0.0
    model.soft_contact_mu = 0.0
    return model, body, rings, q0, qd0


def run(scene):
    import newton  # noqa: PLC0415

    model, body, rings, q0, qd0 = build(scene)
    axis = unit(scene["axis"])
    omega = scene.get("omega", 0.0) if scene["kind"] == "spin" else 0.0
    velocity = np.asarray(scene.get("velocity", [0.0, 0.0, 0.0]), dtype=float)
    dt = scene["dt"]
    steps = round(scene["duration"] / dt)
    state, scratch = model.state(), model.state()
    state.particle_q.assign(q0.astype(np.float32))
    state.particle_qd.assign(qd0.astype(np.float32))
    pipeline = newton.CollisionPipeline(model, soft_contact_gap=GAP)
    contacts = pipeline.contacts()
    solver = newton.solvers.SolverVBD(model, iterations=ITERATIONS)
    motor = np.zeros((max(model.body_count, 1), 6), dtype=np.float32)
    if body >= 0:
        motor[body, :3] = velocity
        motor[body, 3:] = omega * axis
    poses = np.zeros((max(model.body_count, 1), 7), dtype=np.float32)
    trace = {k: [] for k in ("particle_q", "particle_qd", "body_q", "body_qd", "contact_count")}

    def record(s):
        trace["particle_q"].append(s.particle_q.numpy().astype(np.float64))
        trace["particle_qd"].append(s.particle_qd.numpy().astype(np.float64))
        if body >= 0:
            trace["body_q"].append(s.body_q.numpy()[body].astype(np.float64))
            trace["body_qd"].append(s.body_qd.numpy()[body].astype(np.float64))
        trace["contact_count"].append(int(contacts.soft_contact_count.numpy()[0]))

    record(state)
    origin, rot, turn, previous = None, None, None, None
    for step in range(steps):
        state.clear_forces()
        if body >= 0:
            # An ideal bearing and motor: at every step start the drum is back on its commanded
            # path, its axis is back on the scene axis, and it moves at the commanded velocity.
            # The turn about the axis is integrated by the solver.
            origin, rot = drum_pose(scene, step, state.body_q.numpy()[body].astype(np.float64))
            turn = predicted_turn(scene, rot, previous)
            previous = rot
            poses[body, :3] = origin
            poses[body, 3:] = rot
            state.body_q.assign(poses)
            state.body_qd.assign(motor)
        p = state.particle_q.numpy().astype(np.float64)
        v = state.particle_qd.numpy().astype(np.float64)
        state.particle_f.assign(external_force(scene, rings, p, v, origin, rot, turn).astype(np.float32))
        pipeline.collide(state, contacts)
        solver.step(state, scratch, None, contacts, dt)
        state, scratch = scratch, state
        record(state)
        if not np.isfinite(trace["particle_q"][-1]).all():
            raise FloatingPointError(f"Non-finite particle state in {scene['id']}")
    out = {k: np.asarray(v) for k, v in trace.items() if v}
    out["t"] = dt * np.arange(steps + 1)
    return out


def summary(scene, trace):
    """Mean gap between particle and shape surfaces, for quick checks."""
    rings, _, _ = layout(scene)
    q_axis = quat_z_to(unit(scene["axis"]))
    p = trace["particle_q"]
    if "body_q" in trace:
        rel = quat_rotate_inv(trace["body_q"][:, None, 3:7], p - trace["body_q"][:, None, :3])
    else:
        rel = p - np.asarray(scene["center"], dtype=float)
    gap = np.concatenate([shape_gap(quat_rotate_inv(q_axis, rel[:, r["slice"]] - r["local"]), r["shape"]) - RADIUS
                          for r in rings], axis=1)
    half = gap.shape[0] // 2
    return {"id": scene["id"], "mean_gap_mm": 1e3 * float(gap[half:].mean()),
            "min_gap_mm": 1e3 * float(gap.min()), "max_gap_mm": 1e3 * float(gap.max())}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("/tmp/s04-public"))
    parser.add_argument("--case", type=Path, help="JSON case file (defaults to the public case)")
    parser.add_argument("--only", nargs="*", help="run only the scenes with these ids")
    parser.add_argument("--nonce-fd", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    nonce = "-"
    if args.nonce_fd is not None:  # read and closed before any Newton code is loaded
        nonce = os.read(args.nonce_fd, 64).decode().strip()
        os.close(args.nonce_fd)
    case = json.loads(args.case.read_text()) if args.case else public_case()
    args.out.mkdir(parents=True, exist_ok=True)
    for scene in case["scenes"]:
        if args.only and scene["id"] not in args.only:
            continue
        trace = run(scene)
        path = args.out / f"{scene['id']}.npz"
        SAVE(path, **trace)
        print(f"S04-DIGEST {nonce} {scene['id']} {hashlib.sha256(path.read_bytes()).hexdigest()}", flush=True)
        info = summary(scene, trace)
        normal = scene["force"] / 2 if scene["kind"] == "orbit" else scene["force"]
        print(f"{info['id']:<22} mean gap {info['mean_gap_mm']:+9.4f} mm  "
              f"range [{info['min_gap_mm']:+8.3f}, {info['max_gap_mm']:+8.3f}] mm  "
              f"(target {-1e3 * normal / KE:+.4f} mm)", flush=True)


if __name__ == "__main__":
    main()
