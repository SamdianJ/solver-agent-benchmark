"""S05 scenes: rigid sliders on SDF-collided plates, SolverXPBD on the GPU.

All quantities are SI. Gravity is 9.81 m/s^2 along -z and contact is frictionless. Plate and
slider are triangle meshes that collide through their signed-distance fields (Mesh.build_sdf),
which is how Newton collides two meshes.

The plate is a kinematic body whose top face is the plane z = 0 of its own frame: a box in the
public scenes, an extruded polygon with a fan-triangulated top in the holdout. The slider
rides an ideal linear guide: its rotational inertia is huge, so it translates but never turns.
It starts with its bottom a fraction of a millimetre above the plate, drops onto it and stays
there. The exact motion is therefore known in every scene: after landing the slider keeps its
bottom on the plate, and along the plate it moves with the tangential part of gravity.

- rest:    level plate at rest; the slider should stay where it lands.
- slide:   level plate; the slider glides at constant velocity.
- incline: tilted plate; the slider accelerates downhill at g sin(tilt).
- lift:    level plate; the slider rests on it.

In every scene the plate may also vibrate along its own normal, A sin(2 pi f t), like a shaker
table. Its acceleration stays well below the normal part of gravity, so the slider rides on
it, and the vibration does not change the motion along the plate.

Newton and Warp are imported where they are used, so the verifier can reuse the geometry
below without loading the code under test.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

GRAVITY = 9.81
DENSITY = 1000.0  # slider material
LOCKED_INERTIA = 1.0e6  # kg m^2 about every axis: the linear guide keeps the slider from turning
ITERATIONS = 8
GAP = 0.005  # contact detection gap of every shape
SDF_MARGIN = 0.02  # padding of every SDF box
TEXTURE_FORMAT = "float32"  # SDF texels stored exactly, so the exact rest height is the SDF zero
PLATE_HALF = (0.4, 0.4, 0.02)
SPHERE_SEGMENTS = 64
CYLINDER_SEGMENTS = 48
DEVICE = "cuda:0"
SAVE = np.savez_compressed  # bound before any Newton code is loaded
PLATE_THICKNESS = 2.0 * PLATE_HALF[2]


def public_case():
    common = {"duration": 1.5, "center": [0.0, 0.0, 0.0], "plate": {"type": "box"}, "plate_res": 64, "slider_res": 64,
              "tilt_deg": 0.0, "yaw_deg": 0.0, "start": [0.0123, -0.0377], "velocity": [0.0, 0.0],
              "drop": 0.0003, "amplitude": 0.0, "frequency": 0.0}
    cube = {"type": "cube", "half": 0.05}
    sphere = {"type": "sphere", "radius": 0.05}
    scenes = [
        {**common, "id": "rest-cube-240hz", "kind": "rest", "slider": cube, "dt": 1 / 240},
        {**common, "id": "rest-sphere-120hz", "kind": "rest", "slider": sphere, "dt": 1 / 120},
        {**common, "id": "slide-cube-240hz", "kind": "slide", "slider": cube, "dt": 1 / 240,
         "start": [-0.03, -0.25], "velocity": [0.05, 0.3], "amplitude": 0.001, "frequency": 3.0},
        {**common, "id": "slide-sphere-240hz", "kind": "slide", "slider": sphere, "dt": 1 / 240,
         "start": [0.2, 0.1], "velocity": [-0.25, -0.1]},
        {**common, "id": "incline-cube-240hz", "kind": "incline", "slider": cube, "dt": 1 / 240,
         "tilt_deg": 8.0, "yaw_deg": 30.0, "start": uphill(8.0, 30.0, 0.25), "duration": 0.8,
         "amplitude": 0.001, "frequency": 2.5},
        {**common, "id": "lift-cube-240hz", "kind": "lift", "slider": cube, "dt": 1 / 240,
         "amplitude": 0.002, "frequency": 2.0},
    ]
    return {"name": "public", "scenes": scenes}


def uphill(tilt_deg, yaw_deg, distance):
    """Plate-frame start point `distance` uphill of the plate centre."""
    g = tangential_gravity({"tilt_deg": tilt_deg, "yaw_deg": yaw_deg})[:2]
    return [float(c) for c in -distance * g / np.linalg.norm(g)]


# ---------------------------------------------------------------- geometry (NumPy, float64)

def quat_axis_angle(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    s = math.sin(0.5 * angle)
    return np.array([axis[0] * s, axis[1] * s, axis[2] * s, math.cos(0.5 * angle)])


def quat_rotate(q, v):
    q = np.asarray(q, dtype=float)
    v = np.asarray(v, dtype=float)
    u, w = q[..., :3], q[..., 3:4]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def quat_rotate_inv(q, v):
    q = np.asarray(q, dtype=float)
    return quat_rotate(np.concatenate([-q[..., :3], q[..., 3:4]], axis=-1), v)


def quat_multiply(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])


def plate_rotation(scene):
    """Yaw about the world z axis, then tilt about the yawed x axis."""
    yaw = math.radians(scene["yaw_deg"])
    turn = quat_axis_angle([0.0, 0.0, 1.0], yaw)
    return quat_multiply(quat_axis_angle([math.cos(yaw), math.sin(yaw), 0.0], math.radians(scene["tilt_deg"])), turn)


def plate_normal(scene):
    return quat_rotate(plate_rotation(scene), [0.0, 0.0, 1.0])


def plate_origin(scene, t):
    """Commanded origin of the plate frame (a point of the top face) at time t."""
    origin = np.asarray(scene["center"], dtype=float)
    return origin + scene["amplitude"] * math.sin(2.0 * math.pi * scene["frequency"] * t) * plate_normal(scene)


def plate_mesh(plate):
    """Plate mesh in the plate frame, top face on z = 0."""
    import newton  # noqa: PLC0415

    if plate["type"] == "box":
        box = newton.Mesh.create_box(*PLATE_HALF)
        vertices = np.asarray(box.vertices, dtype=np.float64) - np.array([0.0, 0.0, PLATE_HALF[2]])
        return newton.Mesh(vertices.astype(np.float32), np.asarray(box.indices, dtype=np.int32))
    if plate["type"] != "polygon":
        raise ValueError(f"Unsupported plate type {plate['type']!r}")
    ring = np.array([[r * math.cos(a), r * math.sin(a)] for r, a in zip(plate["radii"], plate["angles"])])
    n = len(ring)
    top = np.column_stack([ring, np.zeros(n)])
    bottom = np.column_stack([ring, np.full(n, -PLATE_THICKNESS)])
    vertices = np.vstack([top, bottom, [[0.0, 0.0, 0.0], [0.0, 0.0, -PLATE_THICKNESS]]])
    tc, bc = 2 * n, 2 * n + 1
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces += [[tc, i, j], [bc, n + j, n + i], [i, n + i, n + j], [i, n + j, j]]
    return newton.Mesh(vertices.astype(np.float32), np.asarray(faces, dtype=np.int32).ravel())


def slider_vertices(slider):
    """Triangle mesh of the slider in its own frame: (vertices, indices)."""
    import newton  # noqa: PLC0415

    if slider["type"] == "cube":
        mesh = newton.Mesh.create_box(slider["half"], slider["half"], slider["half"])
    elif slider["type"] == "sphere":
        mesh = newton.Mesh.create_sphere(slider["radius"], num_latitudes=SPHERE_SEGMENTS,
                                         num_longitudes=SPHERE_SEGMENTS)
    elif slider["type"] == "cylinder":
        mesh = newton.Mesh.create_cylinder(slider["radius"], slider["half_height"], up_axis=newton.Axis.Z,
                                           segments=CYLINDER_SEGMENTS)
    else:
        raise ValueError(f"Unsupported slider type {slider['type']!r}")
    return mesh


def support_height(slider):
    """Distance from the slider origin to its lowest point along its own -z axis."""
    if slider["type"] == "cube":
        return slider["half"]
    if slider["type"] == "sphere":
        # The UV sphere has its poles on the z axis, so its lowest point is a vertex at -radius.
        return slider["radius"]
    if slider["type"] == "cylinder":
        return slider["half_height"]
    raise ValueError(f"Unsupported slider type {slider['type']!r}")


def tangential_gravity(scene):
    """Gravity resolved in the plate frame: its (x, y) part drives the slider along the plate."""
    return quat_rotate_inv(plate_rotation(scene), [0.0, 0.0, -GRAVITY])


def layout(scene):
    """Initial world pose and velocity of the slider: (position, quaternion, linear velocity)."""
    rot = plate_rotation(scene)
    local = np.array([scene["start"][0], scene["start"][1], support_height(scene["slider"]) + scene["drop"]])
    position = plate_origin(scene, 0.0) + quat_rotate(rot, local)
    velocity = quat_rotate(rot, [scene["velocity"][0], scene["velocity"][1], 0.0])
    velocity = velocity + scene["amplitude"] * 2.0 * math.pi * scene["frequency"] * plate_normal(scene)
    return position, rot, velocity


# ---------------------------------------------------------------- simulation (Newton, GPU)

def build(scene):
    import newton  # noqa: PLC0415
    import warp as wp  # noqa: PLC0415

    rot = plate_rotation(scene)
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -GRAVITY))
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.0, density=DENSITY, gap=GAP)
    origin = plate_origin(scene, 0.0)
    plate_body = builder.add_body(xform=wp.transform(wp.vec3(*origin), wp.quat(*rot)), is_kinematic=True,
                                  label="plate")
    plate = plate_mesh(scene["plate"])
    plate.build_sdf(max_resolution=scene["plate_res"], margin=SDF_MARGIN, texture_format=TEXTURE_FORMAT)
    builder.add_shape_mesh(plate_body, mesh=plate, cfg=cfg)
    position, srot, _ = layout(scene)
    slider_body = builder.add_body(xform=wp.transform(wp.vec3(*position), wp.quat(*srot)), label="slider")
    slider = slider_vertices(scene["slider"])
    slider.build_sdf(max_resolution=scene["slider_res"], margin=SDF_MARGIN, texture_format=TEXTURE_FORMAT)
    builder.add_shape_mesh(slider_body, mesh=slider, cfg=cfg)
    builder.body_inertia[slider_body] = wp.mat33(*(np.eye(3) * LOCKED_INERTIA).ravel())
    model = builder.finalize(device=DEVICE)
    return model


def run(scene):
    import newton  # noqa: PLC0415
    import warp as wp  # noqa: PLC0415

    if not wp.is_cuda_available():
        raise RuntimeError("S05 needs an NVIDIA GPU: Newton builds mesh SDFs only on CUDA devices")
    dt = scene["dt"]
    steps = round(scene["duration"] / dt)
    with wp.ScopedDevice(DEVICE):
        model = build(scene)
        state, scratch = model.state(), model.state()
        _, _, velocity = layout(scene)
        qd = state.body_qd.numpy()
        qd[1, :3] = velocity
        qd[1, 3:] = 0.0
        state.body_qd.assign(qd)
        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
        solver = newton.solvers.SolverXPBD(model, iterations=ITERATIONS)
        rot = plate_rotation(scene)
        trace = {"body_q": [], "body_qd": [], "contact_count": []}

        def record(s):
            trace["body_q"].append(s.body_q.numpy().astype(np.float64))
            trace["body_qd"].append(s.body_qd.numpy().astype(np.float64))

        record(state)
        for step in range(steps):
            # Kinematic plate: commanded pose at the step start, and the velocity that carries it
            # exactly to the commanded pose at the step end.
            q = state.body_q.numpy()
            qd = state.body_qd.numpy()
            start, end = plate_origin(scene, step * dt), plate_origin(scene, (step + 1) * dt)
            q[0, :3], q[0, 3:] = start, rot
            qd[0, :3], qd[0, 3:] = (end - start) / dt, 0.0
            state.body_q.assign(q)
            state.body_qd.assign(qd)
            before_q, before_qd = state.body_q.numpy().copy(), state.body_qd.numpy().copy()
            state.clear_forces()
            pipeline.collide(state, contacts)
            wp.synchronize()  # every stream, so no work launched by collide is still running
            if not (np.array_equal(before_q, state.body_q.numpy()) and np.array_equal(before_qd, state.body_qd.numpy())):
                raise RuntimeError(f"{scene['id']}: collision detection changed the body state")
            trace["contact_count"].append(int(contacts.rigid_contact_count.numpy()[0]))
            solver.step(state, scratch, None, contacts, dt)
            state, scratch = scratch, state
            record(state)
            if not np.isfinite(trace["body_q"][-1]).all():
                raise FloatingPointError(f"Non-finite body state in {scene['id']}")
    out = {k: np.asarray(v) for k, v in trace.items()}
    out["t"] = dt * np.arange(steps + 1)
    return out


def normal_offset(scene, body_q):
    """Signed distance [m] between the slider's lowest point and the plate's top face."""
    n = plate_normal(scene)
    return (body_q[:, 1, :3] - body_q[:, 0, :3]) @ n - support_height(scene["slider"])


def summary(scene, trace):
    offset = normal_offset(scene, trace["body_q"])
    rate = np.diff(offset) / scene["dt"]
    half = len(offset) // 2
    return {"id": scene["id"], "offset_mean_um": 1e6 * float(offset[half:].mean()),
            "offset_p2p_um": 1e6 * float(np.ptp(offset[half:])),
            "normal_speed_rms_mm_s": 1e3 * float(np.sqrt(np.mean(rate[half:] ** 2)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("/tmp/s05-public"))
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
        print(f"S05-DIGEST {nonce} {scene['id']} {hashlib.sha256(path.read_bytes()).hexdigest()}", flush=True)
        info = summary(scene, trace)
        print(f"{info['id']:<22} slider bottom above plate: mean {info['offset_mean_um']:+8.2f} um, "
              f"peak-to-peak {info['offset_p2p_um']:8.2f} um, normal speed rms {info['normal_speed_rms_mm_s']:8.4f} mm/s "
              f"(exact: 0, 0, 0)", flush=True)


if __name__ == "__main__":
    main()
