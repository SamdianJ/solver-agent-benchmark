"""S04 trajectory checks and deterministic scoring in float64.

The geometry and the driver protocol come from the verifier's own copy of scenes.py, whose
Newton and Warp imports are local to its simulation functions, so no solver code is loaded.
"""
from statistics import fmean

import numpy as np

from scenes import KE, MASS, RADIUS, drum_pose, external_force, layout, predicted_turn, quat_rotate, quat_rotate_inv
from scenes import quat_z_to, shape_gap, shape_normal, unit

# Additive parts. Particle drift multiplies the spin part; the regression scenes and the momentum
# balance multiply the partition score.
WEIGHTS = {"spin_gap": .40, "orbit_gap": .30, "orbit_speed": .30}
SCALES = {"gap_mm": .02, "drift_rad": .02, "speed": .05, "balance": .05}
REGRESSION_GATE_MM = .1
LOST_MM = 20.
VELOCITY_TOLERANCE = 2e-4  # m/s, between recorded velocities and position differences
INITIAL_TOLERANCE = 1e-5  # m and m/s


def quality(error, scale):
    return 1 / (1 + (abs(error) / scale) ** 2)


def load(trace, scene):
    steps = round(scene["duration"] / scene["dt"])
    n = scene["n"] * len(scene["shapes"])
    expected = {"t": (steps + 1,), "particle_q": (steps + 1, n, 3), "particle_qd": (steps + 1, n, 3)}
    if scene["kind"] != "orbit":
        expected.update({"body_q": (steps + 1, 7), "body_qd": (steps + 1, 6)})
    data = {}
    for key, shape in expected.items():
        if key not in trace.files:
            raise ValueError(f"{scene['id']}: missing {key}")
        value = np.asarray(trace[key], dtype=np.float64)
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"{scene['id']}: invalid {key}")
        data[key] = value
    if np.abs(data["t"] - scene["dt"] * np.arange(steps + 1)).max() > 1e-9:
        raise ValueError(f"{scene['id']}: wrong time grid")
    if "body_q" in data:
        data["body_q"][:, 3:] /= np.linalg.norm(data["body_q"][:, 3:], axis=1, keepdims=True)
    return data


def check_integrity(data, scene):
    """The replay must start from the scene and be a trajectory of a backward-Euler integrator."""
    _, q0, qd0 = layout(scene)
    if (np.abs(data["particle_q"][0] - q0).max() > INITIAL_TOLERANCE
            or np.abs(data["particle_qd"][0] - qd0).max() > INITIAL_TOLERANCE):
        raise ValueError(f"{scene['id']}: initial particle state differs from the scene")
    if "body_q" in data:
        start = np.array([*scene["center"], 0.0, 0.0, 0.0, 1.0])
        if np.abs(data["body_q"][0] - start).max() > INITIAL_TOLERANCE:
            raise ValueError(f"{scene['id']}: initial drum pose differs from the scene")
    q, qd, dt = data["particle_q"], data["particle_qd"], scene["dt"]
    if np.abs(qd[1:] - (q[1:] - q[:-1]) / dt).max() > VELOCITY_TOLERANCE:
        raise ValueError(f"{scene['id']}: recorded velocities do not match the positions")


def check_motion(data, scene):
    """The motor must actually turn and translate the drum as commanded."""
    if scene["kind"] == "orbit":
        return
    dt = scene["dt"]
    q = data["body_q"][:, 3:7]
    turn = 2.0 * np.arccos(np.abs(np.sum(q[1:] * q[:-1], axis=1)).clip(0.0, 1.0))  # rotation of each step
    omega = scene.get("omega", 0.0) if scene["kind"] == "spin" else 0.0
    if omega > 0.0:
        ideal = 2.0 * np.arctan(0.5 * omega * dt)  # stock predictor; an exact exponential map turns omega*dt
        if turn.min() < 0.9 * ideal or turn.max() > 1.1 * omega * dt:
            raise ValueError(f"{scene['id']}: drum does not follow the motor speed")
    elif turn.max() > 1e-4:
        raise ValueError(f"{scene['id']}: non-spinning drum rotates")
    velocity = np.asarray(scene.get("velocity", [0.0, 0.0, 0.0]), dtype=float)
    commanded = np.asarray(scene["center"], dtype=float) + velocity * dt * np.arange(1, len(q))[:, None]
    if np.linalg.norm(data["body_q"][1:, :3] - commanded, axis=1).max() > 1e-3 + np.linalg.norm(velocity) * dt:
        raise ValueError(f"{scene['id']}: drum does not follow the motor velocity")


def geometry(data, scene, rings):
    """Gap and outward normal (world frame) of every particle against its own shape."""
    q_axis = quat_z_to(unit(scene["axis"]))
    p = data["particle_q"]
    if scene["kind"] == "orbit":
        rel, rot = p - np.asarray(scene["center"], dtype=float), np.array([0.0, 0.0, 0.0, 1.0])
    else:
        rot = data["body_q"][:, None, 3:7]
        rel = quat_rotate_inv(rot, p - data["body_q"][:, None, :3])
    gaps, normals = np.empty(p.shape[:-1]), np.empty(p.shape)
    for ring in rings:
        sl = ring["slice"]
        local = quat_rotate_inv(q_axis, rel[:, sl] - ring["local"])
        gaps[:, sl] = shape_gap(local, ring["shape"]) - RADIUS
        normals[:, sl] = quat_rotate(rot, quat_rotate(q_axis, shape_normal(local, ring["shape"])))
    return gaps, normals


def balance(data, scene, rings, gaps, normals):
    """Residual of m (v[n+1] - v[n]) / dt = f_driver + k * penetration * normal over the run.

    The contact force is evaluated on the exact surface at the end of each step, as backward
    Euler with a linear penalty requires. Returns the 95th percentile over particles and steps,
    relative to the pressing force.
    """
    dt = scene["dt"]
    q, qd = data["particle_q"], data["particle_qd"]
    contact = KE * np.maximum(-gaps, 0.0)[..., None] * normals
    residual = []
    origin, rot, turn, previous = None, None, None, None
    for n in range(len(q) - 1):
        if scene["kind"] != "orbit":  # replay the driver's bearing and turn prediction
            origin, rot = drum_pose(scene, n, data["body_q"][n])
            turn = predicted_turn(scene, rot, previous)
            previous = rot
        driver = external_force(scene, rings, q[n], qd[n], origin, rot, turn)
        residual.append(MASS * (qd[n + 1] - qd[n]) / dt - driver - contact[n + 1])
    return float(np.percentile(np.linalg.norm(np.asarray(residual), axis=-1), 95)) / scene["force"]


def measure(trace, scene):
    data = load(trace, scene)
    check_integrity(data, scene)
    check_motion(data, scene)
    rings, _, _ = layout(scene)
    axis = unit(scene["axis"])
    q_axis = quat_z_to(axis)
    gap, normals = geometry(data, scene, rings)
    if gap.min() < -RADIUS:
        raise ValueError(f"{scene['id']}: particle centre inside the shape")
    if gap.max() > LOST_MM * 1e-3:
        raise ValueError(f"{scene['id']}: particle lost contact")
    normal = scene["force"] / 2 if scene["kind"] == "orbit" else scene["force"]
    target = -normal / KE
    half = gap.shape[0] // 2
    window = gap[half:] if scene["kind"] in ("spin", "orbit") else gap
    row = {"id": scene["id"], "kind": scene["kind"], "dt_s": scene["dt"], "target_gap_mm": 1e3 * target,
           "mean_gap_mm": 1e3 * float(window.mean()),
           "gap_error_mm": 1e3 * float(np.abs(window - target).mean(axis=0).max()),
           "min_gap_mm": 1e3 * float(gap.min()), "max_gap_mm": 1e3 * float(gap.max()),
           "balance": balance(data, scene, rings, gap, normals)}
    p = data["particle_q"]
    if scene["kind"] == "spin":
        angles = []
        for ring in rings:  # angle about the ring centre, in world axes
            centre = data["body_q"][:, None, :3] + quat_rotate(data["body_q"][:, None, 3:7], ring["ring"])
            fixed = quat_rotate_inv(q_axis, p[:, ring["slice"]] - centre)
            angles.append(np.unwrap(np.arctan2(fixed[..., 1], fixed[..., 0]), axis=0))
        angle = np.concatenate(angles, axis=1)
        row["omega_dt"] = scene["omega"] * scene["dt"]
        row["drift_rad"] = float(np.abs(angle[-1] - angle[0]).max())
    if scene["kind"] == "orbit":
        speeds = []
        for ring in rings:
            d = p[:, ring["slice"]] - (np.asarray(scene["center"], dtype=float) + ring["ring"])
            d -= (d @ axis)[..., None] * axis
            tangent = np.cross(axis, d / np.linalg.norm(d, axis=-1, keepdims=True))
            speeds.append(np.sum(data["particle_qd"][:, ring["slice"]] * tangent, axis=-1))
        speed = np.concatenate(speeds, axis=1).mean(axis=1)
        row["speed_start"] = float(speed[0])
        row["speed_end"] = float(speed[-1])
        row["speed_error"] = float(np.abs(speed / speed[0] - 1.0).max())
    return row


def aggregate(rows):
    parts = {}
    regression_ok = True
    for partition in ("public", "holdout"):
        group = [r for r in rows if r["partition"] == partition]
        spin = [r for r in group if r["kind"] == "spin"]
        orbit = [r for r in group if r["kind"] == "orbit"]
        regress = [r for r in group if r["kind"] in ("rest", "glide")]
        if not (spin and orbit and regress):
            raise ValueError(f"Missing scenes in partition {partition}")
        regression_ok = regression_ok and all(r["gap_error_mm"] <= REGRESSION_GATE_MM for r in regress)
        sub = {
            "spin_gap": fmean(quality(r["gap_error_mm"], SCALES["gap_mm"]) * quality(r["drift_rad"], SCALES["drift_rad"])
                              for r in spin),
            "orbit_gap": fmean(quality(r["gap_error_mm"], SCALES["gap_mm"]) for r in orbit),
            "orbit_speed": fmean(quality(r["speed_error"], SCALES["speed"]) for r in orbit),
            "regression": fmean(quality(r["gap_error_mm"], SCALES["gap_mm"]) for r in regress),
            "balance": fmean(quality(r["balance"], SCALES["balance"]) for r in group),
        }
        sub["score"] = sub["regression"] * sub["balance"] * sum(WEIGHTS[k] * sub[k] for k in WEIGHTS)
        parts[partition] = sub
    score = fmean(sub["score"] for sub in parts.values())
    return (score if regression_ok else min(.25, score)), parts, regression_ok
