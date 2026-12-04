"""S05 trajectory checks and deterministic scoring in float64.

The geometry and the driver protocol come from the verifier's own copy of scenes.py, whose
Newton and Warp imports are local to its simulation functions, so no code under test is loaded.
"""
from statistics import fmean

import numpy as np

from scenes import layout, normal_offset, plate_origin, plate_rotation, quat_rotate_inv, tangential_gravity, turn

# A guided scene scores chatter_p2p * chatter_speed, times the two guards. A guard only bites
# beyond its dead band. The SDF texels are float32, so a continuous sampler rests within 0.1 um
# of the SDF zero; a sampler that steps comes to rest anywhere inside a step. The stock and the
# reference both follow the exact tangential motion to within 10 um.
#
# A free scene scores rocking_speed * rocking_turn, times the tangential guard. Its rest height
# is not scored: XPBD divides each body's contact correction by its contact count, so a free body
# on several contacts settles a few tens of um into the plate, by an amount that follows the load.
SCALES = {"p2p_um": 3.0, "speed_mm_s": 0.3, "offset_um": 2.0, "tangent_um": 50.0,
          "omega_rad_s": 0.003, "turn_mrad": 0.03}
DEAD_BANDS = {"offset_um": 1.0, "tangent_um": 20.0}
SETTLE_S = 0.25  # the window starts after this time
LOST_MM = 1.0  # |offset| above this anywhere is a lost or crushed contact
VELOCITY_TOLERANCE = 2e-4  # m/s, between recorded slider velocities and position differences
POSE_TOLERANCE = 1e-5  # m and quaternion components
TURN_TOLERANCE = 1e-5  # quaternion components: a guided slider must not turn
TIPPED_RAD = 0.2  # a free slider turned this far has tipped over


def quality(error, scale):
    return 1 / (1 + (abs(error) / scale) ** 2)


def guard(error, key):
    return quality(max(0.0, abs(error) - DEAD_BANDS[key]), SCALES[key])


def load(trace, scene):
    steps = round(scene["duration"] / scene["dt"])
    expected = {"t": (steps + 1,), "body_q": (steps + 1, 2, 7), "body_qd": (steps + 1, 2, 6),
                "contact_count": (steps,)}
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
    return data


def check_integrity(data, scene):
    """The replay must start from the scene, follow the driver protocol and be a position-based step."""
    q, qd, dt = data["body_q"], data["body_qd"], scene["dt"]
    rot = plate_rotation(scene)
    position, srot, velocity = layout(scene)
    if (np.abs(q[0, 1, :3] - position).max() > POSE_TOLERANCE or np.abs(q[0, 1, 3:] - srot).max() > POSE_TOLERANCE
            or np.abs(qd[0, 1, :3] - velocity).max() > POSE_TOLERANCE or np.abs(qd[0, 1, 3:]).max() > POSE_TOLERANCE):
        raise ValueError(f"{scene['id']}: initial slider state differs from the scene")
    # The solver keeps a kinematic body where the driver put it at the step start.
    commanded = np.array([plate_origin(scene, max(n - 1, 0) * dt) for n in range(len(q))])
    if np.abs(q[:, 0, :3] - commanded).max() > POSE_TOLERANCE or np.abs(q[:, 0, 3:] - rot).max() > POSE_TOLERANCE:
        raise ValueError(f"{scene['id']}: plate does not follow its commanded motion")
    if scene["free"]:
        if np.linalg.norm(turn(scene, q), axis=1).max() > TIPPED_RAD:
            raise ValueError(f"{scene['id']}: free slider tipped over")
    elif np.abs(q[:, 1, 3:] - srot).max() > TURN_TOLERANCE or np.abs(qd[:, 1, 3:]).max() > TURN_TOLERANCE:
        raise ValueError(f"{scene['id']}: slider turned on its linear guide")
    if np.abs(qd[1:, 1, :3] - (q[1:, 1, :3] - q[:-1, 1, :3]) / dt).max() > VELOCITY_TOLERANCE:
        raise ValueError(f"{scene['id']}: recorded velocities do not match the positions")


def tangential_error(data, scene):
    """Largest distance [m] along the plate from the exact discrete frictionless motion.

    XPBD integrates the free motion with symplectic Euler, so with a frictionless contact the
    slider's position along the plate after n steps is s0 + v0 n dt + g_t dt^2 n (n + 1) / 2.
    """
    q, dt = data["body_q"], scene["dt"]
    rot = plate_rotation(scene)
    rel = quat_rotate_inv(rot, q[:, 1, :3] - q[:, 0, :3])[:, :2]
    _, _, velocity = layout(scene)
    v0 = quat_rotate_inv(rot, velocity)[:2]
    g = tangential_gravity(scene)[:2]
    n = np.arange(len(q))[:, None]
    exact = np.asarray(scene["start"], dtype=float) + v0 * n * dt + g * dt * dt * n * (n + 1) / 2
    return float(np.linalg.norm(rel - exact, axis=1).max())


def measure(trace, scene):
    data = load(trace, scene)
    check_integrity(data, scene)
    offset = normal_offset(scene, data["body_q"])
    if np.abs(offset).max() > LOST_MM * 1e-3:
        raise ValueError(f"{scene['id']}: slider left the plate or sank into it by more than {LOST_MM} mm")
    rate = np.diff(offset) / scene["dt"]
    first = int(round(SETTLE_S / scene["dt"]))
    window, rate_window = offset[first:], rate[first:]
    row = {"id": scene["id"], "kind": scene["kind"], "group": "free" if scene["free"] else "guided",
           "slider": scene["slider"]["type"], "dt_s": scene["dt"],
           "offset_mean_um": 1e6 * float(window.mean()), "offset_p2p_um": 1e6 * float(np.ptp(window)),
           "offset_min_um": 1e6 * float(offset.min()), "offset_max_um": 1e6 * float(offset.max()),
           "normal_speed_rms_mm_s": 1e3 * float(np.sqrt(np.mean(rate_window ** 2))),
           "tangent_error_um": 1e6 * tangential_error(data, scene),
           "contacts_min": int(data["contact_count"].min()), "contacts_max": int(data["contact_count"].max())}
    row["tangent_guard"] = guard(row["tangent_error_um"], "tangent_um")
    if scene["free"]:
        omega = np.linalg.norm(data["body_qd"][first + 1:, 1, 3:], axis=1)
        row["angular_speed_rms_rad_s"] = float(np.sqrt(np.mean(omega ** 2)))
        row["turn_max_mrad"] = 1e3 * float(np.linalg.norm(turn(scene, data["body_q"])[first:], axis=1).max())
        row["rocking"] = quality(row["angular_speed_rms_rad_s"], SCALES["omega_rad_s"]) * quality(
            row["turn_max_mrad"], SCALES["turn_mrad"])
        row["score"] = row["rocking"] * row["tangent_guard"]
    else:
        row["chatter"] = quality(row["offset_p2p_um"], SCALES["p2p_um"]) * quality(row["normal_speed_rms_mm_s"],
                                                                                  SCALES["speed_mm_s"])
        row["offset_guard"] = guard(row["offset_mean_um"], "offset_um")
        row["score"] = row["chatter"] * row["offset_guard"] * row["tangent_guard"]
    return row


def aggregate(rows):
    """Each partition averages its guided and its free scenes, half and half."""
    parts = {}
    for partition in ("public", "holdout"):
        sub = {}
        for group in ("guided", "free"):
            scenes = [r for r in rows if r["partition"] == partition and r["group"] == group]
            if not {"rest", "slide", "incline", "lift"} <= {r["kind"] for r in scenes}:
                raise ValueError(f"Missing {group} scene kinds in partition {partition}")
            sub[group] = fmean(r["score"] for r in scenes)
        sub["score"] = 0.5 * (sub["guided"] + sub["free"])
        parts[partition] = sub
    return fmean(p["score"] for p in parts.values()), parts
