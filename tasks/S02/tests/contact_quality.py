"""Independent S02 diagnostics from synchronized measured poses and particle trajectories."""
import xml.etree.ElementTree as ET

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation


def vector(element, attribute):
    return np.fromstring(element.get(attribute, "0 0 0"), sep=" ")


def finger_frames(robot, q):
    """Batched URDF FK using the public FR3 joint coordinate ordering."""
    names = [f"fr3_joint{i}" for i in range(1, 8)] + ["fr3_finger_joint1", "fr3_finger_joint2"]
    frames = {"base": np.eye(4)}
    for joint in robot.findall("joint"):
        origin = joint.find("origin")
        fixed = np.eye(4)
        fixed[:3, :3] = Rotation.from_euler("xyz", vector(origin, "rpy")).as_matrix()
        fixed[:3, 3] = vector(origin, "xyz")
        world = frames[joint.find("parent").get("link")] @ fixed
        kind = joint.get("type")
        if kind != "fixed":
            motion = np.tile(np.eye(4), (len(q), 1, 1))
            coordinate = q[:, names.index(joint.get("name")), None] * vector(joint.find("axis"), "xyz")
            if kind == "revolute":
                motion[:, :3, :3] = Rotation.from_rotvec(coordinate).as_matrix()
            elif kind == "prismatic":
                motion[:, :3, 3] = coordinate
            else:
                raise ValueError(f"Unsupported FR3 joint type {kind}")
            world = world @ motion
        frames[joint.find("child").get("link")] = world
    return frames


def box_depth(points, centers, rotation, half, radius):
    """Per-frame maximum signed sphere/box overlap in metres (negative for clearance)."""
    local = (points - centers[:, None, :]) @ rotation
    face_distances = np.abs(local) - half
    sdf = (np.linalg.norm(np.maximum(face_distances, 0.), axis=-1)
           + np.minimum(face_distances.max(axis=-1), 0.))
    return radius - sdf.min(axis=1)


def penetration(t, q, points, pads, radius, urdf):
    robot = ET.parse(urdf)
    frames = finger_frames(robot, q)
    pad_depth = np.zeros((len(t), 2))
    body_depth = np.zeros_like(pad_depth)
    fk_error = 0.
    for side, finger in enumerate(("fr3_leftfinger", "fr3_rightfinger")):
        finger_pose = frames[finger]
        rotation = finger_pose[:, :3, :3]
        boxes = robot.find(f"link[@name='{finger}']").findall("collision")
        # arm.py uses the last collision box (rubber pad) on each finger.
        pad_offset = vector(boxes[-1].find("origin"), "xyz")
        fk_center = finger_pose[:, :3, 3] + rotation @ pad_offset
        fk_error = max(fk_error, np.linalg.norm(fk_center - pads[:, side], axis=1).max())
        for i, box in enumerate(boxes):
            origin = box.find("origin")
            center = pads[:, side] + rotation @ (vector(origin, "xyz") - pad_offset)
            axes = rotation @ Rotation.from_euler("xyz", vector(origin, "rpy")).as_matrix()
            half = .5 * vector(box.find("geometry/box"), "size")
            depth = box_depth(points, center, axes, half, radius)
            if i == len(boxes) - 1:
                pad_depth[:, side] = depth
            else:
                body_depth[:, side] = np.maximum(body_depth[:, side], depth)
    if fk_error > 2e-5:
        raise ValueError("Finger FK and logged pad centres disagree by more than 0.02 mm")
    signed_overlap = pad_depth.max(axis=1)
    # A split-step contact may finish with a small positive clearance after projection.
    touch = np.flatnonzero((t >= .90) & (t <= 1.35) & (signed_overlap >= -0.00005))
    worst = np.maximum(signed_overlap, 0.)
    carry = (t >= 2.40) & (t <= 3.45)
    index = int(np.argmax(worst))
    return {
        "sphere_radius_mm": float(radius * 1000),
        "first_closing_contact_s": float(t[touch[0]]) if touch.size else None,
        "pad_max_mm": float(worst[index] * 1000),
        "pad_max_time_s": float(t[index]) if worst[index] > 0 else None,
        "pad_max_by_side_mm": (np.maximum(pad_depth.max(axis=0), 0.) * 1000).tolist(),
        "carry_p95_frame_max_mm": float(np.percentile(worst[carry], 95) * 1000),
        "pad_center_inside_max_mm": float(max(0., worst[index] - radius) * 1000),
        "other_finger_boxes_max_mm": float(body_depth.max() * 1000),
        "fk_center_error_mm": float(fk_error * 1000),
    }


def jitter(t, q, pads, first_contact):
    """Travel of each jaw relative to its carriage; world pad motion also catches common motion."""
    closed = q[:, 7:].astype(float)
    gap = closed.sum(axis=1)
    fs = 1. / (t[1] - t[0])
    sos = butter(4, 20., fs=fs, btype="highpass", output="sos")
    # Filter complete traces before windowing to avoid two artificial window edges.
    hp_jaw = sosfiltfilt(sos, closed, axis=0)
    hp_world = sosfiltfilt(sos, pads, axis=0)
    result = {
        "closing_rebound_mm": None, "closing_rebound_from_s": None, "closing_rebound_to_s": None,
    }
    if first_contact is not None:
        closing = (t >= first_contact) & (t <= 1.35)  # target is still closing
        closing_gap = gap[closing]
        opening_excursion = closing_gap - np.minimum.accumulate(closing_gap)
        peak = int(np.argmax(opening_excursion))
        result["closing_rebound_mm"] = float(1000 * opening_excursion[peak])
        if opening_excursion[peak] > 0:
            trough = int(np.argmin(closing_gap[:peak+1]))
            result["closing_rebound_from_s"] = float(t[closing][trough])
            result["closing_rebound_to_s"] = float(t[closing][peak])
    windows = (("engage", .90, 1.55), ("lift", 1.55, 2.40), ("airborne_hold", 2.40, 2.60),
               ("carry", 2.40, 3.45), ("lower_and_open", 3.50, 4.45))
    for name, start, end in windows:
        window = (t >= start) & (t <= end)
        signal = hp_jaw[window]
        result[name] = {
            "window_s": [start, end],
            "gap_peak_to_peak_mm": float(np.ptp(gap[window]) * 1000),
            "jaw_peak_to_peak_mm": (np.ptp(closed[window], axis=0) * 1000).tolist(),
            "gap_highpass_peak_mm": float(np.max(np.abs(signal.sum(axis=1))) * 1000),
            "gap_highpass_rms_mm": float(np.sqrt(np.mean(signal.sum(axis=1)**2)) * 1000),
            "jaw_highpass_rms_mm": (np.sqrt(np.mean(signal**2, axis=0)) * 1000).tolist(),
            "world_pad_highpass_rms_mm": (np.sqrt(np.mean(np.sum(hp_world[window]**2, axis=2), axis=0)) * 1000).tolist(),
        }
    return result


def diagnose(t, q, points, pads, radius, urdf):
    if pads.shape != (len(t), 2, 3) or not np.isfinite(pads).all() or not np.isfinite(radius) or radius <= 0:
        raise ValueError("Invalid pad poses or particle radius")
    depths = penetration(t, q, points, pads, radius, urdf)
    return {"jitter": jitter(t, q, pads, depths["first_closing_contact_s"]), "penetration": depths}
