"""S06 trajectory checks and scoring rules, computed in float64 from the recorded states alone.

Every quantity is recomputed with the verifier's own geometry (geometry.py); nothing the solver
reports about itself is trusted except the per-body contact forces that R4/R5 hold it to.
"""
import math
from statistics import fmean

import numpy as np

import geometry as G

KEYS = {"pos": (3,), "quat": (4,), "lin_vel": (3,), "ang_vel": (3,), "contact_force": (3,), "contact_torque": (3,)}
INITIAL_TOLERANCE = 1e-6  # m, m/s, rad/s and quaternion components
CONTRACT_TOLERANCE = 2e-6  # m: com_{n+1} = com_n + dt v_{n+1} (float32 positions round to ~1e-7 m)
STATIC_TOLERANCE = 1e-9  # a static body must not move at all
PENETRATION_FRAMES = 150  # frames sampled per scene for the exact penetration measure
SCALES = {"penetration_m": 1e-3, "energy_gain": 0.01, "momentum": 0.05, "third_law": 0.02,
          "rest_speed": 0.01, "stick_m": 1e-3, "angular_momentum": 0.01, "roll_m": 1e-3,
          "settle_m": 2e-3, "spin_rad": 0.02, "order": 0.3, "determinism_m": 1e-5}
ORDER_MIN = 0.8  # observed order below which the time-step refinement rule loses points (backward Euler: 1)
ORDER_NEGLIGIBLE = 1e-6  # m: a dt vs dt/2 difference below this is solver-tolerance noise (exact predictors)
# Expectations of the public scenes; the holdout scenes bring their own (families.py). Both stay
# out of the agent's sight: which scenes must come to rest (and from when), which body must stay
# stuck by static friction, which must conserve L in free flight.
EXPECT = {
    # Rolling bodies (balls, capsules on their side) need not come to rest: rolling without slip
    # dissipates nothing. Only scenes whose bodies end up on flat faces carry a rest expectation.
    "box-drop": {"rest_after": 1.5}, "mixed-drop": {"determinism": True},
    # a uniform ball rolling without slipping down a 15-degree ramp: a = 5/7 g sin(15 deg) along the ramp
    "ball-ramp": {"roll": {"body": "ball", "until": 0.8, "direction": [0.965925826289, 0.0, -0.258819045103],
                            "accel": 1.813582023183}, "order": 0.8},
}
DEAD_BANDS = {"penetration_m": 5e-4, "settle_m": 1e-3}


def quality(error, scale, dead_band=0.0):
    return 1.0 / (1.0 + (max(0.0, abs(error) - dead_band) / scale) ** 2)


class Bodies:
    """Mass properties and samples of a scene's bodies, from the verifier's geometry."""

    def __init__(self, scene):
        self.scene = scene
        self.n = len(scene.bodies)
        props = [G.mass_properties(b.shape, b.density) for b in scene.bodies]
        self.mass = np.array([p[0] for p in props])
        self.com_local = np.array([p[1] for p in props])
        self.inertia_local = np.array([p[2] for p in props])
        self.static = np.array([b.static for b in scene.bodies])
        self.samples = [G.surface_samples(b.shape) for b in scene.bodies]
        self.radius = np.array([np.linalg.norm(s - c, axis=1).max() for s, c in zip(self.samples, self.com_local)])


def load(trace, scene, bodies):
    frames = scene.steps + 1
    n = bodies.n
    data = {}
    for key, tail in KEYS.items():
        value = np.asarray(trace[key], dtype=np.float64)
        if value.shape != (frames, n, *tail):
            raise ValueError(f"{scene.name}: {key} has shape {value.shape}, expected {(frames, n, *tail)}")
        data[key] = value
    pair = np.asarray(trace["pair_force"], dtype=np.float64)
    if pair.shape != (frames, n + 1, n + 1, 3):
        raise ValueError(f"{scene.name}: pair_force has shape {pair.shape}, expected {(frames, n + 1, n + 1, 3)}")
    data["pair_force"] = pair
    for key in ("converged", "solve_error"):  # per-step scalars of the uncertainty report
        value = np.asarray(trace[key], dtype=np.float64)
        if value.shape != (frames,):
            raise ValueError(f"{scene.name}: {key} has shape {value.shape}, expected {(frames,)} (one scalar per state)")
        data[key] = value
    if not np.isin(data["converged"], (0.0, 1.0)).all():
        raise ValueError(f"{scene.name}: converged must be a bool")
    if (data["solve_error"] < 0).any():
        raise ValueError(f"{scene.name}: solve_error must not be negative")
    for key, value in data.items():
        if not np.isfinite(value).all():
            raise ValueError(f"{scene.name}: non-finite {key}")
    norms = np.linalg.norm(data["quat"], axis=-1)
    if np.abs(norms - 1.0).max() > 1e-4:
        raise ValueError(f"{scene.name}: quaternions are not normalised")
    data["quat"] /= norms[..., None]
    return data


def check_contract(data, scene, bodies):
    """Initial state, static bodies and the backward-Euler position update (hard failures)."""
    rot0 = G.quat_to_matrix(np.array([b.quat for b in scene.bodies]))
    com0 = np.array([b.pos for b in scene.bodies]) + np.einsum("nij,nj->ni", rot0, bodies.com_local)
    q0 = np.array([b.quat for b in scene.bodies])
    same_q = np.minimum(np.abs(data["quat"][0] - q0).max(axis=1), np.abs(data["quat"][0] + q0).max(axis=1))
    dyn = ~bodies.static
    v0 = np.array([b.lin_vel for b in scene.bodies])
    w0 = np.array([b.ang_vel for b in scene.bodies])
    if (np.abs(data["pos"][0] - com0).max() > INITIAL_TOLERANCE or same_q.max() > INITIAL_TOLERANCE
            or np.abs(data["lin_vel"][0][dyn] - v0[dyn]).max(initial=0) > INITIAL_TOLERANCE
            or np.abs(data["ang_vel"][0][dyn] - w0[dyn]).max(initial=0) > INITIAL_TOLERANCE):
        raise ValueError(f"{scene.name}: initial state differs from the scene")
    if bodies.static.any():
        moved = np.abs(data["pos"][:, bodies.static] - data["pos"][0, bodies.static]).max()
        turned = np.abs(data["quat"][:, bodies.static] - data["quat"][0, bodies.static]).max()
        if max(moved, turned) > STATIC_TOLERANCE:
            raise ValueError(f"{scene.name}: a static body moved")
    step = data["pos"][1:, dyn] - data["pos"][:-1, dyn] - scene.dt * data["lin_vel"][1:, dyn]
    if np.abs(step).max(initial=0) > CONTRACT_TOLERANCE:
        raise ValueError(f"{scene.name}: positions do not follow com_(n+1) = com_n + dt v_(n+1)")


def world_samples(bodies, data, i, frame):
    rot = G.quat_to_matrix(data["quat"][frame, i])
    origin = data["pos"][frame, i] - rot @ bodies.com_local[i]
    return bodies.samples[i] @ rot.T + origin, rot, origin


def penetration(data, scene, bodies):
    """Deepest penetration [m] between any two bodies or a body and the ground, exact geometry."""
    frames = np.unique(np.linspace(0, scene.steps, min(PENETRATION_FRAMES, scene.steps + 1)).round().astype(int))
    deepest = 0.0
    for f in frames:
        cache = [world_samples(bodies, data, i, f) for i in range(bodies.n)]
        for i in range(bodies.n):
            if scene.ground and not bodies.static[i]:
                deepest = max(deepest, float(-cache[i][0][:, 2].min()))
            for j in range(bodies.n):
                if i == j or (bodies.static[i] and bodies.static[j]):
                    continue
                if np.linalg.norm(data["pos"][f, i] - data["pos"][f, j]) > bodies.radius[i] + bodies.radius[j]:
                    continue
                points, _, _ = cache[i]
                _, rot_j, origin_j = cache[j]
                local = (points - origin_j) @ rot_j  # into body j's shape frame
                near = np.linalg.norm(local - bodies.com_local[j], axis=1) <= bodies.radius[j]
                if near.any():
                    sd = G.shape_sdf(scene.bodies[j].shape, local[near])
                    deepest = max(deepest, float(-sd.min()))
    return deepest


def energy(data, scene, bodies):
    dyn = ~bodies.static
    rot = G.quat_to_matrix(data["quat"][:, dyn])
    inertia = np.einsum("fnij,njk,fnlk->fnil", rot, bodies.inertia_local[dyn], rot)
    w = data["ang_vel"][:, dyn]
    kinetic = 0.5 * (bodies.mass[dyn] * np.sum(data["lin_vel"][:, dyn] ** 2, axis=-1)).sum(axis=1)
    kinetic += 0.5 * np.einsum("fni,fnij,fnj->f", w, inertia, w)
    potential = -(bodies.mass[dyn] * (data["pos"][:, dyn] @ scene.gravity)).sum(axis=1)
    return kinetic + potential


CONTACT_STORE_M = 1e-3  # m: contact compression whose stored energy may come back as motion


def energy_gain(data, scene, bodies):
    """Largest rise of kinetic plus gravitational energy over any window, relative to a scene scale.

    Contact stores a little elastic energy while it is compressed (up to about weight times the
    1 mm contact zone) and may give it back, so rises up to that amount are not counted.
    """
    e = energy(data, scene, bodies)
    running_min = np.minimum.accumulate(e)
    weight = float((bodies.mass[~bodies.static] * max(np.linalg.norm(scene.gravity), 1.0)).sum())
    gain = max(0.0, float((e - running_min).max()) - weight * CONTACT_STORE_M)
    scale = weight * 0.1 + float(max(e[0] - e.min(), 0.0))
    return gain / max(scale, 1e-12)


def momentum_residual(data, scene, bodies):
    """95th percentile of |m dv/dt - m g - F_contact| over bodies and steps, relative to m |g| (or m)."""
    dyn = ~bodies.static
    m = bodies.mass[dyn][None, :, None]
    dv = (data["lin_vel"][1:, dyn] - data["lin_vel"][:-1, dyn]) / scene.dt
    r = m * dv - m * scene.gravity - data["contact_force"][1:, dyn]
    ref = bodies.mass[dyn] * max(np.linalg.norm(scene.gravity), 1.0)
    return float(np.percentile(np.linalg.norm(r, axis=-1) / ref[None, :], 95)) if dyn.any() else 0.0


def third_law(data, scene, bodies):
    """Antisymmetry of pair forces and agreement of their row sums with the per-body contact force."""
    pair = data["pair_force"][1:]
    anti = np.linalg.norm(pair + np.swapaxes(pair, 1, 2), axis=-1).max(axis=(1, 2))
    dyn = ~bodies.static
    rows = np.zeros(len(pair))
    if dyn.any():  # force on body j = sum over i of pair_force[i, j]
        on_body = pair.sum(axis=1)[:, : bodies.n]
        rows = np.linalg.norm(on_body[:, dyn] - data["contact_force"][1:, dyn], axis=-1).max(axis=1)
    ref = float(bodies.mass[~bodies.static].sum() * max(np.linalg.norm(scene.gravity), 1.0))
    return float(np.percentile(np.maximum(anti, rows), 95)) / max(ref, 1e-12)


def rest_speed(data, scene, bodies, after):
    """Largest point speed [m/s] of any dynamic body after ``after`` seconds (|v| + |w| * radius)."""
    first = int(round(after / scene.dt))
    dyn = ~bodies.static
    v = np.linalg.norm(data["lin_vel"][first:, dyn], axis=-1)
    w = np.linalg.norm(data["ang_vel"][first:, dyn], axis=-1) * bodies.radius[dyn]
    return float((v + w).max())


def stick_drift(data, scene, bodies, body_id, after):
    """Displacement [m] of a body that static friction must hold, from ``after`` seconds to the end."""
    i = [b.id for b in scene.bodies].index(body_id)
    first = int(round(after / scene.dt))
    return float(np.linalg.norm(data["pos"][first:, i] - data["pos"][first, i], axis=-1).max())


def settle_error(data, scene, spec):
    """Largest distance [m] between a body's final centre height and the nearest resting height."""
    ids = [b.id for b in scene.bodies]
    worst = 0.0
    for body_id, heights in spec.items():
        z = data["pos"][-1, ids.index(body_id), 2]
        worst = max(worst, float(min(abs(z - hz) for hz in heights)))
    return worst


SETTLE_FRACTION = 0.2  # line/roll: the fit starts after this fraction of the window
# The residual scale (roll_m, 1 mm) is about the residual of a 2 % error in the acceleration over a
# 0.64 s window (residual ~ da L^2 / 16): a lagged normal force or a friction lever off by a few
# percent scores near 0.5; an exact solver's residual is a few hundredths of a millimetre.


def _uniform_acceleration_residual(pos, dt, accel, last):
    """Largest residual [m] of a centre path from uniform acceleration ``accel`` (3-vector).

    The contact of a body set down at t = 0 first settles: any barrier or penalty contact is
    compliant, a sliding block pitches a little while friction builds up, and how far depends on
    the barrier range the solver chose (up to 2 mm is allowed). That transient may leave an offset
    in position and velocity; what the scene tests is the acceleration afterwards. So the path from
    SETTLE_FRACTION of the window on is compared with the backward-Euler solution under ``accel``
    from a free initial position and velocity (fitted by least squares):
    x_(k0+j) = x_k0 + v_k0 j h + a h^2 j (j + 1) / 2.
    """
    first = int(round(SETTLE_FRACTION * last))
    j = np.arange(last - first + 1)[:, None]
    rest = pos[first: last + 1] - np.asarray(accel, dtype=float) * dt ** 2 * j * (j + 1) / 2
    basis = np.concatenate([np.ones_like(j, dtype=float), j * dt], axis=1)
    coef, *_ = np.linalg.lstsq(basis, rest, rcond=None)
    return float(np.linalg.norm(rest - basis @ coef, axis=-1).max())


def line_error(data, scene, spec):
    """Largest deviation [m] from uniform acceleration a until a time (see the residual above)."""
    body_id, accel, until = spec
    i = [b.id for b in scene.bodies].index(body_id)
    return _uniform_acceleration_residual(data["pos"][:, i], scene.dt, accel, int(round(until / scene.dt)))


def exact_rotation(r0, w0, inertia_body, times, substeps=64):
    """Orientations of a torque-free rigid body (RK4 on Euler's equations, re-orthonormalised)."""
    inv = np.linalg.inv(inertia_body)

    def rates(rot, wb):
        return rot @ np.array([[0, -wb[2], wb[1]], [wb[2], 0, -wb[0]], [-wb[1], wb[0], 0]]), \
            inv @ (-np.cross(wb, inertia_body @ wb))

    rot, wb = r0.copy(), r0.T @ w0
    out = [rot.copy()]
    for k in range(1, len(times)):
        h = (times[k] - times[k - 1]) / substeps
        for _ in range(substeps):
            k1 = rates(rot, wb)
            k2 = rates(rot + 0.5 * h * k1[0], wb + 0.5 * h * k1[1])
            k3 = rates(rot + 0.5 * h * k2[0], wb + 0.5 * h * k2[1])
            k4 = rates(rot + h * k3[0], wb + h * k3[1])
            rot = rot + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            wb = wb + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            u, _, vt = np.linalg.svd(rot)
            rot = u @ vt
        out.append(rot.copy())
    return np.array(out)


def spin_error(data, scene, bodies, ids):
    """Largest rotation angle [rad] between the recorded and the exactly integrated orientation."""
    names = [b.id for b in scene.bodies]
    worst = 0.0
    for body_id in ids:
        i = names.index(body_id)
        rec = G.quat_to_matrix(data["quat"][:, i])
        exact = exact_rotation(rec[0], data["ang_vel"][0, i], bodies.inertia_local[i], data["t"])
        rel = np.einsum("fji,fjk->fik", exact, rec)
        angle = np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1.0, 1.0))
        worst = max(worst, float(angle.max()))
    return worst


def side_violation(data, scene, spec):
    """How far [m] a body's centre got behind a plane it must not pass (0 if never)."""
    body_id, point, normal = spec
    i = [b.id for b in scene.bodies].index(body_id)
    s = (data["pos"][:, i] - np.asarray(point)) @ np.asarray(normal)
    return float(max(0.0, -s.min()))


def roll_error(data, scene, spec):
    """Largest deviation [m] of a body's centre from uniform acceleration along a direction, until a
    time (the same residual as line_error)."""
    i = [b.id for b in scene.bodies].index(spec["body"])
    accel = spec["accel"] * np.asarray(spec["direction"], dtype=float)
    return _uniform_acceleration_residual(data["pos"][:, i], scene.dt, accel, int(round(spec["until"] / scene.dt)))


def angular_momentum_drift(data, scene, bodies):
    """Relative change of each free body's world angular momentum about its centre of mass."""
    dyn = ~bodies.static
    rot = G.quat_to_matrix(data["quat"][:, dyn])
    inertia = np.einsum("fnij,njk,fnlk->fnil", rot, bodies.inertia_local[dyn], rot)
    L = np.einsum("fnij,fnj->fni", inertia, data["ang_vel"][:, dyn])
    return float((np.linalg.norm(L - L[0], axis=-1) / np.linalg.norm(L[0], axis=-1)).max())


def measure(trace, scene, expect=None):
    bodies = Bodies(scene)
    data = load(trace, scene, bodies)
    data["t"] = np.asarray(trace["t"], dtype=np.float64)
    check_contract(data, scene, bodies)
    row = {"id": scene.name, "penetration_m": penetration(data, scene, bodies),
           "energy_gain": energy_gain(data, scene, bodies),
           "momentum": momentum_residual(data, scene, bodies), "third_law": third_law(data, scene, bodies)}
    # Momentum balance and the third law are reported, not scored: the variational contract
    # (variational.py) already ties the reported forces to the potential gradient, and with stiff
    # contact a converged step still leaves a force residual of a few percent of the weight.
    rules = {"energy": quality(row["energy_gain"], SCALES["energy_gain"])}
    expect = EXPECT.get(scene.name, {}) if expect is None else expect
    if "rest_after" in expect:
        row["rest_speed"] = rest_speed(data, scene, bodies, expect["rest_after"])
        rules["rest"] = quality(row["rest_speed"], SCALES["rest_speed"])
    if "stick" in expect:
        stick = expect["stick"]
        body_id, after = (stick, expect["rest_after"]) if isinstance(stick, str) else stick
        row["stick_m"] = stick_drift(data, scene, bodies, body_id, after)
        rules["stick"] = quality(row["stick_m"], SCALES["stick_m"])
    if "roll" in expect:
        row["roll_m"] = roll_error(data, scene, expect["roll"])
        rules["roll"] = quality(row["roll_m"], SCALES["roll_m"])
    if "settle" in expect:
        row["settle_m"] = settle_error(data, scene, expect["settle"])
        rules["settle"] = quality(row["settle_m"], SCALES["settle_m"], DEAD_BANDS["settle_m"])
    if "line" in expect:
        row["line_m"] = line_error(data, scene, expect["line"])
        rules["line"] = quality(row["line_m"], SCALES["roll_m"])
    if "free_spin" in expect:
        row["angular_momentum"] = angular_momentum_drift(data, scene, bodies)
        row["spin_rad"] = spin_error(data, scene, bodies, expect["free_spin"])
        rules["angular_momentum"] = quality(row["angular_momentum"], SCALES["angular_momentum"])
        rules["spin"] = quality(row["spin_rad"], SCALES["spin_rad"])
    if "side" in expect:
        row["tunnel_m"] = side_violation(data, scene, expect["side"])
    if expect.get("angular_momentum"):
        row["angular_momentum"] = angular_momentum_drift(data, scene, bodies)
        rules["angular_momentum"] = quality(row["angular_momentum"], SCALES["angular_momentum"])
    # Bodies passing through each other or the ground make every other check meaningless.
    row["penetration_gate"] = quality(row["penetration_m"], SCALES["penetration_m"], DEAD_BANDS["penetration_m"])
    if row.get("tunnel_m", 0.0) > 0.0:  # passed through a plate it should have hit
        row["penetration_gate"] = 0.0
    row["rules"] = rules
    # every expectation of a scene must hold: one that fails (a free body losing its angular
    # momentum) fails the scene, however well the other rules (energy, the free-fall line) are met
    row["score"] = scene_score(row)
    return row


def refinement_order(levels, scene, bodies, until):
    """Observed order of the paths under time-step refinement.

    ``levels``: traces of the same scene at dt, dt/2 and dt/4. The dynamic bodies are compared at the
    coarse times up to ``until`` (centre distance plus rotation angle times the bounding radius):
    e1 between the dt and dt/2 runs, e2 between dt/2 and dt/4, and the order is log2(e1 / e2)
    (backward Euler: 1). Returns (order, e1, e2); the order is inf when e1 is negligible.
    """
    last = int(round(until / scene.dt))
    coarse = [{key: np.asarray(t[key], dtype=np.float64)[:: 2 ** k][: last + 1] for key in ("pos", "quat")}
              for k, t in enumerate(levels)]
    if any(len(c["pos"]) != last + 1 for c in coarse):
        raise ValueError(f"{scene.name}: a refined run is shorter than the original one")
    e1 = rerun_difference(coarse[0], coarse[1], bodies)
    e2 = rerun_difference(coarse[1], coarse[2], bodies)
    if e1 < ORDER_NEGLIGIBLE:
        return math.inf, e1, e2
    return (math.log2(e1 / e2) if e2 > 0 else math.inf), e1, e2


def rerun_difference(trace_a, trace_b, bodies):
    """Largest difference [m] between two runs of one scene: centre distance plus rotation angle times
    the bounding radius, over every frame and dynamic body."""
    dyn = ~bodies.static
    pa, pb = (np.asarray(t["pos"], dtype=np.float64)[:, dyn] for t in (trace_a, trace_b))
    if pa.shape != pb.shape:
        return math.inf
    qa, qb = (np.asarray(t["quat"], dtype=np.float64)[:, dyn] for t in (trace_a, trace_b))
    dot = np.clip(np.abs(np.sum(qa * qb, axis=-1)) / (np.linalg.norm(qa, axis=-1) * np.linalg.norm(qb, axis=-1)), 0, 1)
    angle = 2.0 * np.arccos(dot)
    return float((np.linalg.norm(pa - pb, axis=-1) + angle * bodies.radius[dyn]).max(initial=0.0))


def refinement_quality(order):
    return quality(max(0.0, ORDER_MIN - order), SCALES["order"]) if math.isfinite(order) else 1.0


FAMILY_FLOOR = 0.05  # a family scored 0 still leaves the others something to separate


def family_of(row):
    """The public scenes form one family; a holdout scene "NN-name" belongs to family "name"."""
    return "public" if row["partition"] == "public" else row["id"].split("-", 1)[1]


def scene_score(row):
    """Penetration gate times the product of the scene's rule qualities (the variational factor is
    applied by the caller)."""
    return row["penetration_gate"] * math.prod(row["rules"].values())


def aggregate(rows):
    """Reward: geometric mean over scene families of each family's mean scene score (floored at
    FAMILY_FLOOR), rescaled so that every family at the floor gives 0 and every family at 1 gives 1.

    A rigid-body solver has to get every property right: one that loses angular momentum in free
    flight is wrong however well it stacks boxes. With 11 families, one family at the floor costs
    about a quarter of the reward (an arithmetic mean over scenes cost 2-4 %).
    """
    groups = {}
    for row in rows:
        groups.setdefault(family_of(row), []).append(row["score"])
    parts = {name: fmean(scores) for name, scores in groups.items()}
    if not parts:
        return 0.0, parts
    mean = math.exp(fmean(math.log(max(score, FAMILY_FLOOR)) for score in parts.values()))
    return (mean - FAMILY_FLOOR) / (1.0 - FAMILY_FLOOR), parts
