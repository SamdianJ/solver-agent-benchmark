"""Independent clean path and SI-unit rollback errors; no candidate module is imported."""
import random

import numpy as np

from replay import initial, observe, schedule


def cases(seed):
    rng = random.Random(seed)
    for split in ("public", "holdout"):
        for kind, multiples in (("accept", []), ("one", [15]), ("two", [15, 8])):
            public = split == "public"
            mass = 0.5 if public else rng.uniform(0.3, 0.8)
            stiffness = 2000.0 if public else rng.uniform(1600.0, 2400.0)
            dt = 0.001 if public else rng.uniform(0.00085, 0.00115)
            closing = 0.14 if public else rng.uniform(0.12, 0.16)
            direction = 1 if public else -1
            impact = kind == "two"
            yield split, kind, {
                "contact": {"mass": mass, "kn": mass * stiffness, "cn": 4.0 * mass,
                            "kt": mass * (300.0 if public else rng.uniform(240, 390)),
                            "mu": 0.65 if public else rng.uniform(0.48, 0.82),
                            "depth_budget": 4.0 * dt * closing},
                "q": [0.025, 0.3 * dt * closing if impact else -9.81 / stiffness],
                "v": [direction * (0.08 if public else rng.uniform(0.055, 0.105)), -closing],
                "time": 0.2 if public else rng.uniform(0.1, 1.2),
                "slip": 0.0 if impact else direction * (0.00032 if public else rng.uniform(0.0002, 0.0005)),
                "dt": dt, "prefix": 2 if public else rng.randrange(2, 5),
                "strided": impact if public else kind != "two",
                "reject_multiples": multiples,
            }


def clean_path(model, case):
    state = initial(model, case)
    contact = model.Contact(**case["contact"])
    rows = []
    for dt, accept in schedule(case):
        if accept:
            actual = model.advance(state, dt, contact)
        else:
            scratch = model.State(state.q.copy(), state.v.copy(), state.slip.copy(), state.time)
            actual = model.advance(scratch, dt, contact)
        if actual != accept:
            raise RuntimeError("Invalid benchmark fixture: physical rejection schedule differs")
        rows.append(observe(state))
    return np.asarray(rows)


def measure(case, expected, trace):
    accepted = np.array([ok for _, ok in schedule(case)])
    if len(trace) != len(expected):
        raise ValueError("Incomplete trial trace")
    states = np.asarray([row["state"] for row in trace], dtype=float)
    if states.shape != expected.shape or not np.isfinite(states).all():
        raise ValueError("Invalid state array")
    contract = all(row["valid"] is True and row["accepted"] is bool(ok)
                   for row, ok in zip(trace, accepted))
    delta = np.abs(states - expected)
    worst = float(delta.max())
    success = contract and worst <= 1e-11
    if accepted.all():
        return {"success": success, "contract": contract, "max_state_error": worst}

    rejected = np.flatnonzero(~accepted)
    err = delta[rejected].max(axis=0)
    pos, vel, slip, clock = float(max(err[:2])), float(max(err[2:4])), float(err[4]), float(err[5])
    # Compare the impulse accumulated on the same eight accepted steps after the final rejection.
    start = rejected[-1]
    end = start + 8
    impulse_error = case["contact"]["mass"] * abs(
        (states[end, 2] - states[start, 2]) - (expected[end, 2] - expected[start, 2]))
    post = delta[start + 1:]
    later_position = float(post[:, :2].max())
    later_velocity = float(post[:, 2:4].max())

    def quality(ratio):
        return 1.0 / (1.0 + ratio * ratio)

    kinematics = quality(max(pos / 5e-5, vel / 2e-3))
    time = quality(clock / 1e-5)
    history = quality(slip / 2e-5)
    continuation = quality(max(impulse_error / 1e-5, later_position / 2e-5, later_velocity / 2e-4))
    reward = 0.3 * kinematics + 0.1 * time + 0.3 * history + 0.3 * continuation if contract else 0.0
    return {"success": success, "contract": contract, "max_state_error": worst, "reward": float(reward),
            "subscores": {"kinematics": kinematics, "time": time, "history": history,
                          "continuation": float(continuation)},
            "errors": {"position_m": pos, "velocity_m_s": vel, "clock_s": clock, "slip_m": slip,
                       "impulse_Ns": float(impulse_error), "later_position_m": later_position,
                       "later_velocity_m_s": later_velocity}}
