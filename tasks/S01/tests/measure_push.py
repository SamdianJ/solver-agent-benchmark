"""Independently audit the applied load, then measure creep, slip and re-sticking."""
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

CYCLE = 3.5
UNLOADED_AT = 2.7
ONSET_HOLD = 0.020
REST_SPEED = 0.001
REST_HOLD = 0.100


def expected_load(t, limit):
    if t >= CYCLE:
        t, limit = t - CYCLE, -limit
    if t <= 0.5:
        return t * limit
    if t <= 1.5:
        return 0.5 * limit
    if t <= 2.4:
        return (t - 1.0) * limit
    if t <= 2.5:
        return 1.4 * limit
    return max(0.0, 1.4 * (2.7 - t) / 0.2) * limit


def onset(rows, direction, threshold, dt):
    """First directed crossing sustained for at least 20 ms on the loading branch."""
    start = None
    for i, row in enumerate(rows):
        if direction * row["vx_m_s"] < threshold:
            start = None
            continue
        if start is None:
            start = i
        if (i - start) * dt >= ONSET_HOLD - 1e-12:
            return {"time_s": rows[start]["t_s"], "force_N": rows[start]["command_N"]}
    return None


def cycle_metrics(rows, direction, dt):
    begin, end = rows[round(0.5/dt)], rows[round(1.5/dt)]
    zero = round(UNLOADED_AT / dt)
    loading = rows[:round(2.5/dt) + 1]
    dwell = rows[zero:]
    last_moving = max((i for i, r in enumerate(dwell) if math.hypot(r["vx_m_s"], r["vy_m_s"]) > REST_SPEED),
                      default=-1)
    quiet = dwell[last_moving + 1:]
    stopped = len(quiet) > 0 and (len(quiet)-1) * dt >= REST_HOLD - 1e-12
    return {
        "direction": direction, "start_planar_speed_m_s": math.hypot(rows[0]["vx_m_s"], rows[0]["vy_m_s"]),
        "hold_directed_drift_mm": direction * (end["x_m"] - begin["x_m"]) * 1000,
        "onset_1mm_s": onset(loading, direction, 0.001, dt),
        "onset_20mm_s": onset(loading, direction, 0.020, dt),
        "unloaded_planar_speed_m_s": math.hypot(dwell[0]["vx_m_s"], dwell[0]["vy_m_s"]),
        "rest_reached": stopped, "rest_delay_ms": (last_moving+1) * dt * 1000 if stopped else None,
        "travel_until_rest_mm": direction * (quiet[0]["x_m"] - dwell[0]["x_m"]) * 1000 if stopped else None,
        "final_planar_speed_m_s": math.hypot(rows[-1]["vx_m_s"], rows[-1]["vy_m_s"]),
    }


def measure_push(trace, setup):
    limit = setup["mass_kg"] * setup["mu"] * setup["gravity_m_s2"]
    groups = defaultdict(list)
    with trace.open(newline="") as stream:
        for record in csv.DictReader(stream):
            row = {key: float(value) for key, value in record.items()}
            if not all(math.isfinite(v) for v in row.values()):
                raise ValueError("Non-finite push trace")
            dt = row.pop("dt_s")
            groups[dt].append(row)
    if set(groups) != set(setup["dt_s"]):
        raise ValueError("Missing or unexpected step size")
    measurements = []
    for dt in setup["dt_s"]:
        rows = groups[dt]
        length = round(CYCLE / dt)
        if len(rows) != 2*length + 1:
            raise ValueError(f"Incomplete push trace at dt={dt}")
        for i, r in enumerate(rows):
            t = i * dt
            if (abs(r["t_s"] - t) > 1e-10
                    or abs(r["command_N"] - expected_load(t, limit)) > 1e-7
                    or abs(r["step_force_N"] - expected_load(max(0.0, t - dt/2), limit)) > 1e-6):
                raise ValueError(f"Protocol mismatch at dt={dt}, step={i}")
        measurements.append({"dt_s": dt, "cycles": [
            cycle_metrics(rows[:length+1], 1, dt), cycle_metrics(rows[length:], -1, dt)
        ]})
    return {"setup": setup, "critical_load_N": limit, "hold_force_N": 0.5*limit,
            "peak_force_N": 1.4*limit, "onset_hold_s": ONSET_HOLD, "rest_speed_m_s": REST_SPEED,
            "rest_hold_s": REST_HOLD, "measurements": measurements}


if __name__ == "__main__":
    trace, previous, output = map(Path, sys.argv[1:])
    setup = json.loads(previous.read_text())["setup"]
    output.write_text(json.dumps(measure_push(trace, setup), indent=2, allow_nan=False) + "\n")
