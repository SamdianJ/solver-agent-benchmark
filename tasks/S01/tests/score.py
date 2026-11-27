"""S01 v1 trajectory checks and deterministic scoring, independent of Newton."""
import csv
import math
from statistics import fmean

from measure_push import cycle_metrics, expected_load

WEIGHTS = {"incline": .25, "holding": .20, "distance": .20, "onset": .20, "rest": .15}
FIELDS = "t_s command_N step_force_N x_m y_m z_m vx_m_s vy_m_s vz_m_s bottom_m".split()


def quality(error, scale):
    return 1 / (1 + (abs(error) / scale) ** 2)


def read(path, step, duration):
    expected = round(duration/step) + 1
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 24_000_000:
        raise ValueError("Invalid replay file")
    rows = []
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            raise ValueError("Invalid trace columns")
        for i, record in enumerate(reader):
            row = {k: float(record[k]) for k in FIELDS}
            if i >= expected or abs(row["t_s"] - i*step) > 1e-8 or not all(map(math.isfinite, row.values())):
                raise ValueError("Invalid trace or time grid")
            if not -.005 <= row["bottom_m"] <= .10 or max(abs(row[k]) for k in ("x_m", "y_m", "z_m")) > 10:
                raise ValueError("Contact penetration, separation or motion out of bounds")
            rows.append(row)
    if len(rows) != expected:
        raise ValueError("Incomplete scene")
    return rows


def span(values):
    return max(values) - min(values)


def measure(folder, case, dt):
    mu, mass, speed = (case[k] for k in ("mu", "mass", "speed"))
    angle = math.radians(case["angle"])
    limit = mu * mass * 9.81
    slope = read(folder/"incline.csv", .005, 2.)
    incline_mm = 1000 * span([r["x_m"] * math.cos(angle) - r["z_m"] * math.sin(angle) for r in slope])
    flat = read(folder/"horizontal.csv", .005, 2.)
    if abs(flat[0]["vx_m_s"] - speed) > 1e-5:
        raise ValueError("Wrong initial slide speed")
    last = max(i for i, r in enumerate(flat) if math.hypot(r["vx_m_s"], r["vy_m_s"]) > .001)
    stopped = last + 1 <= len(flat) - 21
    distance = flat[last+1]["x_m"] - flat[0]["x_m"] if stopped else None
    ideal = speed**2/(2*mu*9.81)
    push = read(folder/"push.csv", dt, 7.)
    for i, r in enumerate(push):
        if (abs(r["command_N"] - expected_load(i*dt, limit)) > 5e-6
                or abs(r["step_force_N"] - expected_load(max(0,(i-.5)*dt), limit)) > 5e-6):
            raise ValueError("Wrong loading protocol")
    cycles = []
    plateau, starts, rest = [], [], []
    dynamic = stopped and .5*ideal < distance < 1.5*ideal
    length = round(3.5/dt)
    for direction, offset in ((1, 0), (-1, length)):
        samples = push[offset:offset+length+1]
        c = cycle_metrics(samples, direction, dt)
        hold = samples[round(.5/dt):round(1.5/dt)+1]
        c["hold_peak_to_peak_mm"] = 1000 * span([r["x_m"] for r in hold])
        plateau.append(quality(c["hold_peak_to_peak_mm"], .5))
        for key, v in (("onset_1mm_s", .001), ("onset_20mm_s", .02)):
            crossing = c[key]
            ideal_force = limit + math.sqrt(2*mass*limit*v)  # upper ramp has slope limit / second
            starts.append(quality((abs(crossing["force_N"]) - ideal_force)/limit, .05) if crossing else 0.)
            dynamic = dynamic and crossing is not None
        delay = c["rest_delay_ms"]
        ideal_ms = 60 - 1000*.001*mass/limit
        rest.append(quality(delay - ideal_ms, 20) if delay is not None else 0.)
        dynamic = dynamic and c["rest_reached"]
        cycles.append(c)
    subs = {"incline": quality(incline_mm, .5), "holding": fmean(plateau),
            "distance": quality(distance/ideal - 1, .025) if stopped else 0.,
            "onset": fmean(starts), "rest": fmean(rest)}
    return {"dt_s": dt, "incline_span_mm": incline_mm, "stop_m": distance, "ideal_stop_m": ideal,
            "cycles": cycles, "subscores": subs, "dynamic_pass": bool(dynamic),
            "max_penetration_mm": max(0., -1000 * min(r["bottom_m"] for trace in (slope,flat,push) for r in trace))}


def aggregate(results):
    parts = {}
    for partition in ("public", "holdout"):
        rows = [row for row in results if row["partition"] == partition]
        parts[partition] = {k: fmean(row["subscores"][k] for row in rows) for k in WEIGHTS}
    score = fmean(sum(WEIGHTS[k] * sub[k] for k in WEIGHTS) for sub in parts.values())
    good = all(row["dynamic_pass"] for row in results)
    return (score if good else min(.25, score)), parts, good
