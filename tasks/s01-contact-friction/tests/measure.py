"""Derive baseline measurements from samples in a clean container (stdlib only)."""
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean

REST_SPEED = 0.001
REST_HOLD_S = 0.100
STOCK_KERNEL = "42543200c4fbc7fb1d352688659d63af489b234e7ecda09bf087749659dde21c"


def incline(rows, setup):
    angle = math.radians(setup["incline_deg"])
    cosine, sine = math.cos(angle), math.sin(angle)

    def position(r):
        return cosine * r["x_m"] - sine * r["z_m"]

    drift = position(rows[-1]) - position(rows[0])
    return {
        "drift_m": drift,
        "mean_downslope_speed_m_s": drift / rows[-1]["t_s"],
        "terminal_downslope_speed_m_s": cosine * rows[-1]["vx_m_s"] - sine * rows[-1]["vz_m_s"],
        "ideal_drift_m": 0.0,
        "critical_angle_deg": math.degrees(math.atan(setup["mu"])),
    }


def horizontal(rows, setup):
    speeds = [math.hypot(r["vx_m_s"], r["vy_m_s"]) for r in rows]
    initial_speed = speeds[0]
    if not math.isclose(initial_speed, setup["initial_horizontal_speed_m_s"], abs_tol=1e-6):
        raise ValueError(f"Incorrect initial slide speed {initial_speed}")
    last_moving = max(i for i, speed in enumerate(speeds) if speed > REST_SPEED)
    quiet = rows[last_moving + 1:]
    stopped = bool(quiet) and rows[-1]["t_s"] - quiet[0]["t_s"] >= REST_HOLD_S - 1e-10
    distance = quiet[0]["x_m"] - rows[0]["x_m"] if stopped else None
    ideal = initial_speed**2 / (2 * setup["mu"] * setup["gravity_m_s2"])
    return {
        "stopped": stopped, "stop_time_s": quiet[0]["t_s"] if stopped else None,
        "stop_distance_m": distance, "ideal_stop_distance_m": ideal,
        "relative_error_pct": (distance / ideal - 1) * 100 if stopped else None,
        "final_displacement_m": rows[-1]["x_m"] - rows[0]["x_m"],
        "terminal_planar_speed_m_s": speeds[-1],
        "last_100ms_mean_planar_speed_m_s": fmean(
            v for r, v in zip(rows, speeds) if r["t_s"] >= rows[-1]["t_s"] - REST_HOLD_S
        ),
    }


def measure(directory, expected_kernel=STOCK_KERNEL):
    setup = json.loads((directory / "setup.json").read_text())
    identity = (setup["solver"], setup["device"], setup["newton"], setup["contact_kernel_sha256"])
    if identity != ("SolverSemiImplicit", "cpu", "1.8.0", expected_kernel):
        raise ValueError(f"Unexpected baseline {identity}")
    groups = defaultdict(list)
    with (directory / "trajectory.csv").open(newline="") as stream:
        for record in csv.DictReader(stream):
            scene = record.pop("scene")
            row = {k: float(v) for k, v in record.items()}
            if not all(math.isfinite(v) for v in row.values()):
                raise ValueError("Invalid sample")
            groups[(row.pop("dt_s"), scene)].append(row)
    expected = {(dt, s) for dt in setup["dt_s"] for s in ("incline", "horizontal")}
    if groups.keys() != expected:
        raise ValueError("Missing or unexpected trajectory")
    result = []
    for dt in setup["dt_s"]:
        entry = {"dt_s": dt}
        for scene, calculate in (("incline", incline), ("horizontal", horizontal)):
            rows = groups[(dt, scene)]
            n = round(setup["measure_s"] / setup["sample_s"]) + 1
            if len(rows) != n or any(
                abs(row["t_s"] - i * setup["sample_s"]) > 1e-9 for i, row in enumerate(rows)
            ):
                raise ValueError(f"Incomplete time series for {scene} at dt={dt}")
            entry[scene] = calculate(rows, setup)
        result.append(entry)
    return {"setup": setup, "rest_speed_m_s": REST_SPEED, "rest_hold_s": REST_HOLD_S, "measurements": result}


if __name__ == "__main__":
    metrics = measure(Path(sys.argv[1]), sys.argv[3] if len(sys.argv) > 3 else STOCK_KERNEL)
    Path(sys.argv[2]).write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    print(json.dumps(metrics["measurements"], indent=2))
