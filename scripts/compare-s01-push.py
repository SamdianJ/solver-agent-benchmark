"""Collate the three verified force-ramp trials and their provenance."""
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path


def rest_crossings(trace, rest_speed):
    """Describe crossings back above the rest threshold after first slowing down."""
    windows = defaultdict(list)
    with trace.open(newline="") as stream:
        for r in csv.DictReader(stream):
            dt = float(r["dt_s"])
            i = round(float(r["t_s"]) / dt)
            cycle = int(i > round(3.5 / dt))
            since_zero = i - round((2.7 + cycle * 3.5) / dt)
            if since_zero >= 0:
                speed = math.hypot(float(r["vx_m_s"]), float(r["vy_m_s"]))
                windows[dt, 1 - 2*cycle].append((since_zero * dt * 1000, speed))
    results = {}
    for key, window in windows.items():
        first = next((i for i, (_, speed) in enumerate(window) if speed <= rest_speed), len(window))
        tail = window[first:]
        results[key] = {
            "first_below_rest_ms": tail[0][0] if tail else None,
            "recrossings_above_rest": sum(a[1] <= rest_speed < b[1] for a, b in zip(tail, tail[1:])),
            "peak_speed_after_first_below_mm_s": 1000 * max(v for _, v in tail) if tail else None,
        }
    return results


def compare(batch, include_history=False):
    paths = {}
    data = {}
    variants = [("stock", "nop"), ("gain400", "nop"), ("quartic", "oracle")]
    if include_history:
        variants.append(("history", "oracle"))
    for name, agent in variants:
        trial_file, = (batch/name).glob("*/result.json")
        trial = json.loads(trial_file.read_text())
        if (trial["exception_info"] is not None or not trial["reward_valid"]
                or trial["verifier_result"]["rewards"]["reward"] != 1
                or trial["agent_info"]["name"] != agent or trial["verifier_environment_mode"] != "separate"):
            raise ValueError(f"Incomplete {name} trial")
        metrics = trial_file.parent / "verifier/push_metrics.json"
        paths[name] = str(metrics.relative_to(batch))
        data[name] = json.loads(metrics.read_text())
    stock = data["stock"]["setup"]
    if [data[n]["setup"]["kf_Ns_m"] for n in data] != [100, 400, 100] + ([100] if include_history else []):
        raise ValueError("Unexpected gain settings")
    changes = {"gain400": {"kf_Ns_m"}, "quartic": {"contact_kernel_sha256"}}
    if include_history:
        changes["history"] = {"contact_kernel_sha256"}
    for n, changed in changes.items():
        if {k for k in stock if stock[k] != data[n]["setup"][k]} != changed:
            raise ValueError(f"Incomparable setup for {n}")
    protocol = {k: v for k, v in data["stock"].items() if k not in ("setup", "measurements")}
    rows = []
    for name, d in data.items():
        if any(d[k] != v for k, v in protocol.items()):
            raise ValueError(f"Incomparable protocol for {name}")
        if [m["dt_s"] for m in d["measurements"]] != [0.0005, 0.00025]:
            raise ValueError("Unexpected time steps")
        trial_dir = (batch / paths[name]).parents[1]
        crossings = rest_crossings(trial_dir / "artifacts/work/output/push.csv", d["rest_speed_m_s"])
        for m in d["measurements"]:
            for c in m["cycles"]:
                slow, fast = c["onset_1mm_s"], c["onset_20mm_s"]
                rows.append({"variant": name, "dt_ms": 1000*m["dt_s"], "direction": c["direction"],
                    "loaded_drift_mm": c["hold_directed_drift_mm"],
                    "onset_1mm_s_N": slow["force_N"] if slow else None,
                    "onset_20mm_s_N": fast["force_N"] if fast else None,
                    "rest_reached": c["rest_reached"], "rest_delay_ms": c["rest_delay_ms"],
                    "travel_until_rest_mm": c["travel_until_rest_mm"],
                    "speed_at_zero_load_mm_s": 1000*c["unloaded_planar_speed_m_s"],
                    "final_speed_mm_s": 1000*c["final_planar_speed_m_s"],
                    **crossings[m["dt_s"], c["direction"]]})
    # During the upper loading ramp F rises by one Coulomb limit per second.
    # From ideal breakaway onward, v = loading_rate * (t - t_c)^2 / (2*m).
    limit = protocol["critical_load_N"]
    rate = limit / 1.0
    ideal = {f"onset_{speed_mm_s}mm_s_N": limit + math.sqrt(2 * stock["mass_kg"] * rate * speed_mm_s / 1000)
             for speed_mm_s in (1, 20)}
    # Integral of (F/Fc - 1) from breakaway to complete unloading, in seconds:
    # 0.4 s linear rise, 0.1 s peak, 0.2 s linear fall.
    net_impulse_over_limit_s = 0.4 * 0.4 / 2 + 0.1 * 0.4 + 0.2 * (1.4/2 - 1)
    ideal["true_stop_delay_ms"] = 1000 * net_impulse_over_limit_s
    ideal["rest_threshold_delay_ms"] = 1000 * (net_impulse_over_limit_s - protocol["rest_speed_m_s"] * stock["mass_kg"] / limit)
    return {"metrics_paths": paths, "protocol": protocol, "ideal_coulomb": ideal, "measurements": rows}


if __name__ == "__main__":
    batch = Path(sys.argv[1])
    result = compare(batch)
    (batch / "push_comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    with (batch / "push_comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result["measurements"][0]))
        writer.writeheader()
        writer.writerows(result["measurements"])
    print(batch / "push_comparison.csv")
