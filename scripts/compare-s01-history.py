"""Write a matched, four-way S01 comparison plus sustained contact-yield diagnostics."""
import csv
import json
import math
import runpy
import sys
from collections import defaultdict
from pathlib import Path

compare_push = runpy.run_path(str(Path(__file__).with_name("compare-s01-push.py")))["compare"]


def summarize_modes(push, dt, sign):
    start = 0 if sign == 1 else round(3.5 / dt)
    phase = push[start:start + round(2.5 / dt) + 1]
    cap = None
    simultaneous = None
    streak = 0
    for i, row in enumerate(phase):
        active, sliding = row["active_contacts"], row["sliding_contacts"]
        if not 0 <= sliding <= active <= 16:
            raise ValueError(f"Invalid contact counts at {row['t_s']}")
        if cap is None and sliding > 0:
            cap = abs(row["step_force_N"])
        if simultaneous is None:
            streak = streak + 1 if active > 0 and sliding == active else 0
            if (streak - 1) * dt >= 0.020 - 1e-12:
                simultaneous = abs(phase[i - streak + 1]["step_force_N"])
    return {"first_local_yield_N": cap, "sustained_all_contact_slip_N": simultaneous}


def read_groups(path, scene=None):
    groups = defaultdict(list)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            label = row.pop("scene", None)
            if scene is not None and scene != label:
                continue
            groups[float(row.pop("dt_s"))].append({k: float(v) for k, v in row.items()})
    return groups


def main(batch):
    result = compare_push(batch, include_history=True)
    rows = result["measurements"]
    for name, verifier in result["metrics_paths"].items():
        path = batch / verifier
        base = json.loads(path.with_name("metrics.json").read_text())
        if (base["setup"].get("contact_matching"), base["setup"].get("match_distance_m")) != ("latest", 0.002):
            raise ValueError(f"Unexpected contact matching setup for {name}")
        metrics = {r["dt_s"]: r for r in base["measurements"]}
        out = path.parents[1] / "artifacts/work/output"
        if name == "history":
            observed = (out/"history_sources.sha256").read_text()
            expected = Path(__file__).resolve().parents[1]/"references/s01-contact-history/history_sources.sha256"
            if observed != expected.read_text():
                raise ValueError("History source fingerprints differ from this reference")
            result["history_sources"] = dict(line.split()[::-1] for line in observed.splitlines())
            result["history_parameters"] = {"kt_N_m": base["setup"]["ke_N_m"], "ct_Ns_m": 2 * base["setup"]["kf_Ns_m"]}
        incline = read_groups(out/"trajectory.csv", scene="incline")
        push = read_groups(out/"push.csv")
        angle = math.radians(base["setup"]["incline_deg"])
        for row in rows:
            if row["variant"] != name:
                continue
            dt, sign = row["dt_ms"] / 1000, row["direction"]
            sample = metrics[dt]
            if not sample["horizontal"]["stopped"]:
                raise ValueError(f"Horizontal rest not reached: {name}, dt={dt}")
            x = [r["x_m"] * math.cos(angle) - r["z_m"] * math.sin(angle) for r in incline[dt]]
            speeds = [abs(r["vx_m_s"] * math.cos(angle) - r["vz_m_s"] * math.sin(angle)) for r in incline[dt]]
            start = 0 if sign == 1 else round(3.5 / dt)
            trace = push[dt]
            hold_start, hold_mid, hold_end = [start + round(t / dt) for t in (0.5, 1, 1.5)]
            hold = trace[hold_start:hold_end+1]
            row.update({
                "incline_drift_mm": sample["incline"]["drift_m"] * 1000,
                "incline_peak_to_peak_mm": (max(x) - min(x)) * 1000,
                "incline_peak_speed_mm_s": max(speeds) * 1000,
                "horizontal_stop_mm": sample["horizontal"]["stop_distance_m"] * 1000,
                "horizontal_error_mm": (sample["horizontal"]["stop_distance_m"] - sample["horizontal"]["ideal_stop_distance_m"]) * 1000,
                "hold_final_half_drift_mm": sign * (hold[-1]["x_m"] - trace[hold_mid]["x_m"]) * 1000,
                "hold_peak_to_peak_mm": 1000 * (max(r["x_m"] for r in hold) - min(r["x_m"] for r in hold)),
                "first_local_yield_N": None, "sustained_all_contact_slip_N": None,
            })
            if name == "history":
                row.update(summarize_modes(trace, dt, sign))
    (batch/"push_comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    with (batch/"comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
