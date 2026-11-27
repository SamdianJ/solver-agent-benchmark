"""Compare two independently verified S01 runs at matching integration steps."""
import json
import sys
from pathlib import Path


def read_metrics(job, agent):
    paths = list(job.glob("*/result.json"))
    if len(paths) != 1:
        raise ValueError(f"Expected one trial in {job}")
    trial = json.loads(paths[0].read_text())
    if (not trial["reward_valid"] or trial["verifier_result"]["rewards"]["reward"] != 1
            or trial["agent_info"]["name"] != agent or trial["verifier_environment_mode"] != "separate"):
        raise ValueError(f"Invalid {agent} trial in {job}")
    path = paths[0].parent / "verifier/metrics.json"
    return path, json.loads(path.read_text())


def compare(batch):
    stock_path, stock = read_metrics(batch / "stock", "nop")
    reference_path, reference = read_metrics(batch / "reference", "oracle")
    original, modified = stock["setup"].copy(), reference["setup"].copy()
    if original.pop("contact_kernel_sha256") == modified.pop("contact_kernel_sha256") or original != modified:
        raise ValueError("Expected matching conditions and distinct contact kernels")
    if any(stock[k] != reference[k] for k in ("rest_speed_m_s", "rest_hold_s")):
        raise ValueError("Stop criteria differ")

    comparison = []
    for s, r in zip(stock["measurements"], reference["measurements"], strict=True):
        if s["dt_s"] != r["dt_s"]:
            raise ValueError("Mismatched time steps")
        hs, hr = s["horizontal"], r["horizontal"]
        if not (hs["stopped"] and hr["stopped"]):
            raise ValueError(f"Slider did not stop at dt={s['dt_s']}; inspect the trial metrics")
        ideal = 1000 * hs["ideal_stop_distance_m"]
        if not hs["ideal_stop_distance_m"] == hr["ideal_stop_distance_m"]:
            raise ValueError("Analytical stopping distances differ")
        ds, dr = 1000 * s["incline"]["drift_m"], 1000 * r["incline"]["drift_m"]
        xs, xr = 1000 * hs["stop_distance_m"], 1000 * hr["stop_distance_m"]
        comparison.append({
            "dt_ms": 1000 * s["dt_s"], "stock_drift_mm": ds, "reference_drift_mm": dr,
            "absolute_drift_reduction_pct": 100 * (1 - abs(dr / ds)),
            "ideal_stop_mm": ideal, "stock_stop_mm": xs, "reference_stop_mm": xr,
            "stock_absolute_stop_error_mm": abs(xs - ideal),
            "reference_absolute_stop_error_mm": abs(xr - ideal),
            "change_in_absolute_stop_error_mm": abs(xr - ideal) - abs(xs - ideal),
            "stock_stop_s": hs["stop_time_s"], "reference_stop_s": hr["stop_time_s"],
        })
    return {"stock_metrics": str(stock_path.relative_to(batch)),
            "reference_metrics": str(reference_path.relative_to(batch)), "comparison": comparison}


if __name__ == "__main__":
    batch = Path(sys.argv[1])
    report = json.dumps(compare(batch), indent=2, allow_nan=False) + "\n"
    (batch / "comparison.json").write_text(report)
    print(report)
