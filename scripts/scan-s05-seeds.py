"""Scan S05 holdout seeds for several submissions with scripts/verify-s05-local.py (GPU, serial).

    python scripts/scan-s05-seeds.py --out runs/s05-scan reference:1-30 stock:1-10 samplingonly:1-10

Each argument is <control>:<first>-<last>; "stock" means no patch, any other name is
results/S05/controls/<name>.patch. Writes <out>/seed-scan.json with the per-seed holdout scores
and the per-scene metrics.
"""
import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("score", "offset_p2p_um", "normal_speed_rms_mm_s", "offset_mean_um", "tangent_error_um",
           "angular_speed_rms_rad_s", "turn_max_mrad")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("variants", nargs="+")
    args = parser.parse_args()
    result = {"note": "Holdout partition only (verify-s05-local.py --holdout-only); see results/S05/README.md "
                      "for the stack and the GPU", "variants": {}}
    for spec in args.variants:
        name, seeds = spec.split(":")
        first, last = map(int, seeds.split("-"))
        runs = []
        for seed in range(first, last + 1):
            out = args.out / name / str(seed)
            command = [sys.executable, str(ROOT / "scripts/verify-s05-local.py"), "--holdout-only", "--seed", str(seed),
                       "--out", str(out)]
            if name != "stock":
                command += ["--patch", str(ROOT / f"results/S05/controls/{name}.patch")]
            subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            report = json.loads((out / "score.json").read_text())
            runs.append({"seed": seed, "holdout_score": report.get("holdout_score", 0.0),
                         "holdout_subscores": report.get("holdout_subscores"),
                         "hard_failures": report["hard_failures"],
                         "scenes": {r["id"]: {k: r[k] for k in METRICS if k in r} for r in report["scenes"]}})
            print(f"{name} seed {seed}: {runs[-1]['holdout_score']:.4f} {report['hard_failures'][:1]}", flush=True)
        scores = [r["holdout_score"] for r in runs]
        result["variants"][name] = {"seeds": len(runs), "min": min(scores), "median": statistics.median(scores),
                                    "max": max(scores), "hard_failure_seeds": sum(bool(r["hard_failures"]) for r in runs),
                                    "runs": runs}
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "seed-scan.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
