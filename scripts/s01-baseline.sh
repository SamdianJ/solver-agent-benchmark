#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
task=tasks/s01-contact-friction
mkdir -p runs
batch=$(mktemp -d "runs/s01-$(date +%Y%m%d-%H%M%S)-XXXX")
bash scripts/harbor.sh lint --select ALL "$task"
bash scripts/harbor.sh run -p "$task" -a nop -e docker -n 1 --jobs-dir "$batch" --job-name baseline --quiet
python3 - "$batch/baseline" <<'PY'
import json
import sys
from pathlib import Path

job = Path(sys.argv[1])
stats = json.loads((job / "result.json").read_text())["stats"]
if stats["n_completed_trials"] != 1 or stats["n_errored_trials"] != 0:
    raise SystemExit(f"Baseline failed. Inspect {job}")
trial_path, = job.glob("*/result.json")
trial = json.loads(trial_path.read_text())
if not trial["reward_valid"] or trial["verifier_result"]["rewards"]["reward"] != 1:
    raise SystemExit(f"Invalid baseline collection in {trial_path}")
metrics = trial_path.parent / "verifier" / "metrics.json"
print(metrics)
print(metrics.read_text())
PY
