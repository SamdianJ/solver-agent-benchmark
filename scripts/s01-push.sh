#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs
batch=$(mktemp -d "runs/s01-push-$(date +%Y%m%d-%H%M%S)-XXXX")
stock=tasks/s01-contact-friction
gain="$batch/s01-gain400"
quartic="$batch/s01-quartic"
cp -R "$stock" "$gain"
python3 - "$gain/environment/baseline.py" <<'PY'
from pathlib import Path
import sys

p = Path(sys.argv[1])
old = p.read_text()
if old.count("\nKF = 100.0\n") != 1:
    raise ValueError("Expected the stock material gain")
p.write_text(old.replace("\nKF = 100.0\n", "\nKF = 400.0\n"))
PY
bash references/s01-contact-friction/prepare.sh "$quartic"
bash scripts/harbor.sh lint --select ALL "$stock" "$gain" "$quartic"
run_trial() {
    bash scripts/harbor.sh run -p "$1" -a "$2" -e docker -n 1 --jobs-dir "$batch" --job-name "$3" --quiet
    python3 - "$batch/$3" <<'PY'
import json
import sys
from pathlib import Path

job = Path(sys.argv[1])
trial_file, = job.glob("*/result.json")
trial = json.loads(trial_file.read_text())
if (trial["exception_info"] or not trial["reward_valid"] or trial["verifier_result"]["rewards"]["reward"] != 1
        or trial["verifier_environment_mode"] != "separate"
        or not (trial_file.parent/"verifier/push_metrics.json").is_file()):
    raise SystemExit(f"Incomplete push trial in {job}")
PY
}
run_trial "$stock" nop stock
run_trial "$gain" nop gain400
run_trial "$quartic" oracle quartic
python3 scripts/compare-s01-push.py "$batch"
