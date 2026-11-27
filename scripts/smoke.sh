#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
task=tasks/environment-smoke
mkdir -p runs
batch=$(mktemp -d "runs/smoke-$(date +%Y%m%d-%H%M%S)-XXXX")
bash scripts/harbor.sh lint --select ALL "$task"

for agent in oracle nop; do
    bash scripts/harbor.sh run -p "$task" -a "$agent" -e docker -n 1 \
        --jobs-dir "$batch" --job-name "$agent" --quiet
    python3 - "$batch/$agent" "$agent" <<'PY'
import json
import sys
from pathlib import Path

job, agent = Path(sys.argv[1]), sys.argv[2]
expected = {"oracle": 1, "nop": 0}[agent]
stats = json.loads((job / "result.json").read_text())["stats"]
if stats["n_completed_trials"] != 1 or stats["n_errored_trials"] != 0:
    raise SystemExit(f"{agent}: trial did not finish cleanly, see {job}")
trial_path, = job.glob("*/result.json")
trial = json.loads(trial_path.read_text())
if not trial["reward_valid"] or trial["verifier_environment_mode"] != "separate":
    raise SystemExit(f"{agent}: invalid verifier result in {trial_path}")
reward = trial["verifier_result"]["rewards"]["reward"]
recorded = float((trial_path.parent / "verifier" / "reward.txt").read_text())
if recorded != expected or reward != expected:
    raise SystemExit(f"{agent}: expected {expected}, got file={recorded}, runner={reward}")
print(f"{agent}: reward={reward:g}, result={trial_path}")
PY
done
