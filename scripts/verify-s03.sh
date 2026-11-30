#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs
batch=$(mktemp -d "runs/s03-rollback-$(date +%Y%m%d-%H%M%S)-XXXX")
echo "Harbor jobs: $batch"
(cd tasks/S03/environment && sha256sum -c ../tests/public.sha256)
cmp tasks/S03/{environment,tests}/requirements.lock
bash scripts/harbor.sh lint --select ALL tasks/S03
for variant in nop oracle kinematics_only kinematics_clock; do
    task=tasks/S03
    agent=$variant
    if [[ $variant == kinematics_* ]]; then
        task="$batch/control-tasks/$variant/S03"
        mkdir -p "$(dirname "$task")"
        cp -R tasks/S03 "$task"
        cp "results/S03/controls/$variant.py" "$task/solution/stepper.py"
        agent=oracle
    fi
    bash scripts/harbor.sh run --yes -p "$task" -e docker -a "$agent" -n 1 \
        --jobs-dir "$batch" --job-name "$variant" --quiet
    python3 - "$batch/$variant" <<'PY'
import json
from pathlib import Path
import sys

job = Path(sys.argv[1])
stats = json.loads((job / "result.json").read_text())["stats"]
assert (stats["n_completed_trials"], stats["n_errored_trials"]) == (1, 0), job
result, = job.glob("*/result.json")
trial = json.loads(result.read_text())
assert trial["reward_valid"] and trial["verifier_environment_mode"] == "separate", job
folder = result.parent / "verifier"
score = json.loads((folder / "score.json").read_text())
assert "error" not in score and len(score["cases"]) == 6, score
assert abs(score["reward"] - trial["verifier_result"]["rewards"]["reward"]) < 1e-8
assert abs(score["reward"] - float((folder / "reward.txt").read_text())) < 1e-8
print(job.name, score["reward"], "success", score["success"], flush=True)
PY
done
python3 - "$batch" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
controls = ("kinematics_only", "kinematics_clock")
sources = {"nop": "tasks/S03/environment/starter/stepper.py", "oracle": "tasks/S03/solution/stepper.py"}
sources.update({name: f"results/S03/controls/{name}.py" for name in controls})
runs = {}
for name, source in sources.items():
    path, = (root / name).glob("*/verifier/score.json")
    row = json.loads(path.read_text())
    assert row["source_sha256"] == hashlib.sha256(Path(source).read_bytes()).hexdigest()
    runs[name] = row
assert runs["oracle"]["success"] and runs["oracle"]["reward"] == 1
assert all(not runs[name]["success"] for name in ("nop", *controls))
assert runs["nop"]["reward"] < runs["kinematics_only"]["reward"] < runs["kinematics_clock"]["reward"] < 1
for split in ("public", "holdout"):
    for n in sources:
        assert runs[n]["cases"][split + "-accept"]["success"]
    for kind in ("one", "two"):
        label = split + "-" + kind
        for name in controls:
            row = runs[name]["cases"][label]
            assert row["contract"] and row["subscores"]["kinematics"] == 1
            assert row["errors"]["slip_m"] > 0 and row["errors"]["impulse_Ns"] > 0
        assert runs["kinematics_only"]["cases"][label]["errors"]["clock_s"] > 0
        assert runs["kinematics_clock"]["cases"][label]["errors"]["clock_s"] == 0
print("Verified four distinct submissions and the contact-history ablation:", root)
PY
