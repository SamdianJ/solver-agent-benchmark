#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs
batch=${S01_BATCH:-$(mktemp -d "runs/s01-history-$(date +%Y%m%d-%H%M%S)-XXXX")}
variants=("$@")
if (( ${#variants[@]} == 0 )); then variants=(stock gain400 quartic history); fi
for variant in "${variants[@]}"; do
    if ! compgen -G "$batch/$variant/*/result.json" >/dev/null; then
        task="$batch/s01-matched-$variant"
        bash references/s01-contact-history/prepare.sh "$task" "$variant"
        bash scripts/harbor.sh lint --select ALL "$task"
        agent=nop
        if [[ "$variant" == quartic || "$variant" == history ]]; then agent=oracle; fi
        bash scripts/harbor.sh run -p "$task" -a "$agent" -e docker -n 1 --jobs-dir "$batch" --job-name "$variant" --quiet
    fi
    python3 - "$batch/$variant" <<'PY'
import json
import sys
from pathlib import Path
result, = Path(sys.argv[1]).glob("*/result.json")
trial = json.loads(result.read_text())
if (trial["exception_info"] or not trial["reward_valid"] or trial["verifier_result"]["rewards"]["reward"] != 1
        or trial["verifier_environment_mode"] != "separate" or not (result.parent/"verifier/push_metrics.json").exists()):
    raise SystemExit(f"Invalid trial {result}")
PY
done
complete=1
for variant in stock gain400 quartic history; do
    if ! compgen -G "$batch/$variant/*/result.json" >/dev/null; then complete=0; fi
done
if (( complete )); then python3 scripts/compare-s01-history.py "$batch"; fi
echo "$batch"
