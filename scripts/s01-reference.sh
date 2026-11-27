#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs
batch=$(mktemp -d "runs/s01-reference-$(date +%Y%m%d-%H%M%S)-XXXX")
ref=references/s01-contact-friction
stock=tasks/s01-contact-friction
candidate="$batch/s01-contact-friction-reference"
bash "$ref/prepare.sh" "$candidate"
bash scripts/harbor.sh lint --select ALL "$stock" "$candidate"
bash scripts/harbor.sh run -p "$stock" -a nop -e docker -n 1 --jobs-dir "$batch" --job-name stock --quiet
bash scripts/harbor.sh run -p "$candidate" -a oracle -e docker -n 1 --jobs-dir "$batch" --job-name reference --quiet
python3 "$ref/compare.py" "$batch"
