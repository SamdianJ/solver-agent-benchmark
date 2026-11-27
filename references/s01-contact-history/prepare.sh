#!/usr/bin/env bash
set -euo pipefail
project=$(cd "$(dirname "$0")/../.." && pwd)
ref="$project/references/s01-contact-history"
dest=${1:?Pass a new task directory}
variant=${2:?Pass stock, gain400, quartic or history}
case "$variant" in
    quartic) bash "$project/references/s01-contact-friction/prepare.sh" "$dest" ;;
    stock|gain400|history)
        mkdir "$dest"
        cp -R "$project/tasks/s01-contact-friction/." "$dest/"
        if [[ "$variant" == gain400 ]]; then
            sed -i 's/^KF = 100.0$/KF = 400.0/' "$dest/environment/baseline.py"
        elif [[ "$variant" == history ]]; then
            cp -R "$ref/solution" "$dest/"
            cp "$ref/test.sh" "$dest/tests/test.sh"
        fi
        ;;
    *) echo "Unknown variant: $variant" >&2; exit 2 ;;
esac
python3 - "$dest/environment" <<'PY'
from pathlib import Path
import sys

for name in ("baseline.py", "push.py"):
    p = Path(sys.argv[1]) / name
    src = p.read_text()
    old = "newton.CollisionPipeline(model)"
    if src.count(old) != 1:
        raise ValueError(f"Unexpected pipeline in {p}")
    src = src.replace(old, 'newton.CollisionPipeline(model, contact_matching="latest", contact_matching_pos_threshold=0.002)')
    if name == "baseline.py":
        src = src.replace('"solver": "SolverSemiImplicit",', '"contact_matching": "latest", "match_distance_m": 0.002,\n        "solver": "SolverSemiImplicit",')
    p.write_text(src)
PY
if [[ "$variant" == history ]]; then
    python3 "$ref/instrument.py" "$dest/environment"
    printf '\nCOPY history_sources.sha256 /tests/\n' >> "$dest/tests/Dockerfile"
    cp "$ref/history_sources.sha256" "$dest/tests/"
fi
