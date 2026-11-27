"""Re-score a local S01 Harbor trial from its frozen source and archived trajectories."""
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tasks/S01/tests"))
from score import aggregate, measure


def verify(trial):
    result = json.loads((trial/"result.json").read_text())
    logs = trial/"verifier"
    reported = json.loads((logs/"score.json").read_text())
    if result["exception_info"] or not result["reward_valid"] or result["verifier_environment_mode"] != "separate":
        raise ValueError("Invalid Harbor trial")
    source = trial/"artifacts/submission/source.json"
    if hashlib.sha256(source.read_bytes()).hexdigest() != reported["submission_sha256"]:
        raise ValueError("Frozen source digest mismatch")
    if reported["hard_failures"] or len(reported["cases"]) != 4:
        raise ValueError("Expected a completed four-case calibration run")
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for record in reported["cases"]:
            dt = record["dt_s"]
            for name in ("incline", "horizontal", "push"):
                compressed = logs/f'{record["case"]}-{dt:.12g}-{name}.csv.gz'
                with gzip.open(compressed, "rb") as src, (folder/f"{name}.csv").open("wb") as dest:
                    shutil.copyfileobj(src, dest)
            measured = measure(folder, record["parameters"], dt)
            if any(record[k] != value for k, value in measured.items()):
                raise ValueError(f'Archived metrics do not reproduce in {record["case"]} at {dt}')
            measured["partition"] = record["partition"]
            rows.append(measured)
    reward, parts, gate = aggregate(rows)
    if (parts != reported["subscores"] or gate != reported["dynamic_gate_passed"]
            or reward != reported["reward"]
            or not math.isclose(reward, result["verifier_result"]["rewards"]["reward"], abs_tol=1e-8)):
        raise ValueError("Reward mismatch")
    print(f'{trial.name}: {reward:.8f} (seed {reported["seed"]}, {len(rows)} cases)')


if __name__ == "__main__":
    for path in sys.argv[1:]:
        verify(Path(path))
