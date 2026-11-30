"""Replay and score S04 outside Docker, optionally after applying a patch to a copy of Newton.

Run with a Python that has the pinned S04 stack (tasks/S04/environment/requirements.lock):

    python scripts/verify-s04-local.py --out runs/s04-local/stock
    python scripts/verify-s04-local.py --patch results/S04/controls/reference.patch --out runs/s04-local/reference

It applies the verifier's own source audit, trace digests, holdout case and metrics
(tests/grade.py, tests/score.py), but the submission runs in this process's environment,
not in the isolated container.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
TASK = Path(__file__).resolve().parents[1] / "tasks/S04"
sys.path[:0] = [str(TASK / "tests"), str(TASK / "environment")]
from grade import audit, holdout_case  # noqa: E402
from scenes import public_case  # noqa: E402
from score import aggregate, measure  # noqa: E402


def newton_copy(patch, workdir):
    source = Path(importlib.util.find_spec("newton").origin).parent
    shutil.copytree(source, workdir / "newton", ignore=shutil.ignore_patterns("__pycache__"))
    with open(patch, "rb") as stream:
        subprocess.run(["patch", "-p1", "--batch", "--quiet"], stdin=stream, cwd=workdir, check=True)
    return workdir / "newton"


def replay(case, out, env, failures):
    case_file = out / f"{case['name']}.json"
    case_file.write_text(json.dumps(case))
    folder = out / case["name"]
    log = out / f"{case['name']}.log"
    with log.open("wb") as stream:
        subprocess.run([sys.executable, str(TASK / "environment/scenes.py"), "--case", str(case_file),
                        "--out", str(folder)], stdout=stream, stderr=subprocess.STDOUT, env=env, check=False)
    digests = {}
    for line in log.read_text(errors="replace").splitlines():
        match = re.fullmatch(r"S04-DIGEST (\S+) ([0-9a-f]{64})", line.strip())
        if match:
            digests.setdefault(match[1], match[2])
    rows = []
    for scene in case["scenes"]:
        path = folder / f"{scene['id']}.npz"
        try:
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digests.get(scene["id"]):
                raise ValueError(f"{scene['id']}: missing replay or changed after it was written")
            with np.load(path, allow_pickle=False) as trace:
                row = measure(trace, scene)
            row["partition"] = case["name"]
            rows.append(row)
        except Exception as error:  # noqa: BLE001 - every failure is recorded per scene
            failures.append(f"{case['name']}/{scene['id']}: {error}")
    return rows


def main():
    for shared in ("scenes.py", "requirements.lock", "docker-compose.yaml"):
        if (TASK / "environment" / shared).read_bytes() != (TASK / "tests" / shared).read_bytes():
            raise SystemExit(f"Agent and verifier have different {shared}")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--patch", type=Path, help="unified diff against Newton 1.8.0 (paths newton/...)")
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OPENBLAS_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    report = {"task_id": "S04", "seed": args.seed, "patch": str(args.patch) if args.patch else None,
              "hard_failures": [], "reward": 0.0, "scenes": []}
    with tempfile.TemporaryDirectory(prefix="s04-newton-") as tmp:
        if args.patch:
            package = newton_copy(args.patch.resolve(), Path(tmp))
            env["PYTHONPATH"] = str(package.parent)
        else:
            package = Path(importlib.util.find_spec("newton").origin).parent
        try:
            for path in sorted((package / "_src/solvers/vbd").glob("*.py")):
                audit(f"vbd/{path.name}", path.read_text())
        except ValueError as error:
            report["hard_failures"].append(str(error))
        if not report["hard_failures"]:
            for case in (public_case(), holdout_case(args.seed)):
                report["scenes"] += replay(case, args.out, env, report["hard_failures"])
    if not report["hard_failures"]:
        report["reward"], report["subscores"], report["regression_gate_passed"] = aggregate(report["scenes"])
    (args.out / "score.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"S04 local reward {report['reward']:.4f}, hard failures {report['hard_failures']}")


if __name__ == "__main__":
    main()
