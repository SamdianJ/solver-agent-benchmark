"""Replay and score S05 outside Docker, optionally after applying a patch to a copy of Newton.

Run on a machine with an NVIDIA GPU, with a Python that has the pinned S05 stack
(tasks/S05/environment/requirements.lock):

    python scripts/verify-s05-local.py --out runs/s05-local/stock
    python scripts/verify-s05-local.py --patch results/S05/controls/reference.patch --out runs/s05-local/reference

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
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
TASK = Path(__file__).resolve().parents[1] / "tasks/S05"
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
    start = time.monotonic()
    nonce = secrets.token_hex(16)
    read_end, write_end = os.pipe()
    os.write(write_end, nonce.encode())
    os.close(write_end)
    with log.open("wb") as stream:
        subprocess.run([sys.executable, str(TASK / "environment/scenes.py"), "--case", str(case_file),
                        "--out", str(folder), "--nonce-fd", str(read_end)], stdout=stream, stderr=subprocess.STDOUT,
                       stdin=subprocess.DEVNULL, env=env, pass_fds=[read_end], check=False)
    os.close(read_end)
    elapsed = time.monotonic() - start
    digests = {}
    for line in log.read_text(errors="replace").splitlines():
        match = re.fullmatch(rf"S05-DIGEST {nonce} (\S+) ([0-9a-f]{{64}})", line.strip())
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
    return rows, elapsed


def main():
    for shared in ("scenes.py", "neutralize_docs.py", "requirements.lock", "docker-compose.yaml"):
        if (TASK / "environment" / shared).read_bytes() != (TASK / "tests" / shared).read_bytes():
            raise SystemExit(f"Agent and verifier have different {shared}")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--patch", type=Path, help="unified diff against Newton 1.8.0 (paths newton/...)")
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--holdout-only", action="store_true", help="skip the public case (seed scans)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    report = {"task_id": "S05", "seed": args.seed, "patch": str(args.patch) if args.patch else None,
              "hard_failures": [], "reward": 0.0, "scenes": [], "replay_s": {}}
    stock = Path(importlib.util.find_spec("newton").origin).parent / "_src/geometry"
    with tempfile.TemporaryDirectory(prefix="s05-newton-") as tmp:
        if args.patch:
            package = newton_copy(args.patch.resolve(), Path(tmp))
            env["PYTHONPATH"] = str(package.parent)
        else:
            package = Path(importlib.util.find_spec("newton").origin).parent
        try:
            submitted = {path.name: path.read_text() for path in (package / "_src/geometry").glob("*.py")}
            for name, text in sorted(submitted.items()):
                original = stock / name
                base = original.read_text() if original.is_file() else None
                if text != base:
                    audit(f"geometry/{name}", text, base, stock, submitted)
        except ValueError as error:
            report["hard_failures"].append(str(error))
        if not report["hard_failures"]:
            cases = [holdout_case(args.seed)] if args.holdout_only else [public_case(), holdout_case(args.seed)]
            for case in cases:
                rows, elapsed = replay(case, args.out, env, report["hard_failures"])
                report["scenes"] += rows
                report["replay_s"][case["name"]] = round(elapsed, 1)
    if not report["hard_failures"] and not args.holdout_only:
        report["reward"], report["subscores"] = aggregate(report["scenes"])
    elif args.holdout_only and not report["hard_failures"]:
        # Same weighting as score.aggregate: guided and free scenes count half each.
        groups = {g: float(np.mean([r["score"] for r in report["scenes"] if r["group"] == g])) for g in ("guided", "free")}
        report["holdout_subscores"] = {**groups, "score": 0.5 * (groups["guided"] + groups["free"])}
        report["holdout_score"] = report["holdout_subscores"]["score"]
    (args.out / "score.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"S05 local reward {report['reward']:.4f}, holdout {report.get('holdout_score', '-')}, "
          f"hard failures {report['hard_failures']}")


if __name__ == "__main__":
    main()
