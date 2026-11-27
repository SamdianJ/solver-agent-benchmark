"""Install only the frozen solver sources, replay physics, and publish a terminal reward."""
import gzip
import hashlib
import json
import math
import os
import random
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, "/tests")
from score import aggregate, measure, WEIGHTS

LOG = Path("/logs/verifier")
BASE = Path("/work/newton/_src/solvers")


def install(snapshot):
    if not snapshot.is_file() or snapshot.is_symlink() or snapshot.stat().st_size > 4_000_000:
        raise ValueError("Missing or oversized source submission")
    raw = snapshot.read_bytes()
    sources = json.loads(raw)
    expected = {str(p.relative_to(BASE)) for p in (BASE/"semi_implicit").glob("*.py")}
    expected.add("featherstone/solver_featherstone.py")
    if not isinstance(sources, dict) or not expected <= sources.keys() or len(sources) > 64:
        raise ValueError("Incomplete solver submission")
    for name, content in sources.items():
        if not (re.fullmatch(r"semi_implicit/[A-Za-z_]\w*\.py", name) or name == "featherstone/solver_featherstone.py"):
            raise ValueError("Unexpected solver source path")
        if not isinstance(content, str):
            raise ValueError("Expected text source")
    for name, content in sources.items():
        (BASE/name).write_text(content, encoding="utf-8")
    return hashlib.sha256(raw).hexdigest()


def cases(seed):
    yield "public", {"mu": .5, "mass": 1., "angle": 10., "speed": 2.}, [.0005, .00025]
    rng = random.Random(seed)
    for i, dt in enumerate((1/3000, .0002), 1):
        mu = round(rng.uniform(.35, .65), 3)
        yield f"holdout-{i}", {"mu": mu, "mass": round(rng.uniform(.8, 1.5), 3),
              "angle": round(math.degrees(math.atan(mu)) * rng.uniform(.3, .65), 2),
              "speed": round(rng.uniform(1.3, 2.1), 2)}, [dt]


def child_limits():
    resource.setrlimit(resource.RLIMIT_FSIZE, (32_000_000, 32_000_000))


def evaluate(name, case, steps, output):
    from pwd import getpwnam
    account = getpwnam("solver")
    output.mkdir()
    os.chown(output, account.pw_uid, account.pw_gid)
    command = [sys.executable, "/opt/s01/scenes.py", "--out", str(output), "--dt", *map(str, steps)]
    for key, value in case.items():
        command.extend([f"--{key}", str(value)])
    env = {"HOME": account.pw_dir, "PATH": "/usr/local/bin:/usr/bin:/bin", "PYTHONPATH": "/work",
           "OPENBLAS_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    with (LOG/f"{name}.log").open("wb") as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, cwd=output, env=env, timeout=240,
                       user=account.pw_uid, group=account.pw_gid, extra_groups=[], preexec_fn=child_limits,
                       check=True)
    results = []
    for dt in steps:
        folder = output/format(dt, ".12g")
        if folder.is_symlink() or not folder.is_dir():
            raise ValueError("Invalid replay directory")
        row = measure(folder, case, dt)
        row.update({"case": name, "partition": "public" if name == "public" else "holdout", "parameters": case})
        results.append(row)
        for scene in ("incline", "horizontal", "push"):
            filename = f"{name}-{dt:.12g}-{scene}.csv.gz"
            with (folder/f"{scene}.csv").open("rb") as src, gzip.open(LOG/filename, "wb", compresslevel=3) as dst:
                shutil.copyfileobj(src, dst)
    return results


def main():
    LOG.mkdir(parents=True, exist_ok=True)
    for directory in (Path("/tests"), LOG.parent, LOG):
        directory.chmod(0o700)
    start = time.monotonic()
    seed = int(os.environ.get("S01_SEED", "20261127"))
    report = {"task_id":"S01", "version":"1.0.0", "seed":seed, "weights":WEIGHTS,
              "reward":0., "hard_failures":[], "cases":[]}
    try:
        report["submission_sha256"] = install(Path("/submission/source.json"))
        with tempfile.TemporaryDirectory(prefix="s01-replay-") as tmp:
            work = Path(tmp)
            work.chmod(0o711)
            for name, case, steps in cases(seed):
                report["cases"].extend(evaluate(name, case, steps, work/name))
        report["reward"], report["subscores"], report["dynamic_gate_passed"] = aggregate(report["cases"])
    except (ValueError, OSError, KeyError, subprocess.SubprocessError) as error:
        report["hard_failures"].append(str(error)[:600])
    report["elapsed_s"] = round(time.monotonic()-start, 3)
    (LOG/"score.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    (LOG/"reward.txt").write_text(f'{report["reward"]:.8f}\n')
    print(f'S01 reward {report["reward"]:.8f}, hard failures {report["hard_failures"]}')


if __name__ == "__main__":
    main()
