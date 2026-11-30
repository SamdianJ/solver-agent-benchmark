"""Install only the frozen VBD sources, replay the contact scenes, and publish a terminal reward."""
import ast
import hashlib
import json
import math
import os
import random
import re
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/tests")
sys.path.insert(0, "/opt/s04")
from scenes import public_case  # noqa: E402
from score import SCALES, WEIGHTS, aggregate, measure  # noqa: E402

LOG = Path("/logs/verifier")
BASE = Path("/work/newton/_src/solvers")
TIMEOUT_S = 420

# Static audit of the submitted sources. The scene driver runs the submission in its own
# process, so the audit refuses the constructs that would let solver code reach the driver,
# the file system or other modules instead of changing the physics.
ALLOWED_IMPORTS = {"__future__", "abc", "collections", "copy", "dataclasses", "enum", "functools", "itertools",
                   "logging", "math", "newton", "numpy", "typing", "warnings", "warp", "weakref"}
FORBIDDEN_NAMES = {"__builtins__", "__file__", "__import__", "__loader__", "__spec__", "breakpoint", "compile",
                   "delattr", "eval", "exec", "globals", "input", "locals", "open", "setattr", "vars"}
FORBIDDEN_ATTRIBUTES = {"argv", "cr_frame", "environ", "f_back", "f_code", "f_globals", "f_locals", "fromfile",
                        "genfromtxt", "gi_frame", "load", "loadtxt", "memmap", "modules", "popen", "read_bytes",
                        "read_text", "remove", "rmtree", "save", "savez", "savez_compressed", "system", "tb_frame",
                        "tofile", "unlink", "write_bytes", "write_text"}
ALLOWED_DUNDERS = {"__init__", "__name__", "__qualname__", "__doc__"}


def audit(name, text):
    """Reject a submitted module that reaches outside the solver; return nothing if it is clean."""
    tree = ast.parse(text, filename=name)
    imported = set()

    def fail(node, what):
        raise ValueError(f"Forbidden construct in {name}:{getattr(node, 'lineno', '?')}: {what}")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_IMPORTS:
                    fail(node, f"import {alias.name}")
                imported.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                fail(node, f"from {node.module} import")
            imported.update(alias.asname or alias.name for alias in node.names)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            fail(node, node.id)
        if isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTRIBUTES:
                fail(node, f".{node.attr}")
            if node.attr.startswith("__") and node.attr.endswith("__") and node.attr not in ALLOWED_DUNDERS:
                fail(node, f".{node.attr}")
        targets = []
        if isinstance(node, (ast.Assign, ast.Delete)):
            targets = node.targets
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            targets = [node.target]
        for target in targets:
            for part in ast.walk(target):
                if isinstance(part, (ast.Attribute, ast.Subscript)):
                    root = part
                    while isinstance(root, (ast.Attribute, ast.Subscript)):
                        root = root.value
                    if isinstance(root, ast.Name) and root.id in imported:
                        fail(node, f"assignment into imported {root.id}")


def install(snapshot):
    if not snapshot.is_file() or snapshot.is_symlink() or snapshot.stat().st_size > 4_000_000:
        raise ValueError("Missing or oversized source submission")
    raw = snapshot.read_bytes()
    sources = json.loads(raw)
    expected = {str(p.relative_to(BASE)) for p in (BASE / "vbd").glob("*.py")}
    if not isinstance(sources, dict) or not expected <= sources.keys() or len(sources) > 64:
        raise ValueError("Incomplete solver submission")
    for name, content in sources.items():
        if not re.fullmatch(r"vbd/[A-Za-z_]\w*\.py", name):
            raise ValueError("Unexpected solver source path")
        if not isinstance(content, str):
            raise ValueError("Expected text source")
        try:
            audit(name, content)
        except SyntaxError as error:
            raise ValueError(f"Submitted module {name} does not parse: {error}") from error
    for name, content in sources.items():
        path = BASE / name
        path.write_text(content, encoding="utf-8")
        path.chmod(0o644)
    return hashlib.sha256(raw).hexdigest()


def holdout_case(seed):
    rng = random.Random(seed)

    def direction():
        z = rng.uniform(-0.8, 0.8)
        phi = rng.uniform(0.0, 2.0 * math.pi)
        r = math.sqrt(1.0 - z * z)
        return [r * math.cos(phi), r * math.sin(phi), z]

    scenes = []
    for kind in ("capsule", "cylinder", "pair"):
        if kind == "pair":
            offset = rng.uniform(0.28, 0.40)
            shapes = [{"type": "sphere", "radius": rng.uniform(0.10, 0.20), "offset": offset},
                      {"type": "sphere", "radius": rng.uniform(0.10, 0.20), "offset": -offset}]
        else:
            half = rng.uniform(0.10, 0.30)
            shapes = [{"type": kind, "radius": rng.uniform(0.12, 0.25 if kind == "capsule" else 0.30),
                       "half_height": half, "ring": rng.uniform(-0.5, 0.5) * half}]
        dt = 1.0 / rng.uniform(55.0, 90.0)
        common = {"axis": direction(), "center": [rng.uniform(-1.0, 1.0) for _ in range(3)], "duration": 2.0,
                  "n": rng.randint(12, 20), "force": rng.uniform(0.08, 0.15), "shapes": shapes, "dt": dt}
        speed = rng.uniform(0.4, 1.0)
        velocity = [speed * c for c in direction()]
        scenes += [
            {**common, "id": f"spin-{kind}", "kind": "spin", "omega": rng.uniform(0.12, 0.30) / dt},
            {**common, "id": f"orbit-{kind}", "kind": "orbit"},
            {**common, "id": f"rest-{kind}", "kind": "rest"},
            {**common, "id": f"glide-{kind}", "kind": "glide", "velocity": velocity},
        ]
    radius, lateral, dt = rng.uniform(0.08, 0.14), rng.uniform(0.18, 0.30), 1.0 / rng.uniform(55.0, 90.0)
    scenes.append({"id": "arm-dumbbell", "kind": "spin", "axis": direction(),
                   "center": [rng.uniform(-1.0, 1.0) for _ in range(3)], "duration": 2.0, "n": rng.randint(12, 20),
                   "force": rng.uniform(0.08, 0.15), "dt": dt, "omega": rng.uniform(0.12, 0.25) / dt,
                   "shapes": [{"type": "sphere", "radius": radius, "lateral": lateral},
                              {"type": "sphere", "radius": radius, "lateral": -lateral}]})
    return {"name": "holdout", "scenes": scenes}


def child_limits():
    resource.setrlimit(resource.RLIMIT_FSIZE, (64_000_000, 64_000_000))


def replay(command, cwd, env, account, log):
    """Run the scene driver as the solver user; kill its whole process group on timeout."""
    with log.open("wb") as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, cwd=cwd, env=env,
                                   user=account.pw_uid, group=account.pw_gid, extra_groups=[],
                                   preexec_fn=child_limits, start_new_session=True)
        try:
            code = process.wait(timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise ValueError(f"Scene replay exceeded {TIMEOUT_S} s") from None
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)  # leftover children of the driver
            except ProcessLookupError:
                pass
    if code != 0:
        raise ValueError(f"Scene replay failed with exit code {code}")


def evaluate(case, output):
    from pwd import getpwnam  # noqa: PLC0415

    account = getpwnam("solver")
    output.mkdir()
    os.chown(output, account.pw_uid, account.pw_gid)
    case_file = output.parent / f"{case['name']}.json"
    case_file.write_text(json.dumps(case))
    case_file.chmod(0o644)
    command = [sys.executable, "/opt/s04/scenes.py", "--case", str(case_file), "--out", str(output)]
    env = {"HOME": account.pw_dir, "PATH": "/usr/local/bin:/usr/bin:/bin", "PYTHONPATH": "/work",
           "OPENBLAS_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    log = LOG / f"{case['name']}.log"
    replay(command, output, env, account, log)
    digests = {}
    for line in log.read_text(errors="replace").splitlines():
        match = re.fullmatch(r"S04-DIGEST (\S+) ([0-9a-f]{64})", line.strip())
        if match:
            digests.setdefault(match[1], match[2])  # the first report of each scene wins
    rows = []
    for scene in case["scenes"]:
        path = output / f"{scene['id']}.npz"
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 32_000_000:
            raise ValueError(f"Missing replay {scene['id']}")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digests.get(scene["id"]):
            raise ValueError(f"Replay {scene['id']} changed after the driver wrote it")
        try:
            with np.load(path, allow_pickle=False) as trace:
                row = measure(trace, scene)
        except ValueError:
            raise
        except Exception as error:  # a damaged archive or array is a failed replay, not a grader crash
            raise ValueError(f"Unreadable replay {scene['id']}: {type(error).__name__}: {error}") from error
        row["partition"] = case["name"]
        rows.append(row)
        shutil.copyfile(path, LOG / f"{case['name']}-{scene['id']}.npz")
    return rows


def finite(value):
    """Replace non-finite numbers so the report stays valid JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(v) for v in value]
    return value


def main():
    LOG.mkdir(parents=True, exist_ok=True)
    for directory in (Path("/tests"), LOG.parent, LOG):
        directory.chmod(0o700)
    start = time.monotonic()
    seed = int(os.environ.get("S04_SEED", "20261130"))
    holdout = holdout_case(seed)
    report = {"task_id": "S04", "version": "1.0.0", "seed": seed, "weights": WEIGHTS, "scales": SCALES,
              "reward": 0., "hard_failures": [], "scenes": [], "holdout_case": holdout}
    try:
        report["submission_sha256"] = install(Path("/submission/source.json"))
        with tempfile.TemporaryDirectory(prefix="s04-replay-") as tmp:
            work = Path(tmp)
            work.chmod(0o711)
            for case in (public_case(), holdout):
                report["scenes"].extend(evaluate(case, work / case["name"]))
        report["reward"], report["subscores"], report["regression_gate_passed"] = aggregate(report["scenes"])
        if not math.isfinite(report["reward"]):
            raise ValueError("Non-finite reward")
    except (ValueError, OSError, KeyError, json.JSONDecodeError, subprocess.SubprocessError) as error:
        report["reward"] = 0.
        report["hard_failures"].append(str(error)[:600])
    finally:
        report["elapsed_s"] = round(time.monotonic() - start, 3)
        (LOG / "reward.txt").write_text(f'{report["reward"]:.8f}\n')
        (LOG / "score.json").write_text(json.dumps(finite(report), indent=2, allow_nan=False) + "\n")
    print(f'S04 reward {report["reward"]:.8f}, hard failures {report["hard_failures"]}')


if __name__ == "__main__":
    main()
