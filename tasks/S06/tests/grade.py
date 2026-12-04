"""Install the submitted solver, replay every scene in an isolated process, and publish a reward.

The solver runs as the unprivileged "solver" user in its own process (host.py) and talks to this
recorder only through two pipes: one byte per step request, one .npz state frame per answer, read
with pickling disabled. It cannot reach this process, the output files or the scoring code.
"""
import ast
import hashlib
import io
import json
import math
import os
import re
import resource
import select
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import zlib
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/tests")
sys.path.insert(0, "/opt/s06")
import families  # noqa: E402
from rules import (DEAD_BANDS, EXPECT, SCALES, Bodies, aggregate, measure, quality, refinement_order,  # noqa: E402
                   refinement_quality, rerun_difference, scene_score)
from scene import load_scene  # noqa: E402
from variational import ContractError, Probe  # noqa: E402

LOG = Path("/logs/verifier")
SOLVER_DIR = Path("/work/solver")
PUBLIC = Path("/opt/s06/scenes/public")
# The holdout scenes are generated from this seed (tests/families.py): every scene family with its
# expectations, drawn fresh for a different seed.
HOLDOUT_SEED = int(os.environ.get("S06_HOLDOUT_SEED", "20261203"))
SCENE_TIMEOUT_S = 300  # stepping, including kernel compilation
PROBE_TIMEOUT_S = 240  # all potential() evaluations of one scene
PROBE_FRACTIONS = (0.15, 0.3, 0.5, 0.7, 0.9, 1.0)
MAX_FILES = 64
MAX_BYTES = 4_000_000
MAX_FRAME_BYTES = 64_000_000
STATE_KEYS = ("pos", "quat", "lin_vel", "ang_vel", "contact_force", "contact_torque", "pair_force", "converged",
              "solve_error")
# The solver must be its own: Newton's solvers and its collision pipeline are off limits, and
# so are ways around a static check of that.
FORBIDDEN_NAMES = {"CollisionPipeline", "solvers", "__import__", "importlib", "exec", "eval",
                   "SolverXPBD", "SolverVBD", "SolverMuJoCo", "SolverFeatherstone", "SolverSemiImplicit",
                   "SolverKamino", "SolverImplicitMPM", "SolverStyle3D"}


def scan(name, source):
    """Reject Newton solvers, the collision pipeline and dynamic imports in a submitted module."""
    tree = ast.parse(source, filename=name)
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [part for alias in node.names for part in alias.name.split(".")]
        elif isinstance(node, ast.ImportFrom):
            names = (node.module or "").split(".") + [alias.name for alias in node.names]
        elif isinstance(node, ast.Name):
            names = [node.id]
        elif isinstance(node, ast.Attribute):
            names = [node.attr]
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            names = re.findall(r"[A-Za-z_]\w*", node.value) if "solver" in node.value.lower() else []
            names = [n for n in names if n in FORBIDDEN_NAMES and n != "solvers"] + (
                ["solvers"] if re.search(r"newton[._/]+(?:_src[._/]+)?solvers", node.value) else [])
        bad = sorted(set(names) & FORBIDDEN_NAMES)
        if bad:
            raise ValueError(f"{name}:{getattr(node, 'lineno', 0)}: use of {bad[0]} is not allowed")


def install(snapshot):
    if not snapshot.is_file() or snapshot.is_symlink() or snapshot.stat().st_size > MAX_BYTES:
        raise ValueError("Missing or oversized solver submission")
    raw = snapshot.read_bytes()
    sources = json.loads(raw)
    if not isinstance(sources, dict) or "solver.py" not in sources or len(sources) > MAX_FILES:
        raise ValueError("Submission must contain solver.py and at most 64 files")
    for name, content in sources.items():
        if not re.fullmatch(r"(?:[A-Za-z_]\w*/)*[A-Za-z_]\w*\.py", name) or not isinstance(content, str):
            raise ValueError(f"Unexpected submitted file {name!r}")
        try:
            scan(name, content)
        except SyntaxError as error:
            raise ValueError(f"Submitted module {name} does not parse: {error}") from error
    if SOLVER_DIR.exists():
        shutil.rmtree(SOLVER_DIR)
    for name, content in sources.items():
        path = SOLVER_DIR / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    for path in [SOLVER_DIR, *SOLVER_DIR.rglob("*")]:
        path.chmod(0o755 if path.is_dir() else 0o644)
    return hashlib.sha256(raw).hexdigest(), sorted(sources)


def child_limits():
    resource.setrlimit(resource.RLIMIT_FSIZE, (2_000_000_000, 2_000_000_000))  # NVRTC temporary files


def kill_user(uid):
    """Kill every process of a user, including ones that left the host's process group."""
    for _ in range(3):
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                if entry.stat().st_uid == uid:
                    os.kill(int(entry.name), signal.SIGKILL)
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                pass
        time.sleep(0.2)


def read_exact(fd, n, deadline):
    chunks, remaining = [], n
    while remaining:
        left = deadline - time.monotonic()
        if left <= 0 or not select.select([fd], [], [], left)[0]:
            raise TimeoutError
        chunk = os.read(fd, min(remaining, 1 << 20))
        if not chunk:
            raise EOFError
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_arrays(fd, deadline, keys):
    (size,) = struct.unpack("<Q", read_exact(fd, 8, deadline))
    if size > MAX_FRAME_BYTES:
        raise ValueError("Frame too large")
    with np.load(io.BytesIO(read_exact(fd, size, deadline)), allow_pickle=False) as frame:
        missing = [k for k in keys if k not in frame.files]
        if missing:
            raise ValueError(f"answer lacks {missing[0]}")
        return {key: np.array(frame[key], dtype=np.float64) for key in keys}


def read_frame(fd, deadline):
    return read_arrays(fd, deadline, STATE_KEYS)


def write_frame(fd, arrays):
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    data = buffer.getvalue()
    os.write(fd, struct.pack("<Q", len(data)))
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view):]


class PipeChannel:
    """Solver.potential() and Solver.state() of the hosted solver, over the pipes."""

    def __init__(self, command_w, state_r, deadline):
        self.command_w, self.state_r, self.deadline = command_w, state_r, deadline

    def potential(self, pos, quat):
        os.write(self.command_w, b"p")
        write_frame(self.command_w, {"pos": np.asarray(pos, dtype=np.float64), "quat": np.asarray(quat, dtype=np.float64)})
        answer = read_arrays(self.state_r, self.deadline, ("energy", "grad", "hess"))
        return answer["energy"], answer["grad"], answer["hess"]

    def state(self):
        os.write(self.command_w, b"t")
        return read_frame(self.state_r, self.deadline)


def replay(scene_path, scene, account, log, probes=True):
    """Drive one scene through host.py; return the recorded trace, the wall time and the probes
    (``probes=False``: step only, for the reruns)."""
    command_r, command_w = os.pipe()
    state_r, state_w = os.pipe()
    env = {"HOME": account.pw_dir, "PATH": "/usr/local/bin:/usr/bin:/bin", "OPENBLAS_NUM_THREADS": "4",
           "PYTHONDONTWRITEBYTECODE": "1"}
    for key in ("CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH", "NVIDIA_VISIBLE_DEVICES"):
        if key in os.environ:
            env[key] = os.environ[key]
    start = time.monotonic()
    deadline = start + SCENE_TIMEOUT_S
    frames = []
    with log.open("wb") as stream:
        process = subprocess.Popen(
            [sys.executable, "-I", "/opt/s06/host.py", str(scene_path), str(SOLVER_DIR), str(command_r), str(state_w)],
            stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=account.pw_dir, env=env,
            user=account.pw_uid, group=account.pw_gid, extra_groups=[], preexec_fn=child_limits,
            start_new_session=True, pass_fds=[command_r, state_w])
        os.close(command_r)
        os.close(state_w)
        bodies = Bodies(scene)
        probe = Probe(scene, bodies, np.random.default_rng(zlib.crc32(scene.name.encode())))
        planned = {max(1, round(f * scene.steps)) for f in PROBE_FRACTIONS}
        weight = bodies.mass * max(float(np.linalg.norm(scene.gravity)), 1.0)
        impact_probed = False
        probe_time = 0.0
        try:
            frames.append(read_frame(state_r, deadline))
            for k in range(1, scene.steps + 1):
                os.write(command_w, b"s")
                frames.append(read_frame(state_r, deadline))
                force = np.linalg.norm(frames[-1]["contact_force"], axis=1)
                impact = not impact_probed and bool((force[~bodies.static] > 3 * weight[~bodies.static]).any())
                if probes and (k in planned or impact):
                    impact_probed |= impact
                    began = time.monotonic()
                    channel = PipeChannel(command_w, state_r, began + PROBE_TIMEOUT_S - probe_time)
                    probe.probe(channel, k, frames[-2], frames[-1], scene.dt)
                    probe.finish(channel, frames[-1])
                    probe_time += time.monotonic() - began
                    deadline += time.monotonic() - began  # probes do not use up the stepping budget
            os.write(command_w, b"q")
        except TimeoutError:
            raise ValueError(f"{scene.name}: exceeded the time limit after {len(frames) - 1} of "
                             f"{scene.steps} steps (stepping {SCENE_TIMEOUT_S} s, potential() {PROBE_TIMEOUT_S} s)") from None
        except ContractError as error:
            raise ValueError(f"{scene.name}: variational contract: {error}") from None
        except EOFError:
            when = f"after {len(frames) - 1} of {scene.steps} steps" if frames else "before its initial state"
            raise ValueError(f"{scene.name}: solver process ended {when} (see {log.name})") from None
        finally:
            for fd in (command_w, state_r):
                try:
                    os.close(fd)
                except OSError:
                    pass
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            kill_user(account.pw_uid)
    trace = {key: np.stack([f[key] for f in frames]) if len({f[key].shape for f in frames}) == 1 else None
             for key in STATE_KEYS}
    if any(v is None for v in trace.values()):
        raise ValueError(f"{scene.name}: state arrays change shape between frames")
    trace["t"] = scene.dt * np.arange(len(frames))
    return trace, time.monotonic() - start, probe


def variant(path, factor):
    """A copy of a scene file with the time step divided by ``factor`` (same duration), next to it."""
    data = json.loads(path.read_text())
    data["dt"] = data["dt"] / factor
    out = path.with_name(f"{path.stem}@dt{factor}.json")
    out.write_text(json.dumps(data))
    out.chmod(0o644)
    return out


def rerun_rules(path, scene, spec, trace, row, account, partition):
    """Determinism (the scene once more) and time-step refinement (dt/2, dt/4) where the scene asks
    for them; a rerun that fails costs only its own rule."""
    bodies = Bodies(scene)
    if spec.get("determinism"):
        try:
            again = replay(path, scene, account, LOG / f"{partition}-{scene.name}-rerun.log", probes=False)[0]
            row["rerun_m"] = rerun_difference(trace, again, bodies)
            row["rules"]["determinism"] = quality(row["rerun_m"], SCALES["determinism_m"])
        except ValueError as error:
            row["rerun_failure"] = str(error)[:300]
            row["rules"]["determinism"] = 0.0
    if "order" in spec:
        try:
            levels = [trace]
            for factor in (2, 4):
                refined = variant(path, factor)
                levels.append(replay(refined, load_scene(refined), account,
                                     LOG / f"{partition}-{refined.stem}.log", probes=False)[0])
            row["order"], row["order_e1_m"], row["order_e2_m"] = refinement_order(levels, scene, bodies, spec["order"])
            row["rules"]["order"] = refinement_quality(row["order"])
        except ValueError as error:
            row["order_failure"] = str(error)[:300]
            row["rules"]["order"] = 0.0


def scene_jobs(work):
    """(partition, scene file, expectations) of every scene, written under ``work`` where the solver
    user can read them but not change them: the public scenes and the seed's holdout scenes (each
    in its own folder with its meshes). Holdout expectations stay in this process."""
    shutil.copytree(PUBLIC, work / "public")
    jobs = [("public", p, None) for p in sorted((work / "public").glob("*.json"))]
    for name, data, meshes, expect in families.holdout(HOLDOUT_SEED):
        folder = work / "holdout" / name
        (folder / "meshes").mkdir(parents=True)
        for file, text in meshes.items():
            (folder / "meshes" / file).write_text(text)
        (folder / f"{name}.json").write_text(json.dumps(data))
        jobs.append(("holdout", folder / f"{name}.json", expect))
    for item in [work, *work.rglob("*")]:
        item.chmod(0o755 if item.is_dir() else 0o644)
    return jobs


def finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(v) for v in value]
    return value


def main():
    from pwd import getpwnam  # noqa: PLC0415

    LOG.mkdir(parents=True, exist_ok=True)
    for directory in (Path("/tests"), LOG.parent, LOG):
        directory.chmod(0o700)
    start = time.monotonic()
    report = {"task_id": "S06", "version": "0.6.0", "holdout_seed": HOLDOUT_SEED, "scales": SCALES,
              "dead_bands": DEAD_BANDS, "reward": 0.0, "hard_failures": [], "scenes": []}
    try:
        report["submission_sha256"], report["files"] = install(Path("/submission/source.json"))
        account = getpwnam("solver")
        with tempfile.TemporaryDirectory(prefix="s06-scenes-") as tmp:
            for partition, path, expect in scene_jobs(Path(tmp)):
                scene = load_scene(path)
                row = {"id": scene.name, "partition": partition, "score": 0.0}
                try:
                    trace, wall, probe = replay(path, scene, account, LOG / f"{partition}-{scene.name}.log")
                    row = {**measure(trace, scene, expect), "partition": partition, "wall_s": round(wall, 1)}
                    row["variational"] = probe.factor()
                    row["probes"] = probe.results
                    row["rules"]["uq"] = probe.uq()
                    spec = EXPECT.get(scene.name, {}) if expect is None else expect
                    rerun_rules(path, scene, spec, trace, row, account, partition)
                    row["score"] = scene_score(row) * row["variational"]
                    np.savez_compressed(LOG / f"{partition}-{scene.name}.npz", **trace)
                except ValueError as error:  # this scene fails its execution gate; the others still count
                    row["failure"] = str(error)[:400]
                report["scenes"].append(row)
        report["reward"], report["subscores"] = aggregate(report["scenes"])
        corner = [score for name, score in report["subscores"].items() if name in families.CORNER]
        report["corner"] = sum(corner) / len(corner) if corner else None  # mean over the corner families
    except Exception as error:  # noqa: BLE001 - any failure outside a single scene scores 0
        report["reward"] = 0.0
        report["hard_failures"].append(f"{type(error).__name__}: {error}"[:600])
    finally:
        report["elapsed_s"] = round(time.monotonic() - start, 3)
        (LOG / "reward.txt").write_text(f'{report["reward"]:.8f}\n')
        (LOG / "score.json").write_text(json.dumps(finite(report), indent=2, allow_nan=False) + "\n")
    print(f'S06 reward {report["reward"]:.8f}, hard failures {report["hard_failures"]}')


if __name__ == "__main__":
    main()
