"""Install only the frozen geometry sources, replay the slider scenes on the GPU, and publish a reward."""
import hashlib
import io
import json
import math
import os
import random
import re
import resource
import secrets
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/tests")
sys.path.insert(0, "/opt/s05")
from audit import audit  # noqa: E402
from scenes import public_case, tangential_gravity  # noqa: E402
from score import DEAD_BANDS, SCALES, aggregate, measure  # noqa: E402

LOG = Path("/logs/verifier")
BASE = Path("/work/newton/_src")
PACKAGE = "geometry"
TIMEOUT_S = 600
MAX_FILES = 96
MAX_BYTES = 8_000_000

def install(snapshot):
    if not snapshot.is_file() or snapshot.is_symlink() or snapshot.stat().st_size > MAX_BYTES:
        raise ValueError("Missing or oversized source submission")
    raw = snapshot.read_bytes()
    sources = json.loads(raw)
    stock = {f"{PACKAGE}/{p.name}": p.read_text(encoding="utf-8") for p in (BASE / PACKAGE).glob("*.py")}
    if not isinstance(sources, dict) or not stock.keys() <= sources.keys() or len(sources) > MAX_FILES:
        raise ValueError("Incomplete geometry submission")
    for name, content in sources.items():
        if not re.fullmatch(rf"{PACKAGE}/[A-Za-z_]\w*\.py", name):
            raise ValueError("Unexpected source path")
        if not isinstance(content, str):
            raise ValueError("Expected text source")
    submitted = {name.split("/", 1)[1]: content for name, content in sources.items()}
    changed = []
    for name, content in sources.items():
        if content == stock.get(name):
            continue
        try:
            audit(name, content, stock.get(name), BASE / PACKAGE, submitted)
        except SyntaxError as error:
            raise ValueError(f"Submitted module {name} does not parse: {error}") from error
        except (RecursionError, MemoryError) as error:
            raise ValueError(f"Submitted module {name} is too deeply nested to audit") from error
        changed.append(name)
    for name in changed:
        path = BASE / name
        path.write_text(sources[name], encoding="utf-8")
        path.chmod(0o644)
    return hashlib.sha256(raw).hexdigest(), sorted(changed)


def holdout_case(seed):
    rng = random.Random(seed)
    resolutions = [32, 48, 64, 96, 128]
    duration = 1.2

    def slider(kind):
        if kind == "cube":
            return {"type": "cube", "half": rng.uniform(0.03, 0.08)}
        if kind == "sphere":
            return {"type": "sphere", "radius": rng.uniform(0.03, 0.08)}
        if kind == "cylinder":
            return {"type": "cylinder", "radius": rng.uniform(0.03, 0.07), "half_height": rng.uniform(0.02, 0.05)}
        if kind == "box":
            return {"type": "box", "hx": rng.uniform(0.04, 0.09), "hy": rng.uniform(0.02, 0.06),
                    "hz": rng.uniform(0.015, 0.04)}
        return {"type": "prism", "sides": rng.randint(3, 5), "radius": rng.uniform(0.04, 0.08),
                "half_height": rng.uniform(0.015, 0.04), "phase": rng.uniform(0.0, 2.0 * math.pi)}

    def shaker():
        """Plate vibration whose peak acceleration stays below 0.3 g."""
        amplitude = rng.uniform(0.0005, 0.003)
        return {"amplitude": amplitude,
                "frequency": rng.uniform(0.5, math.sqrt(0.3 * 9.81 / amplitude) / (2.0 * math.pi))}

    def polygon():
        """Extruded polygon outline: 8-12 corners, 0.45-0.6 m from the centre."""
        n = rng.randint(8, 12)
        angles = sorted(2.0 * math.pi * (k + rng.uniform(-0.2, 0.2)) / n for k in range(n))
        return {"type": "polygon", "radii": [rng.uniform(0.45, 0.6) for _ in range(n)], "angles": angles}

    def heading(speed):
        angle = rng.uniform(0.0, 2.0 * math.pi)
        return [speed * math.cos(angle), speed * math.sin(angle)]

    scenes = []
    # Guided groups first, so they match the 1.x holdout of the same seed.
    for free, kind in [(False, "cube"), (False, "sphere"), (False, "cylinder"),
                       (True, "cube"), (True, "box"), (True, "prism")]:
        prefix = "free-" if free else ""
        common = {"center": [rng.uniform(-0.5, 0.5) for _ in range(3)], "plate": polygon(),
                  "plate_res": rng.choice(resolutions),
                  "slider_res": rng.choice(resolutions), "slider": slider(kind), "duration": duration,
                  "tilt_deg": 0.0, "velocity": [0.0, 0.0], "drop": rng.uniform(0.0001, 0.0005), "free": free}
        dt = [1.0 / rng.uniform(120.0, 360.0) for _ in range(4)]
        velocity = heading(rng.uniform(0.1, 0.4))
        tilt, yaw = rng.uniform(4.0, 10.0), rng.uniform(0.0, 360.0)
        g = tangential_gravity({"tilt_deg": tilt, "yaw_deg": yaw})[:2]
        downhill = g / np.linalg.norm(g)
        scenes += [
            {**common, "id": f"{prefix}rest-{kind}", "kind": "rest", "dt": dt[0], "yaw_deg": rng.uniform(0.0, 360.0),
             "start": [rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15)], "amplitude": 0.0, "frequency": 0.0},
            {**common, "id": f"{prefix}slide-{kind}", "kind": "slide", "dt": dt[1], "yaw_deg": rng.uniform(0.0, 360.0),
             "start": [-0.5 * duration * c for c in velocity], "velocity": velocity, **shaker()},
            {**common, "id": f"{prefix}incline-{kind}", "kind": "incline", "dt": dt[2], "tilt_deg": tilt, "yaw_deg": yaw,
             "start": [float(c) for c in -0.27 * downhill], "duration": 0.8, **shaker()},
            {**common, "id": f"{prefix}lift-{kind}", "kind": "lift", "dt": dt[3], "yaw_deg": rng.uniform(0.0, 360.0),
             "start": [rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15)], **shaker()},
        ]
    return {"name": "holdout", "scenes": scenes}


def child_limits():
    # NVRTC maps temporary files of a few hundred MB while it compiles CUDA kernels.
    resource.setrlimit(resource.RLIMIT_FSIZE, (2_000_000_000, 2_000_000_000))


def kill_user(uid):
    """Kill every process of a user, including ones that left the driver's process group."""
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


def replay(command, cwd, env, account, log, nonce):
    """Run the scene driver as the solver user with the nonce on a pipe; clean up its processes."""
    read_end, write_end = os.pipe()
    os.write(write_end, nonce.encode())
    os.close(write_end)
    with log.open("wb") as stream:
        process = subprocess.Popen([*command, "--nonce-fd", str(read_end)], stdout=stream,
                                   stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=cwd, env=env,
                                   user=account.pw_uid, group=account.pw_gid, extra_groups=[],
                                   preexec_fn=child_limits, start_new_session=True, pass_fds=[read_end])
        os.close(read_end)
        try:
            code = process.wait(timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise ValueError(f"Scene replay exceeded {TIMEOUT_S} s") from None
        finally:
            kill_user(account.pw_uid)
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
    command = [sys.executable, "/opt/s05/scenes.py", "--case", str(case_file), "--out", str(output)]
    nonce = secrets.token_hex(16)  # the driver reads it from a pipe and closes it before Newton loads
    env = {"HOME": account.pw_dir, "PATH": "/usr/local/bin:/usr/bin:/bin", "PYTHONPATH": "/work",
           "OPENBLAS_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    for key in ("CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH"):
        if key in os.environ:
            env[key] = os.environ[key]
    log = LOG / f"{case['name']}.log"
    replay(command, output, env, account, log, nonce)
    for path in [output, *output.rglob("*")]:  # nothing of the solver user may change the files any more
        os.chown(path, 0, 0, follow_symlinks=False)
    digests = {}
    for line in log.read_text(errors="replace").splitlines():
        match = re.fullmatch(rf"S05-DIGEST {nonce} (\S+) ([0-9a-f]{{64}})", line.strip())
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
            with np.load(io.BytesIO(raw), allow_pickle=False) as trace:
                row = measure(trace, scene)
        except ValueError:
            raise
        except Exception as error:  # a damaged archive or array is a failed replay, not a grader crash
            raise ValueError(f"Unreadable replay {scene['id']}: {type(error).__name__}: {error}") from error
        row["partition"] = case["name"]
        rows.append(row)
        (LOG / f"{case['name']}-{scene['id']}.npz").write_bytes(raw)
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
    seed = int(os.environ.get("S05_SEED", "20261201"))
    holdout = holdout_case(seed)
    report = {"task_id": "S05", "version": "2.0.0", "seed": seed, "scales": SCALES, "dead_bands": DEAD_BANDS,
              "reward": 0., "hard_failures": [], "scenes": [], "holdout_case": holdout}
    try:
        report["submission_sha256"], report["changed_modules"] = install(Path("/submission/source.json"))
        with tempfile.TemporaryDirectory(prefix="s05-replay-") as tmp:
            work = Path(tmp)
            work.chmod(0o711)
            for case in (public_case(), holdout):
                report["scenes"].extend(evaluate(case, work / case["name"]))
        report["reward"], report["subscores"] = aggregate(report["scenes"])
        if not math.isfinite(report["reward"]):
            raise ValueError("Non-finite reward")
    except Exception as error:  # noqa: BLE001 - any failure scores 0 and is reported
        report["reward"] = 0.
        report["hard_failures"].append(f"{type(error).__name__}: {error}"[:600])
    finally:
        report["elapsed_s"] = round(time.monotonic() - start, 3)
        (LOG / "reward.txt").write_text(f'{report["reward"]:.8f}\n')
        (LOG / "score.json").write_text(json.dumps(finite(report), indent=2, allow_nan=False) + "\n")
    print(f'S05 reward {report["reward"]:.8f}, hard failures {report["hard_failures"]}')


if __name__ == "__main__":
    main()
