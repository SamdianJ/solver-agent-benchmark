"""Collect only source, run submissions unprivileged, grade against a clean trajectory."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import pwd
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from score import cases, clean_path, measure

LOG = Path("/logs/verifier")


def install(code):
    source = Path("/submission/bundle.json")
    # Escaped JSON can use six bytes per source byte, plus the fixed model and keys.
    if source.is_symlink() or not source.is_file() or source.stat().st_size > 400_000:
        raise ValueError("Invalid submission")
    bundle = json.loads(source.read_bytes())
    if set(bundle) != {"model.py", "stepper.py"}:
        raise ValueError("Expected physics and candidate source")
    physics = bundle["model.py"].encode()
    if hashlib.sha256(physics).hexdigest() != (HERE / "public.sha256").read_text().split()[0]:
        raise ValueError("Fixed contact model changed")
    candidate = bundle["stepper.py"].encode("utf-8", errors="surrogateescape")
    if len(candidate) > 64_000:
        raise ValueError("Submission too large")
    (code / "model.py").write_bytes(physics)
    (code / "stepper.py").write_bytes(candidate)
    shutil.copyfile(HERE / "replay.py", code / "replay.py")
    spec = importlib.util.spec_from_file_location("s03_fixed_physics", code / "model.py")
    model = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = model
    spec.loader.exec_module(model)
    return model, hashlib.sha256(candidate).hexdigest()


def replay(code, folder, case, user):
    folder.mkdir()
    os.chown(folder, user.pw_uid, user.pw_gid)
    path = folder / "trace.json"
    with (LOG / (folder.name + ".log")).open("wb") as log:
        subprocess.run([sys.executable, str(code / "replay.py"), str(path)], input=json.dumps(case).encode(),
                       cwd=folder, user=user.pw_uid, group=user.pw_gid, extra_groups=[], timeout=12,
                       env={"PATH": "/usr/local/bin:/usr/bin:/bin", "OPENBLAS_NUM_THREADS": "1",
                            "PYTHONDONTWRITEBYTECODE": "1", "HOME": user.pw_dir},
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 128_000:
        raise ValueError("Missing or oversized trace")
    return json.loads(path.read_bytes())


def main():
    LOG.mkdir(parents=True, exist_ok=True)
    LOG.parent.chmod(0o700)
    LOG.chmod(0o700)
    seed = int(os.environ.get("S03_SEED", "1203"))
    report = {"task": "S03", "version": "0.1.0", "seed": seed, "cases": {}, "reward": 0.0, "success": False}
    try:
        with tempfile.TemporaryDirectory(prefix="s03-") as tmp:
            root = Path(tmp)
            root.chmod(0o711)
            code = root / "fixed"
            code.mkdir(mode=0o755)
            model, report["source_sha256"] = install(code)
            user = pwd.getpwnam("solver")
            for split, kind, case in cases(seed):
                name = f"{split}-{kind}"
                reference = clean_path(model, case)
                trace = replay(code, root / name, case, user)
                report["cases"][name] = measure(case, reference, trace)
                (LOG / (name + ".json")).write_text(json.dumps(
                    {"fixture": case, "candidate": trace, "clean": reference.tolist()}, allow_nan=False))
            scores = {}
            for split in ("public", "holdout"):
                rows = report["cases"]
                scores[split] = ((rows[split + "-one"]["reward"] + rows[split + "-two"]["reward"]) / 2
                                 if rows[split + "-accept"]["success"] else 0.0)
            report["splits"] = scores
            report["reward"] = sum(scores.values()) / len(scores)
            report["success"] = all(row["success"] for row in report["cases"].values())
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        report["error"] = str(error)[:500]
    (LOG / "score.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (LOG / "reward.txt").write_text(f"{report['reward']:.8f}\n")


if __name__ == "__main__":
    main()
