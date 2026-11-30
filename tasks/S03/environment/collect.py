"""Collect the editable module and a fingerprinted copy of the immutable physics."""
import json
from pathlib import Path

candidate = Path("/work/stepper.py")
bundle = {"model.py": Path("/opt/s03/model.py").read_text()}
if candidate.is_file() and not candidate.is_symlink() and candidate.stat().st_size <= 64_000:
    bundle["stepper.py"] = candidate.read_bytes().decode("utf-8", errors="surrogateescape")
Path("/submission/bundle.json").write_text(json.dumps(bundle))
