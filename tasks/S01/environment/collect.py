"""Freeze the allowed solver sources at the end of the episode."""
import json
from pathlib import Path

root = Path("/work/newton/_src/solvers")
out = Path("/submission/source.json")
try:
    files = [*sorted((root / "semi_implicit").glob("*.py")), root / "featherstone/solver_featherstone.py"]
    if len(files) > 64 or any(p.is_symlink() or not p.is_file() for p in files):
        raise ValueError("Expected ordinary Python source files")
    if sum(p.stat().st_size for p in files) > 2_000_000:
        raise ValueError("Submission exceeds 2 MB")
    submission = {str(p.relative_to(root)): p.read_text(encoding="utf-8") for p in files}
except (OSError, ValueError) as exc:
    submission = {"collection_error": str(exc)}
out.write_text(json.dumps(submission, ensure_ascii=False, sort_keys=True), encoding="utf-8")
