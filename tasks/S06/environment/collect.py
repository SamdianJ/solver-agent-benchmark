"""Freeze the solver sources at the end of the episode."""
import json
from pathlib import Path

root = Path("/work/solver")
out = Path("/submission/source.json")
try:
    files = sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)
    if len(files) > 64 or any(p.is_symlink() or not p.is_file() for p in files):
        raise ValueError("Expected at most 64 ordinary Python files")
    if sum(p.stat().st_size for p in files) > 4_000_000:
        raise ValueError("Submission exceeds 4 MB")
    submission = {str(p.relative_to(root)): p.read_text(encoding="utf-8") for p in files}
except (OSError, ValueError) as exc:
    submission = {"collection_error": str(exc)}
out.write_text(json.dumps(submission, ensure_ascii=False, sort_keys=True), encoding="utf-8")
