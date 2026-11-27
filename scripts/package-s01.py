"""Build a deterministic, standalone Harbor task archive and its SHA-256 file."""
import gzip
import hashlib
from pathlib import Path
import tarfile
import tomllib

project = Path(__file__).resolve().parents[1]
task = project / "tasks/S01"
for shared in ("scenes.py", "requirements.lock", "docker-compose.yaml"):
    if (task/"environment"/shared).read_bytes() != (task/"tests"/shared).read_bytes():
        raise ValueError(f"Agent and verifier have different {shared}")
version = tomllib.loads((task/"task.toml").read_text())["task"]["version"]
out = project / "dist"
out.mkdir(exist_ok=True)
archive = out / f"S01-v{version}.tar.gz"
with archive.open("wb") as f, gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as zipped:
    with tarfile.open(fileobj=zipped, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for p in sorted(task.rglob("*")):
            if p.is_dir() or "__pycache__" in p.parts or p.suffix == ".pyc":
                continue
            if p.is_symlink() or not p.is_file():
                raise ValueError(f"Expected ordinary file: {p}")
            info = tarfile.TarInfo(str(p.relative_to(task.parent).as_posix()))
            info.size = p.stat().st_size
            info.mode = 0o755 if p.suffix == ".sh" else 0o644
            with p.open("rb") as source:
                tar.addfile(info, source)
digest = hashlib.sha256(archive.read_bytes()).hexdigest()
archive.with_suffix(archive.suffix + ".sha256").write_text(f"{digest}  {archive.name}\n",encoding="ascii")
print(f"{digest}  {archive}")
