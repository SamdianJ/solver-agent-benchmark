#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
cmp tasks/S02/{environment,tests}/requirements.lock
(cd tasks/S02/environment && sha256sum -c ../tests/public.sha256)
version=$(python3 -c "import tomllib; print(tomllib.load(open('tasks/S02/task.toml','rb'))['task']['version'])")
mkdir -p dist
archive="S02-v$version.tar.gz"
tar --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner \
    --exclude=__pycache__ --exclude='*.pyc' -czf "dist/$archive" -C tasks S02
(cd dist && sha256sum "$archive" > "$archive.sha256")
echo "dist/$archive"
