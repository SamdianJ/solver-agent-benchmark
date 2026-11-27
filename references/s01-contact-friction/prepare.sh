#!/usr/bin/env bash
set -euo pipefail
project=$(cd "$(dirname "$0")/../.." && pwd)
ref="$project/references/s01-contact-friction"
dest=${1:?Pass a new Harbor task directory}
mkdir "$dest"
cp -R "$project/tasks/s01-contact-friction/"{environment,tests,task.toml} "$dest/"
cp -R "$ref/solution" "$dest/"
sed -i 's|name = "solver/s01-contact-friction"|name = "solver/s01-contact-friction-reference"|' "$dest/task.toml"
printf '%s\n' '在原版 Newton 1.8.0 上应用 S01 低速摩擦参考解。用任务自带场景运行两种步长，提交轨迹供独立 verifier 测量。' > "$dest/instruction.md"
cp "$ref/test.sh" "$dest/tests/test.sh"
