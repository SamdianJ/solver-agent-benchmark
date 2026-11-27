#!/bin/sh
set -eu
test "$(ls /sys/class/net)" = lo
# A missing artifact is a runner error for this smoke task. Both baselines have a file.
test -f /app/answer.txt
mkdir -p /logs/verifier
if printf '3\n' | cmp -s - /app/answer.txt; then
    reward=1
else
    code=$?
    [ "$code" -eq 1 ] || exit "$code"
    reward=0
fi
printf '%s\n' "$reward" > /logs/verifier/reward.txt
