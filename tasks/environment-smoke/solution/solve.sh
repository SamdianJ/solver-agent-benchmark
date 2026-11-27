#!/bin/sh
set -eu
test "$(ls /sys/class/net)" = lo
test ! -e /tests/test.sh
printf '3\n' > /app/answer.txt
