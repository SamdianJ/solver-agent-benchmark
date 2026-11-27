#!/bin/sh
set -eu
cmp /tests/history_sources.sha256 /work/output/history_sources.sha256
read -r expected ignored < /tests/history_sources.sha256
python /tests/measure.py /work/output /logs/verifier/metrics.json "$expected"
python /tests/measure_push.py /work/output/push.csv /logs/verifier/metrics.json /logs/verifier/push_metrics.json
printf '1\n' > /logs/verifier/reward.txt
