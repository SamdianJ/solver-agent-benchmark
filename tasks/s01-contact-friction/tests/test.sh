#!/bin/sh
set -eu
python /tests/measure.py /work/output /logs/verifier/metrics.json
python /tests/measure_push.py /work/output/push.csv /logs/verifier/metrics.json /logs/verifier/push_metrics.json
printf '1\n' > /logs/verifier/reward.txt
