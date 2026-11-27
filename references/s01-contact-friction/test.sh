#!/bin/sh
set -eu
expected=c3a08a7f06b08b150055fa3ebf6726958638730733870b06acd3385e6b1738fe
python /tests/measure.py /work/output /logs/verifier/metrics.json "$expected"
python /tests/measure_push.py /work/output/push.csv /logs/verifier/metrics.json /logs/verifier/push_metrics.json
printf '1\n' > /logs/verifier/reward.txt
