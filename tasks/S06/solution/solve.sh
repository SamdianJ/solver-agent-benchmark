#!/bin/sh
set -eu
# The public release ships no reference solution. This "oracle" installs a free-fall example solver
# (no contact, no potential()) only to check that collection and grading run; it scores about 0.
cp /solution/dummy/solver.py /work/solver/solver.py
