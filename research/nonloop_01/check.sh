#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
suite=research/nonloop_01
sha256sum -c "$suite/SHA256SUMS"
node scripts/run_repro.js
python3 -B -m unittest discover -v -s "$suite" -p 'test_*.py'
node --test "$suite"/test_*.js
python3 -B "$suite/archive.py"
python3 -B "$suite/run.py"
