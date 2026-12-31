#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
export PYTHONDONTWRITEBYTECODE=1
suite=research/nonloop_redteam_02
sha256sum -c "$suite/SHA256SUMS"
python3 -B -m unittest discover -v -s "$suite" -p 'test_*.py'
node --test "$suite"/test_*.js
python3 -B "$suite/smoke.py"
