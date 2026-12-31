"""One-command semantic and Lean replay for the published bundle."""
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import mcc_verify
import run
import test_fsc

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lean", default=shutil.which("lean"))
    parser.add_argument("--write", action="store_true", help="Record this environment's successful replay")
    args = parser.parse_args()
    if not args.lean:
        raise SystemExit("Lean 4.19.0 is required for the full gate; provide --lean /absolute/path/to/lean")
    pilot = subprocess.run([sys.executable, str(ROOT / "independent_replay.py"), "--verify",
                            str(ROOT / "receipts/pilot_replay.json")], capture_output=True, text=True)
    if pilot.returncode:
        raise RuntimeError("Original pilot replay failed:\n" + pilot.stdout + pilot.stderr)
    files, summary = run.build()
    for relative, text in files.items():
        if (ROOT / relative).read_text() != text:
            raise AssertionError("Generated finite artifact mismatch: " + relative)
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_fsc)
    log = io.StringIO()
    result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise RuntimeError(log.getvalue())
    with tempfile.TemporaryDirectory(prefix="trace-fsc-verify-") as temp:
        receipt = Path(temp) / "lean.json"
        proc = subprocess.run([sys.executable, str(ROOT / "lean/check.py"), "--lean", args.lean,
                               "--receipt", str(receipt)], capture_output=True, text=True, timeout=70)
        if proc.returncode:
            raise RuntimeError("Lean replay failed:\n" + proc.stdout + proc.stderr)
        observed = json.loads(receipt.read_text())
        expected = json.loads((ROOT / "receipts/lean_build.json").read_text())
        if observed != expected:
            raise AssertionError("Lean build differs from the recorded source/toolchain receipt")
    mcc = mcc_verify.verify()
    validation = {
        "schema": "trace-fsc-02/validation-v1", "status": "PASS",
        "pilot_node_receipt": "byte_identical", "pilot_candidates": 14,
        "pilot_python_assertions": 253, "pilot_node_assertions": 70,
        "finite_artifacts_verified": len(files), "semantic_test_methods": result.testsRun,
        "tiny_relation_comparisons": 144, "candidate_contracts": summary["candidate_count"],
        "validated_total_countermodels": summary["validated_total_countermodels"],
        "lean_theorems": observed["theorem_count"], "lean_status": observed["status"],
        "mcc_cases": mcc["cases"], "mcc_assertions": mcc["assertions"],
        "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                          for name in ("verify.py", "test_fsc.py", "mcc_verify.py", "independent_replay.py")},
        "scope": "Finite executable semantics and separately compiled Lean declarations; refinement bridge remains open.",
    }
    for name, data in (("validation.json", validation), ("mcc_checks.json", mcc)):
        target = ROOT / "receipts" / name
        text = run.pretty(data)
        if args.write:
            target.write_text(text)
        elif not target.exists() or target.read_text() != text:
            raise AssertionError("Verification receipt differs: " + name)
    print(run.pretty(validation))


if __name__ == "__main__":
    main()
