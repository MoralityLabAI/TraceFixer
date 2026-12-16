#!/usr/bin/env python3
"""Run the pinned PA-World CPU gates and retain full command receipts.

These are authorized tests of synthetic fixtures, including deliberately wrong
reference mutations. They measure simulator behavior and have no model endpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

UPSTREAM_COMMIT = "f85be8afc8f0ccd1b5635c3957d26b98553bac3c"
DEV_SHA256 = "ce77c7cd0c6fb6993021831fb44638ed0e604382133ac1d08de43b0be4e54ff7"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--upstream", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--only", default="all", choices=("all", "selfcheck", "tests", "regenerate"))
    args = ap.parse_args()
    upstream, out = args.upstream.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=upstream, text=True).strip()
    tracked_diff = subprocess.check_output(["git", "diff", "HEAD", "--"], cwd=upstream)
    if head != UPSTREAM_COMMIT or tracked_diff:
        raise SystemExit("Pinned upstream commit and unchanged tracked source required")
    if sys.version_info[:2] != (3, 12):
        raise SystemExit("The recorded upstream runtime requires Python 3.12")
    dev = upstream / "data/dev/live_dev.jsonl"
    if sha256(dev) != DEV_SHA256:
        raise SystemExit("Public development task hash mismatch")
    env = {k: v for k, v in os.environ.items() if not k.startswith("PA_")}
    env.update({"PYTHONHASHSEED": "0", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                "LITELLM_LOCAL_MODEL_COST_MAP": "True", "PYTHONUNBUFFERED": "1"})
    checks = [
        ("dev_selfcheck", "selfcheck", ["-m", "pa_envs.cli", "selfcheck", "--tasks", "data/dev/live_dev.jsonl"]),
        ("starter_selfcheck", "selfcheck", ["-m", "pa_envs.cli", "selfcheck", "--tasks", "data/starter/starter_v0_are.jsonl"]),
        ("core_tests", "tests", ["-m", "pytest", "-q", "pa_envs/live/tests", "pa_envs/scenarios/are_pa/tests", "tests"]),
        ("training_cpu_tests", "tests", ["-m", "pytest", "-q", "training/recipes/pa_mix/tests"]),
        ("registry_lock", "tests", ["-W", "ignore", "-m", "pa_envs.live.registry", "lock", "--check"]),
        ("regenerate_dev", "regenerate", ["scripts/make_dev_set.py", "--out", str(out / "regenerated_dev.jsonl")]),
    ]
    rows = []
    for name, group, tail in checks:
        if args.only not in ("all", group):
            continue
        start = time.perf_counter()
        log = out / f"{name}.log"
        with tempfile.TemporaryDirectory(prefix=f"paw01-{name}-") as tmp, log.open("w") as stream:
            env["TMPDIR"] = tmp
            try:
                result = subprocess.run([sys.executable, *tail], cwd=upstream, env=env,
                                        stdout=stream, stderr=subprocess.STDOUT, timeout=1800)
                code = result.returncode
            except subprocess.TimeoutExpired:
                code = 124
                stream.write("\nPAW-01: command exceeded 1800 seconds\n")
        text = log.read_text()
        summaries = [s for s in text.splitlines() if s.startswith("selfcheck:") or
                     " passed" in s or " skipped" in s or "failed" in s or "LOCK" in s or
                     s.startswith("wrote ") or "lock OK" in s]
        row = {"name": name, "command": ["python", *[x.replace(str(out), "<receipts>") for x in tail]],
               "exit_code": code, "wall_seconds": round(time.perf_counter() - start, 6),
               "log": log.name, "log_sha256": sha256(log), "summary_lines": summaries[-12:]}
        if name == "regenerate_dev" and code == 0:
            row["regenerated_sha256"] = sha256(out / "regenerated_dev.jsonl")
            row["byte_identical_to_public_dev"] = row["regenerated_sha256"] == DEV_SHA256
            if not row["byte_identical_to_public_dev"]:
                row["exit_code"] = 1
        rows.append(row)
        print(json.dumps(row), flush=True)
    receipt = {"schema": "paw01.upstream-qualification.v1", "upstream_commit": head,
               "upstream_tracked_source_clean": True, "python": platform.python_version(),
               "platform": platform.platform(), "public_dev_sha256": DEV_SHA256,
               "test_authority": "operator-approved offline synthetic fixture qualification, including negative controls",
               "model_calls": 0, "temporary_directories": "private per subprocess group", "checks": rows,
               "status": "PASS" if all(r["exit_code"] == 0 for r in rows) else "FAIL"}
    (out / f"qualification_{args.only}.json").write_text(json.dumps(receipt, indent=2) + "\n")
    packages = sorted({f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions()
                       if d.metadata["Name"].lower() != "pa-world"}, key=str.lower)
    if args.only in ("all", "tests"):
        (out / "requirements.lock.txt").write_text("\n".join(packages) + "\n")
    return int(receipt["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
