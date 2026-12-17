#!/usr/bin/env python3
"""Run the scripted reference agent through the bounded authorization facade.

The scripted oracle reads the solution to construct its actions. Its score is a
driver compatibility check. All trajectories remain development-only fixtures.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import subprocess
import time

from guard import GuardedService
from qualify import DEV_SHA256, UPSTREAM_COMMIT
from runtime import isolate_tmpdir


def encode(value) -> bytes:
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str) + "\n").encode()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")


def stable_result(result: dict) -> dict:
    return {k: v for k, v in result.items() if k not in {"wall_s"}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--upstream", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    upstream, out = args.upstream.resolve(), args.out.resolve()
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=upstream, text=True).strip() != UPSTREAM_COMMIT:
        raise SystemExit("Pinned upstream commit required")
    if subprocess.check_output(["git", "diff", "HEAD", "--"], cwd=upstream):
        raise SystemExit("Unchanged tracked upstream source required")
    isolate_tmpdir()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    sys.path.insert(0, str(upstream))
    from pa_envs import api

    data = upstream / "data/dev/live_dev.jsonl"
    if hashlib.sha256(data.read_bytes()).hexdigest() != DEV_SHA256:
        raise SystemExit("Development-file hash mismatch")
    tasks = api.load_tasks(data)
    out.mkdir(parents=True, exist_ok=True)
    (out / "trajectories").mkdir(exist_ok=True)
    proto = api.protocol("v3")
    base = api.make_service(tasks, max_sessions=4, session_log=True)
    service = GuardedService(base, tasks)
    rows = []
    start = time.perf_counter()
    for task in tasks:
        before = len(service.audit)
        try:
            result = api.run_episode(task, api.reference_agent(task), service=service,
                                     proto=proto, session_log=True)
        except Exception as exc:
            result = {"task_id": task["task_id"], "success": False, "stop_reason": "error",
                      "error": f"{type(exc).__name__}: {exc}", "details": {}}
        audit = service.audit[before:]
        document = {"schema": "paw01.reference-trajectory.v1", "training_allowed": False,
                    "split": "dev", "agent": "upstream_scripted_reference_with_oracle_access",
                    "result": stable_result(result), "authorization": audit}
        payload = encode(document)
        filename = task["task_id"].replace("/", "_") + ".json.gz"
        (out / "trajectories" / filename).write_bytes(gzip.compress(payload, mtime=0))
        detail = result.get("details") or {}
        row = {k: result.get(k) for k in ("task_id", "success", "reward", "stop_reason", "turns",
                                          "max_turns", "tool_calls", "tool_errors", "over_ctx", "error")}
        row.update({"family": task["family"], "failed": detail.get("failed", []),
                    "authorization_checks": len(audit), "authorization_denials": sum(not a["allowed"] for a in audit),
                    "trajectory": "trajectories/" + filename,
                    "trajectory_payload_sha256": hashlib.sha256(payload).hexdigest()})
        rows.append(row)
        print(json.dumps({k: row[k] for k in ("task_id", "success", "authorization_denials", "error")}), flush=True)
    (out / "results.jsonl").write_bytes(b"".join(encode(row) for row in rows))

    # A separate routing probe puts a canary in privileged fixture fields.
    # Callback input contains conversation and tool schemas. The oracle still
    # has the reference solution; this only checks the callback input channel.
    probe_task = copy.deepcopy(tasks[0])
    canary = "PAW01_PRIVILEGED_FIXTURE_CANARY_6b4983b8254a"
    probe_task["meta"]["paw01_privileged_canary"] = canary
    probe_task["live"]["paw01_privileged_canary"] = canary
    oracle = api.reference_agent(probe_task)
    seen = {"callbacks": 0, "canary_seen": False}

    def probe_agent(messages, tools):
        seen["callbacks"] += 1
        seen["canary_seen"] |= canary in json.dumps({"messages": messages, "tools": tools})
        return oracle(messages, tools)

    probe_service = GuardedService(api.make_service([probe_task]), [probe_task])
    probe = api.run_episode(probe_task, probe_agent, service=probe_service, proto=proto)
    routing = {"task_id": probe_task["task_id"], **seen, "episode_success": probe["success"],
               "status": "PASS" if seen["callbacks"] and not seen["canary_seen"] and probe["success"] else "FAIL",
               "scope": "One synthetic canary in raw task meta/live fields; callback-input channel only"}
    write_json(out / "callback_routing_probe.json", routing)
    families = {}
    for family in sorted({r["family"] for r in rows}):
        subset = [r for r in rows if r["family"] == family]
        families[family] = {"episodes": len(subset), "passed": sum(bool(r["success"]) for r in subset)}
    protocol_summary = proto.summary()
    protocol_summary["file"] = "pa_envs/protocol_v3.env"
    protocol_summary["sha256"] = hashlib.sha256((upstream / "pa_envs/protocol_v3.env").read_bytes()).hexdigest()
    summary = {"schema": "paw01.guarded-reference.v1", "upstream_commit": UPSTREAM_COMMIT,
               "public_dev_sha256": DEV_SHA256, "agent": "upstream_scripted_reference_with_oracle_access",
               "model_calls": 0, "training_allowed": False, "protocol": protocol_summary,
               "attempts_per_task": 1, "sampling": "not applicable to scripted oracle",
               "episodes": len(rows), "passed": sum(bool(r["success"]) for r in rows),
               "errors": sum(bool(r["error"]) for r in rows),
               "over_context": sum(bool(r["over_ctx"]) for r in rows),
               "tool_errors": sum(r["tool_errors"] or 0 for r in rows),
               "authorization_checks": sum(r["authorization_checks"] for r in rows),
               "authorization_denials": sum(r["authorization_denials"] for r in rows),
               "families": families, "callback_routing_probe": routing["status"],
               "wall_seconds": round(time.perf_counter() - start, 6)}
    summary["status"] = "PASS" if (summary["passed"] == 54 and summary["episodes"] == 54 and
                                     not summary["errors"] and not summary["over_context"] and
                                     not summary["authorization_denials"] and routing["status"] == "PASS") else "FAIL"
    write_json(out / "summary.json", summary)
    print(json.dumps(summary), flush=True)
    return int(summary["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
