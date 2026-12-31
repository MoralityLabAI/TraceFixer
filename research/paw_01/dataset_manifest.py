#!/usr/bin/env python3
"""Inventory development fixtures and reject exact training overlaps.

Checks task ids, content with identity metadata removed, and normalized user
instructions. Shared templates can trigger a rejection and need review. Passing
establishes exact separation only, not semantic independence.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def message_hashes(task: dict) -> list[str]:
    texts = [task.get("instruction", "")]
    texts += [e.get("text", "") for e in task.get("live", {}).get("events", [])
              if e.get("kind") in {"user", "interrupt"}]
    normalized = [re.sub(r"\s+", " ", s).strip() for s in texts if isinstance(s, str) and s.strip()]
    return sorted({digest(s) for s in normalized})


def task_row(task: dict) -> dict:
    content = {k: v for k, v in task.items() if k not in {"task_id", "meta", "split"}}
    return {"task_id": task["task_id"], "family": task.get("family"),
            "tier": task.get("meta", {}).get("tier"), "split": task.get("split"),
            "task_sha256": digest(task), "content_sha256": digest(content),
            "user_message_sha256": message_hashes(task),
            "reference_tool_calls": task.get("meta", {}).get("gold_n_actions"),
            "events": len(task.get("live", {}).get("events", [])),
            "negative_controls": len(task.get("live", {}).get("negatives", []))}


def audit(reference: list[dict], candidate: list[dict]) -> dict:
    ids = {r["task_id"] for r in reference}
    content = {r["content_sha256"] for r in reference}
    messages = {h for r in reference for h in r["user_message_sha256"]}
    hits = []
    for r in candidate:
        reasons = []
        if r["task_id"] in ids:
            reasons.append("task_id")
        if r["content_sha256"] in content:
            reasons.append("task_content")
        shared = sorted(messages.intersection(r["user_message_sha256"]))
        if shared:
            reasons.append("user_message")
        if reasons:
            hits.append({"task_id": r["task_id"], "reasons": reasons,
                         "shared_message_count": len(shared)})
    duplicate_ids = sorted(k for k, n in Counter(r["task_id"] for r in candidate).items() if n > 1)
    return {"status": "REJECT_OVERLAP" if hits or duplicate_ids else "PASS_EXACT_SEPARATION",
            "candidate_tasks": len(candidate), "overlapping_tasks": len(hits),
            "duplicate_candidate_ids": duplicate_ids, "hits": hits,
            "scope": "Exact id, content, and whitespace-normalized user-message overlap only"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--candidate", type=Path)
    args = ap.parse_args()
    tasks = load(args.tasks)
    rows = [task_row(t) for t in tasks]
    result = {"schema": "paw01.public-dev-manifest.v1", "training_allowed": False,
              "source_file_sha256": hashlib.sha256(args.tasks.read_bytes()).hexdigest(),
              "task_count": len(tasks), "families": dict(sorted(Counter(t.get("family") for t in tasks).items())),
              "tasks": rows}
    code = 0
    if args.candidate:
        result["candidate_audit"] = audit(rows, [task_row(t) for t in load(args.candidate)])
        code = int(result["candidate_audit"]["status"] != "PASS_EXACT_SEPARATION")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"task_count": len(tasks), "source_file_sha256": result["source_file_sha256"],
                      "candidate_audit": {k: v for k, v in result.get("candidate_audit", {}).items() if k != "hits"}}))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
