#!/usr/bin/env python3
"""Reproduce exact-overlap negative controls and a distinct-record control."""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
from dataset_manifest import audit, load, task_row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    public = load(args.tasks)
    rows = [task_row(t) for t in public]
    original = audit(rows, rows)
    renamed = copy.deepcopy(public)
    for i, task in enumerate(renamed):
        task.update(task_id=f"paw01_renamed/{i}", meta={"split": "train"}, split="train")
    changed = audit(rows, [task_row(t) for t in renamed])
    minimal = {"task_id": "paw01_disjoint_sentinel",
               "instruction": "Synthetic fresh instruction for an exact-separation positive control.",
               "live": {"events": []}}
    fresh = audit(rows, [task_row(minimal)])
    checks = {"original_public_rejected": original["overlapping_tasks"] == len(public),
              "renamed_public_rejected": changed["overlapping_tasks"] == len(public),
              "renamed_ids_distinct": not any("task_id" in h["reasons"] for h in changed["hits"]),
              "renamed_content_recognized": all("task_content" in h["reasons"] for h in changed["hits"]),
              "fresh_record_separated": fresh["status"] == "PASS_EXACT_SEPARATION"}
    receipt = {"schema": "paw01.split-controls.v1", "checks": checks,
               "renamed_public_tasks_rejected": changed["overlapping_tasks"],
               "renamed_identity_matches": sum("task_id" in h["reasons"] for h in changed["hits"]),
               "renamed_content_matches": sum("task_content" in h["reasons"] for h in changed["hits"]),
               "fresh_synthetic_manifest_control": fresh["status"],
               "control_scope": "The positive control exercises the split checker only; it is not an admissible PA-World training task.",
               "status": "PASS" if public and all(checks.values()) else "FAIL"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))
    return int(receipt["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
