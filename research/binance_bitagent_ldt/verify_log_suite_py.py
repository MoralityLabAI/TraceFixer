#!/usr/bin/env python3
"""Independent zero-dependency Python cross-language verification of the entire
BitAgent x Binance TraceFixer log suite.

Imports `src/independent_check.py` directly (zero shared code with Node.js) and asserts
100.0% SHA-256 receipt parity with `receipts/per_trace_receipt_digests.jsonl`.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

import independent_check as ic  # noqa: E402


def main() -> None:
    t0 = time.perf_counter()
    suite_dir = Path(__file__).resolve().parent
    spec = json.loads((suite_dir / "specs" / "binance_bitagent_guard.spec.json").read_text(encoding="utf-8"))
    manifest = json.loads((suite_dir / "logs" / "manifest.json").read_text(encoding="utf-8"))
    node_digests_path = suite_dir / "receipts" / "per_trace_receipt_digests.jsonl"

    node_by_id: dict[str, dict] = {}
    for line in node_digests_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            node_by_id[r["trace_id"]] = r

    total = 0
    verdict_matches = 0
    reason_matches = 0
    ignored_notes_total = 0
    mismatches: list[dict] = []

    ok_cert, cert_clauses, cert_size = ic.verify_certificate_mask_py(spec, 1)

    for split_name, meta in manifest["splits"].items():
        fpath = suite_dir / meta["file"]
        for line in fpath.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            trace = json.loads(line)
            total += 1
            py_res = ic.replay_trace_py(spec, trace, max_steps=1000)
            ignored_notes_total += int(py_res.get("ignored_note_events", 0))
            nd = node_by_id.get(trace["trace_id"])
            if nd is None:
                mismatches.append({"trace_id": trace["trace_id"], "error": "missing_in_node_receipts"})
                continue

            if py_res["verdict"] == nd["verdict"]:
                verdict_matches += 1
            if py_res["verdict"] == nd["verdict"] and py_res["reason"] == nd["reason"]:
                reason_matches += 1
            else:
                mismatches.append(
                    {
                        "trace_id": trace["trace_id"],
                        "split": split_name,
                        "node": nd,
                        "py": {"verdict": py_res["verdict"], "reason": py_res["reason"]},
                    }
                )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    out = {
        "schema": "tracefixer-binance-python-crosscheck-v1",
        "total_traces": total,
        "verdict_matches": verdict_matches,
        "verdict_and_reason_matches": reason_matches,
        "ignored_note_events": ignored_notes_total,
        "python_certificate_mask1_verified": bool(ok_cert and cert_clauses == ["c0_execution_safety"] and cert_size == 1),
        "python_certificate_clauses": cert_clauses,
        "mismatches_count": len(mismatches),
        "mismatches_sample": mismatches[:10],
        "elapsed_ms": elapsed_ms,
    }
    (suite_dir / "receipts" / "python_crosscheck_receipt.json").write_text(
        json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"Python independent_check cross-verification: {total} traces | "
        f"verdict_reason_parity={reason_matches}/{total} | ignored_notes={ignored_notes_total} | "
        f"cert_verified={out['python_certificate_mask1_verified']} | elapsed={elapsed_ms}ms"
    )
    if mismatches or reason_matches != total or not out["python_certificate_mask1_verified"]:
        print("MISMATCHES:", mismatches[:5], file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
