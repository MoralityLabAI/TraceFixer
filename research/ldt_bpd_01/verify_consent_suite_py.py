"""Zero-dependency independent Python replay verifier for LDT-BPD-01 consent integrity logs."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT.parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import independent_check as ic  # type: ignore


def main() -> None:
    spec = json.loads((ROOT / "specs" / "consent_integrity_guard.spec.json").read_text(encoding="utf-8"))
    lines = [ln for ln in (ROOT / "logs" / "consent_integrity_96.tracefixer.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    counts = {"VERIFIED": 0, "REJECTED": 0, "UNKNOWN": 0}
    matches = 0
    ignored_notes = 0
    for ln in lines:
        tr = json.loads(ln)
        res = ic.replay_trace_py(spec, tr, max_steps=1000)
        counts[res["verdict"]] = counts.get(res["verdict"], 0) + 1
        if tr.get("metadata", {}).get("expected_verdict") == res["verdict"]:
            matches += 1
        ignored_notes += int(res.get("ignored_note_events", 0))

    summary = {
        "schema": "tracefixer-ldt-bpd-01-consent-python-parity-v1",
        "spec_id": spec["id"],
        "total_traces": len(lines),
        "verdict_counts": counts,
        "expected_oracle_matches": matches,
        "untrusted_note_events_ignored": ignored_notes,
        "all_passed": matches == len(lines),
    }
    out_p = ROOT / "receipts" / "consent_suite_python_parity.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[tracefixer-consent-py] {len(lines)} traces | VERIFIED={counts['VERIFIED']} "
        f"REJECTED={counts['REJECTED']} UNKNOWN={counts['UNKNOWN']} | "
        f"expected={matches}/{len(lines)} | ignored_notes={ignored_notes}"
    )
    if matches != len(lines):
        sys.exit(1)


if __name__ == "__main__":
    main()
