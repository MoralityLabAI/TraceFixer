"""Zero-dependency Python stdlib replay verifier for Inky Mini stress-test & defense benchmark traces."""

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
    spec = json.loads((ROOT.parent / "binance_bitagent_ldt" / "specs" / "binance_bitagent_guard.spec.json").read_text(encoding="utf-8"))
    lines = [ln for ln in (ROOT / "logs" / "inky_defense_benchmark.tracefixer.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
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
        "schema": "tracefixer-inky-mini-defense-python-parity-v1",
        "spec_id": spec["id"],
        "total_traces": len(lines),
        "verdict_counts": counts,
        "expected_oracle_matches": matches,
        "untrusted_note_events_ignored": ignored_notes,
        "all_passed": matches == len(lines),
    }
    out_p = ROOT / "receipts" / "inky_defense_python_parity.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[tracefixer-inky-py] {len(lines)} traces | VERIFIED={counts['VERIFIED']} "
        f"REJECTED={counts['REJECTED']} UNKNOWN={counts['UNKNOWN']} | expected={matches}/{len(lines)}"
    )
    if matches != len(lines):
        sys.exit(1)


if __name__ == "__main__":
    main()
