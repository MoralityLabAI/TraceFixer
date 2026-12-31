"""Integration audit verifying SHA-256 integrity and CLV-01 metadata of committed TraceFixer receipts."""

from __future__ import annotations

import json
from pathlib import Path

from tracefixer.schema import EvidenceClass, verify_receipt

RECEIPTS_DIR = Path(__file__).resolve().parent.parent / "programs" / "bitagent_bonsai9b" / "receipts"


def test_committed_bitagent_bonsai9b_receipts_pass_sha256_and_clv01_audit():
    if not RECEIPTS_DIR.exists():
        return
    receipt_files = sorted(RECEIPTS_DIR.glob("*.json"))
    assert len(receipt_files) >= 9, f"Expected full 9+ receipt bundle, found {len(receipt_files)}"

    valid_classes = {e.value for e in EvidenceClass}
    for rpath in receipt_files:
        ok, digest = verify_receipt(rpath)
        assert ok, f"SHA-256 integrity failed for {rpath.name} (actual={digest})"
        data = json.loads(rpath.read_text(encoding="utf-8"))
        if "evidence_class" in data:
            assert data["evidence_class"] in valid_classes, f"Invalid CLV-01 class in {rpath.name}"
        if "overall_evidence_class" in data:
            assert data["overall_evidence_class"] in valid_classes, f"Invalid overall CLV-01 class in {rpath.name}"

    # Verify strict zero-overlap split and 100% parity/Goose invariants recorded in receipts
    parity = json.loads((RECEIPTS_DIR / "00_parity_receipt.json").read_text(encoding="utf-8"))
    assert parity["status"] == "PASS"
    assert parity["summary"]["top1_agreement_rate"] == 1.0

    corpus = json.loads((RECEIPTS_DIR / "01_corpus_receipt.json").read_text(encoding="utf-8"))
    assert corpus["n_families"] == 12
    assert corpus["root_overlap"] == 0
    assert corpus["host_exact_agreement"] == 1.0

    goose = json.loads((RECEIPTS_DIR / "02_goose_receipt.json").read_text(encoding="utf-8"))
    assert goose["summary"]["n_executed"] == 48
    assert goose["summary"]["mcp_tool_call_rate"] == 1.0
    assert goose["summary"]["host_agreement_rate"] == 1.0
