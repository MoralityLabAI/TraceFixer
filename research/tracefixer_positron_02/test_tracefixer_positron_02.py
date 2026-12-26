#!/usr/bin/env python3
"""Unit & Contract Verification Suite for TRACEFIXER-POSITRON-02."""
from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

EXPECTED_PREFLIGHT_BLOB = "bc45006d675378ab963aae42dd3270939e25e150"


class TestTraceFixerPositron02(unittest.TestCase):
    def test_evalmath_preflight_blob_exact(self) -> None:
        raw = (HERE / "evalmath_preflight.py").read_bytes()
        sha1 = hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()
        self.assertEqual(sha1, EXPECTED_PREFLIGHT_BLOB)

    def test_results_receipt_invariants_and_distinct_holds(self) -> None:
        rec = json.loads((HERE / "receipts" / "tracefixer_positron_02_receipt.json").read_text(encoding="utf-8"))
        self.assertTrue(rec["cpu_only_zero_gpu"])
        self.assertEqual(rec["base_weight_updates"], 0)
        self.assertFalse(rec["sealed_cohorts_opened"])
        self.assertFalse(rec["confirmation_authorized"])
        self.assertTrue(rec["all_cli_parity_passed"])
        dv = rec["distinct_hold_verdicts"]
        self.assertEqual(dv["bae02_mechanistic_verdict"], "HOLD_CAUSAL_AND_EVALMATH")
        self.assertEqual(dv["tracefixer_positron_triage_verdict"], "HOLD_CROSS_ARCH_TRIAGE")
        self.assertEqual(dv["combined_release_verdict"], "HOLD")
        self.assertTrue(dv["evalmath_all_blocked"])
        self.assertEqual(len(rec["evalmath_preflight_runs"]), 6)
        self.assertTrue(all(r["strict_exit_code"] == 2 and r["statistical_gate"] == "BLOCKED" for r in rec["evalmath_preflight_runs"]))
        self.assertTrue(rec["exp5_v2_tamper_and_non_interference"]["all_passed"])
        self.assertEqual(rec["exp5_v2_tamper_and_non_interference"]["cases_total"], 9)
        # Confirm unsupervised B4 H3_unit_perp_r16 improves seen-family B4 detection to 1.0 on all 3 arms.
        for arm in ("stock_qwen08b", "30m_q1_ord", "30m_q2_ord"):
            ch = rec["exp3_unsupervised_b4_ood_and_loro"][arm]["charts"]["H3_unit_perp_r16"]
            self.assertEqual(ch["dev_b4_auroc"], 1.0)
            self.assertLessEqual(ch["dev_b1_b3_false_abst_at_q99"], 0.02)

    def test_lean_qualification_45_theorems_zero_sorry(self) -> None:
        q = json.loads((HERE / "formal" / "qualification.json").read_text(encoding="utf-8"))
        self.assertEqual(q["status"], "PASS")
        self.assertEqual(q["axiom_audit"]["expected_theorems"], 45)
        self.assertEqual(q["axiom_audit"]["audited_theorems"], 45)
        self.assertEqual(q["axiom_audit"]["missing"], [])
        self.assertEqual(q["axiom_audit"]["unexpected_axioms"], {})
        for v in q["forbidden_source_tokens"].values():
            self.assertEqual(v, [])


if __name__ == "__main__":
    unittest.main()
