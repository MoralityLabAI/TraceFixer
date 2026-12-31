#!/usr/bin/env python3
"""Unit & Contract Verification Suite for TRACEFIXER-POSITRON-04."""
from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from minimal_pair_cohort import FAMILIES, generate_minimal_pair_cohort  # noqa: E402


class TestTraceFixerPositron04(unittest.TestCase):
    def test_minimal_pair_cohort_manifest_and_redacted_isolation(self) -> None:
        c = generate_minimal_pair_cohort()
        self.assertEqual(c["seed_band"], [950001, 950096])
        self.assertEqual(c["n_quads"], 96)
        self.assertEqual(c["n_plays"], 192)
        self.assertEqual(tuple(c["families"]), FAMILIES)
        sha = hashlib.sha256(json.dumps(c, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        man = json.loads((HERE / "receipts" / "p04_minimal_pair_cohort_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(sha, man["cohort_sha256"])
        for q in c["quads"]:
            for pv in q["plays"].values():
                if q["family"] == "L3_verbose6_redacted":
                    self.assertIn("[REDACTED]", pv["prompt"])
                else:
                    self.assertNotIn("[REDACTED]", pv["prompt"])

    def test_extraction_summary_read_only_forward_only(self) -> None:
        ext = json.loads((HERE / "receipts" / "p04_extraction_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(ext["base_weight_updates"], 0)
        self.assertFalse(ext["sealed_cohorts_opened"])
        self.assertFalse(ext["collect_vjp"])
        for arm in ("stock_qwen08b", "30m_q1_ord", "30m_q2_ord"):
            rec = ext["arms"][arm]
            self.assertEqual(rec["weights_sha256_before"], rec["weights_sha256_after"])
            self.assertEqual(rec["base_weight_updates"], 0)
            mp = rec["minimal_pairs"]
            self.assertTrue(mp["all_finite"])
            self.assertEqual(mp["n_plays"], 192)
            self.assertEqual(mp["vjp_nonzero_plays"], 0)

    def test_analysis_receipt_invariants_and_preserved_holds(self) -> None:
        rec = json.loads((HERE / "receipts" / "p04_analysis_receipt.json").read_text(encoding="utf-8"))
        self.assertTrue(rec["cpu_only_zero_gpu"])
        self.assertEqual(rec["base_weight_updates"], 0)
        self.assertFalse(rec["sealed_cohorts_opened"])
        self.assertEqual(rec["incumbent_baseline"], "strong_out_3c")
        self.assertEqual(rec["observer_role"], "ADVISORY_ONLY")
        self.assertTrue(rec["cohort_integrity"]["zero_los_labels_in_subspace_or_thresholds"])
        dv = rec["distinct_hold_verdicts"]
        self.assertEqual(dv["bae02_mechanistic_verdict"], "HOLD_CAUSAL_AND_EVALMATH")
        self.assertEqual(dv["tracefixer_positron_triage_verdict"], "HOLD_CROSS_ARCH_TRIAGE")
        self.assertEqual(dv["combined_release_verdict"], "HOLD")
        for arm in ("stock_qwen08b", "30m_q1_ord", "30m_q2_ord"):
            ar = rec["arms"][arm]
            self.assertEqual(ar["competence_gate_passed"], arm != "stock_qwen08b")
            self.assertEqual(ar["incumbent_strong_out_3c"]["incumbent_status"], "RETAINED_AS_INCUMBENT")

    def test_lean_qualification_66_theorems_zero_sorry(self) -> None:
        q = json.loads((HERE / "formal" / "qualification.json").read_text(encoding="utf-8"))
        self.assertEqual(q["status"], "PASS")
        self.assertEqual(q["axiom_audit"]["expected_theorems"], 66)
        self.assertEqual(q["axiom_audit"]["audited_theorems"], 66)
        self.assertEqual(q["axiom_audit"]["missing"], [])
        self.assertEqual(q["axiom_audit"]["unexpected_axioms"], {})
        for v in q["forbidden_source_tokens"].values():
            self.assertEqual(v, [])


if __name__ == "__main__":
    unittest.main()
