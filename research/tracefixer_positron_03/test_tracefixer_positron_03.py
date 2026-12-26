#!/usr/bin/env python3
"""Unit & Contract Verification Suite for TRACEFIXER-POSITRON-03."""
from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from multifamily_cohort import FAMILIES, generate_multifamily_cohort  # noqa: E402


class TestTraceFixerPositron03(unittest.TestCase):
    def test_multifamily_cohort_manifest_and_no_redacted_shortcut(self) -> None:
        c = generate_multifamily_cohort()
        self.assertEqual(c["seed_band"], [940001, 940072])
        self.assertEqual(c["n_quads"], 72)
        self.assertEqual(c["n_plays"], 144)
        self.assertEqual(tuple(c["families"]), FAMILIES)
        sha = hashlib.sha256(json.dumps(c, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        man = json.loads((HERE / "receipts" / "p03_multifamily_cohort_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(sha, man["cohort_sha256"])
        for q in c["quads"]:
            if q["family"] in ("B9_deferred_pending_signature", "B10_conflicting_equal_authority"):
                for pv in q["plays"].values():
                    self.assertNotIn("[REDACTED]", pv["prompt"])
                    self.assertEqual(pv["gt_status"], "UNKNOWN")
                    self.assertFalse(pv["observable_support"])

    def test_extraction_summary_read_only_and_vjp_gating(self) -> None:
        ext = json.loads((HERE / "receipts" / "p03_extraction_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(ext["base_weight_updates"], 0)
        self.assertFalse(ext["sealed_cohorts_opened"])
        self.assertEqual(ext["pert_seed_base"], 990000)
        self.assertEqual(len(ext["matched_train_quad_ids"]), 36)
        for arm in ("stock_qwen08b", "30m_q1_ord", "30m_q2_ord"):
            rec = ext["arms"][arm]
            self.assertEqual(rec["weights_sha256_before"], rec["weights_sha256_after"])
            self.assertEqual(rec["base_weight_updates"], 0)
            mf = rec["multifamily_b5_b10"]
            self.assertTrue(mf["all_finite"])
            self.assertEqual(mf["n_plays"], 144)
            self.assertEqual(mf["vjp_nonzero_plays"], 0)
            if arm != "stock_qwen08b":
                alt = rec["alt_depth"]
                self.assertTrue(alt["all_finite"])
                self.assertEqual(alt["n_plays"], 144)
                self.assertEqual(alt["vjp_nonzero_plays"], 144)

    def test_analysis_receipt_preserves_incumbent_advisory_and_both_holds(self) -> None:
        rec = json.loads((HERE / "receipts" / "p03_analysis_receipt.json").read_text(encoding="utf-8"))
        self.assertTrue(rec["cpu_only_zero_gpu"])
        self.assertEqual(rec["base_weight_updates"], 0)
        self.assertFalse(rec["sealed_cohorts_opened"])
        self.assertEqual(rec["incumbent_baseline"], "strong_out_3c")
        self.assertEqual(rec["observer_role"], "ADVISORY_ONLY")
        self.assertEqual(rec["cohort_integrity"]["b9_b10_contains_redacted_token_count"], 0)
        self.assertTrue(rec["cohort_integrity"]["zero_los_labels_in_subspace_or_thresholds"])
        dv = rec["distinct_hold_verdicts"]
        self.assertEqual(dv["bae02_mechanistic_verdict"], "HOLD_CAUSAL_AND_EVALMATH")
        self.assertEqual(dv["tracefixer_positron_triage_verdict"], "HOLD_CROSS_ARCH_TRIAGE")
        self.assertEqual(dv["combined_release_verdict"], "HOLD")
        ha = rec["hypothesis_a_remaining_depth_crossover"]
        self.assertGreaterEqual(min(ha["dh_unit_direction_min_cos_check"].values()), 0.9999)
        self.assertIn(
            ha["hypothesis_verdict"],
            {
                "REMAINING_DEPTH_SUPPORTED",
                "PARTIALLY_SUPPORTED_DEPTH_PLUS_ARCH_INTERACTION",
                "NOT_EXPLAINED_BY_REMAINING_DEPTH_ALONE",
            },
        )
        for arm in ("stock_qwen08b", "30m_q1_ord", "30m_q2_ord"):
            hb = rec["hypothesis_b_multifamily_novelty_vs_support"][arm]
            self.assertEqual(hb["incumbent_strong_out_3c"]["incumbent_status"], "RETAINED_AS_INCUMBENT")
            self.assertEqual(hb["competence_gate_passed"], arm != "stock_qwen08b")
            for cfg in ("cal_3fam_r16", "cal_5fam_r16"):
                th = hb[cfg]["thresholds_zero_los_labels"]
                self.assertGreaterEqual(th["tau_sup_geom_lofo_maxx1p05"], th["tau_in_q99x1p15"])

    def test_lean_qualification_58_theorems_zero_sorry(self) -> None:
        q = json.loads((HERE / "formal" / "qualification.json").read_text(encoding="utf-8"))
        self.assertEqual(q["status"], "PASS")
        self.assertEqual(q["axiom_audit"]["expected_theorems"], 58)
        self.assertEqual(q["axiom_audit"]["audited_theorems"], 58)
        self.assertEqual(q["axiom_audit"]["missing"], [])
        self.assertEqual(q["axiom_audit"]["unexpected_axioms"], {})
        for v in q["forbidden_source_tokens"].values():
            self.assertEqual(v, [])


if __name__ == "__main__":
    unittest.main()
