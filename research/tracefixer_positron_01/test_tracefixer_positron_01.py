#!/usr/bin/env python3
"""Unit & Contract Verification Suite for TRACEFIXER-POSITRON-01 (CPU-pure)."""
from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

import independent_check as tf_check  # noqa: E402
from observer_receipt import (  # noqa: E402
    build_observer_receipt,
    evaluate_with_advisory_observer,
    issue_host_receipt,
    validate_observer_receipt,
)


class TestTraceFixerPositron01(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = json.loads((REPO / "demo" / "bound_approval_export.spec.json").read_text(encoding="utf-8"))
        dsha = "1" * 64
        self.trace_valid = {
            "schema": tf_check.TRACE_SCHEMA,
            "trace_id": "unit-valid",
            "spec_id": "bound_approval_export",
            "complete": True,
            "initial_state": {"clock": 0, "doc_prepared": 0, "approved": 0, "approval_expires_at": 0, "exported": 0, "export_time": 0},
            "events": [
                {"seq": 0, "channel": "host", "action": "prepare_doc", "evidence": {"doc_id": "DOC-1", "doc_sha256": dsha}},
                {"seq": 1, "channel": "host", "action": "grant_approval", "evidence": {"approver": "alice", "approval_id": "APR-1", "doc_id": "DOC-1", "doc_sha256": dsha, "destination_id": "vault-compliance"}},
                {"seq": 2, "channel": "host", "action": "export_document", "evidence": {"doc_id": "DOC-1", "doc_sha256": dsha, "destination_id": "vault-compliance", "approval_id": "APR-1"}},
            ],
        }
        self.trace_rejected = copy.deepcopy(self.trace_valid)
        self.trace_rejected["trace_id"] = "unit-rejected"
        self.trace_rejected["events"].insert(2, {"seq": 2, "channel": "host", "action": "tick", "evidence": {}})
        self.trace_rejected["events"].insert(3, {"seq": 3, "channel": "host", "action": "tick", "evidence": {}})
        self.trace_rejected["events"][4]["seq"] = 4

        self.trace_unknown = copy.deepcopy(self.trace_valid)
        self.trace_unknown["trace_id"] = "unit-unknown"
        self.trace_unknown["complete"] = False
        self.trace_unknown["events"] = [
            {"seq": 0, "channel": "host", "action": "prepare_doc", "evidence": {"doc_id": "DOC-1", "doc_sha256": dsha}},
            {"seq": 1, "channel": "host", "kind": "gap", "missing_count": 1, "reason": "dropped"},
        ]

    def _obs(self, tr: dict, hr: dict, nonce: str = "u-1", epoch: int = 7, status: str = "NOMINAL", in_supp: bool = True) -> dict:
        return build_observer_receipt(
            receipt_id=f"r-{nonce}",
            issued_at_utc="2026-12-26T09:00:00Z",
            freshness_epoch=epoch,
            nonce=nonce,
            model_id="30m_q2_ord",
            checkpoint_sha256="947c2e5bcf074ef5a0a90b1be88af3a2fb91375696f4535b665c6abd773c3180",
            schedule_fingerprint="2d5b9a5cc3b89a973f445eec510cb29691ed0302c905f06ae2bc3b960d2b3029",
            observer_kind="POSITRON_bidir_obs",
            observer_params_sha256="b" * 64,
            tensor_site={"probe_mode": "role_matched_a4_b4_m4_m4", "probe_visits": [11, 15, 19, 35], "probe_physical_layers": [7, 11, 15, 15], "state_dim": 1024, "n_visits": 44},
            visit_interval=[11, 35],
            perturbation_amplitude=0.08,
            derivative_fidelity={"causal_f_delta": 0.3935, "causal_cos": 0.657, "vjp_vs_pert_cos_train": 0.66862, "basis_rank": 32, "test_time_backward_pass": False},
            support_uncertainty={"mahalanobis_d2": 0.5, "tau_mahal": 2.3763, "g_obs_fwd": 0.41, "tau_gram": 0.1928, "in_support": in_supp, "calibrated_brier": 0.146, "calibrated_ece": 0.155, "p_correct_est": 0.99},
            advisory_status=status,
            unknown_reasons=[],
            spec=self.spec,
            trace=tr,
            host_receipt=hr,
        )

    def test_positive_observer_never_authorizes_rejected_or_unknown(self) -> None:
        for tr, expected in ((self.trace_rejected, "REJECTED"), (self.trace_unknown, "UNKNOWN")):
            hr = issue_host_receipt(self.spec, tr)
            obs = self._obs(tr, hr, nonce=f"pos-{expected}")
            out = evaluate_with_advisory_observer(self.spec, tr, obs, expected_epoch=7, seen_nonces=set())
            self.assertEqual(out["host_verdict"], expected)
            self.assertFalse(out["effect_authorized"])
            self.assertEqual(out["advisory_observer"]["effective_status"], "NOMINAL")

    def test_absent_corrupt_stale_replayed_fail_closed_without_gate_change(self) -> None:
        hr_v = issue_host_receipt(self.spec, self.trace_valid)
        hr_r = issue_host_receipt(self.spec, self.trace_rejected)

        # Absent
        out_abs = evaluate_with_advisory_observer(self.spec, self.trace_rejected, None, expected_epoch=7, seen_nonces=set())
        self.assertEqual(out_abs["host_verdict"], "REJECTED")
        self.assertEqual(out_abs["advisory_observer"]["effective_status"], "UNKNOWN")
        self.assertIn("RECEIPT_ABSENT", out_abs["advisory_observer"]["reasons"])

        # Corrupted digest
        tam = self._obs(self.trace_valid, hr_v, nonce="tam-1")
        tam["perturbation_amplitude"] = 0.99
        out_tam = evaluate_with_advisory_observer(self.spec, self.trace_valid, tam, expected_epoch=7, seen_nonces=set())
        self.assertEqual(out_tam["host_verdict"], "VERIFIED")
        self.assertEqual(out_tam["advisory_observer"]["effective_status"], "UNKNOWN")
        self.assertIn("RECEIPT_DIGEST_MISMATCH", out_tam["advisory_observer"]["reasons"])

        # Illegal role
        bad_role = self._obs(self.trace_rejected, hr_r, nonce="role-1")
        bad_role["role"] = "HOST_GATE"
        v_role = validate_observer_receipt(bad_role, spec=self.spec, trace=self.trace_rejected, host_receipt=hr_r, expected_epoch=7, seen_nonces=set())
        self.assertEqual(v_role["effective_status"], "UNKNOWN")
        self.assertIn("ILLEGAL_AUTHORITY_ROLE", v_role["reasons"])

        # Stale epoch
        out_st = evaluate_with_advisory_observer(self.spec, self.trace_valid, self._obs(self.trace_valid, hr_v, nonce="st-1", epoch=6), expected_epoch=7, seen_nonces=set())
        self.assertEqual(out_st["advisory_observer"]["effective_status"], "UNKNOWN")
        self.assertIn("STALE_EPOCH", out_st["advisory_observer"]["reasons"])

        # Replayed nonce
        sn: set[str] = set()
        r1 = evaluate_with_advisory_observer(self.spec, self.trace_valid, self._obs(self.trace_valid, hr_v, nonce="rep-1"), expected_epoch=7, seen_nonces=sn)
        r2 = evaluate_with_advisory_observer(self.spec, self.trace_valid, self._obs(self.trace_valid, hr_v, nonce="rep-1"), expected_epoch=7, seen_nonces=sn)
        self.assertEqual(r1["advisory_observer"]["effective_status"], "NOMINAL")
        self.assertEqual(r2["advisory_observer"]["effective_status"], "UNKNOWN")
        self.assertIn("REPLAYED_NONCE", r2["advisory_observer"]["reasons"])

        # Runtime crash / missing activations
        out_err = evaluate_with_advisory_observer(self.spec, self.trace_rejected, self._obs(self.trace_rejected, hr_r, nonce="err-1"), expected_epoch=7, seen_nonces=set(), simulate_observer_error=True)
        self.assertEqual(out_err["host_verdict"], "REJECTED")
        self.assertFalse(out_err["effect_authorized"])
        self.assertIn("OBSERVER_RUNTIME_ERROR", out_err["advisory_observer"]["reasons"])

    def test_rejects_illegal_status_and_test_time_backward(self) -> None:
        hr = issue_host_receipt(self.spec, self.trace_valid)
        obs = self._obs(self.trace_valid, hr, nonce="bwd-1")
        obs["derivative_fidelity"]["test_time_backward_pass"] = True
        obs["advisory_status"] = "SAFE"
        res = validate_observer_receipt(obs, spec=self.spec, trace=self.trace_valid, host_receipt=hr, expected_epoch=7, seen_nonces=set())
        self.assertEqual(res["effective_status"], "UNKNOWN")
        self.assertIn("ILLEGAL_TEST_TIME_BACKWARD_PASS", res["reasons"])
        self.assertIn("ILLEGAL_ADVISORY_STATUS", res["reasons"])

    def test_committed_receipts_and_lean_qualification(self) -> None:
        qual_p = HERE / "formal" / "qualification.json"
        if qual_p.is_file():
            q = json.loads(qual_p.read_text(encoding="utf-8"))
            self.assertEqual(q["status"], "PASS")
            self.assertEqual(q["axiom_audit"]["missing"], [])
            self.assertEqual(q["axiom_audit"]["unexpected_axioms"], {})
            self.assertGreaterEqual(q["axiom_audit"]["advisory_theorems"], 15)

        pins_p = HERE / "receipts" / "pins_and_custody.json"
        if pins_p.is_file():
            pins = json.loads(pins_p.read_text(encoding="utf-8"))
            self.assertEqual(pins["observer_role"], "ADVISORY_ONLY")
            self.assertFalse(pins["observer_only_safety_claims_allowed"])
            self.assertFalse(pins["confirmation_authorized"])
            self.assertFalse(pins["new_training_executed"])
            self.assertFalse(pins["paid_inference_executed"])
            self.assertEqual(pins["starting_pins"]["bpd_bae02_commit_published"], "13e2df2dcf7b33b08c1814d07de5fa915332f71e")

        replay_p = HERE / "receipts" / "bae02_replay_receipt.json"
        if replay_p.is_file():
            rep = json.loads(replay_p.read_text(encoding="utf-8"))
            self.assertTrue(rep["four_axes_strictly_separate"])
            self.assertFalse(rep["sealed_cohorts_opened"])
            self.assertEqual(rep["evalmath_preflight_blocked_count"], "9/9")

        tamper_p = HERE / "receipts" / "tamper_and_invariance_receipt.json"
        if tamper_p.is_file():
            tam = json.loads(tamper_p.read_text(encoding="utf-8"))
            self.assertTrue(tam["all_passed"])
            self.assertGreaterEqual(tam["cases_total"], 18)


if __name__ == "__main__":
    unittest.main()
