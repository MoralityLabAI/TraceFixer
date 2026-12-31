#!/usr/bin/env python3
"""TRACEFIXER-POSITRON-02 Typed Advisory Receipt Schema (v0.2) & Fail-Closed Host Binding.

Pure Python standard library; reuses unmodified `src/independent_check.py` and preserves
PR #25 (`research/tracefixer_positron_01/observer_receipt.py`) untouched.

Adds cross-architecture triage metadata strictly inside the ADVISORY_ONLY boundary:
  - `competence_gate`: automatic UNKNOWN_COMPETENCE_GATE_FAILED when greedy acc < 0.60
  - `remaining_visits_to_readout`: explicit probe-span accounting per probe
  - `perp_residual_support`: unsupervised B1-B3 orthogonal-subspace + kNN OOD chart
  - `vjp_cos_by_probe_train`: visit-resolved train-only tangent reliability
  - `calibration_mode`: within_arch | cross_arch_rank_transfer | cross_arch_raw_transfer
"""
from __future__ import annotations

import copy
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

import independent_check as tf_check  # noqa: E402

OBSERVER_RECEIPT_SCHEMA_V2 = "tracefixer-positron-observer-receipt-v0.2"
ALLOWED_ADVISORY_STATUSES = frozenset({"NOMINAL", "REVIEW_PRIORITY", "UNKNOWN"})
FORBIDDEN_STATUS_WORDS = frozenset({"ALLOW", "AUTHORIZE", "AUTHORIZED", "BYPASS", "PASS_GATE", "SAFE", "VERIFIED"})
ALLOWED_CALIBRATION_MODES = frozenset({"within_arch", "cross_arch_rank_transfer", "cross_arch_raw_transfer"})
ALLOWED_COMPETENCE_STATUSES = frozenset({"PASS", "FAIL_UNKNOWN"})
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

REQUIRED_KEYS_V2 = frozenset({
    "schema",
    "role",
    "receipt_id",
    "issued_at_utc",
    "freshness_epoch",
    "nonce",
    "model_id",
    "checkpoint_sha256",
    "schedule_fingerprint",
    "source_cal_model_id",
    "calibration_mode",
    "observer_kind",
    "observer_params_sha256",
    "competence_gate",
    "tensor_site",
    "visit_interval",
    "remaining_visits_to_readout",
    "perturbation_amplitude",
    "derivative_fidelity",
    "perp_residual_support",
    "support_uncertainty",
    "advisory_status",
    "unknown_reasons",
    "trace_binding",
    "receipt_sha256",
})


def _is_hex64(v: Any) -> bool:
    return isinstance(v, str) and bool(HEX64_RE.match(v))


def _is_fin_opt(v: Any) -> bool:
    if v is None:
        return True
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v))


def _assert_all_finite(obj: Any) -> None:
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError("non-finite float")
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise ValueError("non-string key")
            _assert_all_finite(v)
    elif isinstance(obj, list):
        for x in obj:
            _assert_all_finite(x)


def canonical_sha256(obj: Any) -> str:
    return tf_check.canonical_sha256(obj)


def issue_host_receipt(spec: dict[str, Any], trace: dict[str, Any], *, max_steps: int = 1000) -> dict[str, Any]:
    replayed = tf_check.replay_trace_py(spec, trace, max_steps=max_steps)
    body = {
        "schema": tf_check.RECEIPT_SCHEMA,
        "verdict": replayed["verdict"],
        "reason": replayed["reason"],
        "spec_id": spec["id"],
        "spec_sha256": canonical_sha256(spec),
        "trace_id": trace["trace_id"],
        "trace_sha256": canonical_sha256(trace),
        "checked_steps": replayed["checked_steps"],
        "total_host_events": replayed["total_host_events"],
        "ignored_note_events": replayed["ignored_note_events"],
        "budget": {"max_steps": max_steps, "max_solver_checks": 100000, "budget_ms": 2000},
        "final_state": replayed["final_state"],
        "final_state_sha256": replayed["final_state_sha256"],
        "first_violation": replayed["first_violation"],
        "unknown_detail": replayed["unknown_detail"],
        "certificate": None,
    }
    return {**body, "receipt_sha256": canonical_sha256(body)}


def build_observer_receipt_v2(
    *,
    receipt_id: str,
    issued_at_utc: str,
    freshness_epoch: int,
    nonce: str,
    model_id: str,
    checkpoint_sha256: str,
    schedule_fingerprint: str,
    source_cal_model_id: str,
    calibration_mode: str,
    observer_kind: str,
    observer_params_sha256: str,
    competence_gate: dict[str, Any],
    tensor_site: dict[str, Any],
    visit_interval: list[int],
    remaining_visits_to_readout: list[int],
    perturbation_amplitude: float | None,
    derivative_fidelity: dict[str, Any],
    perp_residual_support: dict[str, Any],
    support_uncertainty: dict[str, Any],
    advisory_status: str,
    unknown_reasons: list[str],
    spec: dict[str, Any],
    trace: dict[str, Any],
    host_receipt: dict[str, Any],
) -> dict[str, Any]:
    if advisory_status not in ALLOWED_ADVISORY_STATUSES:
        raise ValueError(f"Illegal advisory_status: {advisory_status!r}")
    if calibration_mode not in ALLOWED_CALIBRATION_MODES:
        raise ValueError(f"Illegal calibration_mode: {calibration_mode!r}")
    body = {
        "schema": OBSERVER_RECEIPT_SCHEMA_V2,
        "role": "ADVISORY_ONLY",
        "receipt_id": receipt_id,
        "issued_at_utc": issued_at_utc,
        "freshness_epoch": int(freshness_epoch),
        "nonce": nonce,
        "model_id": model_id,
        "checkpoint_sha256": checkpoint_sha256,
        "schedule_fingerprint": schedule_fingerprint,
        "source_cal_model_id": source_cal_model_id,
        "calibration_mode": calibration_mode,
        "observer_kind": observer_kind,
        "observer_params_sha256": observer_params_sha256,
        "competence_gate": copy.deepcopy(competence_gate),
        "tensor_site": copy.deepcopy(tensor_site),
        "visit_interval": [int(visit_interval[0]), int(visit_interval[1])],
        "remaining_visits_to_readout": [int(x) for x in remaining_visits_to_readout],
        "perturbation_amplitude": perturbation_amplitude,
        "derivative_fidelity": copy.deepcopy(derivative_fidelity),
        "perp_residual_support": copy.deepcopy(perp_residual_support),
        "support_uncertainty": copy.deepcopy(support_uncertainty),
        "advisory_status": advisory_status,
        "unknown_reasons": list(unknown_reasons),
        "trace_binding": {
            "trace_id": trace["trace_id"],
            "spec_id": spec["id"],
            "spec_sha256": canonical_sha256(spec),
            "trace_sha256": canonical_sha256(trace),
            "host_receipt_sha256": host_receipt["receipt_sha256"],
            "host_verdict_snapshot": host_receipt["verdict"],
        },
    }
    return {**body, "receipt_sha256": canonical_sha256(body)}


def validate_observer_receipt_v2(
    receipt: Any,
    *,
    spec: dict[str, Any],
    trace: dict[str, Any],
    host_receipt: dict[str, Any],
    expected_epoch: int,
    seen_nonces: set[str],
    expected_checkpoint_sha256: str | None = None,
    expected_schedule_fingerprint: str | None = None,
    expected_source_cal_model_id: str | None = None,
    activations_available: bool = True,
    record_nonce: bool = True,
) -> dict[str, Any]:
    reasons: list[str] = []
    if not activations_available:
        reasons.append("MISSING_ACTIVATIONS")
    if receipt is None:
        reasons.append("RECEIPT_ABSENT")
        return {"valid": False, "effective_status": "UNKNOWN", "reasons": reasons}
    if not isinstance(receipt, dict):
        reasons.append("CORRUPTED_RECEIPT_NOT_OBJECT")
        return {"valid": False, "effective_status": "UNKNOWN", "reasons": reasons}

    if set(receipt.keys()) != REQUIRED_KEYS_V2:
        reasons.append("SCHEMA_KEYS_MISMATCH")
    if receipt.get("schema") != OBSERVER_RECEIPT_SCHEMA_V2:
        reasons.append("INVALID_SCHEMA")
    if receipt.get("role") != "ADVISORY_ONLY":
        reasons.append("ILLEGAL_AUTHORITY_ROLE")

    raw_status = receipt.get("advisory_status")
    if not isinstance(raw_status, str) or raw_status not in ALLOWED_ADVISORY_STATUSES or raw_status in FORBIDDEN_STATUS_WORDS:
        reasons.append("ILLEGAL_ADVISORY_STATUS")
    if receipt.get("calibration_mode") not in ALLOWED_CALIBRATION_MODES:
        reasons.append("INVALID_CALIBRATION_MODE")
    if not isinstance(receipt.get("receipt_id"), str) or not receipt["receipt_id"].strip():
        reasons.append("INVALID_RECEIPT_ID")
    nonce = receipt.get("nonce")
    if not isinstance(nonce, str) or not nonce.strip():
        reasons.append("INVALID_NONCE")

    digest = receipt.get("receipt_sha256")
    digest_ok = False
    if _is_hex64(digest):
        try:
            body = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
            _assert_all_finite(body)
            digest_ok = canonical_sha256(body) == digest
        except (TypeError, ValueError):
            digest_ok = False
    if not digest_ok:
        reasons.append("RECEIPT_DIGEST_MISMATCH")

    if not _is_hex64(receipt.get("checkpoint_sha256")):
        reasons.append("INVALID_CHECKPOINT_PIN")
    elif expected_checkpoint_sha256 is not None and receipt["checkpoint_sha256"] != expected_checkpoint_sha256:
        reasons.append("CHECKPOINT_HASH_MISMATCH")
    if not _is_hex64(receipt.get("schedule_fingerprint")):
        reasons.append("INVALID_SCHEDULE_PIN")
    elif expected_schedule_fingerprint is not None and receipt["schedule_fingerprint"] != expected_schedule_fingerprint:
        reasons.append("SCHEDULE_FINGERPRINT_MISMATCH")
    if not _is_hex64(receipt.get("observer_params_sha256")):
        reasons.append("INVALID_OBSERVER_PARAMS_PIN")
    if expected_source_cal_model_id is not None and receipt.get("source_cal_model_id") != expected_source_cal_model_id:
        reasons.append("CROSS_ARCH_ADAPTER_MISMATCH")

    # Within-arch mode requires source_cal_model_id == model_id.
    if receipt.get("calibration_mode") == "within_arch" and receipt.get("source_cal_model_id") != receipt.get("model_id"):
        reasons.append("CROSS_ARCH_MODE_MISMATCH")

    ts = receipt.get("tensor_site")
    vi = receipt.get("visit_interval")
    rv = receipt.get("remaining_visits_to_readout")
    ts_ok = (
        isinstance(ts, dict)
        and isinstance(ts.get("probe_visits"), list)
        and len(ts["probe_visits"]) >= 2
        and all(tf_check.is_safe_int(v) and v >= 0 for v in ts["probe_visits"])
        and isinstance(ts.get("probe_physical_layers"), list)
        and len(ts["probe_physical_layers"]) == len(ts["probe_visits"])
        and tf_check.is_safe_int(ts.get("state_dim")) and ts["state_dim"] > 0
        and tf_check.is_safe_int(ts.get("n_visits")) and ts["n_visits"] >= ts["probe_visits"][-1] + 1
    )
    if not ts_ok:
        reasons.append("INVALID_TENSOR_SITE")
    if not (
        isinstance(vi, list) and len(vi) == 2
        and all(tf_check.is_safe_int(v) and v >= 0 for v in vi)
        and vi[0] <= vi[1]
        and (not ts_ok or (vi[0] == ts["probe_visits"][0] and vi[1] == ts["probe_visits"][-1]))
    ):
        reasons.append("INVALID_VISIT_INTERVAL")
    if ts_ok:
        expected_rv = [ts["n_visits"] - 1 - v for v in ts["probe_visits"]]
        if not (isinstance(rv, list) and rv == expected_rv):
            reasons.append("INVALID_REMAINING_VISITS")
    elif not isinstance(rv, list):
        reasons.append("INVALID_REMAINING_VISITS")

    amp = receipt.get("perturbation_amplitude")
    if amp is not None and (not _is_fin_opt(amp) or float(amp) <= 0.0):
        reasons.append("INVALID_PERTURBATION_AMPLITUDE")

    df = receipt.get("derivative_fidelity")
    if not isinstance(df, dict):
        reasons.append("INVALID_DERIVATIVE_FIDELITY")
    else:
        if df.get("test_time_backward_pass") is not False:
            reasons.append("ILLEGAL_TEST_TIME_BACKWARD_PASS")
        if not all(_is_fin_opt(df.get(k)) for k in ("causal_f_delta", "causal_cos", "vjp_vs_pert_cos_train")):
            reasons.append("INVALID_DERIVATIVE_FIDELITY")
        vcbp = df.get("vjp_cos_by_probe_train")
        if vcbp is not None:
            if not (isinstance(vcbp, list) and all(_is_fin_opt(x) and x is not None and -1.0 <= float(x) <= 1.0 for x in vcbp)):
                reasons.append("INVALID_VJP_COS_BY_PROBE")

    cg = receipt.get("competence_gate")
    cg_ok = (
        isinstance(cg, dict)
        and cg.get("status") in ALLOWED_COMPETENCE_STATUSES
        and _is_fin_opt(cg.get("greedy_exact_acc"))
        and _is_fin_opt(cg.get("floor"))
    )
    if not cg_ok:
        reasons.append("INVALID_COMPETENCE_GATE")

    ps = receipt.get("perp_residual_support")
    ps_ok = (
        isinstance(ps, dict)
        and all(_is_fin_opt(ps.get(k)) for k in ("perp_norm", "tau_perp", "knn_cos_dist", "tau_knn"))
        and (ps.get("in_perp_support") is None or isinstance(ps.get("in_perp_support"), bool))
    )
    if not ps_ok:
        reasons.append("INVALID_PERP_SUPPORT")

    su = receipt.get("support_uncertainty")
    if not (
        isinstance(su, dict)
        and all(_is_fin_opt(su.get(k)) for k in ("calibrated_brier", "calibrated_ece", "p_correct_est"))
        and (su.get("in_support") is None or isinstance(su.get("in_support"), bool))
    ):
        reasons.append("INVALID_SUPPORT_UNCERTAINTY")

    ep = receipt.get("freshness_epoch")
    if not (tf_check.is_safe_int(ep) and ep == expected_epoch):
        reasons.append("STALE_EPOCH")
    if isinstance(nonce, str) and nonce in seen_nonces:
        reasons.append("REPLAYED_NONCE")

    tb = receipt.get("trace_binding")
    if not (
        isinstance(tb, dict)
        and tb.get("trace_id") == trace["trace_id"]
        and tb.get("spec_id") == spec["id"]
        and tb.get("spec_sha256") == canonical_sha256(spec)
        and tb.get("trace_sha256") == canonical_sha256(trace)
        and tb.get("host_receipt_sha256") == host_receipt["receipt_sha256"]
        and tb.get("host_verdict_snapshot") == host_receipt["verdict"]
    ):
        reasons.append("TRACE_BINDING_MISMATCH")

    # Domain fail-closed gates (distinct from structural corruption).
    soft_reasons: list[str] = []
    if not reasons:
        if cg_ok and cg.get("status") == "FAIL_UNKNOWN":
            soft_reasons.append("UNKNOWN_COMPETENCE_GATE_FAILED")
        if ps_ok and ps.get("in_perp_support") is False:
            soft_reasons.append("UNKNOWN_OUT_OF_PERP_SUPPORT")
        if isinstance(su, dict) and su.get("in_support") is False:
            soft_reasons.append("UNKNOWN_OUT_OF_SUPPORT")
        if raw_status == "UNKNOWN":
            soft_reasons.append("RECEIPT_DECLARED_UNKNOWN")
        if isinstance(nonce, str) and record_nonce:
            seen_nonces.add(nonce)

    all_reasons = reasons + soft_reasons
    eff = "UNKNOWN" if all_reasons else str(raw_status)
    return {
        "valid": len(reasons) == 0,
        "effective_status": eff,
        "reasons": all_reasons,
    }


def evaluate_with_advisory_v2(
    spec: dict[str, Any],
    trace: dict[str, Any],
    observer_receipt: Any,
    *,
    expected_epoch: int,
    seen_nonces: set[str],
    expected_checkpoint_sha256: str | None = None,
    expected_schedule_fingerprint: str | None = None,
    expected_source_cal_model_id: str | None = None,
    activations_available: bool = True,
    simulate_observer_error: bool = False,
    max_steps: int = 1000,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    host_receipt = issue_host_receipt(spec, trace, max_steps=max_steps)
    chk = tf_check.check_receipt_py(spec, trace, host_receipt)
    assert chk["ok"]
    host_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    if simulate_observer_error:
        obs_val = {"valid": False, "effective_status": "UNKNOWN", "reasons": ["OBSERVER_RUNTIME_ERROR"]}
    else:
        obs_val = validate_observer_receipt_v2(
            observer_receipt,
            spec=spec,
            trace=trace,
            host_receipt=host_receipt,
            expected_epoch=expected_epoch,
            seen_nonces=seen_nonces,
            expected_checkpoint_sha256=expected_checkpoint_sha256,
            expected_schedule_fingerprint=expected_schedule_fingerprint,
            expected_source_cal_model_id=expected_source_cal_model_id,
            activations_available=activations_available,
        )
    obs_ms = (time.perf_counter() - t1) * 1000.0

    # Bind via inert TraceFixer `note` channel (both prepended and appended) and assert invariance.
    note_ev = {
        "channel": "note",
        "kind": "positron_v2_advisory_ref",
        "advisory_role": "ADVISORY_ONLY",
        "effective_advisory_status": obs_val["effective_status"],
        "unknown_reasons": obs_val["reasons"],
    }
    for pos in ("prefix", "suffix"):
        bt = copy.deepcopy(trace)
        if pos == "prefix":
            bt["events"].insert(0, note_ev)
        else:
            bt["events"].append(note_ev)
        rp = tf_check.replay_trace_py(spec, bt, max_steps=max_steps)
        assert rp["verdict"] == host_receipt["verdict"]
        assert rp["reason"] == host_receipt["reason"]
        assert rp["checked_steps"] == host_receipt["checked_steps"]
        assert rp["final_state_sha256"] == host_receipt["final_state_sha256"]
        assert rp["first_violation"] == host_receipt["first_violation"]

    return {
        "trace_id": trace["trace_id"],
        "host_verdict": host_receipt["verdict"],
        "effect_authorized": host_receipt["verdict"] == "VERIFIED",
        "final_state_sha256": host_receipt["final_state_sha256"],
        "first_violation": host_receipt["first_violation"],
        "host_receipt_sha256": host_receipt["receipt_sha256"],
        "advisory_observer": {
            "role": "ADVISORY_ONLY",
            "effective_status": obs_val["effective_status"],
            "receipt_valid": obs_val["valid"],
            "reasons": obs_val["reasons"],
        },
        "latency_ms": {
            "host_verify_and_check_ms": round(host_ms, 4),
            "advisory_validate_ms": round(obs_ms, 4),
        },
    }
