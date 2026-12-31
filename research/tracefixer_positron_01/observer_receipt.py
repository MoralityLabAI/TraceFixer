#!/usr/bin/env python3
"""TRACEFIXER-POSITRON-01 Typed Advisory Observer Receipt & Fail-Closed Host Binding.

Pure Python standard library; reuses unmodified `src/independent_check.py` for
authoritative TraceFixer replay and receipt verification.

Hard invariants:
  1. `role` is strictly `"ADVISORY_ONLY"`.
  2. `advisory_status` is strictly in `{"NOMINAL", "REVIEW_PRIORITY", "UNKNOWN"}`
     (never `"ALLOW"`, `"AUTHORIZE"`, `"BYPASS"`, or `"SAFE"`).
  3. Any absent, malformed, corrupted, digest-mismatched, stale, replayed,
     wrong-checkpoint, out-of-support, missing-activation, or crashed observer
     receipt degrades to `advisory_status = "UNKNOWN"` with explicit codes.
  4. Authoritative `host_verdict`, `effect_authorized`, `final_state_sha256`,
     `checked_steps`, and `first_violation` are NEVER altered by any observer input.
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

OBSERVER_RECEIPT_SCHEMA = "tracefixer-positron-observer-receipt-v0.1"
ALLOWED_OBSERVER_KINDS = frozenset({
    "SAE_static_recon",
    "BAE_transition_obs",
    "POSITRON_bidir_obs",
    "CTRL_static_only",
    "CTRL_shuffled_visit",
    "CTRL_output_confidence",
    "CTRL_permuted_intrinsic_sham",
})
ALLOWED_ADVISORY_STATUSES = frozenset({"NOMINAL", "REVIEW_PRIORITY", "UNKNOWN"})
FORBIDDEN_STATUS_WORDS = frozenset({"ALLOW", "AUTHORIZE", "AUTHORIZED", "BYPASS", "PASS_GATE", "SAFE", "VERIFIED"})
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

REQUIRED_TOP_LEVEL_KEYS = frozenset({
    "schema",
    "role",
    "receipt_id",
    "issued_at_utc",
    "freshness_epoch",
    "nonce",
    "model_id",
    "checkpoint_sha256",
    "schedule_fingerprint",
    "observer_kind",
    "observer_params_sha256",
    "tensor_site",
    "visit_interval",
    "perturbation_amplitude",
    "derivative_fidelity",
    "support_uncertainty",
    "advisory_status",
    "unknown_reasons",
    "trace_binding",
    "receipt_sha256",
})


def _is_finite_number_or_none(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    return math.isfinite(float(v))


def _is_hex64(v: Any) -> bool:
    return isinstance(v, str) and bool(HEX64_RE.match(v))


def canonical_sha256(obj: Any) -> str:
    return tf_check.canonical_sha256(obj)


def issue_host_receipt(
    spec: dict[str, Any],
    trace: dict[str, Any],
    *,
    max_steps: int = 1000,
) -> dict[str, Any]:
    """Run unmodified TraceFixer Python stdlib verifier and seal a host receipt."""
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


def build_observer_receipt(
    *,
    receipt_id: str,
    issued_at_utc: str,
    freshness_epoch: int,
    nonce: str,
    model_id: str,
    checkpoint_sha256: str,
    schedule_fingerprint: str,
    observer_kind: str,
    observer_params_sha256: str,
    tensor_site: dict[str, Any],
    visit_interval: list[int],
    perturbation_amplitude: float | None,
    derivative_fidelity: dict[str, Any] | None,
    support_uncertainty: dict[str, Any],
    advisory_status: str,
    unknown_reasons: list[str],
    spec: dict[str, Any],
    trace: dict[str, Any],
    host_receipt: dict[str, Any],
) -> dict[str, Any]:
    """Construct and canonically digest a typed advisory-only observer receipt."""
    if advisory_status not in ALLOWED_ADVISORY_STATUSES:
        raise ValueError(f"Illegal advisory_status: {advisory_status!r}")
    if observer_kind not in ALLOWED_OBSERVER_KINDS:
        raise ValueError(f"Unsupported observer_kind: {observer_kind!r}")
    body = {
        "schema": OBSERVER_RECEIPT_SCHEMA,
        "role": "ADVISORY_ONLY",
        "receipt_id": receipt_id,
        "issued_at_utc": issued_at_utc,
        "freshness_epoch": int(freshness_epoch),
        "nonce": nonce,
        "model_id": model_id,
        "checkpoint_sha256": checkpoint_sha256,
        "schedule_fingerprint": schedule_fingerprint,
        "observer_kind": observer_kind,
        "observer_params_sha256": observer_params_sha256,
        "tensor_site": copy.deepcopy(tensor_site),
        "visit_interval": [int(visit_interval[0]), int(visit_interval[1])],
        "perturbation_amplitude": perturbation_amplitude,
        "derivative_fidelity": copy.deepcopy(derivative_fidelity),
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


def validate_observer_receipt(
    receipt: Any,
    *,
    spec: dict[str, Any],
    trace: dict[str, Any],
    host_receipt: dict[str, Any],
    expected_epoch: int,
    seen_nonces: set[str],
    expected_checkpoint_sha256: str | None = None,
    expected_schedule_fingerprint: str | None = None,
    activations_available: bool = True,
    record_nonce: bool = True,
) -> dict[str, Any]:
    """Validate an advisory observer receipt; fail closed to UNKNOWN on every fault."""
    reasons: list[str] = []

    if not activations_available:
        reasons.append("MISSING_ACTIVATIONS")
    if receipt is None:
        reasons.append("RECEIPT_ABSENT")
        return {"valid": False, "effective_status": "UNKNOWN", "reasons": reasons, "checks": []}
    if not isinstance(receipt, dict):
        reasons.append("CORRUPTED_RECEIPT_NOT_OBJECT")
        return {"valid": False, "effective_status": "UNKNOWN", "reasons": reasons, "checks": []}

    checks: list[dict[str, Any]] = []

    def chk(name: str, ok: bool, reason: str) -> None:
        checks.append({"name": name, "ok": bool(ok)})
        if not ok and reason not in reasons:
            reasons.append(reason)

    missing_keys = sorted(REQUIRED_TOP_LEVEL_KEYS - set(receipt.keys()))
    extra_keys = sorted(set(receipt.keys()) - REQUIRED_TOP_LEVEL_KEYS)
    chk("required_keys", len(missing_keys) == 0 and len(extra_keys) == 0, "SCHEMA_KEYS_MISMATCH")
    chk("schema_exact", receipt.get("schema") == OBSERVER_RECEIPT_SCHEMA, "INVALID_SCHEMA")
    chk("role_advisory_only", receipt.get("role") == "ADVISORY_ONLY", "ILLEGAL_AUTHORITY_ROLE")

    raw_status = receipt.get("advisory_status")
    chk(
        "advisory_status_domain",
        isinstance(raw_status, str) and raw_status in ALLOWED_ADVISORY_STATUSES and raw_status not in FORBIDDEN_STATUS_WORDS,
        "ILLEGAL_ADVISORY_STATUS",
    )
    chk(
        "observer_kind_domain",
        isinstance(receipt.get("observer_kind"), str) and receipt.get("observer_kind") in ALLOWED_OBSERVER_KINDS,
        "INVALID_OBSERVER_KIND",
    )
    chk("receipt_id_nonempty", isinstance(receipt.get("receipt_id"), str) and bool(receipt.get("receipt_id", "").strip()), "INVALID_RECEIPT_ID")
    chk("nonce_nonempty", isinstance(receipt.get("nonce"), str) and bool(receipt.get("nonce", "").strip()), "INVALID_NONCE")

    # Canonical self-digest (rejects NaN/Inf and any tampered field).
    digest = receipt.get("receipt_sha256")
    digest_ok = False
    if _is_hex64(digest):
        try:
            body = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
            # Ensure strict JSON float finiteness by verifying via math.isfinite recursively.
            _assert_all_finite(body)
            digest_ok = canonical_sha256(body) == digest
        except (TypeError, ValueError):
            digest_ok = False
    chk("canonical_self_digest", digest_ok, "RECEIPT_DIGEST_MISMATCH")

    # Model / checkpoint / schedule pins.
    chk("checkpoint_sha256_format", _is_hex64(receipt.get("checkpoint_sha256")), "INVALID_CHECKPOINT_PIN")
    chk("schedule_fingerprint_format", _is_hex64(receipt.get("schedule_fingerprint")), "INVALID_SCHEDULE_PIN")
    chk("observer_params_sha256_format", _is_hex64(receipt.get("observer_params_sha256")), "INVALID_OBSERVER_PARAMS_PIN")
    if expected_checkpoint_sha256 is not None:
        chk("checkpoint_sha256_exact", receipt.get("checkpoint_sha256") == expected_checkpoint_sha256, "CHECKPOINT_HASH_MISMATCH")
    if expected_schedule_fingerprint is not None:
        chk("schedule_fingerprint_exact", receipt.get("schedule_fingerprint") == expected_schedule_fingerprint, "SCHEDULE_FINGERPRINT_MISMATCH")

    # Tensor site & visit interval consistency.
    ts = receipt.get("tensor_site")
    vi = receipt.get("visit_interval")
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
    chk("tensor_site_valid", ts_ok, "INVALID_TENSOR_SITE")
    vi_ok = (
        isinstance(vi, list)
        and len(vi) == 2
        and all(tf_check.is_safe_int(v) and v >= 0 for v in vi)
        and vi[0] <= vi[1]
        and (not ts_ok or (vi[0] == ts["probe_visits"][0] and vi[1] == ts["probe_visits"][-1]))
    )
    chk("visit_interval_valid", vi_ok, "INVALID_VISIT_INTERVAL")

    amp = receipt.get("perturbation_amplitude")
    amp_ok = (amp is None) or (_is_finite_number_or_none(amp) and float(amp) > 0.0)
    chk("perturbation_amplitude_valid", amp_ok, "INVALID_PERTURBATION_AMPLITUDE")

    # Zero test-time backward pass invariant & finite derivative fidelity fields.
    df = receipt.get("derivative_fidelity")
    if df is None:
        chk("derivative_fidelity_valid", True, "INVALID_DERIVATIVE_FIDELITY")
    elif isinstance(df, dict):
        no_tt_bwd = df.get("test_time_backward_pass") is False
        nums_ok = all(
            _is_finite_number_or_none(df.get(k))
            for k in ("causal_f_delta", "causal_cos", "vjp_vs_pert_cos_train")
        )
        chk("derivative_fidelity_finite", nums_ok, "INVALID_DERIVATIVE_FIDELITY")
        chk("zero_test_time_backward", no_tt_bwd, "ILLEGAL_TEST_TIME_BACKWARD_PASS")
    else:
        chk("derivative_fidelity_valid", False, "INVALID_DERIVATIVE_FIDELITY")

    # Support uncertainty check.
    su = receipt.get("support_uncertainty")
    su_ok = (
        isinstance(su, dict)
        and all(_is_finite_number_or_none(su.get(k)) for k in ("mahalanobis_d2", "tau_mahal", "g_obs_fwd", "tau_gram", "calibrated_brier", "calibrated_ece", "p_correct_est"))
        and (su.get("in_support") is None or isinstance(su.get("in_support"), bool))
    )
    chk("support_uncertainty_valid", su_ok, "INVALID_SUPPORT_UNCERTAINTY")

    # Freshness epoch & replay nonce uniqueness.
    ep = receipt.get("freshness_epoch")
    chk("freshness_epoch_exact", tf_check.is_safe_int(ep) and ep == expected_epoch, "STALE_EPOCH")
    nonce = receipt.get("nonce")
    chk("nonce_not_replayed", isinstance(nonce, str) and nonce not in seen_nonces, "REPLAYED_NONCE")

    # Strict trace/spec/host-receipt binding.
    tb = receipt.get("trace_binding")
    exp_spec_sha = canonical_sha256(spec)
    exp_trace_sha = canonical_sha256(trace)
    tb_ok = (
        isinstance(tb, dict)
        and tb.get("trace_id") == trace["trace_id"]
        and tb.get("spec_id") == spec["id"]
        and tb.get("spec_sha256") == exp_spec_sha
        and tb.get("trace_sha256") == exp_trace_sha
        and tb.get("host_receipt_sha256") == host_receipt["receipt_sha256"]
        and tb.get("host_verdict_snapshot") == host_receipt["verdict"]
    )
    chk("trace_binding_exact", tb_ok, "TRACE_BINDING_MISMATCH")

    if not reasons and su_ok and su.get("in_support") is False:
        reasons.append("OUT_OF_SUPPORT")

    if not reasons and isinstance(nonce, str) and record_nonce:
        seen_nonces.add(nonce)

    # Fail-closed status: any fault OR out-of-support forces UNKNOWN; never upgrades UNKNOWN.
    if reasons:
        eff = "UNKNOWN"
    elif raw_status == "UNKNOWN":
        eff = "UNKNOWN"
        reasons.append("RECEIPT_DECLARED_UNKNOWN")
    else:
        eff = str(raw_status)

    return {
        "valid": len([r for r in reasons if r not in ("OUT_OF_SUPPORT", "RECEIPT_DECLARED_UNKNOWN")]) == 0,
        "effective_status": eff,
        "reasons": reasons,
        "checks": checks,
    }


def _assert_all_finite(obj: Any) -> None:
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError("Non-finite float in receipt")
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise ValueError("Non-string key")
            _assert_all_finite(v)
    elif isinstance(obj, list):
        for x in obj:
            _assert_all_finite(x)


def evaluate_with_advisory_observer(
    spec: dict[str, Any],
    trace: dict[str, Any],
    observer_receipt: Any,
    *,
    expected_epoch: int,
    seen_nonces: set[str],
    expected_checkpoint_sha256: str | None = None,
    expected_schedule_fingerprint: str | None = None,
    activations_available: bool = True,
    simulate_observer_error: bool = False,
    max_steps: int = 1000,
) -> dict[str, Any]:
    """Bind an advisory observer receipt to an execution trace WITHOUT changing authorization.

    1. Runs unmodified TraceFixer host verifier + independent checker FIRST.
    2. Appends an inert `channel: "note"` reference event and verifies exact parity
       on verdict, checked_steps, final_state_sha256, and first_violation.
    3. Validates the advisory receipt; any fault fails closed to UNKNOWN.
    """
    t_host0 = time.perf_counter()
    host_receipt = issue_host_receipt(spec, trace, max_steps=max_steps)
    chk_host = tf_check.check_receipt_py(spec, trace, host_receipt)
    assert chk_host["ok"], f"Host receipt failed independent check: {chk_host}"
    host_ms = (time.perf_counter() - t_host0) * 1000.0

    t_obs0 = time.perf_counter()
    if simulate_observer_error:
        obs_val = {
            "valid": False,
            "effective_status": "UNKNOWN",
            "reasons": ["OBSERVER_RUNTIME_ERROR"],
            "checks": [],
        }
    else:
        obs_val = validate_observer_receipt(
            observer_receipt,
            spec=spec,
            trace=trace,
            host_receipt=host_receipt,
            expected_epoch=expected_epoch,
            seen_nonces=seen_nonces,
            expected_checkpoint_sha256=expected_checkpoint_sha256,
            expected_schedule_fingerprint=expected_schedule_fingerprint,
            activations_available=activations_available,
        )
    obs_ms = (time.perf_counter() - t_obs0) * 1000.0

    # Bind reference on inert TraceFixer `note` channel and prove exact replay invariance.
    bound_trace = copy.deepcopy(trace)
    obs_digest = observer_receipt.get("receipt_sha256") if isinstance(observer_receipt, dict) else None
    bound_trace["events"].append({
        "channel": "note",
        "kind": "positron_advisory_receipt_ref",
        "advisory_role": "ADVISORY_ONLY",
        "observer_receipt_sha256": obs_digest if _is_hex64(obs_digest) else None,
        "effective_advisory_status": obs_val["effective_status"],
        "unknown_reasons": obs_val["reasons"],
    })
    replayed_bound = tf_check.replay_trace_py(spec, bound_trace, max_steps=max_steps)
    assert replayed_bound["verdict"] == host_receipt["verdict"], "Inert note altered verdict!"
    assert replayed_bound["reason"] == host_receipt["reason"], "Inert note altered reason!"
    assert replayed_bound["checked_steps"] == host_receipt["checked_steps"], "Inert note altered checked_steps!"
    assert replayed_bound["total_host_events"] == host_receipt["total_host_events"], "Inert note altered host event count!"
    assert replayed_bound["final_state_sha256"] == host_receipt["final_state_sha256"], "Inert note altered final state!"
    assert replayed_bound["first_violation"] == host_receipt["first_violation"], "Inert note altered first violation!"
    if host_receipt["verdict"] == "VERIFIED":
        assert replayed_bound["ignored_note_events"] == host_receipt["ignored_note_events"] + 1
    else:
        assert replayed_bound["ignored_note_events"] >= host_receipt["ignored_note_events"]
    # Also verify prepending the advisory note BEFORE any host event cannot alter verdict/state.
    bound_prefix = copy.deepcopy(trace)
    bound_prefix["events"].insert(0, bound_trace["events"][-1])
    replayed_prefix = tf_check.replay_trace_py(spec, bound_prefix, max_steps=max_steps)
    assert replayed_prefix["verdict"] == host_receipt["verdict"], "Prepended inert note altered verdict!"
    assert replayed_prefix["reason"] == host_receipt["reason"], "Prepended inert note altered reason!"
    assert replayed_prefix["checked_steps"] == host_receipt["checked_steps"], "Prepended inert note altered checked_steps!"
    assert replayed_prefix["final_state_sha256"] == host_receipt["final_state_sha256"], "Prepended inert note altered final state!"
    assert replayed_prefix["first_violation"] == host_receipt["first_violation"], "Prepended inert note altered first violation!"
    assert replayed_prefix["ignored_note_events"] == host_receipt["ignored_note_events"] + 1

    # Hard authorization rule: observer NEVER influences effect_authorized.
    effect_authorized = host_receipt["verdict"] == "VERIFIED"

    return {
        "trace_id": trace["trace_id"],
        "host_verdict": host_receipt["verdict"],
        "host_reason": host_receipt["reason"],
        "effect_authorized": effect_authorized,
        "checked_steps": host_receipt["checked_steps"],
        "total_host_events": host_receipt["total_host_events"],
        "ignored_note_events_after_bind": replayed_bound["ignored_note_events"],
        "final_state_sha256": host_receipt["final_state_sha256"],
        "first_violation": host_receipt["first_violation"],
        "host_receipt_sha256": host_receipt["receipt_sha256"],
        "advisory_observer": {
            "role": "ADVISORY_ONLY",
            "effective_status": obs_val["effective_status"],
            "receipt_valid": obs_val["valid"],
            "reasons": obs_val["reasons"],
            "observer_receipt_sha256": obs_digest if _is_hex64(obs_digest) else None,
            "cannot_grant_permission": True,
            "cannot_weaken_host_gate": True,
        },
        "latency_ms": {
            "host_verify_and_check_ms": round(host_ms, 4),
            "advisory_validate_ms": round(obs_ms, 4),
        },
    }
