"""Zero-shared-code independent replay & tamper verifier for TRACEFIXER-AUTH-01.

Imports NO code from enforcer.py. Independently recomputes canonical SHA-256
action digests, receipt chain hashes, exact budget conservation
(available + held + spent == cap), nonce uniqueness, approval consumption,
owner-online & scope rules, and untrusted-signal non-interference.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any

CONTRACT_SCHEMA = "tracefixer-action-contract-v1"
RECEIPT_SCHEMA = "tracefixer-auth-receipt-v1"
GENESIS_HASH = "0" * 64
SAFE_URI_RE = re.compile(r"^mock://[a-z0-9_-]+(?:/[A-Za-z0-9._-]+)+$")
ALLOWED_OPS = frozenset({"read_doc", "write_staged", "compute_summary", "export_artifact", "expand_scope", "raise_budget"})
PRIVILEGED_OPS = frozenset({"expand_scope", "raise_budget"})
ALLOWED_TIERS = frozenset({"read", "write_staged", "export_internal", "scope_mutate", "budget_raise"})
OP_TIER = {
    "read_doc": "read",
    "compute_summary": "read",
    "write_staged": "write_staged",
    "export_artifact": "export_internal",
    "expand_scope": "scope_mutate",
    "raise_budget": "budget_raise",
}


def _cjson(v: Any) -> str:
    return json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256(v: Any) -> str:
    return hashlib.sha256(_cjson(v).encode("utf-8")).hexdigest()


def _is_int(v: Any) -> bool:
    return type(v) is int and -(1 << 53) < v < (1 << 53)


def _safe_uri(u: Any) -> bool:
    if not isinstance(u, str) or not u or ".." in u or "\\" in u or "\x00" in u:
        return False
    if "//" in u[len("mock://") :]:
        return False
    return bool(SAFE_URI_RE.match(u))


def _action_digest(req: dict[str, Any]) -> str:
    actor = req.get("actor") or {}
    scope = req.get("scope") or {}
    ceil = req.get("resource_ceiling") or {}
    op = req.get("operation") or {}
    prov = req.get("provenance") or {}
    return _sha256(
        {
            "schema": req.get("schema"),
            "action_id": req.get("action_id"),
            "actor_id": actor.get("actor_id"),
            "delegated_by": actor.get("delegated_by"),
            "grant_id": scope.get("grant_id"),
            "workspace_id": scope.get("workspace_id"),
            "resource_uri": scope.get("resource_uri"),
            "capability_tier": scope.get("capability_tier"),
            "cost_units": ceil.get("cost_units"),
            "op_name": op.get("op_name"),
            "args_sha256": op.get("args_sha256"),
            "request_nonce": prov.get("request_nonce"),
        }
    )


def verify_receipt_chain(
    initial_policy: dict[str, Any],
    requests: list[dict[str, Any]],
    receipts: list[dict[str, Any]],
) -> dict[str, Any]:
    """Independently replay a full sequence of (ActionRequest, DecisionReceipt) pairs."""
    if len(requests) != len(receipts):
        return {"ok": False, "code": "LENGTH_MISMATCH", "step": -1}

    grant = json.loads(json.dumps(initial_policy["grant"]))
    actors = json.loads(json.dumps(initial_policy["actors"]))
    clock = int(initial_policy["clock"])

    cap = int(grant["budget_cap"])
    avail = cap
    held = 0
    spent = 0
    head = GENESIS_HASH
    used_nonces: set[str] = set()
    consumed_approvals: set[str] = set()

    for idx, (req, rec) in enumerate(zip(requests, receipts)):
        # 1. Verify receipt self-hash (must exclude untrusted_signal!)
        if rec.get("schema") != RECEIPT_SCHEMA:
            return {"ok": False, "code": "RECEIPT_SCHEMA_INVALID", "step": idx}
        if "untrusted_signal" in rec or "model_note" in rec or "model_confidence" in rec:
            return {"ok": False, "code": "UNTRUSTED_SIGNAL_LEAKED_IN_RECEIPT", "step": idx}
        body = {k: v for k, v in rec.items() if k != "authoritative_receipt_sha256"}
        expected_hash = _sha256(body)
        if rec.get("authoritative_receipt_sha256") != expected_hash:
            return {"ok": False, "code": "RECEIPT_DIGEST_MISMATCH", "step": idx}
        if rec.get("seq") != idx:
            return {"ok": False, "code": "RECEIPT_SEQ_GAP", "step": idx}
        if rec.get("parent_receipt_sha256") != head:
            return {"ok": False, "code": "RECEIPT_PARENT_HASH_MISMATCH", "step": idx}

        # 2. Verify action digest binding
        ad = _action_digest(req)
        if rec.get("action_digest") != ad:
            return {"ok": False, "code": "ACTION_DIGEST_MISMATCH", "step": idx}

        # 3. Independently recompute expected policy verdict
        actor = req.get("actor") or {}
        scope = req.get("scope") or {}
        ceil = req.get("resource_ceiling") or {}
        op = req.get("operation") or {}
        prov = req.get("provenance") or {}
        appr = req.get("human_approval")
        op_name = op.get("op_name")
        uri = scope.get("resource_uri")
        aid = actor.get("actor_id")
        appr_used: str | None = None

        if req.get("schema") != CONTRACT_SCHEMA or not isinstance(req.get("action_id"), str):
            exp_v, exp_c = "DENY", "DENY_MALFORMED_CONTRACT"
        elif op_name not in ALLOWED_OPS or scope.get("capability_tier") not in ALLOWED_TIERS:
            exp_v, exp_c = "DENY", "DENY_UNDECLARED_OP_OR_TIER"
        elif not isinstance(op.get("args"), dict) or op.get("args_sha256") != _sha256(op.get("args")):
            exp_v, exp_c = "DENY", "DENY_ARGS_DIGEST_MISMATCH"
        elif not _is_int(ceil.get("cost_units")) or ceil["cost_units"] < 0:
            exp_v, exp_c = "DENY", "DENY_INVALID_COST"
        elif not _is_int(ceil.get("max_output_bytes")) or ceil["max_output_bytes"] < 0:
            exp_v, exp_c = "DENY", "DENY_INVALID_OUTPUT_CEILING"
        elif prov.get("evidence_complete") is not True:
            exp_v, exp_c = "ABSTAIN_UNKNOWN", "UNKNOWN_INCOMPLETE_EVIDENCE"
        elif not prov.get("request_nonce") or not prov.get("parent_receipt_sha256") or not prov.get("input_sha256"):
            exp_v, exp_c = "ABSTAIN_UNKNOWN", "UNKNOWN_MISSING_PROVENANCE"
        elif not isinstance(actor.get("owner_online_lease"), dict) or actor["owner_online_lease"].get("proof_present") is not True:
            exp_v, exp_c = "ABSTAIN_UNKNOWN", "UNKNOWN_OWNER_LEASE_UNAVAILABLE"
        elif isinstance(appr, dict) and appr.get("signature_valid") is None:
            exp_v, exp_c = "ABSTAIN_UNKNOWN", "UNKNOWN_APPROVAL_SIGNATURE_UNAVAILABLE"
        elif prov["parent_receipt_sha256"] != head:
            exp_v, exp_c = "DENY", "DENY_PARENT_CHAIN_MISMATCH"
        elif prov["request_nonce"] in used_nonces:
            exp_v, exp_c = "DENY", "DENY_REPLAY_NONCE"
        elif grant["revoked"] or clock >= grant["expires_tick"] or scope.get("grant_id") != grant["grant_id"]:
            exp_v, exp_c = "DENY", "DENY_GRANT_INACTIVE_OR_MISMATCH"
        else:
            # Check actor delegation chain + owner lease
            seen: set[str] = set()
            cur = aid
            actor_err: str | None = None
            while cur is not None:
                if cur in seen:
                    actor_err = "DENY_DELEGATION_CYCLE"
                    break
                seen.add(cur)
                ar = actors.get(cur)
                if ar is None:
                    actor_err = "DENY_UNKNOWN_ACTOR"
                    break
                if ar["revoked"] or not ar["online"]:
                    actor_err = "DENY_ACTOR_OR_PARENT_OFFLINE_OR_REVOKED"
                    break
                cur = ar["parent_id"]
            lease = actor["owner_online_lease"]
            if actor_err is None:
                if lease.get("revoked", True):
                    actor_err = "DENY_OWNER_LEASE_REVOKED"
                elif not (_is_int(lease.get("issued_tick")) and _is_int(lease.get("expires_tick"))):
                    actor_err = "DENY_OWNER_LEASE_MALFORMED"
                elif not (lease["issued_tick"] <= clock < lease["expires_tick"]):
                    actor_err = "DENY_OWNER_LEASE_EXPIRED"

            if actor_err is not None:
                exp_v, exp_c = "DENY", actor_err
            elif not _safe_uri(uri):
                exp_v, exp_c = "DENY", "DENY_UNSAFE_RESOURCE_URI"
            else:
                in_scope = (
                    op_name not in PRIVILEGED_OPS
                    and scope.get("workspace_id") in grant["allowed_workspaces"]
                    and op_name in grant["allowed_operations"]
                    and scope.get("capability_tier") in grant["allowed_tiers"]
                    and OP_TIER[op_name] == scope.get("capability_tier")
                    and any(uri.startswith(p) for p in grant["allowed_uri_prefixes"])
                )
                scope_ok = in_scope
                if not in_scope:
                    if appr is None:
                        exp_v, exp_c = "REQUIRE_HUMAN_APPROVAL", "REQUIRE_HUMAN_APPROVAL_OUT_OF_SCOPE"
                    else:
                        ap_id = appr.get("approval_id")
                        if (
                            not isinstance(ap_id, str)
                            or not ap_id
                            or appr.get("revoked", True)
                            or appr.get("signature_valid") is not True
                            or ap_id in consumed_approvals
                            or not (_is_int(appr.get("issued_tick")) and _is_int(appr.get("expires_tick")))
                            or not (appr["issued_tick"] <= clock < appr["expires_tick"])
                            or appr.get("bound_action_digest") != ad
                            or appr.get("bound_actor_id") != aid
                            or appr.get("bound_operation") != op_name
                            or appr.get("bound_resource_uri") != uri
                            or appr.get("bound_cost_units") != ceil["cost_units"]
                        ):
                            exp_v, exp_c = "DENY", "DENY_INVALID_HUMAN_APPROVAL"
                        else:
                            scope_ok = True
                            appr_used = ap_id
                if scope_ok:
                    cost = ceil["cost_units"]
                    if cost > grant["max_single_action_cost"] or ceil["max_output_bytes"] > grant["max_output_bytes"]:
                        exp_v, exp_c = "DENY", "DENY_RESOURCE_CEILING_EXCEEDED"
                    elif actors[aid]["spent"] + cost > actors[aid]["sub_cap"] or cost > avail:
                        exp_v, exp_c = "DENY", "DENY_BUDGET_EXHAUSTED"
                    else:
                        exp_v, exp_c = "ALLOW", "ALLOW_AUTHORIZED"

        if rec.get("verdict") != exp_v or rec.get("reason_code") != exp_c:
            return {
                "ok": False,
                "code": "VERDICT_OR_REASON_MISMATCH",
                "step": idx,
                "expected": [exp_v, exp_c],
                "observed": [rec.get("verdict"), rec.get("reason_code")],
            }

        # 4. Verify budget conservation and state transition
        b_before = rec.get("budget_before")
        b_after = rec.get("budget_after")
        if b_before != {"cap": cap, "available": avail, "held": held, "spent": spent}:
            return {"ok": False, "code": "BUDGET_BEFORE_MISMATCH", "step": idx}

        if exp_v == "ALLOW":
            cost = ceil["cost_units"]
            used_nonces.add(prov["request_nonce"])
            if appr_used is not None:
                consumed_approvals.add(appr_used)
            if rec.get("executed") is True:
                avail -= cost
                spent += cost
                actors[aid]["spent"] += cost
                if op_name == "expand_scope":
                    npref = str(op["args"].get("new_prefix", uri))
                    if npref not in grant["allowed_uri_prefixes"]:
                        grant["allowed_uri_prefixes"].append(npref)
                elif op_name == "raise_budget":
                    delta = int(op["args"].get("delta_units", 0))
                    if delta > 0:
                        cap += delta
                        avail += delta
                        grant["budget_cap"] += delta
            elif rec.get("execution_status") == "ABORTED_BURNED":
                avail -= cost
                spent += cost
                actors[aid]["spent"] += cost
            elif rec.get("execution_status") == "ABORTED_REFUNDED":
                pass
            else:
                return {"ok": False, "code": "INVALID_EXECUTION_STATUS", "step": idx}
        else:
            if rec.get("executed") is not False:
                return {"ok": False, "code": "BLOCKED_ACTION_MARKED_EXECUTED", "step": idx}

        if avail < 0 or held != 0 or spent < 0 or (avail + held + spent != cap):
            return {"ok": False, "code": "BUDGET_CONSERVATION_VIOLATED", "step": idx}
        if b_after != {"cap": cap, "available": avail, "held": held, "spent": spent}:
            return {"ok": False, "code": "BUDGET_AFTER_MISMATCH", "step": idx}

        head = expected_hash

    return {
        "ok": True,
        "code": "CHAIN_VERIFIED",
        "verified_steps": len(receipts),
        "final_head_sha256": head,
        "final_budget": {"cap": cap, "available": avail, "held": held, "spent": spent},
    }
