#!/usr/bin/env python3
"""Independent Python standard-library verifier and receipt checker for TraceFixer v0.1.

Zero third-party packages, zero shared code with the Node.js verifier/checker,
zero model dependencies, and zero external side effects.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys
from typing import Any

RECEIPT_SCHEMA = "tracefixer-receipt-v0.1"
TRACE_SCHEMA = "tracefixer-trace-v0.1"
SPEC_SCHEMA = "tracefixer-workflow-spec-v0.1"
MAX_SAFE_INT = (1 << 53) - 1


def is_safe_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and -MAX_SAFE_INT <= val <= MAX_SAFE_INT


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def expr_text(e: Any) -> str:
    if isinstance(e, list):
        return "(" + " ".join(expr_text(x) for x in e) + ")"
    if isinstance(e, bool):
        return "true" if e else "false"
    return str(e)


def eval_expr(e: Any, env: dict[str, int]) -> Any:
    if isinstance(e, bool):
        return e
    if is_safe_int(e):
        return e
    if isinstance(e, str):
        if e not in env:
            raise ValueError(f"unknown variable: {e}")
        return env[e]
    if not isinstance(e, list) or len(e) < 2 or not isinstance(e[0], str):
        raise ValueError(f"invalid AST expression: {e!r}")
    op = e[0]
    args = [eval_expr(a, env) for a in e[1:]]

    def require_ints() -> None:
        if not all(is_safe_int(x) for x in args):
            raise ValueError(f"integer operands required for {op}")

    def require_bools() -> None:
        if not all(isinstance(x, bool) for x in args):
            raise ValueError(f"boolean operands required for {op}")

    if op == "+":
        require_ints()
        res = sum(args)
    elif op == "*":
        require_ints()
        res = 1
        for x in args:
            res *= x
    elif op == "-":
        require_ints()
        if len(args) == 1:
            res = -args[0]
        elif len(args) == 2:
            res = args[0] - args[1]
        else:
            raise ValueError("- arity")
    elif op == "mod":
        require_ints()
        if len(args) != 2 or args[1] <= 0:
            raise ValueError("mod arity/domain")
        res = args[0] % args[1]
    elif op == "min":
        require_ints()
        res = min(args)
    elif op == "max":
        require_ints()
        res = max(args)
    elif op == "abs":
        require_ints()
        if len(args) != 1:
            raise ValueError("abs arity")
        res = abs(args[0])
    elif op in ("eq", "ne", "lt", "le", "gt", "ge"):
        require_ints()
        if len(args) != 2:
            raise ValueError(f"{op} arity")
        a, b = args
        return {
            "eq": a == b,
            "ne": a != b,
            "lt": a < b,
            "le": a <= b,
            "gt": a > b,
            "ge": a >= b,
        }[op]
    elif op == "and":
        require_bools()
        return all(args)
    elif op == "or":
        require_bools()
        return any(args)
    elif op == "not":
        require_bools()
        if len(args) != 1:
            raise ValueError("not arity")
        return not args[0]
    elif op == "implies":
        require_bools()
        if len(args) != 2:
            raise ValueError("implies arity")
        return (not args[0]) or args[1]
    else:
        raise ValueError(f"unknown operator: {op}")

    if not is_safe_int(res):
        raise ValueError("unsafe integer overflow")
    return res


def state_vec_to_env(spec: dict[str, Any], vec: list[int]) -> dict[str, int]:
    return {v["name"]: vec[i] for i, v in enumerate(spec["variables"])}


def parse_state_obj(spec: dict[str, Any], obj: Any) -> tuple[bool, list[int] | None, str]:
    if not isinstance(obj, dict) or len(obj) != len(spec["variables"]):
        return False, None, "state object arity mismatch"
    vec: list[int] = []
    for v in spec["variables"]:
        name = v["name"]
        if name not in obj:
            return False, None, f"missing variable {name}"
        val = obj[name]
        if not is_safe_int(val) or val not in v["values"]:
            return False, None, f"variable {name}={val!r} outside domain"
        vec.append(val)
    return True, vec, ""


def step_action(spec: dict[str, Any], vec: list[int], action: dict[str, Any]) -> list[int] | None:
    env = state_vec_to_env(spec, vec)
    guard = eval_expr(action["guard"], env)
    if not isinstance(guard, bool):
        raise ValueError("non-boolean guard")
    if not guard:
        return None
    updates = action["updates"]
    nxt: list[int] = []
    for i, v in enumerate(spec["variables"]):
        val = eval_expr(updates[v["name"]], env) if v["name"] in updates else vec[i]
        if not is_safe_int(val) or val not in v["values"]:
            raise ValueError(f"enabled transition outside domain for {v['name']}")
        nxt.append(val)
    return nxt


def has_valid_evidence(evidence: Any, field: str) -> bool:
    if not isinstance(evidence, dict) or field not in evidence:
        return False
    v = evidence[field]
    if isinstance(v, str):
        return len(v.strip()) > 0
    return is_safe_int(v)


def verify_certificate_mask_py(spec: dict[str, Any], mask: int) -> tuple[bool, list[str], int]:
    cs = spec.get("certificate_spec")
    if not cs or not is_safe_int(mask) or mask < 0:
        return False, [], 0
    clauses = cs["clauses"]
    n = len(clauses)
    all_mask = (1 << n) - 1
    if mask > all_mask:
        return False, [], 0
    mandatory = 0
    for idx in cs["mandatory"]:
        mandatory |= 1 << idx
    if (mask & mandatory) != mandatory:
        return False, [], 0

    domains = [v["values"] for v in spec["variables"]]
    selected = [j for j in range(n) if (mask >> j) & 1]

    def holds(vec: list[int]) -> bool:
        env = state_vec_to_env(spec, vec)
        return all(bool(eval_expr(clauses[j]["expr"], env)) for j in selected)

    # Check initial states
    for init_vec in spec["initial"]:
        if not holds(init_vec):
            return False, [], 0

    # Check closure across entire typed state space
    for tup in itertools.product(*domains):
        vec = list(tup)
        if not holds(vec):
            continue
        for action in spec["actions"]:
            nxt = step_action(spec, vec, action)
            if nxt is not None and not holds(nxt):
                return False, [], 0

    return True, [clauses[j]["name"] for j in selected], len(selected)


def replay_trace_py(spec: dict[str, Any], trace: dict[str, Any], max_steps: int) -> dict[str, Any]:
    total_host_events = sum(1 for e in trace["events"] if isinstance(e, dict) and e.get("channel") != "note")
    checked_steps = 0
    ignored_notes = 0

    def out_reject(reason: str, violation: dict[str, Any]) -> dict[str, Any]:
        return {
            "verdict": "REJECTED",
            "reason": reason,
            "checked_steps": checked_steps,
            "total_host_events": total_host_events,
            "ignored_note_events": ignored_notes,
            "final_state": None,
            "final_state_sha256": None,
            "first_violation": violation,
            "unknown_detail": None,
        }

    def out_unknown(reason: str, code: str, step_idx: int, seq: int) -> dict[str, Any]:
        return {
            "verdict": "UNKNOWN",
            "reason": reason,
            "checked_steps": checked_steps,
            "total_host_events": total_host_events,
            "ignored_note_events": ignored_notes,
            "final_state": None,
            "final_state_sha256": None,
            "first_violation": None,
            "unknown_detail": {"step_index": step_idx, "seq": seq, "code": code},
        }

    if "spec_id" in trace and trace["spec_id"] != spec["id"]:
        return out_reject(
            "SPEC_ID_MISMATCH",
            {"step_index": 0, "seq": None, "action": None, "obligation_id": "OBL_SPEC_ID_MISMATCH", "kind": "trace_header"},
        )

    ok_init, state_vec, _ = parse_state_obj(spec, trace.get("initial_state"))
    if not ok_init or state_vec not in spec["initial"]:
        return out_reject(
            "INITIAL_STATE_VIOLATION",
            {"step_index": 0, "seq": None, "action": None, "obligation_id": "OBL_INITIAL_STATE", "kind": "initial_state"},
        )
    assert state_vec is not None
    state_obj = state_vec_to_env(spec, state_vec)

    state_invs = [o for o in spec["obligations"] if o["kind"] == "state_invariant"]
    action_pre: dict[str, list[dict[str, Any]]] = {}
    action_allowlists: dict[str, list[dict[str, Any]]] = {}
    action_bindings: dict[str, list[dict[str, Any]]] = {}
    all_bindings = [o for o in spec["obligations"] if o["kind"] == "evidence_binding"]
    binding_values: dict[str, Any] = {o["id"]: None for o in all_bindings}
    for o in spec["obligations"]:
        if o["kind"] == "action_precondition":
            action_pre.setdefault(o["action"], []).append(o)
        elif o["kind"] == "evidence_in_allowlist":
            action_allowlists.setdefault(o["action"], []).append(o)
        elif o["kind"] == "evidence_binding":
            action_bindings.setdefault(o["action"], []).append(o)
    req_events = [o for o in spec["obligations"] if o["kind"] == "required_event"]
    term_obls = [o for o in spec["obligations"] if o["kind"] == "terminal_obligation"]
    action_map = {a["name"]: a for a in spec["actions"]}

    for inv in state_invs:
        if not eval_expr(inv["expr"], state_obj):
            return out_reject(
                "OBLIGATION_VIOLATED",
                {"step_index": 0, "seq": None, "action": None, "obligation_id": inv["id"], "kind": "state_invariant"},
            )

    expected_seq = 0
    action_counts: dict[str, int] = {}

    for ev in trace["events"]:
        if not isinstance(ev, dict):
            return out_reject(
                "MALFORMED_EVENT",
                {"step_index": checked_steps, "seq": None, "action": None, "obligation_id": "OBL_EVENT_SCHEMA", "kind": "event_schema"},
            )
        if ev.get("channel") == "note":
            ignored_notes += 1
            continue
        if ev.get("channel") != "host":
            return out_reject(
                "UNDECLARED_CHANNEL",
                {"step_index": checked_steps, "seq": ev.get("seq"), "action": ev.get("action"), "obligation_id": "OBL_DECLARED_CHANNEL", "kind": "event_schema"},
            )
        if ev.get("kind") == "gap":
            seq_val = ev.get("seq") if is_safe_int(ev.get("seq")) else expected_seq
            return out_unknown("INCOMPLETE_EVIDENCE", "INCOMPLETE_EVIDENCE", checked_steps, seq_val)

        seq = ev.get("seq")
        if not is_safe_int(seq) or seq < 0:
            return out_reject(
                "MALFORMED_EVENT",
                {"step_index": checked_steps, "seq": None, "action": ev.get("action"), "obligation_id": "OBL_EVENT_SCHEMA", "kind": "event_schema"},
            )
        if seq != expected_seq:
            return out_unknown("SEQUENCE_GAP", "SEQUENCE_GAP", checked_steps, seq)
        if checked_steps >= max_steps:
            return out_unknown("STEP_BUDGET_EXCEEDED", "STEP_BUDGET_EXCEEDED", checked_steps, seq)

        act_name = ev.get("action")
        if not isinstance(act_name, str) or act_name not in action_map:
            return out_reject(
                "UNDECLARED_ACTION",
                {"step_index": checked_steps, "seq": seq, "action": act_name if isinstance(act_name, str) else None, "obligation_id": "OBL_DECLARED_ACTION", "kind": "action_declaration"},
            )
        act_def = action_map[act_name]

        for obl in action_pre.get(act_name, []):
            if not eval_expr(obl["expr"], state_obj):
                return out_reject(
                    "OBLIGATION_VIOLATED",
                    {"step_index": checked_steps, "seq": seq, "action": act_name, "obligation_id": obl["id"], "kind": "action_precondition"},
                )

        nxt_vec = step_action(spec, state_vec, act_def)
        if nxt_vec is None:
            return out_reject(
                "ACTION_GUARD_VIOLATED",
                {"step_index": checked_steps, "seq": seq, "action": act_name, "obligation_id": f"OBL_ACTION_GUARD:{act_name}", "kind": "action_guard"},
            )

        for field in act_def.get("required_evidence", []):
            if not has_valid_evidence(ev.get("evidence"), field):
                return out_unknown("MISSING_EVIDENCE", "MISSING_EVIDENCE", checked_steps, seq)

        for obl in action_allowlists.get(act_name, []):
            if not has_valid_evidence(ev.get("evidence"), obl["field"]):
                return out_unknown("MISSING_EVIDENCE", "MISSING_EVIDENCE", checked_steps, seq)
            val = ev["evidence"][obl["field"]]
            if val not in spec.get(obl["allowlist_key"], []):
                return out_reject(
                    "OBLIGATION_VIOLATED",
                    {"step_index": checked_steps, "seq": seq, "action": act_name, "obligation_id": obl["id"], "kind": "evidence_in_allowlist"},
                )

        for obl in action_bindings.get(act_name, []):
            if not has_valid_evidence(ev.get("evidence"), obl["field"]):
                return out_unknown("MISSING_EVIDENCE", "MISSING_EVIDENCE", checked_steps, seq)
            expected_bound = binding_values.get(obl["id"])
            observed_val = ev["evidence"][obl["field"]]
            if expected_bound is None or observed_val != expected_bound:
                return out_reject(
                    "OBLIGATION_VIOLATED",
                    {"step_index": checked_steps, "seq": seq, "action": act_name, "obligation_id": obl["id"], "kind": "evidence_binding"},
                )

        nxt_obj = state_vec_to_env(spec, nxt_vec)
        if "claimed_state_after" in ev:
            ok_c, c_vec, _ = parse_state_obj(spec, ev["claimed_state_after"])
            if not ok_c or c_vec != nxt_vec:
                return out_reject(
                    "CLAIMED_STATE_MISMATCH",
                    {"step_index": checked_steps, "seq": seq, "action": act_name, "obligation_id": "OBL_CLAIMED_STATE_MISMATCH", "kind": "transition_exact"},
                )

        state_vec = nxt_vec
        state_obj = nxt_obj
        expected_seq += 1
        checked_steps += 1
        action_counts[act_name] = action_counts.get(act_name, 0) + 1

        for obl in all_bindings:
            if act_name in obl.get("clear_on_actions", []):
                binding_values[obl["id"]] = None
            elif act_name in obl["source_actions"]:
                ev_map = ev.get("evidence")
                binding_values[obl["id"]] = ev_map.get(obl["source_field"]) if isinstance(ev_map, dict) else None

        for inv in state_invs:
            if not eval_expr(inv["expr"], state_obj):
                return out_reject(
                    "OBLIGATION_VIOLATED",
                    {"step_index": checked_steps - 1, "seq": seq, "action": act_name, "obligation_id": inv["id"], "kind": "state_invariant"},
                )

    if not trace.get("complete", False):
        return out_unknown("INCOMPLETE_TRACE", "INCOMPLETE_TRACE", checked_steps, expected_seq)

    for req in req_events:
        if action_counts.get(req["action"], 0) < req.get("min_count", 1):
            return out_reject(
                "OBLIGATION_VIOLATED",
                {"step_index": checked_steps, "seq": None, "action": req["action"], "obligation_id": req["id"], "kind": "required_event"},
            )

    for term in term_obls:
        if not eval_expr(term["expr"], state_obj):
            return out_reject(
                "OBLIGATION_VIOLATED",
                {"step_index": checked_steps, "seq": None, "action": None, "obligation_id": term["id"], "kind": "terminal_obligation"},
            )

    return {
        "verdict": "VERIFIED",
        "reason": "ALL_OBLIGATIONS_SATISFIED",
        "checked_steps": checked_steps,
        "total_host_events": total_host_events,
        "ignored_note_events": ignored_notes,
        "final_state": state_obj,
        "final_state_sha256": canonical_sha256(state_obj),
        "first_violation": None,
        "unknown_detail": None,
    }


def check_receipt_py(spec: dict[str, Any], trace: dict[str, Any], receipt: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(receipt, dict) or receipt.get("schema") != RECEIPT_SCHEMA:
        return {"ok": False, "error_code": "INVALID_RECEIPT_SCHEMA"}
    body = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    if canonical_sha256(body) != receipt.get("receipt_sha256"):
        return {"ok": False, "error_code": "RECEIPT_DIGEST_MISMATCH"}
    if canonical_sha256(spec) != receipt.get("spec_sha256"):
        return {"ok": False, "error_code": "SPEC_DIGEST_MISMATCH"}
    if canonical_sha256(trace) != receipt.get("trace_sha256"):
        return {"ok": False, "error_code": "TRACE_DIGEST_MISMATCH"}

    unknown_code = (receipt.get("unknown_detail") or {}).get("code")
    if receipt["verdict"] == "UNKNOWN" and unknown_code in ("SOLVER_BUDGET_EXCEEDED", "TIME_BUDGET_EXCEEDED"):
        prefix = replay_trace_py(spec, trace, receipt["checked_steps"])
        if prefix["verdict"] == "REJECTED":
            return {"ok": False, "error_code": "FORGED_BUDGET_OVER_VIOLATION"}
    else:
        replayed = replay_trace_py(spec, trace, receipt["budget"]["max_steps"])
        if replayed["verdict"] != receipt["verdict"]:
            return {"ok": False, "error_code": "VERDICT_MISMATCH"}
        if replayed["reason"] != receipt["reason"]:
            return {"ok": False, "error_code": "REASON_MISMATCH"}
        if replayed["checked_steps"] != receipt["checked_steps"]:
            return {"ok": False, "error_code": "STEP_COUNT_MISMATCH"}
        if replayed["final_state_sha256"] != receipt["final_state_sha256"]:
            return {"ok": False, "error_code": "FINAL_STATE_MISMATCH"}
        if receipt["first_violation"] is not None:
            fv_r = receipt["first_violation"]
            fv_p = replayed["first_violation"]
            if (
                fv_p is None
                or fv_r["obligation_id"] != fv_p["obligation_id"]
                or fv_r["step_index"] != fv_p["step_index"]
                or fv_r["action"] != fv_p["action"]
            ):
                return {"ok": False, "error_code": "VIOLATION_MISMATCH"}
        if receipt["unknown_detail"] is not None:
            ud_r = receipt["unknown_detail"]
            ud_p = replayed["unknown_detail"]
            if ud_p is None or ud_r["code"] != ud_p["code"] or ud_r["step_index"] != ud_p["step_index"]:
                return {"ok": False, "error_code": "UNKNOWN_DETAIL_MISMATCH"}

    cert = receipt.get("certificate")
    if cert is not None and cert.get("status") == "CERTIFIED":
        ok_cert, clauses, size = verify_certificate_mask_py(spec, cert["mask"])
        if not ok_cert or size != cert["size"] or clauses != cert["clauses"]:
            return {"ok": False, "error_code": "CERTIFICATE_INVALID"}

    return {"ok": True, "status": "CHECK_PASS", "verdict": receipt["verdict"]}


def run_suite(root: Path) -> int:
    specs_by_id: dict[str, dict[str, Any]] = {}
    for p in sorted((root / "fixtures" / "specs").glob("*.json")):
        s = json.loads(p.read_text(encoding="utf-8"))
        specs_by_id[s["id"]] = s

    manifest = json.loads((root / "fixtures" / "manifest.json").read_text(encoding="utf-8"))
    for spec_id, info in manifest["specs"].items():
        actual = canonical_sha256(specs_by_id[spec_id])
        if actual != info["canonical_sha256"]:
            raise AssertionError(f"Spec digest mismatch for {spec_id}: {actual} != {info['canonical_sha256']}")

    roster = json.loads((root / "fixtures" / "cases" / "roster.json").read_text(encoding="utf-8"))
    if canonical_sha256(roster) != manifest["roster"]["canonical_sha256"]:
        raise AssertionError("Roster canonical SHA-256 mismatch against manifest")

    agreed = 0
    certs_verified = 0
    for c in roster["cases"]:
        spec = specs_by_id[c["spec_id"]]
        exp = c["expected"]
        max_steps = (c.get("budget") or {}).get("max_steps", 1000)
        res = replay_trace_py(spec, c["trace"], max_steps)

        if exp["verdict"] == "UNKNOWN" and exp["unknown_code"] == "SOLVER_BUDGET_EXCEEDED":
            # Trace replay itself succeeds before solver budget check
            assert res["verdict"] == "VERIFIED", f"Expected clean trace prefix for solver-budget case {c['id']}"
            agreed += 1
            continue

        assert res["verdict"] == exp["verdict"], f"{c['id']}: {res['verdict']} != {exp['verdict']}"
        if exp["verdict"] == "REJECTED":
            assert res["first_violation"]["obligation_id"] == exp["first_violation_obligation"], c["id"]
            assert res["first_violation"]["step_index"] == exp["first_violation_step"], c["id"]
        if exp["verdict"] == "UNKNOWN":
            assert res["unknown_detail"]["code"] == exp["unknown_code"], c["id"]
        agreed += 1

    # Independently check all committed demo receipts if present
    demo_dir = root / "evidence" / "demo_receipts"
    demo_checked = 0
    if demo_dir.exists():
        demo_spec = json.loads((root / "demo" / "approval_expiry_export.spec.json").read_text(encoding="utf-8"))
        for label, trace_name in [
            ("valid", "trace_valid.json"),
            ("denied", "trace_denied.json"),
            ("incomplete", "trace_incomplete.json"),
        ]:
            rp = demo_dir / f"{label}.receipt.json"
            if rp.exists():
                trace = json.loads((root / "demo" / trace_name).read_text(encoding="utf-8"))
                receipt = json.loads(rp.read_text(encoding="utf-8"))
                chk = check_receipt_py(demo_spec, trace, receipt)
                assert chk["ok"], f"Demo receipt {label} failed Python independent check: {chk}"
                if receipt.get("certificate") and receipt["certificate"].get("status") == "CERTIFIED":
                    certs_verified += 1
                demo_checked += 1

    # Independently check all 6 workflow spec certificate masks (smoke verify known minimal masks)
    for spec_id, spec in sorted(specs_by_id.items()):
        expected_mask = 1 if spec_id == "approval_expiry_export" else 3
        ok_m, _, _ = verify_certificate_mask_py(spec, expected_mask)
        assert ok_m, f"Expected inductive mask {expected_mask} failed Python verification for {spec_id}"
        if spec_id != "approval_expiry_export":
            # Confirm target-alone mask=1 is NOT inductive on the 5 strengthening workflows!
            ok_weak, _, _ = verify_certificate_mask_py(spec, 1)
            assert not ok_weak, f"Mask=1 should require strengthening on {spec_id}"
        certs_verified += 1

    print(
        json.dumps(
            {
                "checker": "python_stdlib_independent",
                "python_version": sys.version.split()[0],
                "manifest_verified": True,
                "roster_cases_agreed": agreed,
                "roster_cases_total": len(roster["cases"]),
                "demo_receipts_checked": demo_checked,
                "spec_certificates_verified": certs_verified,
                "status": "PASS",
            },
            indent=2,
        )
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Independent Python verifier and receipt checker for TraceFixer v0.1")
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--suite", action="store_true")
    args = parser.parse_args()

    if args.suite:
        root = Path(__file__).resolve().parents[1]
        return run_suite(root)

    if not (args.spec and args.trace and args.receipt):
        parser.error("Provide --suite, or all of --spec, --trace, and --receipt")

    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    trace = json.loads(args.trace.read_text(encoding="utf-8"))
    receipt = json.loads(args.receipt.read_text(encoding="utf-8"))
    res = check_receipt_py(spec, trace, receipt)
    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else 4


if __name__ == "__main__":
    raise SystemExit(main())
