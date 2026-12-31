"""Finite coverage checker; each refutation carries a total implementation.

Pair budgets count candidate evaluations. Reference validation is exhaustive and
separate. A supplied audit is rebound to the actual finite semantics on each use.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

try:
    from .references import Family
    from .candidates import Candidate
except ImportError:
    from references import Family
    from candidates import Candidate


VALID_REFERENCE = "VALIDATED_FINITE_REFERENCE"
INVALID_REFERENCE = "INVALID_REFERENCE"
CERTIFIED = "CERTIFIED_BOUNDED"
REFUTED = "REFUTED_BOUNDED"
UNKNOWN = "UNKNOWN"
INCONSISTENT = "INCONSISTENT"


def canonical(value: Any) -> str:
    """Stable JSON; native tuples and JSON-decoded lists share an encoding."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def _rid(family):
    return f"{family.id}/reference/v1"


def _bool(value):
    if type(value) is not bool:
        raise TypeError("A contract predicate must return a bool")
    return value


def _snapshot(family):
    xs = list(family.inputs())
    keys = [canonical(x) for x in xs]
    if not xs or len(set(keys)) != len(keys):
        raise ValueError("Input domain must be nonempty and have unique JSON encodings")
    ys = {}
    rows = []
    for x, key in zip(xs, keys):
        outputs = list(family.outputs(x))
        output_keys = [canonical(y) for y in outputs]
        if not outputs or len(set(output_keys)) != len(output_keys):
            raise ValueError(f"Output domain must be nonempty and unique at {key}")
        ys[key] = outputs
        rows.append([x, outputs])
    domain = {"scope": family.scope, "input_count": len(xs),
              "output_counts": [len(row[1]) for row in rows],
              "input_output_pairs": sum(len(row[1]) for row in rows),
              "sha256": digest(rows)}
    return xs, ys, domain


def audit_reference(family: Family) -> dict[str, Any]:
    """Check domain, oracle, realizability, and all supplied reference controls."""
    result = {"reference_id": _rid(family), "family": family.id,
              "status": INVALID_REFERENCE, "pair_count": 0, "domain": None,
              "reference_realizable": False, "reference_admissible_pairs": 0,
              "oracle_checks": [], "positive_controls": [], "negative_controls": [],
              "finite_reference_sha256": None, "errors": []}
    try:
        xs, ys, domain = _snapshot(family)
        result.update(domain=domain, pair_count=domain["input_output_pairs"])
        if not family.obligations:
            raise ValueError("Reference must have at least one obligation")
        if not family.positive_cases:
            raise ValueError("Reference must have a nonempty positive-control set for qualification")
        facts, truth_rows, counts = {}, [], []
        for x in xs:
            key = canonical(x)
            admitted = 0
            for y in ys[key]:
                values = {name: _bool(p(x, y)) for name, p in family.obligations.items()}
                facts[key, canonical(y)] = values
                truth_rows.append([x, y, values])
                admitted += all(values.values())
            counts.append(admitted)
            if not admitted:
                result["errors"].append(f"Reference has no output at {key}")
            expected = family.oracle(x)
            values = facts.get((key, canonical(expected)))
            accepted = values is not None and all(values.values())
            result["oracle_checks"].append({"input": x, "output": expected,
                                            "accepted": accepted,
                                            "admissible_output_count": admitted})
            if not accepted:
                result["errors"].append(f"Oracle rejected or outside domain at {key}")
        for field, controls, expected in (
            ("positive_controls", family.positive_cases, True),
            ("negative_controls", family.negative_controls, False),
        ):
            for x, y in controls:
                values = facts.get((canonical(x), canonical(y)))
                accepted = values is not None and all(values.values())
                result[field].append({"input": x, "output": y,
                                      "domain_member": values is not None,
                                      "accepted": accepted,
                                      "rejected_by": [k for k, v in (values or {}).items() if not v]})
                if values is None or accepted != expected:
                    result["errors"].append(f"{field} failed at {canonical([x, y])}")
        result["reference_realizable"] = all(counts)
        result["reference_admissible_pairs"] = sum(counts)
        result["reference_functional"] = all(count == 1 for count in counts)
        result["finite_reference_sha256"] = digest({
            "family": family.id, "domain": domain, "truth_table": truth_rows,
            "oracle_checks": result["oracle_checks"],
            "positive_controls": result["positive_controls"],
            "negative_controls": result["negative_controls"]})
        result["status"] = VALID_REFERENCE if not result["errors"] else INVALID_REFERENCE
    except Exception as exc:
        result["errors"].append(f"{type(exc).__name__}: {exc}")
    return result


def _obligations(family, status):
    return {name: {"obligation_id": f"{_rid(family)}/{name}", "status": status,
                   "witness": None, "implementation": None, "implementation_sha256": None}
            for name in family.obligations}


def evaluate(family: Family, candidate: Candidate, pair_budget: int | None = None,
             audit: dict[str, Any] | None = None) -> dict[str, Any]:
    """Evaluate a finite relation, preserving UNKNOWN under incomplete search.

    The cached audit is compared with a fresh extensional audit. This deliberate
    recomputation detects changed obligations, oracles, domains and controls.
    Contract callables are assumed deterministic and side-effect-free.
    """
    if candidate.family_id != family.id:
        raise ValueError("Candidate and reference family mismatch")
    if pair_budget is not None and (type(pair_budget) is not int or pair_budget < 0):
        raise ValueError("pair_budget must be a nonnegative integer or None")
    fresh = audit_reference(family)
    reference = fresh
    if audit is not None and canonical(audit) != canonical(fresh):
        reference = {**fresh, "status": INVALID_REFERENCE,
                     "errors": [*fresh["errors"], "Cached reference audit differs from current finite semantics"]}
    row = {"schema": "trace-fsc-02/coverage-v1", "reference_id": _rid(family), "candidate_id": candidate.id,
           "family": family.id, "kind": candidate.kind, "split": family.split,
           "domain": reference["domain"],
           "budget": {"pair_limit": pair_budget, "unit": "candidate_pair_evaluations",
                      "reference_audit_included": False},
           "reference_validity": reference["status"],
           "finite_reference_sha256": reference["finite_reference_sha256"],
           "reference_audit_sha256": digest(reference),
           "reference_errors": reference["errors"],
           "status": UNKNOWN, "consistency": UNKNOWN, "utility_controls_pass": None,
           "qualified_for_bounded_use": False, "pairs_examined": 0,
           "enumeration_complete": False, "admissible_pairs": None,
           "admissible_pairs_observed": 0, "unrealizable_input": None,
           "utility_controls": [{"input": x, "output": y, "status": "UNEXAMINED"}
                                for x, y in family.positive_cases],
           "obligations": _obligations(family, UNKNOWN), "evaluation_error": None}
    if reference["status"] != VALID_REFERENCE:
        row.update(status=INVALID_REFERENCE, obligations=_obligations(family, INVALID_REFERENCE))
        return row
    xs, ys, domain = _snapshot(family)
    if canonical(domain) != canonical(reference["domain"]):
        raise ValueError("Domain changed during evaluation")
    chosen, failures, positive_indices = {}, {}, {}
    for i, (x, y) in enumerate(family.positive_cases):
        positive_indices.setdefault((canonical(x), canonical(y)), []).append(i)
    completed = 0
    stop = False
    unrealizable_found = False
    for x in xs:
        xkey = canonical(x)
        exhausted = True
        for y in ys[xkey]:
            if pair_budget is not None and row["pairs_examined"] >= pair_budget:
                exhausted, stop = False, True
                break
            row["pairs_examined"] += 1
            try:
                admitted = _bool(candidate.predicate(x, y))
            except Exception as exc:
                row["evaluation_error"] = {"input": x, "output": y,
                                            "type": type(exc).__name__, "message": str(exc)}
                exhausted, stop = False, True
                break
            completed += 1
            for i in positive_indices.get((xkey, canonical(y)), []):
                row["utility_controls"][i]["status"] = "ADMITTED" if admitted else "REJECTED"
            if admitted:
                row["admissible_pairs_observed"] += 1
                if xkey not in chosen:
                    chosen[xkey] = y
                for name, predicate in family.obligations.items():
                    try:
                        holds = _bool(predicate(x, y))
                    except Exception as exc:
                        row.update(reference_validity=INVALID_REFERENCE, status=INVALID_REFERENCE,
                                   obligations=_obligations(family, INVALID_REFERENCE),
                                   evaluation_error={"type": type(exc).__name__, "message": str(exc)})
                        return row
                    if not holds and name not in failures:
                        failures[name] = {"input": x, "output": y}
        if exhausted and xkey not in chosen and not unrealizable_found:
            row["unrealizable_input"] = x
            unrealizable_found = True
        if stop:
            break
    complete = completed == domain["input_output_pairs"] and row["evaluation_error"] is None
    row["enumeration_complete"] = complete
    if complete:
        row["admissible_pairs"] = row["admissible_pairs_observed"]
    if unrealizable_found:
        row["consistency"] = "UNREALIZABLE"
    elif len(chosen) == len(xs):
        row["consistency"] = "REALIZABLE"
    control_status = [c["status"] for c in row["utility_controls"]]
    row["utility_controls_pass"] = (False if "REJECTED" in control_status else
                                    True if all(s == "ADMITTED" for s in control_status) else None)
    if row["consistency"] == "UNREALIZABLE":
        row.update(status=INCONSISTENT, obligations=_obligations(family, INCONSISTENT))
    else:
        for name, obligation in row["obligations"].items():
            if row["consistency"] == "REALIZABLE" and name in failures:
                witness = failures[name]
                table = [[x, witness["output"] if canonical(x) == canonical(witness["input"])
                          else chosen[canonical(x)]] for x in xs]
                obligation.update(status=REFUTED, witness=witness, implementation=table,
                                  implementation_sha256=digest(table))
            elif complete and row["consistency"] == "REALIZABLE":
                obligation["status"] = CERTIFIED
            elif name in failures:
                obligation["pointwise_counterexample"] = failures[name]
        statuses = {o["status"] for o in row["obligations"].values()}
        if REFUTED in statuses:
            row["status"] = REFUTED
        elif statuses == {CERTIFIED}:
            row["status"] = CERTIFIED
    row["qualified_for_bounded_use"] = (row["status"] == CERTIFIED
                                       and row["consistency"] == "REALIZABLE"
                                       and row["utility_controls_pass"] is True)
    return row


def validate_countermodels(family: Family, candidate: Candidate, receipt: dict[str, Any]) -> int:
    """Replay total countermodels from native or JSON-decoded receipts."""
    def require(condition, message):
        if not condition:
            raise ValueError(message)

    require(candidate.family_id == family.id, "Candidate/reference family mismatch")
    require(receipt.get("family") == family.id, "Receipt family mismatch")
    require(receipt.get("candidate_id") == candidate.id, "Receipt candidate mismatch")
    require(receipt.get("reference_id") == _rid(family), "Receipt reference mismatch")
    xs, ys, domain = _snapshot(family)
    require(canonical(receipt.get("domain")) == canonical(domain), "Receipt domain mismatch")
    native_x = {canonical(x): x for x in xs}
    native_y = {key: {canonical(y): y for y in values} for key, values in ys.items()}
    obligations = receipt.get("obligations")
    require(isinstance(obligations, dict) and set(obligations) == set(family.obligations),
            "Receipt obligation set mismatch")
    current_audit = None
    validated = 0
    for name, obligation in obligations.items():
        require(isinstance(obligation, dict), "Malformed obligation record")
        require(obligation.get("obligation_id") == f"{_rid(family)}/{name}", "Obligation ID mismatch")
        if obligation.get("status") != REFUTED:
            require(obligation.get("implementation") is None
                    and obligation.get("implementation_sha256") is None,
                    "An unrefuted obligation carries a countermodel")
            continue
        if current_audit is None:
            current_audit = audit_reference(family)
        require(current_audit["status"] == VALID_REFERENCE, "Current reference is invalid")
        require(receipt.get("finite_reference_sha256") == current_audit["finite_reference_sha256"],
                "Reference semantics changed after the receipt")
        require(receipt.get("reference_validity") == VALID_REFERENCE, "Refutation has invalid reference")
        require(receipt.get("consistency") == "REALIZABLE", "Refutation lacks total realizability")
        require(receipt.get("status") == REFUTED, "Refutation disagrees with candidate status")
        table = obligation.get("implementation")
        require(isinstance(table, (list, tuple)), "Missing implementation table")
        require(obligation.get("implementation_sha256") == digest(table), "Implementation hash mismatch")
        require(len(table) == len(xs), "Implementation has wrong input count")
        assignments = {}
        for pair in table:
            require(isinstance(pair, (list, tuple)) and len(pair) == 2, "Malformed implementation row")
            xkey, ykey = canonical(pair[0]), canonical(pair[1])
            require(xkey in native_x, "Countermodel input outside domain")
            require(xkey not in assignments, "Countermodel duplicates an input")
            require(ykey in native_y[xkey], "Countermodel output outside domain")
            x, y = native_x[xkey], native_y[xkey][ykey]
            try:
                allowed = _bool(candidate.predicate(x, y))
            except Exception as exc:
                raise ValueError(f"Candidate evaluation failed during countermodel replay: {exc}") from exc
            require(allowed, "Countermodel violates the candidate")
            assignments[xkey] = y
        require(set(assignments) == set(native_x), "Countermodel is not total")
        witness = obligation.get("witness")
        require(isinstance(witness, dict) and set(witness) == {"input", "output"}, "Malformed witness")
        xkey, ykey = canonical(witness["input"]), canonical(witness["output"])
        require(xkey in native_x, "Witness input outside domain")
        require(ykey in native_y[xkey], "Witness output outside domain")
        require(canonical(assignments[xkey]) == ykey, "Witness disagrees with implementation")
        try:
            holds = _bool(family.obligations[name](native_x[xkey], native_y[xkey][ykey]))
        except Exception as exc:
            raise ValueError(f"Reference evaluation failed during witness replay: {exc}") from exc
        require(not holds, "Witness satisfies the reference obligation")
        validated += 1
    return validated
