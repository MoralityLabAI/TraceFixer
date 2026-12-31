"""Replay four synthetic claim-coverage cases and bind supported Lean evidence."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def verify():
    cases = json.loads((ROOT / "mcc_cases.json").read_text())["cases"]
    count = 0

    def check(condition):
        nonlocal count
        if not condition:
            raise AssertionError("MCC witness check failed")
        count += 1

    check(all(n <= 10 for n in range(11)))
    check(not 11 <= 10)
    domain = (0, 1)
    check(all(any(x != y for y in domain) for x in domain))
    check(not any(all(x != y for x in domain) for y in domain))
    n = 0
    check((not 0 < n) or 1 <= n)
    check(not 1 <= n)
    valuations = [(p, q) for p in (False, True) for q in (False, True)]
    check(all(not (((not p) or q) and p) or q for p, q in valuations))
    check(((not True) or True) and True and True)
    check([c["expected_logical_status"] for c in cases] == ["REFUTED", "REFUTED", "REFUTED", "CERTIFIED"])

    source_hash = hashlib.sha256((ROOT / "lean/Coverage.lean").read_bytes()).hexdigest()
    lean = json.loads((ROOT / "receipts/lean_build.json").read_text())
    inventory = json.loads((ROOT / "lean/statements.json").read_text())
    statements = {item["name"]: item["declaration"] for item in inventory["statements"]}
    if lean["source_sha256"] != source_hash or inventory["source_sha256"] != source_hash:
        raise AssertionError("MCC Lean evidence has a stale source binding")
    if lean["status"] != "KERNEL_CHECKED" or not lean["axiom_audit_complete"]:
        raise AssertionError("MCC Lean evidence lacks a successful complete audit")
    bindings = []
    for case in cases:
        declaration = case["lean_candidate_declaration"]
        if declaration:
            if declaration not in lean["theorems"] or declaration not in statements:
                raise AssertionError("Missing MCC bridge declaration")
            bindings.append({"claim_id": case["claim_id"], "status": "MATCHED_KERNEL_CHECKED_SCHEMA",
                             "declaration": declaration, "statement": statements[declaration],
                             "source_sha256": source_hash, "axioms": lean["theorems"][declaration],
                             "instantiation": {"bound": 10} if case["claim_id"] == "MCC-01" else {},
                             "interpretation": "Reviewed mapping from manifest statement to the compiled theorem schema."})
        else:
            bindings.append({"claim_id": case["claim_id"], "status": "PYTHON_WITNESS_EVIDENCE",
                             "related_theorem_is_not_a_transfer": case.get("related_lean_example")})
    return {"schema": "trace-fsc-02/mcc-replay-v1", "status": "PASS",
            "assertions": count, "cases": len(cases), "lean_bindings": bindings,
            "manifest_sha256": hashlib.sha256((ROOT / "mcc_cases.json").read_bytes()).hexdigest(),
            "scope": "Synthetic statement mappings and witnesses; external research claims require independent formalization review."}


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, sort_keys=True))
