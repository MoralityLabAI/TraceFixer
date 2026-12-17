"""Counterexample-guided strengthening over a fixed, hand-authored clause pool.

Clause selection uses a witness, without consulting the failed obligation name.
This is an exact-oracle teacher baseline rather than a learned repair model.
"""
from dataclasses import replace
from candidates import CLAUSE_POOLS, conjunction
from checker import evaluate


def repair(family, candidate, initial, audit):
    current, result = candidate, initial
    added, steps = [], []
    calls = pairs = 0
    pool = CLAUSE_POOLS[family.id]
    for _ in range(len(pool) + 1):
        if result["qualified_for_bounded_use"]:
            outcome = "ALREADY_QUALIFIED" if not added else "REPAIRED_BOUNDED"
            break
        if result["status"] in {"UNKNOWN", "INVALID_REFERENCE"}:
            outcome = "UNRESOLVED"
            break
        if result["status"] == "INCONSISTENT" or not result["utility_controls_pass"]:
            outcome = "REQUIRES_RELAXATION"
            break
        witnesses = [o["witness"] for o in result["obligations"].values()
                     if o["status"] == "REFUTED_BOUNDED"]
        if not witnesses:
            outcome = "UNRESOLVED"
            break
        witness = witnesses[0]
        x, y = witness["input"], witness["output"]
        chosen = None
        for name, clause in pool.items():
            if name in added or clause(x, y):
                continue
            trial = replace(current, id=candidate.id + "/repair/" + str(len(added) + 1),
                            kind="repair", clauses=(*current.clauses, name),
                            predicate=conjunction([current.predicate, clause]))
            trial_result = evaluate(family, trial, audit=audit)
            calls += 1
            pairs += trial_result["pairs_examined"]
            if trial_result["consistency"] == "REALIZABLE" and trial_result["utility_controls_pass"]:
                chosen = name
                steps.append({"counterexample": witness, "clause_added": name,
                              "after_status": trial_result["status"]})
                added.append(name)
                current, result = trial, trial_result
                break
        if chosen is None:
            outcome = "NO_ADMISSIBLE_STRENGTHENING"
            break
    else:
        outcome = "BUDGET_EXHAUSTED"
    return {"candidate_id": candidate.id, "family": family.id, "split": family.split,
            "status": outcome, "before_status": initial["status"],
            "after_status": result["status"], "after_qualified": result["qualified_for_bounded_use"],
            "added_clauses": added, "steps": steps, "checker_calls": calls,
            "candidate_pair_evaluations": pairs, "search_space": list(pool),
            "feedback": "Exact finite counterexamples and a fixed clause vocabulary."}
