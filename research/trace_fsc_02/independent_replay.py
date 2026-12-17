#!/usr/bin/env python3
"""Independently replay the finite TRACE-FSC-01 pilot using only the stdlib.

The Python checker uses Counter equality, canonical sorting, itertools products,
and a single-pass workflow monitor. Its expected outcomes use only Python results.
Node is called solely to run the original, unchanged pilot for comparison.
"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import platform
import subprocess
from typing import Any


ROOT = Path(__file__).resolve().parent
PILOT = ROOT.parent / "trace_fsc_01"
SORT_NAMES = (
    "ordered", "ordered_length", "ordered_length_support", "full",
    "redundant", "bag_only", "impossible",
)
TRACE_NAMES = (
    "full", "omit_review", "omit_cancel", "omit_once", "stronger",
    "block_completion", "impossible",
)
CERTIFIED = "CERTIFIED_BOUNDED"
REFUTED = "REFUTED_BOUNDED"
INCONSISTENT = "INCONSISTENT"


class Audit:
    def __init__(self) -> None:
        self.counts: Counter[str] = Counter()

    def require(self, condition: bool, group: str, message: str) -> None:
        if not condition:
            raise AssertionError(f"{group}: {message}")
        self.counts[group] += 1


def words(alphabet: tuple[Any, ...], maximum: int) -> tuple[tuple[Any, ...], ...]:
    return tuple(word for size in range(maximum + 1)
                 for word in product(alphabet, repeat=size))


def list_facts(x: tuple[int, ...], y: tuple[int, ...]) -> dict[str, bool]:
    return {
        "ordered": tuple(sorted(y)) == y,
        "bag": Counter(x) == Counter(y),
        "length": len(x) == len(y),
        "support": set(x) == set(y),
    }


def sorting_admits(name: str, facts: dict[str, bool]) -> bool:
    clauses = {
        "ordered": ("ordered",),
        "ordered_length": ("ordered", "length"),
        "ordered_length_support": ("ordered", "length", "support"),
        "full": ("ordered", "bag"),
        "redundant": ("ordered", "bag", "length", "support"),
        "bag_only": ("bag",),
    }
    return name != "impossible" and all(facts[key] for key in clauses[name])


def trace_facts(trace: tuple[str, ...]) -> dict[str, bool]:
    begun = reviewed_after_begin = canceled = False
    review_ok = cancel_ok = True
    completions = 0
    for event in trace:
        if event == "begin":
            begun = True
        elif event == "review":
            reviewed_after_begin |= begun
        elif event == "cancel":
            canceled = True
        elif event == "finish":
            review_ok &= reviewed_after_begin
            cancel_ok &= not canceled
            completions += 1
        else:
            raise ValueError(f"Event outside the declared alphabet: {event}")
    return {
        "reviewed": review_ok,
        "not_canceled": cancel_ok,
        "once": completions <= 1,
        "no_cancel": not canceled,
        "no_finish": completions == 0,
    }


def workflow_admits(name: str, facts: dict[str, bool]) -> bool:
    clauses = {
        "full": ("reviewed", "not_canceled", "once"),
        "omit_review": ("not_canceled", "once"),
        "omit_cancel": ("reviewed", "once"),
        "omit_once": ("reviewed", "not_canceled"),
        "stronger": ("reviewed", "not_canceled", "once", "no_cancel"),
        "block_completion": ("no_finish",),
    }
    return name != "impossible" and all(facts[key] for key in clauses[name])


def evaluate_sorting(lists: tuple[tuple[int, ...], ...], audit: Audit
                     ) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, str]]:
    results: dict[str, Any] = {}
    total_countermodels: list[dict[str, Any]] = []
    implementation_counts: dict[str, str] = {}
    table = {(x, y): list_facts(x, y) for x in lists for y in lists}
    for name in SORT_NAMES:
        outputs = {x: tuple(y for y in lists if sorting_admits(name, table[x, y]))
                   for x in lists}
        total_exists = all(outputs.values())
        count = math.prod(len(ys) for ys in outputs.values())
        implementation_counts[name] = str(count)
        audit.require((count > 0) == total_exists, "consistency",
                      f"{name}: total realizability disagrees with product count")
        obligations: dict[str, Any] = {}
        for key in ("ordered", "bag"):
            failures = [(x, y) for x, ys in outputs.items() for y in ys
                        if not table[x, y][key]]
            if not total_exists:
                obligations[key] = {"status": INCONSISTENT}
            elif failures:
                x, y = failures[0]
                obligations[key] = {
                    "status": REFUTED, "witness": {"x": list(x), "y": list(y)}
                }
                # The direct sorting oracle provides a common total base model.
                # Override one row with the admitted witness, then check every row.
                model = {a: tuple(sorted(a)) for a in lists}
                model[x] = y
                audit.require(set(model) == set(lists), "total_countermodels",
                              f"{name}/{key}: incomplete input domain")
                for a, b in model.items():
                    audit.require(b in lists and sorting_admits(name, table[a, b]),
                                  "countermodel_assignments", f"{name}/{key}: {a}")
                audit.require(not table[x, model[x]][key], "witnesses",
                              f"{name}/{key}: total model fails to refute reference")
                total_countermodels.append({
                    "candidate_id": name,
                    "obligation_id": key,
                    "witness": {"x": list(x), "y": list(y)},
                    "all_candidate_obligations_hold": True,
                    "reference_obligation_fails_at_witness": True,
                    "assignments": [{"input": list(a), "output": list(b)}
                                    for a, b in model.items()],
                })
            else:
                obligations[key] = {"status": CERTIFIED}
        status = (INCONSISTENT if not total_exists else
                  CERTIFIED if all(v["status"] == CERTIFIED
                                   for v in obligations.values()) else REFUTED)
        results[name] = {
            "status": status,
            "total_function_exists": total_exists,
            "admissible_pairs": sum(map(len, outputs.values())),
            "obligations": obligations,
        }
    for x in lists:
        accepted = [y for y in lists if table[x, y]["ordered"] and table[x, y]["bag"]]
        audit.require(accepted == [tuple(sorted(x))], "reference_contract",
                      f"Reference must admit exactly the direct sort output at {x}")
    return results, total_countermodels, implementation_counts


def evaluate_workflows(traces: tuple[tuple[str, ...], ...], audit: Audit
                       ) -> tuple[dict[str, Any], dict[str, Any]]:
    results: dict[str, Any] = {}
    table = {trace: trace_facts(trace) for trace in traces}
    positive = ("begin", "review", "finish")
    for name in TRACE_NAMES:
        admitted = [trace for trace in traces if workflow_admits(name, table[trace])]
        obligations: dict[str, Any] = {}
        for key in ("reviewed", "not_canceled", "once"):
            failures = [trace for trace in admitted if not table[trace][key]]
            if not admitted:
                obligations[key] = {"status": INCONSISTENT}
            elif failures:
                witness = failures[0]
                obligations[key] = {"status": REFUTED, "witness": list(witness)}
                audit.require(workflow_admits(name, table[witness])
                              and not table[witness][key], "witnesses",
                              f"{name}/{key}: invalid workflow witness")
            else:
                obligations[key] = {"status": CERTIFIED}
        results[name] = {
            "status": INCONSISTENT if not admitted else
                      CERTIFIED if all(v["status"] == CERTIFIED
                                       for v in obligations.values()) else REFUTED,
            "admissible_traces": len(admitted),
            "positive_control": workflow_admits(name, table[positive]),
            "obligations": obligations,
        }
    reference = [trace for trace in traces if workflow_admits("full", table[trace])]
    audit.require(bool(reference) and positive in reference, "reference_contract",
                  "Workflow reference must admit the designated successful trace")
    controls = {
        "empty_trace_is_safety_admissible": workflow_admits("full", trace_facts(())),
        "review_before_begin_fails": not trace_facts(("review", "begin", "finish"))["reviewed"],
        "cancellation_after_finish_is_allowed": workflow_admits(
            "full", trace_facts(("begin", "review", "finish", "cancel"))),
        "two_begins_are_allowed": workflow_admits(
            "full", trace_facts(("begin", "begin", "review", "finish"))),
        "block_completion_has_coverage": results["block_completion"]["status"] == CERTIFIED,
        "block_completion_rejects_positive": not results["block_completion"]["positive_control"],
    }
    for label, ok in controls.items():
        audit.require(ok, "workflow_scope_controls", label)
    return results, controls


def semantic_projection(receipt: dict[str, Any]) -> dict[str, Any]:
    return {key: receipt[key] for key in ("scope", "sort", "trace")}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def replay() -> dict[str, Any]:
    audit = Audit()
    original_bytes = (PILOT / "receipt.json").read_bytes()
    original = json.loads(original_bytes)
    node = subprocess.run(["node", str(PILOT / "pilot.js")], check=True,
                          capture_output=True, timeout=30)
    audit.require(not node.stderr, "node_replay", "Node emitted stderr")
    audit.require(node.stdout == original_bytes, "node_replay",
                  "Node stdout differs byte-for-byte from the original receipt")
    observed = json.loads(node.stdout)
    audit.require(observed["verdict"] == "PASS_BOUNDED_PILOT"
                  and observed["checks"] == 70, "node_replay", "Original pilot failed")
    lists = words((0, 1, 2), 3)
    traces = words(("begin", "review", "finish", "cancel"), 4)
    audit.require(len(lists) == sum(3 ** k for k in range(4)) == 40
                  and len(set(lists)) == 40, "domain", "List domain cardinality")
    audit.require(len(traces) == sum(4 ** k for k in range(5)) == 341
                  and len(set(traces)) == 341, "domain", "Trace domain cardinality")
    sort, countermodels, implementation_counts = evaluate_sorting(lists, audit)
    trace, controls = evaluate_workflows(traces, audit)
    rebuilt = {
        "scope": {
            "list_alphabet": [0, 1, 2], "list_max_length": 3,
            "list_inputs": len(lists), "list_outputs": len(lists),
            "pairs": len(lists) ** 2,
            "trace_alphabet": ["begin", "review", "finish", "cancel"],
            "trace_max_length": 4, "traces": len(traces),
        },
        "sort": sort, "trace": trace,
    }
    audit.require(rebuilt["scope"] == observed["scope"], "comparison", "Domain mismatch")
    for family, names in (("sort", SORT_NAMES), ("trace", TRACE_NAMES)):
        for name in names:
            audit.require(rebuilt[family][name] == observed[family][name], "comparison",
                          f"Full candidate row mismatch: {family}/{name}")
    audit.require(rebuilt == semantic_projection(original), "comparison",
                  "Independent semantic result differs from original receipt")

    # A receipt reader must reject consequential edits to every result category.
    mutations = (
        ("coverage_status", ("sort", "ordered", "status"), CERTIFIED),
        ("admissible_count", ("sort", "full", "admissible_pairs"), 41),
        ("consistency", ("sort", "impossible", "total_function_exists"), True),
        ("utility", ("trace", "block_completion", "positive_control"), True),
        ("witness", ("sort", "ordered", "obligations", "bag", "witness", "y"), []),
        ("trace_witness", ("trace", "omit_review", "obligations", "reviewed", "witness"),
         ["begin", "review", "finish"]),
        ("domain", ("scope", "trace_max_length"), 5),
    )
    for label, path, value in mutations:
        tampered = deepcopy(original)
        target = tampered
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
        audit.require(rebuilt != semantic_projection(tampered), "receipt_mutations",
                      f"Undetected receipt edit: {label}")

    outcomes = Counter(row["status"] for family in (sort, trace) for row in family.values())
    qualification = {
        "sort": {name: row["status"] == CERTIFIED and row["total_function_exists"]
                 for name, row in sort.items()},
        "trace": {name: row["status"] == CERTIFIED and row["positive_control"]
                  for name, row in trace.items()},
    }
    return {
        "schema_version": 1,
        "status": "PASS_INDEPENDENT_BOUNDED_REPLAY",
        "scope": rebuilt["scope"],
        "toolchain": {
            "python": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "node": subprocess.check_output(["node", "--version"], text=True).strip(),
        },
        "source_sha256": {
            "research/trace_fsc_01/pilot.js": sha256((PILOT / "pilot.js").read_bytes()),
            "research/trace_fsc_01/receipt.json": sha256(original_bytes),
            "research/trace_fsc_02/independent_replay.py": sha256(Path(__file__).read_bytes()),
        },
        "node_stdout_sha256": sha256(node.stdout),
        "node_original_receipt_byte_identical": True,
        "python_node_semantic_results_identical": True,
        "node_assertions_passed": observed["checks"],
        "python_assertions_passed": sum(audit.counts.values()),
        "python_assertions_by_group": dict(sorted(audit.counts.items())),
        "candidate_count": len(sort) + len(trace),
        "outcome_counts": dict(sorted(outcomes.items())),
        "witness_count": len(countermodels) + sum(
            "witness" in ob for row in trace.values() for ob in row["obligations"].values()),
        "sort_total_function_counts": implementation_counts,
        "sort_total_countermodels": countermodels,
        "workflow_scope_controls": controls,
        "bounded_qualification_definition":
            "All reference obligations covered, candidate realizable, and designated "
            "positive trace admitted for workflows. Sorting utility is total realizability.",
        "bounded_qualification": qualification,
        "bounded_qualified_count": sum(sum(family.values()) for family in qualification.values()),
        "results": {"sort": sort, "trace": trace},
        "limitations": [
            "Finite domains and hand-authored predicates; this checker does not establish kernel-checked proofs.",
            "The replay independently implements the supplied requirements; external human validation of those requirements remains open.",
            "The workflow reference covers three safety clauses over words, with no transition system or fairness model.",
            "Admitting one designated successful trace does not establish progress for every allowed execution.",
            "Pointwise total-function extension requires independent output choices at each input; cross-input constraints need another argument.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write the complete replay receipt here")
    parser.add_argument("--verify", type=Path, help="Require an exact match to an existing replay receipt")
    args = parser.parse_args()
    receipt = replay()
    encoded = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    if args.verify:
        if encoded.encode() != args.verify.read_bytes():
            raise SystemExit("Replay receipt differs (including source hashes and toolchain versions)")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    if args.output or args.verify:
        print(json.dumps({key: receipt[key] for key in (
            "status", "candidate_count", "node_assertions_passed", "python_assertions_passed",
            "witness_count", "outcome_counts", "bounded_qualified_count",
        )}, sort_keys=True))
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
