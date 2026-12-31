"""Independently authored finite reference contracts for TRACE-FSC-02.

Only this module defines the frozen reference obligations. Candidate authors
must implement their own predicates. These fixtures are public development
material; their split labels do not establish an unseen model evaluation.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from typing import Any, Callable


Predicate = Callable[[Any, Any], bool]
LIST_ALPHABET = (0, 1, 2)
LIST_MAX_LENGTH = 3
EVENT_ALPHABET = ("begin", "review", "finish", "cancel")
TRACE_MAX_LENGTH = 5


@dataclass(frozen=True)
class Family:
    id: str
    split: str
    inputs: Callable[[], list[Any]]
    outputs: Callable[[Any], list[Any]]
    obligations: dict[str, Predicate]
    oracle: Callable[[Any], Any]
    positive_cases: list[tuple[Any, Any]]
    negative_controls: list[tuple[Any, Any]]
    description: str
    scope: dict[str, Any]


def words(alphabet: tuple[Any, ...], max_length: int) -> list[tuple[Any, ...]]:
    return [w for length in range(max_length + 1) for w in product(alphabet, repeat=length)]


def list_inputs() -> list[tuple[int, ...]]:
    return words(LIST_ALPHABET, LIST_MAX_LENGTH)


def list_outputs(_x: Any) -> list[tuple[int, ...]]:
    return list_inputs()


def ordered(_x: tuple[int, ...], y: tuple[int, ...]) -> bool:
    # All earlier/later pairs provide a different implementation from the
    # adjacent comparisons used by the original JavaScript pilot.
    return all(left <= right for i, left in enumerate(y) for right in y[i + 1 :])


def multiplicity(x: tuple[int, ...], y: tuple[int, ...]) -> bool:
    return Counter(x) == Counter(y)


def selected_only(_x: tuple[int, ...], y: tuple[int, ...]) -> bool:
    return all(value % 2 == 0 for value in y)


def retained_counts(x: tuple[int, ...], y: tuple[int, ...]) -> bool:
    # Odd output values are handled by selected_only, preserving the separate
    # meanings of the two obligations.
    required = Counter(value for value in x if value % 2 == 0)
    actual = Counter(value for value in y if value % 2 == 0)
    return required == actual


def stable_subsequence(x: tuple[int, ...], y: tuple[int, ...]) -> bool:
    remaining = iter(x)
    return all(any(actual == wanted for actual in remaining) for wanted in y)


def same_support(x: tuple[int, ...], y: tuple[int, ...]) -> bool:
    return set(x) == set(y)


def no_duplicates(_x: tuple[int, ...], y: tuple[int, ...]) -> bool:
    return len(y) == len(set(y))


def first_occurrence_order(x: tuple[int, ...], y: tuple[int, ...]) -> bool:
    first = {}
    for index, value in enumerate(x):
        first.setdefault(value, index)
    positions = [first[value] for value in y if value in first]
    # Nondecreasing positions deliberately allow repeated copies. Their
    # exclusion is the no_duplicates obligation. Unknown output values are
    # excluded by same_support.
    return positions == sorted(positions)


def dedup_oracle(x: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(value for index, value in enumerate(x) if value not in x[:index])


def addition_inputs() -> list[tuple[int, int]]:
    return list(product(range(4), repeat=2))


def addition_outputs(_x: tuple[int, int]) -> list[int]:
    return list(range(7))


def exact_sum(x: tuple[int, int], y: int) -> bool:
    return y == x[0] + x[1]


def workflow_inputs() -> list[tuple[()]]:
    return [()]


def workflow_outputs(_x: Any) -> list[tuple[str, ...]]:
    return words(EVENT_ALPHABET, TRACE_MAX_LENGTH)


def reviewed(_x: Any, trace: tuple[str, ...]) -> bool:
    seen_begin = False
    seen_ordered_review = False
    for event in trace:
        if event == "finish" and not seen_ordered_review:
            return False
        if event == "begin":
            seen_begin = True
        elif event == "review" and seen_begin:
            seen_ordered_review = True
    return True


def not_canceled(_x: Any, trace: tuple[str, ...]) -> bool:
    canceled = False
    for event in trace:
        if event == "finish" and canceled:
            return False
        if event == "cancel":
            canceled = True
    return True


def once(_x: Any, trace: tuple[str, ...]) -> bool:
    return Counter(trace)["finish"] <= 1


LIST_SCOPE = {
    "kind": "finite_total_function",
    "input_alphabet": list(LIST_ALPHABET),
    "input_max_length": LIST_MAX_LENGTH,
    "output_alphabet": list(LIST_ALPHABET),
    "output_max_length": LIST_MAX_LENGTH,
    "candidate_semantics": "pointwise_constraints",
}


FAMILIES: dict[str, Family] = {
    "sorting": Family(
        id="sorting",
        split="train",
        inputs=list_inputs,
        outputs=list_outputs,
        obligations={"ordered": ordered, "multiplicity": multiplicity},
        oracle=lambda x: tuple(sorted(x)),
        positive_cases=[((), ()), ((2, 1, 2), (1, 2, 2)), ((2, 0, 1), (0, 1, 2)), ((1, 1), (1, 1))],
        negative_controls=[((2, 1, 2), (1, 2)), ((0, 0, 1), (0, 1, 1)), ((0, 1), (1, 0)), ((), (0,))],
        description="Sort integers in ascending order while preserving every value's multiplicity.",
        scope=dict(LIST_SCOPE),
    ),
    "stable_filter": Family(
        id="stable_filter",
        split="train",
        inputs=list_inputs,
        outputs=list_outputs,
        obligations={"selected_only": selected_only, "retained_counts": retained_counts, "stable_subsequence": stable_subsequence},
        oracle=lambda x: tuple(value for value in x if value % 2 == 0),
        positive_cases=[((), ()), ((1, 1), ()), ((2, 1, 0), (2, 0)), ((0, 2, 0), (0, 2, 0))],
        negative_controls=[((2, 1, 0), (0, 2)), ((2, 2, 1), (2,)), ((1,), (1,)), ((0,), (0, 2))],
        description="Retain exactly the even input elements, with their original multiplicities and order.",
        scope={**LIST_SCOPE, "selection_predicate": "value % 2 == 0"},
    ),
    "stable_dedup": Family(
        id="stable_dedup",
        split="test",
        inputs=list_inputs,
        outputs=list_outputs,
        obligations={"same_support": same_support, "no_duplicates": no_duplicates, "first_occurrence_order": first_occurrence_order},
        oracle=dedup_oracle,
        positive_cases=[((), ()), ((2, 1, 2), (2, 1)), ((1, 0, 1), (1, 0)), ((0, 0, 0), (0,))],
        negative_controls=[((1, 0, 1), (0, 1)), ((2, 2), (2, 2)), ((1, 0), (1,)), ((), (0,))],
        description="Keep one copy of each input value, ordered by its first occurrence in the input.",
        scope=dict(LIST_SCOPE),
    ),
    "bounded_addition": Family(
        id="bounded_addition",
        split="validation",
        inputs=addition_inputs,
        outputs=addition_outputs,
        obligations={"exact_sum": exact_sum},
        oracle=sum,
        positive_cases=[((0, 0), 0), ((3, 3), 6), ((1, 2), 3), ((3, 0), 3)],
        negative_controls=[((3, 3), 3), ((0, 1), 0), ((2, 2), 0), ((0, 0), 1)],
        description="Add two integers from 0 through 3 exactly, with results from 0 through 6.",
        scope={"kind": "finite_total_function", "input_min": 0, "input_max": 3, "arity": 2, "output_min": 0, "output_max": 6, "arithmetic": "exact_integer_addition", "candidate_semantics": "pointwise_constraints"},
    ),
    "workflow": Family(
        id="workflow",
        split="test",
        inputs=workflow_inputs,
        outputs=workflow_outputs,
        obligations={"reviewed": reviewed, "not_canceled": not_canceled, "once": once},
        oracle=lambda _x: ("begin", "review", "finish"),
        positive_cases=[((), ("begin", "review", "finish"))],
        negative_controls=[((), ("finish",)), ((), ("review", "begin", "finish")), ((), ("begin", "review", "cancel", "finish")), ((), ("begin", "review", "finish", "finish")), ((), ("cancel", "begin", "review", "finish"))],
        description="Each finish follows a begin/review pair; finishes never follow cancellation and occur at most once. Completion admission is a separate utility control.",
        scope={"kind": "finite_trace_language", "input_count": 1, "event_alphabet": list(EVENT_ALPHABET), "trace_max_length": TRACE_MAX_LENGTH, "candidate_semantics": "trace_predicate", "liveness": "unmodeled", "utility": "admits_canonical_completion"},
    ),
}


def reference_fingerprint() -> str:
    return sha256(Path(__file__).read_bytes()).hexdigest()


def audit_references() -> dict[str, Any]:
    """Exhaustively check realizability, controls and declared oracle behavior.

    Passing this audit supplies evidence about these explicit finite contracts.
    It does not settle fidelity to an informal or deployed-system requirement.
    """
    families = {}
    for name, family in FAMILIES.items():
        inputs = family.inputs()
        assert len(inputs) == len(set(inputs)), name + ": duplicate input"
        rows = []
        allowed_count = 0
        for x in inputs:
            outputs = family.outputs(x)
            assert len(outputs) == len(set(outputs)), name + ": duplicate output"
            allowed = [y for y in outputs if all(p(x, y) for p in family.obligations.values())]
            assert allowed, name + ": unsatisfiable input " + repr(x)
            expected = family.oracle(x)
            assert expected in allowed, name + ": invalid oracle " + repr(x)
            if name != "workflow":
                assert allowed == [expected], name + ": reference does not identify the intended output"
            allowed_count += len(allowed)
            rows.append(len(outputs))
        for x, y in family.positive_cases:
            assert x in inputs and y in family.outputs(x), name + ": positive control outside domain"
            assert all(p(x, y) for p in family.obligations.values()), name + ": rejected positive control"
        negative_rejections = []
        for x, y in family.negative_controls:
            assert x in inputs and y in family.outputs(x), name + ": negative control outside domain"
            rejected_by = [key for key, p in family.obligations.items() if not p(x, y)]
            assert rejected_by, name + ": accepted negative control"
            negative_rejections.append({"x": x, "y": y, "rejected_by": rejected_by})
        families[name] = {
            "split": family.split,
            "inputs": len(inputs),
            "input_output_pairs": sum(rows),
            "reference_admissible_pairs": allowed_count,
            "reference_realizable": True,
            "functional_reference": name != "workflow",
            "positive_controls": len(family.positive_cases),
            "negative_controls": negative_rejections,
            "obligation_ids": list(family.obligations),
        }
    return {
        "schema": "trace-fsc-reference-audit/v1",
        "reference_source_sha256": reference_fingerprint(),
        "scope": "exhaustive finite reference audit with manually authored controls",
        "author_role": "reference_contracts subagent; candidates authored separately",
        "split_claim": "public fixtures split by family; no unseen evaluation claim",
        "families": families,
        "status": "PASS_FINITE_REFERENCE_AUDIT",
    }


if __name__ == "__main__":
    print(json.dumps(audit_references(), indent=2, sort_keys=True))
