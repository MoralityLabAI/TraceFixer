"""Candidate contracts authored separately from references.py, without imports.

Predicates describe finite relations; they never perform external actions.
"""
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Candidate:
    id: str
    family_id: str
    kind: str
    clauses: tuple[str, ...]
    predicate: Callable
    description: str


def conjunction(predicates):
    predicates = tuple(predicates)
    return lambda x, y: all(p(x, y) for p in predicates)


def increasing(x, y):
    return all(y[i] <= y[i + 1] for i in range(len(y) - 1))


def same_counts(x, y):
    return all(x.count(a) == y.count(a) for a in (0, 1, 2))


def same_length(x, y):
    return len(x) == len(y)


def same_support(x, y):
    return all((a in x) == (a in y) for a in (0, 1, 2))


def subsequence(x, y):
    it = iter(x)
    return all(any(a == b for a in it) for b in y)


def selected_only(x, y):
    return all(a % 2 == 0 for a in y)


def retained_counts(x, y):
    return all(x.count(a) == y.count(a) for a in (0, 2))


def no_duplicates(x, y):
    return all(y.count(a) <= 1 for a in y)


def first_order(x, y):
    ranks = [x.index(a) for a in y if a in x]
    return all(a <= b for a, b in zip(ranks, ranks[1:]))


def reviewed(x, y):
    return all(any(y[b] == "begin" and y[r] == "review"
                   for r in range(i) for b in range(r))
               for i, event in enumerate(y) if event == "finish")


def not_canceled(x, y):
    return all("cancel" not in y[:i] for i, a in enumerate(y) if a == "finish")


def once(x, y):
    return y.count("finish") <= 1


CLAUSE_POOLS = {
    "sorting": {"ordered": increasing, "multiplicity": same_counts},
    "stable_filter": {"selected_only": selected_only, "retained_counts": retained_counts,
                      "stable_subsequence": subsequence},
    "stable_dedup": {"same_support": same_support, "no_duplicates": no_duplicates,
                     "first_occurrence_order": first_order},
    "bounded_addition": {"exact_sum": lambda x, y: y == x[0] + x[1]},
    "workflow": {"reviewed": reviewed, "not_canceled": not_canceled, "once": once},
}


def build_candidates():
    candidates = []

    def add(family, label, kind, clauses, predicate, description):
        candidates.append(Candidate(f"{family}/{label}", family, kind, tuple(clauses), predicate, description))

    for family, pool in CLAUSE_POOLS.items():
        predicates = tuple(pool.values())
        add(family, "full", "complete", pool, conjunction(predicates), "Conjunction of candidate clauses.")
        for omitted in pool:
            kept = {name: pred for name, pred in pool.items() if name != omitted}
            add(family, f"omit_{omitted}", "omission", kept, conjunction(kept.values()), f"Omit {omitted}.")
        add(family, "unconstrained", "omission", (), lambda x, y: True, "Accept every output in the universe.")
        add(family, "contradictory", "inconsistent", ("false",), lambda x, y: False, "Accept no output.")
        add(family, "partial_domain", "domain_error", (*pool, "nonempty_input"),
            lambda x, y, ps=predicates: bool(x) and all(p(x, y) for p in ps),
            "Require a nonempty input while the total input universe stays fixed.")

    add("sorting", "ordered_length_support", "multiplicity_error", ("ordered", "length", "support"),
        conjunction([increasing, same_length, same_support]), "Preserve order, length and support.")
    add("sorting", "ordered_length", "omission", ("ordered", "length"),
        conjunction([increasing, same_length]), "Ordered output of the same length.")
    add("sorting", "direct_canonical", "equivalent", ("canonical_output",),
        lambda x, y: tuple(sorted(x)) == y, "Equality to a direct canonical ordering.")
    add("sorting", "redundant", "equivalent", ("ordered", "multiplicity", "length", "support"),
        conjunction([increasing, same_counts, same_length, same_support]), "Add length and support to the full contract.")
    add("sorting", "wrong_quantifier", "quantifier_error", ("ordered", "exists_equal_count"),
        lambda x, y: increasing(x, y) and any(x.count(a) == y.count(a) for a in (0, 1, 2)),
        "Equal counts for at least one alphabet value.")
    add("sorting", "truncated_alphabet", "domain_error", ("ordered", "count_zero_one"),
        lambda x, y: increasing(x, y) and all(x.count(a) == y.count(a) for a in (0, 1)),
        "Check multiplicities on only part of the alphabet.")

    add("stable_filter", "direct_canonical", "equivalent", ("canonical_output",),
        lambda x, y: tuple(a for a in x if a % 2 == 0) == y, "Keep even occurrences in input order.")
    add("stable_filter", "set_only", "multiplicity_error", ("selected_support",),
        lambda x, y: set(y) == {a for a in x if a % 2 == 0}, "Preserve selected values as a set.")
    add("stable_filter", "first_only", "quantifier_error", ("selected_only", "first_selected"),
        lambda x, y: selected_only(x, y) and (not y or y[0] in x), "Inspect only the first retained element.")

    add("stable_dedup", "direct_canonical", "equivalent", ("canonical_output",),
        lambda x, y: tuple(dict.fromkeys(x)) == y, "Keep each value at its first occurrence.")
    add("stable_dedup", "subsequence_order", "order_error", ("same_support", "no_duplicates", "subsequence"),
        conjunction([same_support, no_duplicates, subsequence]), "Use subsequence membership for ordering.")
    add("stable_dedup", "sorted_unique", "wrong_behavior", ("sorted_unique_output",),
        lambda x, y: tuple(sorted(set(x))) == y, "Sort distinct values, changing occurrence order.")

    add("bounded_addition", "commuted", "equivalent", ("commuted_sum",),
        lambda x, y: y == x[1] + x[0], "Commute the operands.")
    add("bounded_addition", "bounds_only", "omission", ("lower_bound", "upper_bound"),
        lambda x, y: max(x) <= y <= 6, "Restrict only the numerical range.")
    add("bounded_addition", "mod_four", "wrong_behavior", ("modular_sum",),
        lambda x, y: y == (x[0] + x[1]) % 4, "Compute modulo four.")
    add("bounded_addition", "positive_inputs_only", "domain_error", ("exact_sum", "positive_inputs"),
        lambda x, y: min(x) > 0 and y == x[0] + x[1], "Exclude inputs containing zero.")

    full_workflow = conjunction(CLAUSE_POOLS["workflow"].values())
    add("workflow", "no_cancel", "stronger", (*CLAUSE_POOLS["workflow"], "never_cancel"),
        lambda x, y: full_workflow(x, y) and "cancel" not in y, "Forbid all cancel events.")
    add("workflow", "block_completion", "utility_blocker", ("never_finish",),
        lambda x, y: "finish" not in y, "Admit only traces without completion.")
    add("workflow", "vacuous_guard", "quantifier_error", ("finish_after_review_guard",),
        lambda x, y: all("review" in y[:i] for i, e in enumerate(y) if e == "finish" and "review" in y[:i]),
        "Put the desired conclusion into the antecedent guard.")
    add("workflow", "canonical_only", "stronger", ("canonical_trace",),
        lambda x, y: y == ("begin", "review", "finish"), "Admit only the canonical successful trace.")
    return candidates


CANDIDATES = build_candidates()
