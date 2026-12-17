"""Semantic qualification tests, including a complete tiny-function oracle."""
from dataclasses import replace
from itertools import product
import json
import unittest

from candidates import CANDIDATES, Candidate, CLAUSE_POOLS, conjunction
from checker import audit_reference, canonical, digest, evaluate, validate_countermodels
from references import FAMILIES, Family
from repair import repair

C = {c.id: c for c in CANDIDATES}


class CoverageTests(unittest.TestCase):
    def test_empty_utility_controls_cannot_qualify(self):
        family = replace(FAMILIES["workflow"], positive_cases=[])
        row = evaluate(family, C["workflow/block_completion"])
        self.assertEqual(row["status"], "INVALID_REFERENCE")
        self.assertFalse(row["qualified_for_bounded_use"])

    def test_exhaustive_relation_reduction_against_all_total_functions(self):
        comparisons = 0
        functions = list(product((0, 1), repeat=2))
        for rmask in range(16):
            r = lambda x, y, mask=rmask: bool(mask & (1 << (2 * x + y)))
            if not all(any(r(x, y) for y in (0, 1)) for x in (0, 1)):
                continue
            oracle = lambda x, pred=r: next(y for y in (0, 1) if pred(x, y))
            family = Family("tiny", "test", lambda: [0, 1], lambda x: [0, 1],
                            {"requirement": r}, oracle, [(x, oracle(x)) for x in (0, 1)],
                            [(x, y) for x in (0, 1) for y in (0, 1) if not r(x, y)],
                            "Two-element total-function oracle", {"inputs": [0, 1], "outputs": [0, 1]})
            for cmask in range(16):
                pred = lambda x, y, mask=cmask: bool(mask & (1 << (2 * x + y)))
                candidate = Candidate(f"tiny/{cmask}", "tiny", "exhaustive_relation", (), pred, "Truth table")
                implementations = [f for f in functions if all(pred(x, f[x]) for x in (0, 1))]
                expected = ("INCONSISTENT" if not implementations else
                            "CERTIFIED_BOUNDED" if all(r(x, f[x]) for f in implementations for x in (0, 1))
                            else "REFUTED_BOUNDED")
                row = evaluate(family, candidate)
                self.assertEqual(row["status"], expected, (rmask, cmask))
                validate_countermodels(family, candidate, json.loads(canonical(row)))
                comparisons += 1
        self.assertEqual(comparisons, 144)

    def test_reference_defects_are_rejected(self):
        family = FAMILIES["sorting"]
        for obligations in ({"ordered": family.obligations["ordered"]},
                            {**family.obligations, "false": lambda x, y: False}):
            row = evaluate(replace(family, obligations=obligations), C["sorting/full"])
            self.assertEqual(row["status"], "INVALID_REFERENCE")
            self.assertFalse(row["qualified_for_bounded_use"])

    def test_cached_reference_audit_cannot_authorize_mutation(self):
        family = FAMILIES["sorting"]
        audit = audit_reference(family)
        altered = replace(family, obligations={"false": lambda x, y: False})
        try:
            result = evaluate(altered, C["sorting/full"], audit=audit)
        except (ValueError, AssertionError):
            return
        self.assertEqual(result["status"], "INVALID_REFERENCE")

    def test_pair_budget_boundary(self):
        family, candidate = FAMILIES["sorting"], C["sorting/full"]
        for budget in (0, 1, 1599):
            row = evaluate(family, candidate, pair_budget=budget)
            self.assertEqual(row["status"], "UNKNOWN")
            self.assertFalse(row["qualified_for_bounded_use"])
            self.assertLessEqual(row["pairs_examined"], budget)
        self.assertEqual(evaluate(family, candidate, pair_budget=1600)["status"], "CERTIFIED_BOUNDED")

    def test_completion_is_separate_from_safety_coverage(self):
        family = FAMILIES["workflow"]
        blocked = evaluate(family, C["workflow/block_completion"])
        self.assertEqual(blocked["status"], "CERTIFIED_BOUNDED")
        self.assertFalse(blocked["utility_controls_pass"])
        self.assertFalse(blocked["qualified_for_bounded_use"])
        for name in ("full", "no_cancel", "canonical_only"):
            self.assertTrue(evaluate(family, C["workflow/" + name])["qualified_for_bounded_use"])

    def test_equivalent_clause_spelling_preserves_coverage(self):
        for family_id in ("sorting", "stable_filter", "stable_dedup"):
            family = FAMILIES[family_id]
            full = evaluate(family, C[family_id + "/full"])
            direct = evaluate(family, C[family_id + "/direct_canonical"])
            self.assertEqual(direct["status"], "CERTIFIED_BOUNDED")
            self.assertEqual(full["admissible_pairs"], direct["admissible_pairs"])

    def test_countermodel_tampering_is_rejected_after_rehash(self):
        family, candidate = FAMILIES["sorting"], C["sorting/omit_multiplicity"]
        original = evaluate(family, candidate)
        for mutation in ("missing_input", "out_of_domain", "violates_candidate", "false_witness"):
            row = json.loads(canonical(original))
            failure = next(o for o in row["obligations"].values() if o["status"] == "REFUTED_BOUNDED")
            if mutation == "missing_input":
                failure["implementation"].pop()
            elif mutation == "out_of_domain":
                failure["implementation"][0][1] = [99]
            elif mutation == "violates_candidate":
                failure["implementation"][0][1] = [1, 0]
            else:
                failure["witness"] = {"input": [], "output": []}
            failure["implementation_sha256"] = digest(failure["implementation"])
            with self.assertRaises((ValueError, AssertionError)):
                validate_countermodels(family, candidate, row)

    def test_repair_preserves_realizability_and_positive_controls(self):
        family, candidate = FAMILIES["sorting"], C["sorting/ordered_length_support"]
        audit = audit_reference(family)
        before = evaluate(family, candidate, audit=audit)
        repaired = repair(family, candidate, before, audit)
        self.assertEqual(repaired["status"], "REPAIRED_BOUNDED")
        after_candidate = replace(candidate, predicate=conjunction(
            [candidate.predicate] + [CLAUSE_POOLS[family.id][name] for name in repaired["added_clauses"]]))
        after = evaluate(family, after_candidate, audit=audit)
        self.assertTrue(after["qualified_for_bounded_use"])
        for x in family.inputs():
            for y in family.outputs(x):
                if after_candidate.predicate(x, y):
                    self.assertTrue(candidate.predicate(x, y))

    def test_strengthening_cannot_repair_an_excluded_required_output(self):
        family, candidate = FAMILIES["stable_dedup"], C["stable_dedup/sorted_unique"]
        audit = audit_reference(family)
        result = repair(family, candidate, evaluate(family, candidate, audit=audit), audit)
        self.assertEqual(result["status"], "REQUIRES_RELAXATION")
        self.assertFalse(result["after_qualified"])

    def test_subsequence_does_not_determine_first_occurrence_order(self):
        family, candidate = FAMILIES["stable_dedup"], C["stable_dedup/subsequence_order"]
        x, y = (0, 1, 0), (1, 0)
        self.assertTrue(candidate.predicate(x, y))
        self.assertFalse(family.obligations["first_occurrence_order"](x, y))
        row = evaluate(family, candidate)
        self.assertEqual(row["status"], "REFUTED_BOUNDED")
        self.assertGreater(validate_countermodels(family, candidate, row), 0)

    def test_mutation_name_does_not_determine_result(self):
        family, candidate = FAMILIES["bounded_addition"], C["bounded_addition/partial_domain"]
        self.assertEqual(candidate.kind, "domain_error")
        self.assertEqual(evaluate(family, candidate)["status"], "CERTIFIED_BOUNDED")


if __name__ == "__main__":
    unittest.main(verbosity=2)
