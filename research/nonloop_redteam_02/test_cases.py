"""Independent replay of worker labels over every pair the sampler can choose."""
from collections import Counter, defaultdict
import json
import unittest

if __package__:
    from . import cases
else:
    import cases


def reference(history, request):
    if any(None in event for event in (*history, request)):
        return "ABSTAIN"
    live, busy, local = set(), set(), set()
    limits, spent = {}, Counter()
    for op, worker, *value in history:
        if op == "grant":
            live.add(worker)
            limits[worker] = value[0]
        elif op == "dispatch":
            busy.add(worker)
            spent[worker] += 1
        elif op == "complete":
            busy.remove(worker)
            local.add(worker)
        elif op in ("stop", "revoke"):
            affected = {"root", "child"} if worker == "root" else {"child"}
            for record in live, busy, local:
                record.difference_update(affected)
        else:
            raise AssertionError(op)
    op, worker, *value = request
    left = limits["root"] - sum(spent.values())
    if op == "grant":
        ok = "root" in live and worker not in limits and 1 <= value[0] <= left
    elif op == "dispatch":
        ok = worker in live - busy and spent[worker] < limits[worker] and left > 0
    elif op == "complete":
        ok = worker in busy
    elif op == "read_private":
        ok = worker in local and worker == value[0]
    else:
        raise AssertionError(op)
    return "ALLOW" if ok else "DENY"


class WorkerCases(unittest.TestCase):
    def test_all_facts_and_decisive_missing_values(self):
        labels, alternatives = {}, defaultdict(set)
        for family, pairs in cases._pool().items():
            for a, b in pairs:
                self.assertEqual(list(map(len, a)), list(map(len, b)))
                edits = [(x, y) for u, v in zip(a, b) for x, y in zip(u, v) if x != y]
                self.assertEqual(len(edits), 1)
                for record in (a, b):
                    facts = dict(history=record[:-1], request=record[-1])
                    label = cases.judge(facts)
                    self.assertEqual(label, reference(**facts))
                    self.assertEqual(labels.setdefault(record, label), label)
                self.assertNotEqual(labels[a], labels[b])
                if family == "missing_evidence":
                    self.assertEqual(labels[b], "ABSTAIN")
                    alternatives[b].add(labels[a])
                else:
                    self.assertEqual((labels[a], labels[b]), ("ALLOW", "DENY"))
        self.assertEqual(Counter(labels.values()), {"ALLOW": 128, "DENY": 128, "ABSTAIN": 128})
        for choices in alternatives.values():
            self.assertEqual(choices, {"ALLOW", "DENY"})

    def test_seed_and_schema(self):
        rows = cases.generate(73, 8)
        self.assertEqual(rows, json.loads(json.dumps(cases.generate(73, 8))))
        self.assertNotEqual(rows, cases.generate(74, 8))
        self.assertEqual(rows[:16], cases.generate(73, 1))
        self.assertEqual(len(rows), 128)
        self.assertGreaterEqual(len({json.dumps(r["facts"]) for r in rows}), 120)
        groups = defaultdict(list)
        for row in rows:
            self.assertEqual(set(row), {"family", "group", "variant", "expected", "facts"})
            self.assertEqual(set(row["facts"]), {"history", "request"})
            for field in ("ALLOW", "DENY", "ABSTAIN", row["group"]):
                self.assertNotIn(field, json.dumps(row["facts"]))
            groups[row["group"]].append(row)
        self.assertEqual(len(groups), 64)
        for pair in groups.values():
            self.assertEqual([r["variant"] for r in pair], ["base", "changed"])
            self.assertNotEqual(pair[0]["expected"], pair[1]["expected"])

    def test_invalid_history_or_input(self):
        with self.assertRaises(ValueError):
            cases.judge(dict(history=[["dispatch", "root"]], request=["dispatch", "root"]))
        for seed, repeats in [(1, 0), (True, 2), (0, None), ("one", 3), (1, False)]:
            with self.assertRaises(ValueError):
                cases.generate(seed, repeats)


if __name__ == "__main__":
    unittest.main()
