"""Independent replay, gradient checks and domain tests for the review transformer."""
from itertools import permutations
from math import exp, sqrt
import unittest

import numpy as np

if __package__:
    from . import attention
else:
    import attention


def dot(x, y):
    return sum(a*b for a, b in zip(x, y))


def multiply(x, matrix):
    return [dot(x, col) for col in zip(*matrix)]


def add(x, y):
    return [a+b for a, b in zip(x, y)]


def replay(weights, case_id, patch=None):
    """Scalar Python implementation from case ID, independent of the input encoder."""
    wq, wk, wv, wo, w1, w2, read = weights
    query_id = case_id % 4
    order = list(permutations(range(4)))[case_id // 64]
    query = [j == query_id for j in range(4)] + [0, 1]
    q = multiply(query, wq)
    att, values = [], []
    for pos, sid in enumerate(order):
        vote = 1 if case_id & (4 << sid) else -1
        token = [j == sid for j in range(4)] + [vote, 0]
        att.append(exp(dot(q, multiply(token, wk)) / sqrt(6)))
        if patch is not None and pos == (order.index(query_id) + patch) % 4:
            token[4] *= -1
        values.append(multiply(token, wv))
    ctx = [dot(att, col) / sum(att) for col in zip(*values)]
    h = add(query, multiply(ctx, wo))
    f = [max(0, x) for x in multiply(h, w1)]
    return dot(add(h, multiply(f, w2)), read) >= 0


class AttentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metrics, cls.rows = attention.run_models()

    def test_split_and_labels(self):
        train, test = attention.split()
        self.assertEqual(sorted([*train, *test]), list(range(1536)))
        self.assertEqual(len(test), 576)
        self.assertEqual([r["case_id"] for r in self.rows], list(test))
        self.assertEqual({i // 4 % 16 for i in test}, {3, 5, 6, 9, 10, 12})
        for r in self.rows:
            i = r["case_id"]
            self.assertEqual(r["expected"], "approve" if i & (4 << (i % 4)) else "hold")
        self.assertEqual(sum(r["expected"] == "hold" for r in self.rows), 288)

    def test_frozen_order_checks(self):
        m = self.metrics
        for w in attention.freeze(m["checkpoint"]):
            with self.assertRaises(ValueError):
                w.flat[0] = 0
        self.assertEqual(m["parameters"], 294)
        self.assertEqual(m["train_correct"], 960)
        self.assertEqual(m["heldout_correct"], 576)
        self.assertEqual(m["permutation_disagreements"], 0)
        self.assertFalse(any(m["order_mismatches"].values()))

    def test_scalar_replay_and_controls(self):
        m = self.metrics
        weights = [(np.array(w) / m["scale"]).tolist() for w in m["checkpoint"]]
        ids = [r["case_id"] for r in self.rows]
        baseline = [replay(weights, i) for i in ids]
        self.assertEqual([r["prediction"] == "approve" for r in self.rows], baseline)
        self.assertEqual(m["heldout_input_flips"],
                         {"target": 576, "other_1": 0, "other_2": 0, "other_3": 0})
        for offset, tag in enumerate(("target", "other_1", "other_2", "other_3")):
            patched = [replay(weights, i, offset) for i in ids]
            flips = sum(x != y for x, y in zip(baseline, patched))
            self.assertEqual(m["heldout_value_patches"][tag],
                             {"flips": flips, "correct": 576 - flips})
            self.assertEqual(flips, 288 if offset == 0 else 24)

    def test_backward(self):
        train, _ = attention.split()
        records, query, labels = attention.inputs(train[::13])
        ws = attention.initialize()
        grads = attention.gradients(ws, records, query, labels)

        def loss():
            score, _ = attention.forward(ws, records, query)
            return np.mean(np.logaddexp(0, score) - labels * score)

        for w, grad in zip(ws, grads):
            # At the largest gradient entry per tensor, check a symmetric difference.
            k = np.argmax(abs(grad))
            saved = w.flat[k]
            w.flat[k] = saved + 1e-6
            hi = loss()
            w.flat[k] = saved - 1e-6
            lo = loss()
            w.flat[k] = saved
            self.assertAlmostEqual((hi - lo) / 2e-6, grad.flat[k], places=7)


if __name__ == "__main__":
    unittest.main()
