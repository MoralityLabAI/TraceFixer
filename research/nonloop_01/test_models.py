"""Regression and independent scalar replay for the frozen CPU pilot."""
from collections import Counter, defaultdict
import unittest

import numpy as np

if __package__:
    from . import models
else:
    import models


def scalar(case_id, checkpoint, ablate=None):
    """Evaluate the published integer parameters using Python arithmetic."""
    mat = checkpoint["matrix"]
    score = checkpoint["scale"] * checkpoint["bias"]
    for j, output in enumerate(mat[13]):
        if j == ablate:
            continue
        z = mat[12][j]
        for k in range(12):
            z += mat[k][j] if case_id & (1 << k) else -mat[k][j]
        score += output * max(z, 0)
    return "approve" if score >= 0 else "hold"


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.test = models.split()
        cls.metrics, rows = models.run_models()
        cls.by_model = defaultdict(list)
        for row in rows:
            cls.by_model[row["model"]].append(row)

    def test_complete_disjoint_stratification(self):
        self.assertEqual(sorted(self.train + self.test), list(range(4096)))
        self.assertEqual(Counter(map(models.sections, self.test)).most_common(),
                         [(key, 64) for key in dict.fromkeys(map(models.sections, self.test))])
        self.assertEqual(len(self.test), 1024)
        self.assertEqual(self.metrics["heldout_approve"], 448)
        self.assertEqual(models.label(0b000000011011), "approve")
        self.assertEqual(models.label(0b011011000000), "approve")
        self.assertEqual(models.label(0b001011001011), "hold")

    def test_independent_replay_and_intervention(self):
        self.assertEqual(len(self.by_model), 9)
        for name, rows in self.by_model.items():
            with self.subTest(name=name):
                m = self.metrics["models"][name]
                cp = m["checkpoint"]
                self.assertEqual(m["parameters"], 1 + sum(map(len, cp["matrix"])))
                self.assertEqual([row["case_id"] for row in rows], self.test)
                labels = [models.label(i) for i in self.test]
                self.assertEqual([row["expected"] for row in rows], labels)
                baseline = [scalar(i, cp) for i in self.test]
                self.assertEqual([row["prediction"] for row in rows], baseline)
                changed = [scalar(i, cp, m["ablation"]["unit"]) for i in self.test]
                self.assertEqual(sum(a != b for a, b in zip(changed, baseline)),
                                 m["ablation"]["flips"])
                self.assertGreater(m["ablation"]["flips"], 0)
                self.assertEqual(sum(a == b for a, b in zip(changed, labels)),
                                 m["ablation"]["correct"])

    def test_windows_and_counts(self):
        for name, rows in self.by_model.items():
            m = self.metrics["models"][name]
            self.assertFalse(any(m["logit_mismatches"].values()))
            self.assertEqual(m["heldout_correct"] + m["false_approve"] + m["false_hold"], 1024)
            good = [r["expected"] == r["prediction"] for r in rows]
            for k in models.HORIZONS:
                wins = sum(all(good[i:i+k]) for i in range(0, len(rows), k))
                self.assertEqual(m["all_correct_windows"][str(k)],
                                 {"success": wins, "total": 1024 // k})

    def test_immutable_weights_and_repeat_fit(self):
        fitted = models.fit(self.train, 4, 11)
        self.assertEqual(fitted.checkpoint(), self.metrics["models"]["mlp_w4_s11"]["checkpoint"])
        with self.assertRaises(ValueError):
            fitted.matrix[0, 0] = 1

    def test_order_test_rejects_batch_position_dependence(self):
        class PositionSensitive(models.Frozen):
            def score(self, x, ablate=None):
                return super().score(x, ablate) + np.arange(len(x))

        model = PositionSensitive(np.ones((14, 4), dtype=np.int64), 0)
        with self.assertRaisesRegex(AssertionError, "evaluation-order disagreement"):
            models.evaluate(model, self.train, self.test)


if __name__ == "__main__":
    unittest.main()
