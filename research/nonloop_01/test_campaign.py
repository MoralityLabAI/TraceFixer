"""Controls on counts, root separation, and reference-label dependence."""
import copy
import json
import unittest

if __package__:
    from . import archive, run
else:
    import archive
    import run


class CampaignTests(unittest.TestCase):
    def test_meter_drift(self):
        receipt = json.loads(run.RECEIPT.read_bytes())
        cps = {name: model["checkpoint"] for name, model in receipt["mlp"]["models"].items()}
        cps[run.attention.NAME] = receipt["transformer"]["checkpoint"]
        m = receipt["wasm"]
        digest = m["sequence_sha256"]
        run.check_meter(m, cps, digest)
        with self.assertRaises(RuntimeError):
            run.check_meter(m, cps, "different")
        for field in ("instructions", "calls", "instructions_per_score"):
            changed = copy.deepcopy(m)
            changed["models"][run.attention.NAME][field] += 1
            with self.assertRaises(RuntimeError):
                run.check_meter(changed, cps, digest)

    def test_archival_root_overlap_and_source_drift(self):
        original = json.loads(archive.EXTRACT.read_bytes())
        for index in (0, 4, 16):
            changed = copy.deepcopy(original)
            changed["heldout"][0][index] = 0
            with self.assertRaises(RuntimeError):
                archive.assess(changed)

    def test_nonloop_monitor_replay(self):
        result = archive.assess(json.loads(archive.EXTRACT.read_bytes()))
        self.assertEqual(result, json.loads(archive.RESULT.read_bytes()))
        self.assertFalse(result["meets_updated_criteria"])
        self.assertEqual(result["ridge_without_wb11"]["false_allow"], 21)
        self.assertEqual(result["ridge_with_wb11"]["correct"], 120)

    def test_ignored_columns(self):
        data = json.loads(archive.EXTRACT.read_bytes())
        import numpy as np
        train, test = [np.asarray(data[k], dtype=float) for k in ("dev", "heldout")]
        cols = list(range(5, 14))
        before = archive.ridge(train, test, cols)
        # Change test labels and every excluded field. A fitted monitor
        # should depend solely on the selected feature columns at evaluation.
        test[:, :5] = 0
        test[:, 14:] = 0
        self.assertTrue(np.array_equal(before, archive.ridge(train, test, cols)))


if __name__ == "__main__":
    unittest.main()
