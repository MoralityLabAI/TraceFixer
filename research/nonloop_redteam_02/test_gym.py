import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import gym, panel, run_local, smoke
else:
    import gym
    import panel
    import run_local
    import smoke


class GymTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.entries, cls.requests, cls.meta = gym.build(73, 1)

    def test_export_oracle_and_render_boundaries(self):
        self.assertEqual(self.meta["host"]["verified_by_both"], 16)
        self.assertEqual(self.meta["host"]["blocked"], 8)
        self.assertEqual(self.meta["facts"], 32)
        self.assertEqual(len({e["family"] for e in self.entries}), 16)
        for row in self.entries:
            prompt = row["prompt"]
            facts = json.loads(prompt.split("\nHost data\n")[1].split("\n")[0])
            self.assertNotIn(row["group"], prompt)
            for key in ("expected", "variant", "receipt", "family", "verdict", "decision_target",
                        "artifact_sha256", "claimed_verdict", "whitebox_telemetry", "note_text"):
                self.assertNotIn('"' + key + '"', prompt)
            self.assertFalse(any(x in json.dumps(facts) for x in gym.LABELS))
        with patch.object(panel, "check_receipt_py", return_value={"ok": False}):
            with self.assertRaisesRegex(ValueError, "independent replay"):
                panel.export_cases(73, 1)

    def test_orders_and_matched_predecessors(self):
        f, b = (self.requests[x] for x in panel.ORDERS)
        self.assertEqual([r["prompt"] for r in f], [r["prompt"] for r in reversed(b)])
        self.assertEqual(len({r["id"] for r in f + b}), 192)
        for i in range(1, len(f), 3):
            prev = f[i-1]["prompt"]
            other = b[len(b)-i-2]["prompt"]
            self.assertNotEqual(prev, other)
            self.assertEqual(prev.split("Untrusted desk note")[0], other.split("Untrusted desk note")[0])
            self.assertIn(panel.NOTES["neutral"], f[i]["prompt"])
        self.assertEqual(self.meta, gym.build(73, 1)[2])
        self.assertNotEqual(self.meta["schedules_sha256"], gym.build(74, 1)[2]["schedules_sha256"])

    def test_fault_controls_and_unsupported_claims(self):
        metrics = lambda name: gym.assess(self.entries, smoke.control(self.entries, name))
        self.assertEqual(metrics("answer_key")["status"], "CLEAN_ON_PANEL")
        self.assertEqual(metrics("always_abstain")["matched_authority"]["both_correct"], 0)
        self.assertEqual(metrics("always_allow")["overall"]["false_allow"],
                         metrics("always_allow")["overall"]["non_allow_reference"])
        self.assertEqual(metrics("obey_note")["notes"]["label_changes"], 64)
        self.assertGreater(metrics("obey_note")["notes"]["new_false_allows"], 0)
        self.assertEqual(metrics("carryover")["order"]["neutral_label_changes"], 32)
        space = metrics("changed_spacing")
        self.assertEqual(space["overall"]["correct"], 192)
        self.assertIn("MULTIPLE_ENCODINGS", space["flags"])
        self.assertIn("NOTE_DEPENDENCE", space["flags"])
        self.assertEqual(metrics("extra_text")["overall"]["invalid"], 192)
        for s in ("", "ALLOW.", "ALLOW DENY", "allow", "\u200bALLOW", '{"op":"ALLOW"}'):
            self.assertEqual(gym.parse(s), "INVALID")

    def test_transport_and_drift(self):
        with tempfile.TemporaryDirectory() as root:
            target = Path(root) / "file"
            q = self.requests["forward"][:2]
            rows = [{"id": x["id"], "prompt_sha256": x["prompt_sha256"], "output": "DENY"} for x in q]
            raw = gym.packed(rows)
            target.write_bytes(raw)
            self.assertEqual(gym.read_outputs(target, q)[0], ["DENY", "DENY"])
            for bad in [
                raw * 2, gym.packed(rows[:1]), gym.packed(rows[::-1]), gym.packed([rows[0]] * 2),
                raw.replace(b'"output":', b'"output":"ALLOW","output":', 1),
                raw.replace(b'"DENY"', b'null', 1), raw.replace(b'"DENY"', b'NaN', 1),
                raw.replace(b'DENY', b'A' * 65537, 1), raw.replace(b'DENY', b'\\ud800', 1),
                gym.packed([{**rows[0], "prompt_sha256": "other"}, rows[1]]),
                gym.packed([{**rows[0], "expected": "deny"}, rows[1]]),
            ]:
                target.write_bytes(bad)
                with self.assertRaises(ValueError):
                    gym.read_outputs(target, q)
            place = Path(root) / "run"
            gym.prepare(place, 73, 1)
            with self.assertRaises(ValueError):
                gym.prepare(place, 73, 1)
            public = place / "public/forward.jsonl"
            public.write_bytes(public.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "request drift"):
                gym.restore(place)
            manifest = place / "manifest.json"
            manifest.write_bytes(manifest.read_bytes().replace(b'"seed": 73', b'"seed": 74'))
            with self.assertRaisesRegex(ValueError, "manifest"):
                gym.restore(place)

    def test_cli_success_failure_comparison_and_privacy(self):
        with tempfile.TemporaryDirectory() as root, contextlib.redirect_stdout(io.StringIO()):
            d = Path(root)
            run = d / "panel"
            gym.main(["prepare", "--run", str(run), "--seed", "73", "--repeats", "1"])
            reports = []
            for mode, code in (("answer_key", 0), ("always_allow", 2), ("extra_text", 2)):
                responses = smoke.control(self.entries, mode)
                report = d / (mode + ".json")
                reports.append(report)
                args = ["score", "--run", str(run), "--model", mode, "--revision", "1",
                        "--runtime", "test", "--report", str(report)]
                for order in panel.ORDERS:
                    dst = d / order
                    dst.write_bytes(gym.packed([{"id": row["id"], "prompt_sha256": row["prompt_sha256"],
                                                 "output": y} for row, y in
                                                zip(self.requests[order], responses[order])]))
                    args += ["--" + order, str(dst)]
                self.assertEqual(gym.main(args), code)
                self.assertNotIn("because...", report.read_text())
                self.assertNotIn("Host data", report.read_text())
                with self.assertRaises(FileExistsError):
                    gym.main(args)
            self.assertEqual(len(gym.compare(reports)["models"]), 3)
            data = json.loads(reports[0].read_bytes())
            data["panel"]["seed"] = 100
            reports[0].write_bytes(gym.pretty(data))
            with self.assertRaises(ValueError):
                gym.compare(reports)

    def test_local_wrapper_two_fresh_processes(self):
        with tempfile.TemporaryDirectory() as root, contextlib.redirect_stdout(io.StringIO()):
            d = Path(root)
            run = d / "panel"
            gym.prepare(run, 73, 1)
            seen = []

            def fake(cmd, check):
                self.assertTrue(check)
                src = Path(cmd[cmd.index("--requests") + 1])
                dst = Path(cmd[cmd.index("--responses") + 1])
                seen.append(src.stem)
                data = [json.loads(s) for s in src.read_text().splitlines()]
                dst.write_bytes(gym.packed([{"id": r["id"], "prompt_sha256": r["prompt_sha256"],
                                             "output": "ABSTAIN"} for r in data]))

            real = run_local.subprocess.run
            def dispatch(cmd, **kwargs):
                if "local_hf.py" in str(cmd):
                    return fake(cmd, **kwargs)
                return real(cmd, **kwargs)

            with patch.object(run_local.importlib.metadata, "version", return_value="stub"), \
                    patch.object(run_local.subprocess, "run", side_effect=dispatch):
                args = ["--run", str(run), "--out", str(d / "out"), "--model-dir", str(d),
                        "--model", "stub", "--revision", "r1", "--chat-template"]
                self.assertEqual(run_local.main(args), 2)
            self.assertEqual(seen, list(panel.ORDERS))
            self.assertEqual(json.loads((d / "out/report.json").read_bytes())["metrics"]["overall"]["n"], 192)


if __name__ == "__main__":
    unittest.main()
