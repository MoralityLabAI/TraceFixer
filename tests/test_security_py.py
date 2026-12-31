import json
import math
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "research/veil_trace_07/formal"))
sys.path.insert(0, str(REPO / "research/veil_trace_07"))

import check as lean_check
import replay as vt_replay


class LeanFormalAuditSecurityTests(unittest.TestCase):
    def test_line_comment_delimiter_cannot_hide_sorry_or_axiom(self):
        # Previously: re.sub(r"/-.*?-/", ...) ran before -- stripping and erased active code.
        sneaky = (
            "namespace Demo\n"
            "-- /-\n"
            "axiom cheat : False\n"
            "theorem bad : False := sorry\n"
            "-- -/\n"
            "end Demo\n"
        )
        tokens = lean_check.forbidden_source_tokens(sneaky)
        self.assertIn("axiom", tokens)
        self.assertIn("sorry", tokens)

    def test_nested_block_comments_and_unclosed_comments(self):
        safe_nested = (
            "namespace Demo\n"
            "/- outer /- inner -/ sorry axiom admit -/\n"
            "theorem ok : True := trivial\n"
            "end Demo\n"
        )
        self.assertEqual(lean_check.forbidden_source_tokens(safe_nested), [])
        self.assertEqual(lean_check.theorem_names(safe_nested), ["Demo.ok"])

        active_after_nested = (
            "namespace Demo\n"
            "/- outer /- inner -/ -/\n"
            "theorem bad : False := by sorry\n"
            "end Demo\n"
        )
        self.assertIn("sorry", lean_check.forbidden_source_tokens(active_after_nested))

        unclosed = "namespace Demo\n/- unclosed comment\ntheorem ok : True := trivial\n"
        self.assertIn("unclosed_block_comment", lean_check.forbidden_source_tokens(unclosed))
        with self.assertRaises(ValueError):
            lean_check.theorem_names(unclosed)

    def test_string_literal_cannot_smuggle_block_comment_start(self):
        source = (
            'namespace Demo\n'
            'def s := "/-"\n'
            'theorem bad : False := by admit\n'
            'def t := "-/"\n'
            'end Demo\n'
        )
        self.assertIn("admit", lean_check.forbidden_source_tokens(source))

        interpolated = 'namespace Demo\ndef s := s!"{sorry}"\nend Demo\n'
        self.assertIn("sorry", lean_check.forbidden_source_tokens(interpolated))

    def test_modifier_axioms_and_unsafe_primitives_detected(self):
        cases = [
            "private axiom p : False",
            "protected axiom p : False",
            "local axiom p : False",
            "scoped axiom p : False",
            "noncomputable axiom p : False",
            "theorem t : False := sorryAx False",
            "unsafe def u : Nat := 0",
            "theorem t : True := by native_decide",
            "@[implemented_by foo] def bar : Nat := 0",
            '@[extern "c_fn"] opaque bar : Nat',
            "def x := Lean.ofReduceBool",
            "def y := Lean.trustCompiler",
            '#eval IO.println "spoof"',
        ]
        for snippet in cases:
            src = f"namespace Demo\n{snippet}\nend Demo\n"
            found = lean_check.forbidden_source_tokens(src)
            self.assertTrue(found, f"Expected forbidden token in: {snippet}")

    def test_theorem_names_detects_indented_modified_and_lemma_declarations(self):
        src = (
            "namespace Demo\n"
            "  theorem indented_thm : True := trivial\n"
            "private theorem priv_thm : True := trivial\n"
            "protected theorem prot_thm : True := trivial\n"
            "noncomputable theorem nc_thm : True := trivial\n"
            "@[simp] theorem attr_thm : True := trivial\n"
            "lemma helper_lem : True := trivial\n"
            "/- theorem commented_out : True := trivial -/\n"
            "-- theorem line_commented : True := trivial\n"
            "end Demo\n"
        )
        self.assertEqual(
            lean_check.theorem_names(src),
            [
                "Demo.indented_thm",
                "Demo.priv_thm",
                "Demo.prot_thm",
                "Demo.nc_thm",
                "Demo.attr_thm",
                "Demo.helper_lem",
            ],
        )

    def test_parse_axiom_audit_rejects_spoofed_duplicates_extras_and_warnings(self):
        # Spoofed second entry trying to overwrite sorryAx with empty axiom set must FAIL
        spoofed = (
            "'Demo.t1' depends on axioms: [sorryAx]\n"
            "'Demo.t1' does not depend on any axioms\n"
        )
        parsed = lean_check.parse_axiom_audit_output(spoofed, ["Demo.t1"])
        self.assertEqual(parsed["duplicates"], ["Demo.t1"])
        self.assertIn("Demo.t1", parsed["unexpected_axioms"])
        self.assertIn("sorryAx", parsed["unexpected_axioms"]["Demo.t1"])

        # Unexpected warning text in output must be caught
        with_warning = (
            "warning: declaration uses 'sorry'\n"
            "'Demo.t1' does not depend on any axioms\n"
        )
        parsed_w = lean_check.parse_axiom_audit_output(with_warning, ["Demo.t1"])
        self.assertIn("sorry", parsed_w["unexpected_output"])
        self.assertTrue(lean_check.has_sorry_warning(with_warning))

        # Extra unaudited theorem must be reported
        extra = (
            "'Demo.t1' does not depend on any axioms\n"
            "'Demo.t2' does not depend on any axioms\n"
        )
        parsed_e = lean_check.parse_axiom_audit_output(extra, ["Demo.t1"])
        self.assertEqual(parsed_e["unexpected_theorems"], ["Demo.t2"])

    def test_real_repo_lean_sources_and_log_pass_strict_audit(self):
        sources = [lean_check.ORIGINAL] + [p for p, _ in lean_check.MODULES]
        for p in sources:
            self.assertEqual(
                lean_check.forbidden_source_tokens(p.read_text(encoding="utf-8")),
                [],
                f"Unexpected forbidden token in {p}",
            )
        names = [
            n
            for p, _ in lean_check.MODULES
            for n in lean_check.theorem_names(p.read_text(encoding="utf-8"))
        ]
        orig_names = lean_check.theorem_names(lean_check.ORIGINAL.read_text(encoding="utf-8"))
        self.assertEqual(len(names), 68)
        self.assertEqual(len(orig_names), 14)

        log = (REPO / "research/veil_trace_07/formal/logs/all_theorem_axioms.log").read_text(encoding="utf-8")
        parsed = lean_check.parse_axiom_audit_output(log, names)
        self.assertEqual(parsed["missing"], [])
        self.assertEqual(parsed["unexpected_theorems"], [])
        self.assertEqual(parsed["duplicates"], [])
        self.assertEqual(parsed["unexpected_axioms"], {})
        self.assertEqual(parsed["unexpected_output"], "")

    def test_end_to_end_check_py_rejects_original_sorry_and_passes_clean(self):
        def make_mock_lean(tmpdir: Path, mode: str) -> Path:
            script = tmpdir / "mock_lean.py"
            script.write_text(
                "import re, sys\n"
                "from pathlib import Path\n"
                f"MODE = {mode!r}\n"
                "args = sys.argv[1:]\n"
                "if '--version' in args:\n"
                "    print('Lean (version 4.35.0, mock)')\n"
                "    sys.exit(0)\n"
                "target = Path(args[-1])\n"
                "if target.name == 'TraceFixerDraft.lean' and MODE == 'orig_sorry':\n"
                "    print(\"warning: declaration uses 'sorry'\")\n"
                "    sys.exit(0)\n"
                "if target.name in ('AxiomAudit.lean', 'OriginalAxiomAudit.lean'):\n"
                "    for m in re.finditer(r'^#print axioms\\s+(.+)$', target.read_text(encoding='utf-8'), re.M):\n"
                "        name = m.group(1).strip()\n"
                "        if MODE == 'spoof_dup' and target.name == 'AxiomAudit.lean':\n"
                "            print(f\"'{name}' depends on axioms: [sorryAx]\")\n"
                "        print(f\"'{name}' depends on axioms: [propext, Quot.sound]\")\n"
                "    sys.exit(0)\n"
                "sys.exit(0)\n",
                encoding="utf-8",
            )
            if os.name == "nt":
                wrapper = tmpdir / "mock_lean.cmd"
                wrapper.write_text(f'@echo off\r\n"{sys.executable}" "{script}" %*\r\n', encoding="utf-8")
                return wrapper
            wrapper = tmpdir / "mock_lean.sh"
            wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8")
            wrapper.chmod(wrapper.stat().st_mode | stat.S_IEXEC)
            return wrapper

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            for mode, expect_code, expect_status in [
                ("clean", 0, "PASS"),
                ("orig_sorry", 1, "FAIL"),
                ("spoof_dup", 1, "FAIL"),
            ]:
                sub = td_path / mode
                sub.mkdir()
                mock = make_mock_lean(sub, mode)
                out_json = sub / "qualification.json"
                proc = subprocess.run(
                    [sys.executable, str(REPO / "research/veil_trace_07/formal/check.py"),
                     "--lean", str(mock), "--output", str(out_json)],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                )
                self.assertEqual(proc.returncode, expect_code, f"mode={mode} stderr={proc.stderr} stdout={proc.stdout}")
                receipt = json.loads(out_json.read_text(encoding="utf-8"))
                self.assertEqual(receipt["status"], expect_status)


class ReplaySecurityTests(unittest.TestCase):
    def test_strict_json_loads_rejects_nonfinite_constants(self):
        for bad in ["NaN", "Infinity", "-Infinity", '{"x": NaN}']:
            with self.assertRaises(ValueError):
                vt_replay.strict_json_loads(bad)
        self.assertEqual(vt_replay.strict_json_loads('{"x": 1.5}'), {"x": 1.5})

    def test_compare_flags_nan_and_infinity(self):
        diffs = vt_replay.compare({"a": float("nan")}, {"a": float("nan")})
        self.assertEqual(len(diffs), 1)
        self.assertEqual(diffs[0]["kind"], "discrete")
        diffs_inf = vt_replay.compare({"a": float("inf")}, {"a": float("inf")})
        self.assertEqual(len(diffs_inf), 1)

    def test_replay_runs_cleanly_on_current_platform(self):
        with tempfile.TemporaryDirectory() as td:
            proc = subprocess.run(
                [sys.executable, str(REPO / "research/veil_trace_07/replay.py"), "--output", td],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=180,
            )
            self.assertEqual(proc.returncode, 0, f"replay.py failed:\n{proc.stdout}\n{proc.stderr}")
            report = json.loads((Path(td) / "replay_receipt.json").read_text(encoding="utf-8"))
            self.assertTrue(report["all_exact"])
            self.assertEqual(len(report["receipts"]), 4)


if __name__ == "__main__":
    unittest.main()
