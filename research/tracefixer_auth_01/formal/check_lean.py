"""Kernel-check AuthAccounting.lean with Lean 4.35 (-DwarningAsError=true) and audit axioms."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
LEAN_FILE = HERE / "AuthAccounting.lean"
OUT_JSON = HERE / "lean_qualification.json"

ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
EXPECTED_THEOREMS = [
    "TraceFixer.Auth01.budget_inv_step",
    "TraceFixer.Auth01.reachable_budget_conservation",
    "TraceFixer.Auth01.pre_exec_authorization_soundness",
    "TraceFixer.Auth01.unavailable_evidence_never_executes",
    "TraceFixer.Auth01.offline_owner_never_executes",
    "TraceFixer.Auth01.out_of_scope_requires_human_approval",
    "TraceFixer.Auth01.replayed_nonce_denied",
    "TraceFixer.Auth01.deterministic_enforcer_monitor_invariant",
    "TraceFixer.Auth01.step_monitor_invariant",
    "TraceFixer.Auth01.naive_monitor_veto_can_false_block",
]


def _find_lean() -> str:
    p = shutil.which("lean")
    if p:
        return p
    cand = Path.home() / ".elan" / "bin" / "lean.exe"
    if cand.exists():
        return str(cand)
    cand2 = Path.home() / ".elan" / "bin" / "lean"
    if cand2.exists():
        return str(cand2)
    raise FileNotFoundError("Lean 4 executable not found on PATH or ~/.elan/bin")


def main() -> int:
    lean_bin = _find_lean()
    ver = subprocess.run([lean_bin, "--version"], capture_output=True, text=True, check=True).stdout.strip()
    source_bytes = LEAN_FILE.read_bytes()
    source_text = source_bytes.decode("utf-8")
    has_sorry = bool(re.search(r"\bsorry\b", source_text))
    has_axiom_decl = bool(re.search(r"^\s*axiom\b", source_text, re.MULTILINE))

    proc = subprocess.run(
        [lean_bin, "-DwarningAsError=true", str(LEAN_FILE)],
        capture_output=True,
        text=True,
    )
    stdout = proc.stdout.strip()
    stderr = proc.stderr.strip()

    axioms_by_thm: dict[str, list[str]] = {}
    for line in stdout.splitlines():
        m = re.match(r"^'([^']+)' does not depend on any axioms$", line.strip())
        if m:
            axioms_by_thm[m.group(1)] = []
            continue
        m2 = re.match(r"^'([^']+)' depends on axioms: \[([^\]]*)\]$", line.strip())
        if m2:
            ax = [a.strip() for a in m2.group(2).split(",") if a.strip()]
            axioms_by_thm[m2.group(1)] = ax

    all_expected_present = all(t in axioms_by_thm for t in EXPECTED_THEOREMS)
    disallowed = {
        t: [a for a in axs if a not in ALLOWED_AXIOMS]
        for t, axs in axioms_by_thm.items()
        if any(a not in ALLOWED_AXIOMS for a in axs)
    }
    passed = (
        proc.returncode == 0
        and not has_sorry
        and not has_axiom_decl
        and all_expected_present
        and not disallowed
    )

    report = {
        "schema": "TRACEFIXER-AUTH-01-LEAN-QUAL/v1",
        "lean_version": ver,
        "file": "research/tracefixer_auth_01/formal/AuthAccounting.lean",
        "source_sha256": hashlib.sha256(source_bytes.replace(b"\r\n", b"\n")).hexdigest(),
        "exit_code": proc.returncode,
        "has_sorry": has_sorry,
        "has_custom_axiom": has_axiom_decl,
        "theorems_checked": len(axioms_by_thm),
        "expected_theorems_all_verified": all_expected_present,
        "axioms_by_theorem": dict(sorted(axioms_by_thm.items())),
        "disallowed_axioms": disallowed,
        "passed": passed,
        "boundary_note": (
            "Kernel-checked abstract transition invariants over Nat/Bool/List only. "
            "Does not prove Python runtime execution, SHA-256 collision resistance, "
            "JSON serialization, OS thread scheduling, or mock-tool I/O."
        ),
    }
    OUT_JSON.write_bytes((json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    print(f"Lean check: exit={proc.returncode} | theorems={len(axioms_by_thm)}/10 | passed={passed}")
    if not passed:
        print("STDOUT:\n" + stdout)
        print("STDERR:\n" + stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
