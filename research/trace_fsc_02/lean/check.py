#!/usr/bin/env python3
"""Compile the FSC Lean declarations and audit every exported theorem dependency."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "Coverage.lean"
DEFAULT_RECEIPT = HERE.parent / "receipts" / "lean_build.json"
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean", default=shutil.which("lean"))
    parser.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT)
    args = parser.parse_args()
    source_text = SOURCE.read_text()
    audits = re.findall(r"^#print axioms (\S+)$", source_text, re.MULTILINE)
    declarations = re.findall(r"^theorem (\S+)", source_text, re.MULTILINE)
    prohibited = re.findall(
        r"\b(?:sorry|admit|axiom|native_decide|unsafe|implemented_by|extern)\b",
        source_text,
    )
    if prohibited:
        raise RuntimeError(f"prohibited source tokens: {sorted(set(prohibited))}")
    if sorted(x.rsplit(".", 1)[-1] for x in audits) != sorted(declarations):
        raise RuntimeError("Every declared theorem must have one explicit axiom audit")
    if len(audits) != len(set(audits)):
        raise RuntimeError("Duplicate theorem audit")
    base = {
        "schema": "trace-fsc-02-lean-build-v1",
        "source": "research/trace_fsc_02/lean/Coverage.lean",
        "source_sha256": digest(SOURCE),
        "checker_sha256": digest(Path(__file__)),
        "allowed_axioms": sorted(ALLOWED_AXIOMS),
        "expected_theorem_count": len(audits),
        "proof_method": "Lean elaboration followed by kernel checking and dependency inspection",
        "scope": "The declarations in Coverage.lean; executable Python and JavaScript semantics require a separate refinement proof",
    }
    statements = []
    for name in audits:
        short = name.rsplit(".", 1)[-1]
        signature = re.search(
            rf"^theorem {re.escape(short)}\b([\s\S]*?):=", source_text, re.MULTILINE
        )
        if signature is None:
            raise RuntimeError(f"Missing declaration signature: {name}")
        statements.append({"name": name, "declaration": f"theorem {short}{signature.group(1)}".rstrip()})
    save_json(
        HERE / "statements.json",
        {"source_sha256": base["source_sha256"], "statement_count": len(statements), "statements": statements},
    )
    save_json(args.receipt, {**base, "status": "BUILD_PENDING"})
    if not args.lean:
        save_json(args.receipt, {**base, "status": "UNCOMPILED", "blocker": "Lean executable unavailable"})
        print("Lean executable unavailable; pass --lean with a Lean 4.19.0 binary")
        return 2
    binary = Path(args.lean).resolve()
    version_proc = subprocess.run([str(binary), "--version"], capture_output=True, text=True, check=True)
    version = version_proc.stdout.strip()
    if not version.startswith("Lean (version 4.19.0,"):
        raise RuntimeError(f"Pinned compiler version mismatch: {version}")
    with tempfile.TemporaryDirectory(prefix="trace-fsc-lean-") as work:
        proc = subprocess.run(
            [str(binary), "-o", str(Path(work) / "Coverage.olean"), "Coverage.lean"],
            cwd=HERE,
            capture_output=True,
            text=True,
            timeout=60,
            env={key: value for key, value in os.environ.items() if key not in {"LEAN_PATH", "LEAN_SRC_PATH"}},
        )
        object_exists = (Path(work) / "Coverage.olean").is_file()
    log = proc.stdout + proc.stderr
    (HERE / "axioms.txt").write_text(log)
    matches = re.findall(
        r"'([^']+)' (?:depends on axioms: \[([\s\S]*?)\]|does not depend on any axioms)",
        log,
    )
    by_theorem = {
        name: sorted(item.strip() for item in dependencies.split(",") if item.strip())
        for name, dependencies in matches
    }
    unexpected = {
        name: sorted(set(dependencies) - ALLOWED_AXIOMS)
        for name, dependencies in by_theorem.items()
        if set(dependencies) - ALLOWED_AXIOMS
    }
    complete = set(by_theorem) == set(audits) and len(matches) == len(audits)
    warning = "warning:" in log
    passed = proc.returncode == 0 and object_exists and complete and not unexpected and not warning
    receipt = {
        **base,
        "status": "KERNEL_CHECKED" if passed else "BUILD_OR_AUDIT_FAILED",
        "compiler_version": version,
        "compiler_binary_sha256": digest(binary),
        "exit_code": proc.returncode,
        "compiled_object_produced": object_exists,
        "axiom_audit_complete": complete,
        "theorem_count": len(by_theorem),
        "theorems": by_theorem,
        "unexpected_axioms": unexpected,
        "warnings_present": warning,
        "build_log_sha256": digest(HERE / "axioms.txt"),
        "command_template": "lean -o TEMP_DIR/Coverage.olean Coverage.lean",
    }
    save_json(args.receipt, receipt)
    print(json.dumps({key: receipt[key] for key in ["status", "theorem_count", "axiom_audit_complete", "exit_code"]}, sort_keys=True))
    if not passed:
        print(log)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
