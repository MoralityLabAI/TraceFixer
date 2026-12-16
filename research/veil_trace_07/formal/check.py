#!/usr/bin/env python3
"""Compile VT07 from source and audit every theorem using core Lean only."""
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
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
MODULES = [
    (HERE / "TraceFixerCore.lean", "TraceFixerCore"),
    (HERE.parent / "completeness.lean", "Completeness"),
    (HERE / "Disconnected.lean", "Disconnected"),
    (HERE / "GraphCardinality.lean", "GraphCardinality"),
    (HERE / "Scheduler.lean", "Scheduler"),
]
ORIGINAL = REPO / "research/veil_trace_02/TraceFixerDraft.lean"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def theorem_names(source: str) -> list[str]:
    namespaces = re.findall(r"^namespace\s+([A-Za-z0-9_.]+)\s*$", source, re.M)
    if len(namespaces) != 1:
        raise ValueError("The audited module must use one explicit namespace")
    return [namespaces[0] + "." + name for name in
            re.findall(r"^theorem\s+([A-Za-z0-9_']+)", source, re.M)]


def forbidden_source_tokens(source: str) -> list[str]:
    # The source files use ordinary non-nested module comments. The separate
    # kernel axiom audit catches a proof admission even if text inspection fails.
    body = re.sub(r"/-.*?-/", "", source, flags=re.S)
    body = re.sub(r"--[^\n]*", "", body)
    return re.findall(r"\b(?:sorry|admit)\b|^\s*axiom\s+\w+", body, re.M)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lean", default=shutil.which("lean"))
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--output", type=Path, default=HERE / "qualification.json")
    args = parser.parse_args()
    if not args.lean:
        parser.error("Lean is absent; pass --lean with the Lean 4.35.0 executable")
    lean = Path(args.lean).resolve()
    args.output = args.output.resolve()
    log_dir = args.output.parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    sources = [ORIGINAL] + [path for path, _ in MODULES]
    source_hashes = {str(path.relative_to(REPO)): sha256(path) for path in sources}
    forbidden = {str(path.relative_to(REPO)): forbidden_source_tokens(path.read_text(encoding="utf-8"))
                 for path in sources}
    names = [name for path, _ in MODULES for name in theorem_names(path.read_text(encoding="utf-8"))]
    commands = []
    overall_started = time.monotonic()

    with tempfile.TemporaryDirectory(prefix="veil-trace-07-lean-") as build_path:
        build = Path(build_path)
        env = os.environ.copy()
        env["LEAN_PATH"] = str(build)

        def run(label: str, arguments: list[str]) -> tuple[int, str]:
            started = time.monotonic()
            timed_out = False
            try:
                result = subprocess.run([str(lean), *arguments], cwd=REPO, env=env,
                                        text=True, encoding="utf-8", errors="replace", stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT,
                                        timeout=args.timeout, check=False)
                exit_code, output = result.returncode, result.stdout
            except subprocess.TimeoutExpired as exc:
                timed_out = True
                output = exc.stdout or ""
                if isinstance(output, bytes):
                    output = output.decode("utf-8", errors="replace")
                output += "\nPROCESS TIMEOUT\n"
                exit_code = 124
            elapsed = time.monotonic() - started
            output = output.replace(str(build), "<BUILD>")
            log_path = log_dir / (label + ".log")
            log_path.write_text(output, encoding="utf-8")
            display_args = [part.replace(str(build), "<BUILD>") for part in arguments]
            commands.append({"label": label, "command": ["lean", *display_args],
                             "exit_code": exit_code, "seconds": round(elapsed, 6),
                             "timeout": timed_out,
                             "log": str(log_path.relative_to(args.output.parent)),
                             "log_sha256": sha256(log_path)})
            return exit_code, output

        version_exit, version = run("version", ["--version"])
        exact_version = bool(re.search(r"version 4\.35\.0(?:\s|,)", version))
        run("original_vt02", [str(ORIGINAL.relative_to(REPO))])
        module_failures = []
        for path, module in MODULES:
            exit_code, _ = run(module, ["-o", str(build / (module + ".olean")),
                                        str(path.relative_to(REPO))])
            if exit_code != 0:
                module_failures.append(module)

        audit_source = "\n".join("import " + module for _, module in MODULES)
        audit_source += "\n\n" + "\n".join("#print axioms " + name for name in names) + "\n"
        audit = build / "AxiomAudit.lean"
        audit.write_text(audit_source, encoding="utf-8")
        audit_exit, audit_text = run("all_theorem_axioms", [str(audit)])
        seen = {}
        pattern = r"'([^']+)' (?:depends on axioms:\s*\[([^\]]*)\]|does not depend on any axioms)"
        for match in re.finditer(pattern, audit_text, re.S):
            axioms = sorted(x.strip() for x in (match.group(2) or "").split(",") if x.strip())
            seen[match.group(1)] = axioms
        missing = sorted(set(names) - set(seen))
        unexpected = {name: sorted(set(axioms) - ALLOWED_AXIOMS)
                      for name, axioms in seen.items() if set(axioms) - ALLOWED_AXIOMS}
        passed = (version_exit == 0 and exact_version and not module_failures
                  and all(command["exit_code"] == 0 for command in commands)
                  and audit_exit == 0 and not missing and not unexpected
                  and not any(forbidden.values()))
        receipt = {
            "status": "PASS" if passed else "FAIL",
            "toolchain": {"required": "Lean 4.35.0", "observed": version.strip(),
                          "exact_version": exact_version,
                          "lean_binary_sha256": sha256(lean)},
            "source_sha256": source_hashes,
            "commands": commands,
            "forbidden_source_tokens": forbidden,
            "axiom_audit": {"allowed": sorted(ALLOWED_AXIOMS),
                            "expected_theorems": len(names), "audited_theorems": len(seen),
                            "missing": missing, "unexpected_axioms": unexpected,
                            "theorems": dict(sorted(seen.items()))},
            "total_seconds": round(time.monotonic() - overall_started, 6),
            "scope": "Core Lean definitions and theorem statements; no JS-to-Lean refinement proof",
        }
        args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": receipt["status"], "theorems": len(seen),
                          "missing": missing, "unexpected_axioms": unexpected,
                          "module_failures": module_failures,
                          "output": str(args.output)}))
        return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
