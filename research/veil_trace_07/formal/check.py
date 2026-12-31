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


_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.']*$")
_NAMESPACE_RE = re.compile(r"^[ \t]*namespace\s+([A-Za-z_][A-Za-z0-9_.']*)[ \t]*$", re.M)
_DECL_RE = re.compile(
    r"^[ \t]*(?:@\[[^\]]*\]\s*)*"
    r"(?:(?:private|protected|noncomputable|local|scoped|partial|unsafe|nonrec)\s+)*"
    r"(?:theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_']*)\b",
    re.M,
)
_FORBIDDEN_RE = re.compile(
    r"\b(?:sorry|admit|sorryAx|native_decide|unsafe)\b"
    r"|(?:^|[\s;])axiom\b"
    r"|@\[[^\]]*\b(?:implemented_by|extern)\b[^\]]*\]"
    r"|\bLean\.(?:ofReduceBool|trustCompiler)\b"
    r"|(?:^|[\s;])#(?:eval|reduce)\b",
    re.M,
)
_AXIOM_ENTRY_RE = re.compile(
    r"^'([A-Za-z_][A-Za-z0-9_.']*)' (?:depends on axioms:\s*\[([^\]]*)\]|does not depend on any axioms)[ \t]*$",
    re.M,
)
_SORRY_WARNING_RE = re.compile(r"declaration uses 'sorry'|\bsorryAx\b")


def strip_lean_comments(source: str) -> tuple[str, bool]:
    """Strip Lean 4 line comments and arbitrarily nested block comments.

    Returns ``(stripped_source, had_unclosed_block_comment)``.
    String literals are scanned so comment tokens inside strings cannot hide
    subsequent active code; interpolated strings (``s!"..."``) keep their body
    so embedded expressions remain subject to inspection.
    """
    out: list[str] = []
    i = 0
    n = len(source)
    block_depth = 0
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                out.append("  ")
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                out.append("  ")
                i += 2
            else:
                out.append("\n" if ch == "\n" else " ")
                i += 1
            continue
        if ch == "-" and nxt == "-":
            while i < n and source[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "-":
            block_depth = 1
            out.append("  ")
            i += 2
            continue
        if ch == '"':
            interpolated = i > 0 and source[i - 1] == "!"
            out.append(ch)
            i += 1
            while i < n:
                sc = source[i]
                if sc == "\\" and i + 1 < n:
                    if interpolated:
                        out.append(source[i : i + 2])
                    else:
                        out.append("  ")
                    i += 2
                    continue
                if sc == '"':
                    out.append('"')
                    i += 1
                    break
                if interpolated:
                    out.append(sc)
                else:
                    out.append("\n" if sc == "\n" else " ")
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out), block_depth != 0


def theorem_names(source: str) -> list[str]:
    body, unclosed = strip_lean_comments(source)
    if unclosed:
        raise ValueError("Unclosed Lean block comment in audited module")
    namespaces = _NAMESPACE_RE.findall(body)
    if len(namespaces) != 1:
        raise ValueError("The audited module must use one explicit namespace")
    ns = namespaces[0]
    if not _IDENT_RE.match(ns):
        raise ValueError(f"Invalid Lean namespace identifier: {ns!r}")
    found: list[str] = []
    seen_names: set[str] = set()
    for name in _DECL_RE.findall(body):
        full = f"{ns}.{name}"
        if not _IDENT_RE.match(full):
            raise ValueError(f"Invalid Lean theorem identifier: {full!r}")
        if full in seen_names:
            raise ValueError(f"Duplicate theorem declaration in module: {full}")
        seen_names.add(full)
        found.append(full)
    return found


def forbidden_source_tokens(source: str) -> list[str]:
    body, unclosed = strip_lean_comments(source)
    tokens = [m.group(0).strip() for m in _FORBIDDEN_RE.finditer(body)]
    if unclosed:
        tokens.append("unclosed_block_comment")
    return tokens


def parse_axiom_audit_output(audit_text: str, expected_names: list[str]) -> dict:
    """Strictly parse Lean `#print axioms` output without silent overwrites."""
    seen: dict[str, list[str]] = {}
    duplicates: list[str] = []
    matched_spans: list[tuple[int, int]] = []
    for match in _AXIOM_ENTRY_RE.finditer(audit_text):
        matched_spans.append(match.span())
        name = match.group(1)
        axioms = sorted(x.strip() for x in (match.group(2) or "").split(",") if x.strip())
        if name in seen:
            duplicates.append(name)
            # Never silently discard previously reported axioms on duplicate entries.
            seen[name] = sorted(set(seen[name]) | set(axioms))
        else:
            seen[name] = axioms
    # Reject any unparsed lines (e.g. warnings, `declaration uses 'sorry'`, or spoofed output).
    chunks: list[str] = []
    cursor = 0
    for start, end in matched_spans:
        chunks.append(audit_text[cursor:start])
        cursor = end
    chunks.append(audit_text[cursor:])
    leftover = "".join(chunks).strip()
    expected_set = set(expected_names)
    seen_set = set(seen)
    missing = sorted(expected_set - seen_set)
    unexpected_theorems = sorted(seen_set - expected_set)
    unexpected_axioms = {
        name: sorted(set(axioms) - ALLOWED_AXIOMS)
        for name, axioms in seen.items()
        if set(axioms) - ALLOWED_AXIOMS
    }
    return {
        "seen": seen,
        "missing": missing,
        "unexpected_theorems": unexpected_theorems,
        "duplicates": sorted(set(duplicates)),
        "unexpected_axioms": unexpected_axioms,
        "unexpected_output": leftover,
    }


def has_sorry_warning(output: str) -> bool:
    return bool(_SORRY_WARNING_RE.search(output))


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
    if len(names) != len(set(names)):
        raise ValueError("Duplicate theorem names across audited modules")
    orig_names = theorem_names(ORIGINAL.read_text(encoding="utf-8"))
    commands = []
    sorry_warnings: list[str] = []
    overall_started = time.monotonic()

    with tempfile.TemporaryDirectory(prefix="veil-trace-07-lean-") as build_path:
        build = Path(build_path)
        orig_build = build / "_original"
        orig_build.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["LEAN_PATH"] = str(build)
        orig_env = os.environ.copy()
        orig_env["LEAN_PATH"] = str(orig_build)

        def run(label: str, arguments: list[str], run_env: dict[str, str] | None = None) -> tuple[int, str]:
            started = time.monotonic()
            timed_out = False
            try:
                result = subprocess.run([str(lean), *arguments], cwd=REPO, env=run_env or env,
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
        orig_exit, orig_output = run(
            "original_vt02",
            ["-o", str(orig_build / "TraceFixerDraft.olean"), str(ORIGINAL.relative_to(REPO))],
            run_env=orig_env,
        )
        if has_sorry_warning(orig_output):
            sorry_warnings.append("original_vt02")

        orig_audit_source = "import TraceFixerDraft\n\n" + "\n".join(
            "#print axioms " + name for name in orig_names
        ) + "\n"
        orig_audit = orig_build / "OriginalAxiomAudit.lean"
        orig_audit.write_text(orig_audit_source, encoding="utf-8")
        orig_audit_exit, orig_audit_text = run(
            "original_vt02_axioms", [str(orig_audit)], run_env=orig_env
        )
        orig_parsed = parse_axiom_audit_output(orig_audit_text, orig_names)

        module_failures = []
        for path, module in MODULES:
            exit_code, mod_output = run(module, ["-o", str(build / (module + ".olean")),
                                                 str(path.relative_to(REPO))])
            if has_sorry_warning(mod_output):
                sorry_warnings.append(module)
            if exit_code != 0:
                module_failures.append(module)

        audit_source = "\n".join("import " + module for _, module in MODULES)
        audit_source += "\n\n" + "\n".join("#print axioms " + name for name in names) + "\n"
        audit = build / "AxiomAudit.lean"
        audit.write_text(audit_source, encoding="utf-8")
        audit_exit, audit_text = run("all_theorem_axioms", [str(audit)])
        parsed = parse_axiom_audit_output(audit_text, names)
        seen = parsed["seen"]
        missing = parsed["missing"]
        unexpected = parsed["unexpected_axioms"]
        orig_passed = (
            orig_exit == 0
            and orig_audit_exit == 0
            and len(orig_names) > 0
            and not orig_parsed["missing"]
            and not orig_parsed["unexpected_theorems"]
            and not orig_parsed["duplicates"]
            and not orig_parsed["unexpected_axioms"]
            and not orig_parsed["unexpected_output"]
        )
        passed = (
            version_exit == 0
            and exact_version
            and not module_failures
            and all(command["exit_code"] == 0 for command in commands)
            and not sorry_warnings
            and audit_exit == 0
            and len(names) > 0
            and not missing
            and not parsed["unexpected_theorems"]
            and not parsed["duplicates"]
            and not unexpected
            and not parsed["unexpected_output"]
            and orig_passed
            and not any(forbidden.values())
        )
        receipt = {
            "status": "PASS" if passed else "FAIL",
            "toolchain": {"required": "Lean 4.35.0", "observed": version.strip(),
                          "exact_version": exact_version,
                          "lean_binary_sha256": sha256(lean)},
            "source_sha256": source_hashes,
            "commands": commands,
            "forbidden_source_tokens": forbidden,
            "sorry_warnings": sorry_warnings,
            "axiom_audit": {"allowed": sorted(ALLOWED_AXIOMS),
                            "expected_theorems": len(names), "audited_theorems": len(seen),
                            "missing": missing,
                            "unexpected_theorems": parsed["unexpected_theorems"],
                            "duplicate_theorems": parsed["duplicates"],
                            "unexpected_axioms": unexpected,
                            "unexpected_output": parsed["unexpected_output"],
                            "theorems": dict(sorted(seen.items()))},
            "original_axiom_audit": {"allowed": sorted(ALLOWED_AXIOMS),
                                     "expected_theorems": len(orig_names),
                                     "audited_theorems": len(orig_parsed["seen"]),
                                     "missing": orig_parsed["missing"],
                                     "unexpected_theorems": orig_parsed["unexpected_theorems"],
                                     "duplicate_theorems": orig_parsed["duplicates"],
                                     "unexpected_axioms": orig_parsed["unexpected_axioms"],
                                     "unexpected_output": orig_parsed["unexpected_output"],
                                     "theorems": dict(sorted(orig_parsed["seen"].items()))},
            "total_seconds": round(time.monotonic() - overall_started, 6),
            "scope": "Core Lean definitions and theorem statements; no JS-to-Lean refinement proof",
        }
        args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": receipt["status"], "theorems": len(seen),
                          "missing": missing, "unexpected_axioms": unexpected,
                          "module_failures": module_failures,
                          "sorry_warnings": sorry_warnings,
                          "output": str(args.output)}))
        return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
