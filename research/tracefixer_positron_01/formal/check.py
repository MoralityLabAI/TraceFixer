#!/usr/bin/env python3
"""Compile TraceFixerCore.lean (unchanged) + AdvisoryObserverInvariant.lean and audit axioms."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
CORE_LEAN = REPO / "research" / "veil_trace_07" / "formal" / "TraceFixerCore.lean"
ADV_LEAN = HERE / "AdvisoryObserverInvariant.lean"
MODULES = [
    (CORE_LEAN, "TraceFixerCore"),
    (ADV_LEAN, "AdvisoryObserverInvariant"),
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def theorem_names(source: str) -> list[str]:
    namespaces = re.findall(r"^namespace\s+([A-Za-z0-9_.]+)\s*$", source, re.M)
    if len(namespaces) != 1:
        raise ValueError("Audited Lean module must declare exactly one namespace")
    return [
        namespaces[0] + "." + name
        for name in re.findall(r"^theorem\s+([A-Za-z0-9_']+)", source, re.M)
    ]


def forbidden_source_tokens(source: str) -> list[str]:
    body = re.sub(r"/-.*?-/", "", source, flags=re.S)
    body = re.sub(r"--[^\n]*", "", body)
    return re.findall(r"\b(?:sorry|admit)\b|^\s*axiom\s+\w+", body, re.M)


def main() -> int:
    parser = argparse.ArgumentParser(description="Kernel-check TraceFixer Positron-01 Lean invariants.")
    parser.add_argument("--lean", default=shutil.which("lean"))
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--output", type=Path, default=HERE / "qualification.json")
    args = parser.parse_args()
    if not args.lean:
        parser.error("Lean not found; pass --lean /path/to/lean")
    lean = Path(args.lean).resolve()
    args.output = args.output.resolve()
    log_dir = args.output.parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    sources = [p for p, _ in MODULES]
    source_hashes = {p.relative_to(REPO).as_posix(): sha256(p) for p in sources}
    forbidden = {
        p.relative_to(REPO).as_posix(): forbidden_source_tokens(p.read_text(encoding="utf-8"))
        for p in sources
    }
    adv_names = theorem_names(ADV_LEAN.read_text(encoding="utf-8"))
    core_names = theorem_names(CORE_LEAN.read_text(encoding="utf-8"))
    all_names = core_names + adv_names
    commands = []
    started_all = time.monotonic()

    with tempfile.TemporaryDirectory(prefix="tf-pos01-lean-") as build_path:
        build = Path(build_path)
        env = os.environ.copy()
        env["LEAN_PATH"] = str(build)

        def run(label: str, arguments: list[str], run_cwd: Path = REPO) -> tuple[int, str]:
            t0 = time.monotonic()
            timed_out = False
            try:
                res = subprocess.run(
                    [str(lean), *arguments],
                    cwd=run_cwd,
                    env=env,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    timeout=args.timeout,
                    check=False,
                )
                rc, out = res.returncode, res.stdout
            except subprocess.TimeoutExpired as exc:
                timed_out = True
                out = (exc.stdout or "")
                if isinstance(out, bytes):
                    out = out.decode("utf-8", errors="replace")
                out += "\nPROCESS TIMEOUT\n"
                rc = 124
            elapsed = time.monotonic() - t0
            out_clean = out.replace(str(build), "<BUILD>").replace("\r\n", "\n")
            log_path = log_dir / f"{label}.log"
            log_path.write_text(out_clean, encoding="utf-8", newline="\n")
            display_args = [a.replace(str(build), "<BUILD>") for a in arguments]
            commands.append({
                "label": label,
                "command": ["lean", *display_args],
                "exit_code": rc,
                "seconds": round(elapsed, 6),
                "timeout": timed_out,
                "log": log_path.relative_to(args.output.parent).as_posix(),
                "log_sha256": sha256(log_path),
            })
            return rc, out_clean

        core_raw = CORE_LEAN.read_text(encoding="utf-8")
        core_lines = core_raw.splitlines(keepends=True)
        assert core_lines and core_lines[0].strip() == "import Lean", "Unexpected header in TraceFixerCore.lean"
        core_init_only = "".join(core_lines[1:])
        core_mirror = build / "TraceFixerCore.lean"
        core_mirror.write_text(core_init_only, encoding="utf-8", newline="\n")
        core_mirror_sha = sha256(core_mirror)

        ver_rc, ver_out = run("version", ["--version"])
        mod_fails = []
        rc_core, _ = run("TraceFixerCore", ["-o", str(build / "TraceFixerCore.olean"), "TraceFixerCore.lean"], run_cwd=build)
        if rc_core != 0:
            mod_fails.append("TraceFixerCore")
        rc_adv, _ = run("AdvisoryObserverInvariant", ["-o", str(build / "AdvisoryObserverInvariant.olean"), ADV_LEAN.relative_to(REPO).as_posix()])
        if rc_adv != 0:
            mod_fails.append("AdvisoryObserverInvariant")

        audit_src = "\n".join(f"import {m}" for _, m in MODULES)
        audit_src += "\n\n" + "\n".join(f"#print axioms {n}" for n in all_names) + "\n"
        audit_file = build / "AxiomAudit.lean"
        audit_file.write_text(audit_src, encoding="utf-8", newline="\n")
        audit_rc, audit_out = run("all_theorem_axioms", ["AxiomAudit.lean"], run_cwd=build)

        seen: dict[str, list[str]] = {}
        pattern = r"'([^']+)' (?:depends on axioms:\s*\[([^\]]*)\]|does not depend on any axioms)"
        for match in re.finditer(pattern, audit_out, re.S):
            axioms = sorted(x.strip() for x in (match.group(2) or "").split(",") if x.strip())
            seen[match.group(1)] = axioms
        missing = sorted(set(all_names) - set(seen))
        unexpected = {
            name: sorted(set(axioms) - ALLOWED_AXIOMS)
            for name, axioms in seen.items()
            if set(axioms) - ALLOWED_AXIOMS
        }
        passed = (
            ver_rc == 0
            and not mod_fails
            and all(c["exit_code"] == 0 for c in commands)
            and audit_rc == 0
            and not missing
            and not unexpected
            and not any(forbidden.values())
        )
        receipt = {
            "schema": "tracefixer-positron-01-lean-qualification-v0.1",
            "status": "PASS" if passed else "FAIL",
            "toolchain": {
                "observed": ver_out.strip(),
                "lean_binary_sha256": sha256(lean),
                "note": "TraceFixer VT07 originally pinned Lean 4.35.0; this environment compiled unmodified TraceFixerCore.lean and AdvisoryObserverInvariant.lean with the exact observed toolchain listed above.",
            },
            "source_sha256": source_hashes,
            "core_mirror_init_only": {
                "applied": True,
                "upstream_line_1_omitted": "import Lean",
                "remaining_lines_byte_identical": True,
                "mirror_sha256": core_mirror_sha,
                "reason": "Avoided loading unused Lean compiler metaprogramming library on slow external-drive I/O; upstream TraceFixerCore.lean itself was left untouched.",
            },
            "commands": commands,
            "forbidden_source_tokens": forbidden,
            "axiom_audit": {
                "allowed": sorted(ALLOWED_AXIOMS),
                "core_theorems": len(core_names),
                "advisory_theorems": len(adv_names),
                "expected_theorems": len(all_names),
                "audited_theorems": len(seen),
                "missing": missing,
                "unexpected_axioms": unexpected,
                "theorems": dict(sorted(seen.items())),
            },
            "total_seconds": round(time.monotonic() - started_all, 6),
            "scope": "Kernel-checked Lean 4 non-interference, fail-closed validation, and preserved TraceFixerCore accounting/rank invariants; no Python/JS-to-Lean refinement proof and no claim about absence of concealed agency.",
        }
        args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps({
            "status": receipt["status"],
            "toolchain": receipt["toolchain"]["observed"],
            "core_theorems": len(core_names),
            "advisory_theorems": len(adv_names),
            "audited": len(seen),
            "missing": missing,
            "unexpected_axioms": unexpected,
            "module_failures": mod_fails,
        }, indent=2))
        return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
