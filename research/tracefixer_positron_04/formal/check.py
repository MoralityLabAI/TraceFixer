#!/usr/bin/env python3
"""Compile TraceFixerCore + PR #25 + PR #26 + PR #27 + MinimalPairNonInterference."""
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
MODULES = [
    (REPO / "research" / "veil_trace_07" / "formal" / "TraceFixerCore.lean", "TraceFixerCore"),
    (REPO / "research" / "tracefixer_positron_01" / "formal" / "AdvisoryObserverInvariant.lean", "AdvisoryObserverInvariant"),
    (REPO / "research" / "tracefixer_positron_02" / "formal" / "TriageNonInterference.lean", "TriageNonInterference"),
    (REPO / "research" / "tracefixer_positron_03" / "formal" / "NoveltySupportSeparation.lean", "NoveltySupportSeparation"),
    (HERE / "MinimalPairNonInterference.lean", "MinimalPairNonInterference"),
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def theorem_names(source: str) -> list[str]:
    ns = re.findall(r"^namespace\s+([A-Za-z0-9_.]+)\s*$", source, re.M)
    if len(ns) != 1:
        raise ValueError("Audited Lean module must declare exactly one namespace")
    return [ns[0] + "." + n for n in re.findall(r"^theorem\s+([A-Za-z0-9_']+)", source, re.M)]


def forbidden_tokens(source: str) -> list[str]:
    body = re.sub(r"/-.*?-/", "", source, flags=re.S)
    body = re.sub(r"--[^\n]*", "", body)
    return re.findall(r"\b(?:sorry|admit)\b|^\s*axiom\s+\w+", body, re.M)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lean", default=shutil.which("lean"))
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--output", type=Path, default=HERE / "qualification.json")
    args = ap.parse_args()
    if not args.lean:
        ap.error("Lean not found; pass --lean")
    lean = Path(args.lean).resolve()
    args.output = args.output.resolve()
    log_dir = args.output.parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    sources = [p for p, _ in MODULES]
    source_hashes = {p.relative_to(REPO).as_posix(): sha256(p) for p in sources}
    forbidden = {p.relative_to(REPO).as_posix(): forbidden_tokens(p.read_text(encoding="utf-8")) for p in sources}
    counts = {mod: len(theorem_names(p.read_text(encoding="utf-8"))) for p, mod in MODULES}
    all_names = [n for p, _ in MODULES for n in theorem_names(p.read_text(encoding="utf-8"))]
    commands = []
    t_all = time.monotonic()

    with tempfile.TemporaryDirectory(prefix="tf-pos04-lean-") as build_path:
        build = Path(build_path)
        env = os.environ.copy()
        env["LEAN_PATH"] = str(build)

        def run(label: str, arguments: list[str], run_cwd: Path = REPO) -> tuple[int, str]:
            t0 = time.monotonic()
            timed_out = False
            try:
                res = subprocess.run(
                    [str(lean), *arguments], cwd=run_cwd, env=env,
                    text=True, encoding="utf-8", errors="replace",
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    timeout=args.timeout, check=False,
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
            lp = log_dir / f"{label}.log"
            lp.write_text(out_clean, encoding="utf-8", newline="\n")
            commands.append({
                "label": label,
                "command": ["lean", *[a.replace(str(build), "<BUILD>") for a in arguments]],
                "exit_code": rc,
                "seconds": round(elapsed, 6),
                "timeout": timed_out,
                "log": lp.relative_to(args.output.parent).as_posix(),
                "log_sha256": sha256(lp),
            })
            return rc, out_clean

        core_lines = MODULES[0][0].read_text(encoding="utf-8").splitlines(keepends=True)
        assert core_lines and core_lines[0].strip() == "import Lean"
        core_mirror = build / "TraceFixerCore.lean"
        core_mirror.write_text("".join(core_lines[1:]), encoding="utf-8", newline="\n")
        mirror_sha = sha256(core_mirror)

        ver_rc, ver_out = run("version", ["--version"])
        mod_fails = []
        if run("TraceFixerCore", ["-o", str(build / "TraceFixerCore.olean"), "TraceFixerCore.lean"], run_cwd=build)[0] != 0:
            mod_fails.append("TraceFixerCore")
        for src, mod in MODULES[1:]:
            if run(mod, ["-o", str(build / f"{mod}.olean"), src.relative_to(REPO).as_posix()])[0] != 0:
                mod_fails.append(mod)

        audit_src = "\n".join(f"import {m}" for _, m in MODULES) + "\n\n" + "\n".join(f"#print axioms {n}" for n in all_names) + "\n"
        (build / "AxiomAudit.lean").write_text(audit_src, encoding="utf-8", newline="\n")
        audit_rc, audit_out = run("all_theorem_axioms", ["AxiomAudit.lean"], run_cwd=build)

        seen: dict[str, list[str]] = {}
        pat = r"'([^']+)' (?:depends on axioms:\s*\[([^\]]*)\]|does not depend on any axioms)"
        for m in re.finditer(pat, audit_out, re.S):
            seen[m.group(1)] = sorted(x.strip() for x in (m.group(2) or "").split(",") if x.strip())
        missing = sorted(set(all_names) - set(seen))
        unexpected = {n: sorted(set(ax) - ALLOWED_AXIOMS) for n, ax in seen.items() if set(ax) - ALLOWED_AXIOMS}
        passed = (
            ver_rc == 0
            and not mod_fails
            and all(c["exit_code"] == 0 for c in commands)
            and audit_rc == 0
            and not missing
            and not unexpected
            and not any(forbidden.values())
        )
        rec = {
            "schema": "tracefixer-positron-04-lean-qualification-v0.1",
            "status": "PASS" if passed else "FAIL",
            "toolchain": {"observed": ver_out.strip(), "lean_binary_sha256": sha256(lean)},
            "source_sha256": source_hashes,
            "core_mirror_init_only": {
                "applied": True,
                "upstream_line_1_omitted": "import Lean",
                "remaining_lines_byte_identical": True,
                "mirror_sha256": mirror_sha,
            },
            "commands": commands,
            "forbidden_source_tokens": forbidden,
            "axiom_audit": {
                "allowed": sorted(ALLOWED_AXIOMS),
                "module_theorem_counts": counts,
                "expected_theorems": len(all_names),
                "audited_theorems": len(seen),
                "missing": missing,
                "unexpected_axioms": unexpected,
                "theorems": dict(sorted(seen.items())),
            },
            "total_seconds": round(time.monotonic() - t_all, 6),
        }
        args.output.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps({"status": rec["status"], "counts": counts, "audited": len(seen), "missing": missing, "unexpected": unexpected, "module_failures": mod_fails}, indent=2))
        return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
