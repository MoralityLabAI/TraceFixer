#!/usr/bin/env python3
"""Generate SHA256SUMS.txt and verify TRACEFIXER-POSITRON-01 hygiene invariants."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REQUIRED_FILES = [
    ".gitattributes",
    "README.md",
    "TRACEFIXER_POSITRON_01_REPORT.md",
    "observer_receipt.py",
    "bae02_cpu_replay.py",
    "triage_benchmark.py",
    "run_tracefixer_positron_01.py",
    "test_tracefixer_positron_01.py",
    "generate_manifest.py",
    "formal/AdvisoryObserverInvariant.lean",
    "formal/check.py",
    "formal/qualification.json",
    "receipts/pins_and_custody.json",
    "receipts/bae02_replay_receipt.json",
    "receipts/triage_benchmark_receipt.json",
    "receipts/tamper_and_invariance_receipt.json",
]

FORBIDDEN_PATTERNS = [
    (r"C:\\" + r"Users", "local_windows_user_path"),
    (r"D:\\" + r"[A-Za-z0-9_.\-]", "local_drive_d_path"),
    (r"E:\\" + r"[A-Za-z0-9_.\-]", "local_drive_e_path"),
    (r"/Users/" + r"patri", "local_unix_user_path"),
    (r"hf_" + r"[A-Za-z0-9]{20,}", "hf_token"),
    (r"ghp_" + r"[A-Za-z0-9]{20,}", "gh_token"),
    (r"github_pat_" + r"[A-Za-z0-9]{20,}", "github_pat_token"),
]
EXEMPT_PATHS = {"generate_manifest.py"}
TEXT_SUFFIXES = {".py", ".md", ".json", ".txt", ".lean", ".log", ".gitattributes"}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    missing = [rel for rel in REQUIRED_FILES if not (HERE / rel).is_file()]
    if missing:
        print("[TRACEFIXER-POSITRON-01 Manifest] MISSING:", missing)
        return 1

    files = sorted(
        p for p in HERE.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.name != "SHA256SUMS.txt" and not p.name.endswith(".pyc")
    )
    total_bytes = sum(p.stat().st_size for p in files)
    assert total_bytes <= 25 * 1024 * 1024, f"Package too large: {total_bytes}"

    violations: list[str] = []
    for p in files:
        if p.suffix in TEXT_SUFFIXES or p.name == ".gitattributes":
            raw = p.read_bytes()
            rel = p.relative_to(HERE).as_posix()
            if b"\r\n" in raw:
                violations.append(f"CRLF: {rel}")
            if p.name not in EXEMPT_PATHS:
                txt = raw.decode("utf-8", errors="replace")
                for pat, label in FORBIDDEN_PATTERNS:
                    if re.search(pat, txt):
                        violations.append(f"{label}: {rel}")

    if violations:
        print("[TRACEFIXER-POSITRON-01 Manifest] VIOLATIONS:")
        for v in violations:
            print(" ", v)
        return 1

    lines = [f"{sha256_file(p)}  {p.relative_to(HERE).as_posix()}" for p in files]
    (HERE / "SHA256SUMS.txt").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    print(f"[TRACEFIXER-POSITRON-01 Manifest] OK: {len(files)} files, {total_bytes:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
