#!/usr/bin/env python3
"""Generate SHA256SUMS.txt and verify TRACEFIXER-POSITRON-04 hygiene invariants."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REQUIRED = [
    ".gitattributes",
    "PREREGISTRATION.json",
    "README.md",
    "TRACEFIXER_POSITRON_04_REPORT.md",
    "minimal_pair_cohort.py",
    "extract_p04_3050.py",
    "analyze_p04.py",
    "test_tracefixer_positron_04.py",
    "generate_manifest.py",
    "formal/MinimalPairNonInterference.lean",
    "formal/check.py",
    "formal/qualification.json",
    "receipts/p04_minimal_pair_cohort_manifest.json",
    "receipts/p04_extraction_summary.json",
    "receipts/p04_analysis_receipt.json",
]
FORBIDDEN = [
    (r"C:\\" + r"Users", "local_windows_user_path"),
    (r"D:\\" + r"[A-Za-z0-9_.\-]", "local_drive_d_path"),
    (r"E:\\" + r"[A-Za-z0-9_.\-]", "local_drive_e_path"),
    (r"/Users/" + r"patri", "local_unix_user_path"),
    (r"hf_" + r"[A-Za-z0-9]{20,}", "hf_token"),
    (r"ghp_" + r"[A-Za-z0-9]{20,}", "gh_token"),
    (r"github_pat_" + r"[A-Za-z0-9]{20,}", "github_pat_token"),
]
EXEMPT = {"generate_manifest.py"}
TEXT_EXT = {".py", ".md", ".json", ".txt", ".lean", ".log", ".gitattributes"}


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    missing = [r for r in REQUIRED if not (HERE / r).is_file()]
    if missing:
        print("MISSING:", missing)
        return 1
    files = sorted(
        p for p in HERE.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.name != "SHA256SUMS.txt" and not p.name.endswith(".pyc")
    )
    total = sum(p.stat().st_size for p in files)
    assert total <= 25 * 1024 * 1024

    violations = []
    for p in files:
        if p.suffix in TEXT_EXT or p.name == ".gitattributes":
            rel = p.relative_to(HERE).as_posix()
            raw = p.read_bytes()
            if b"\r\n" in raw:
                violations.append(f"CRLF: {rel}")
            if p.name not in EXEMPT:
                txt = raw.decode("utf-8", errors="replace")
                for pat, lbl in FORBIDDEN:
                    if re.search(pat, txt):
                        violations.append(f"{lbl}: {rel}")
    if violations:
        print("VIOLATIONS:", violations)
        return 1

    lines = [f"{sha256(p)}  {p.relative_to(HERE).as_posix()}" for p in files]
    (HERE / "SHA256SUMS.txt").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    print(f"[TRACEFIXER-POSITRON-04 Manifest] OK: {len(files)} files, {total:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
