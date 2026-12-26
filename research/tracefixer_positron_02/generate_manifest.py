#!/usr/bin/env python3
"""Generate SHA256SUMS.txt and verify TRACEFIXER-POSITRON-02 hygiene invariants."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPECTED_PREFLIGHT_BLOB = "bc45006d675378ab963aae42dd3270939e25e150"
REQUIRED = [
    ".gitattributes",
    "PREREGISTRATION.json",
    "README.md",
    "TRACEFIXER_POSITRON_02_REPORT.md",
    "observer_receipt_v2.py",
    "triage_v2_engine.py",
    "evalmath_preflight.py",
    "mam02_frontier.py",
    "eval_stats.py",
    "test_tracefixer_positron_02.py",
    "generate_manifest.py",
    "formal/TriageNonInterference.lean",
    "formal/check.py",
    "formal/qualification.json",
    "receipts/tracefixer_positron_02_receipt.json",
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
    raw_pf = (HERE / "evalmath_preflight.py").read_bytes()
    blob = hashlib.sha1(f"blob {len(raw_pf)}\0".encode("ascii") + raw_pf).hexdigest()
    assert blob == EXPECTED_PREFLIGHT_BLOB, f"preflight blob mismatch: {blob}"

    files = sorted(p for p in HERE.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.name != "SHA256SUMS.txt" and not p.name.endswith(".pyc"))
    total = sum(p.stat().st_size for p in files)
    assert total <= 25 * 1024 * 1024

    violations = []
    for p in files:
        if p.suffix in TEXT_EXT or p.name == ".gitattributes":
            rel = p.relative_to(HERE).as_posix()
            raw = p.read_bytes()
            if p.name != "evalmath_preflight.py" and b"\r\n" in raw:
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
    print(f"[TRACEFIXER-POSITRON-02 Manifest] OK: {len(files)} files, {total:,} bytes, preflight={blob[:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
