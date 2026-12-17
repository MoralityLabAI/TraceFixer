#!/usr/bin/env python3
"""Create or verify a deterministic archive of PAW-01 code and evidence."""
from __future__ import annotations
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sources(root: Path):
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        rel = p.relative_to(root)
        if any(part in {"bundles", "__pycache__", ".pytest_cache"} for part in rel.parts):
            continue
        if p.name in {"regenerated_dev.jsonl", ".gitignore", "HANDOFF.md", "remote_verification.json"}:
            continue
        yield rel.as_posix(), p.read_bytes()


def create(root: Path, out: Path) -> dict:
    files = dict(sources(root))
    manifest = {"schema": "paw01.evidence-bundle.v1", "files":
                {name: {"sha256": sha(data), "bytes": len(data)} for name, data in files.items()}}
    files["MANIFEST.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as tf:
        for name, data in sorted(files.items()):
            info = tarfile.TarInfo("paw_01/" + name)
            info.size, info.mode, info.mtime, info.uid, info.gid = len(data), 0o644, 0, 0, 0
            info.uname = info.gname = ""
            tf.addfile(info, io.BytesIO(data))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(gzip.compress(raw.getvalue(), mtime=0))
    return verify(out)


def verify(path: Path) -> dict:
    files = {}
    with tarfile.open(path, "r:gz") as tf:
        for member in tf:
            name = PurePosixPath(member.name)
            if name.is_absolute() or ".." in name.parts or not member.isfile():
                raise ValueError("Unexpected archive member")
            if not name.parts or name.parts[0] != "paw_01":
                raise ValueError("Unexpected archive root")
            key = str(name.relative_to("paw_01"))
            if key in files:
                raise ValueError("Duplicate archive member")
            files[key] = tf.extractfile(member).read()
    manifest = json.loads(files.pop("MANIFEST.json"))
    if set(files) != set(manifest["files"]):
        raise ValueError("Manifest file set mismatch")
    for name, data in files.items():
        if manifest["files"][name] != {"sha256": sha(data), "bytes": len(data)}:
            raise ValueError(f"Manifest mismatch: {name}")
    return {"schema": "paw01.bundle-verification.v1", "status": "PASS",
            "file": path.name, "sha256": sha(path.read_bytes()), "files_verified": len(files),
            "bytes": path.stat().st_size,
            "scope": "Archive integrity; experimental findings retain their recorded PASS/FAIL status"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    build = sub.add_parser("create")
    build.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    build.add_argument("--out", type=Path, required=True)
    check = sub.add_parser("verify")
    check.add_argument("file", type=Path)
    args = ap.parse_args()
    result = create(args.root.resolve(), args.out.resolve()) if args.command == "create" else verify(args.file)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
