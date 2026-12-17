"""Create or verify a deterministic source-and-evidence archive."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MANIFEST = HERE / "BUNDLE_MANIFEST.json"
ARCHIVE = HERE / "trace-fsc-02-evidence.tar.gz"


def assemble():
    paths = [REPO / "AGENTS.md", REPO / "LICENSE"]
    for directory in (REPO / "research/trace_fsc_01", HERE):
        for path in directory.rglob("*"):
            if path.is_symlink():
                raise ValueError("Bundle input cannot be a symlink: " + str(path))
            if path.is_file() and path not in (MANIFEST, ARCHIVE) and "__pycache__" not in path.parts and ".lake" not in path.parts:
                if path.suffix not in (".olean", ".ilean", ".pyc"):
                    paths.append(path)
    payloads = {str(p.relative_to(REPO)): p.read_bytes() for p in sorted(paths)}
    manifest = {
        "schema": "trace-fsc-02/source-bundle-v1",
        "pilot_base_commit": "05152604a1918e70ba07a0259563e655fc6c2968",
        "files": [{"path": name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                  for name, data in sorted(payloads.items())],
        "scope": "Source, original pilot, receipts and continuation; external Lean distribution is pinned separately.",
    }
    encoded = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    payloads[str(MANIFEST.relative_to(REPO))] = encoded
    output = io.BytesIO()
    with gzip.GzipFile(filename="", fileobj=output, mode="wb", mtime=0, compresslevel=9) as compressed:
        with tarfile.open(fileobj=compressed, mode="w", format=tarfile.PAX_FORMAT) as tar:
            for name, data in sorted(payloads.items()):
                info = tarfile.TarInfo("TraceFixer/" + name)
                info.size, info.mode, info.mtime, info.uid, info.gid = len(data), 0o644, 0, 0, 0
                info.uname = info.gname = ""
                tar.addfile(info, io.BytesIO(data))
    return encoded, output.getvalue(), len(payloads)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--verify-source", action="store_true", help="Verify the manifest in an unpacked archive")
    args = parser.parse_args()
    manifest, archive, count = assemble()
    if args.verify_source:
        if MANIFEST.read_bytes() != manifest:
            raise AssertionError("Source differs from its manifest")
    elif args.verify:
        if MANIFEST.read_bytes() != manifest or ARCHIVE.read_bytes() != archive:
            raise AssertionError("Bundle differs from its source or evidence")
    else:
        MANIFEST.write_bytes(manifest)
        ARCHIVE.write_bytes(archive)
    print(json.dumps({"status": "SOURCE_VERIFIED" if args.verify_source else "VERIFIED" if args.verify else "CREATED", "archive": ARCHIVE.name,
                      "members": count, "bytes": len(archive), "sha256": hashlib.sha256(archive).hexdigest()}, sort_keys=True))


if __name__ == "__main__":
    main()
