"""Standardized CLI entry point for TraceFixer (`tracefixer ...`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tracefixer.models.parity import run_logit_parity_check
from tracefixer.program.pipeline import ProgramConfig, run_mechinterp_program
from tracefixer.schema import verify_receipt, write_receipt
from tracefixer.workflows import BitAgentWorkflowAdapter


def cmd_workflows(args: argparse.Namespace) -> int:
    adapter = BitAgentWorkflowAdapter()
    cases = adapter.build_cases(
        dev_roots_per_family=args.dev_roots,
        heldout_roots_per_family=args.heldout_roots,
    )
    if args.subcmd == "list":
        print(json.dumps({"adapter": adapter.name, "families": list(adapter.workflow_families())}, indent=2))
        return 0
    if args.subcmd == "verify":
        report = adapter.verify_corpus_integrity(cases)
        print(json.dumps(report, indent=2))
        return 0
    return 1


def cmd_parity(args: argparse.Namespace) -> int:
    receipt = run_logit_parity_check(
        gguf_path=Path(args.gguf),
        llama_server_exe=Path(args.llama_server),
        port=args.port,
        device=args.device,
        compute_gguf_sha256=args.hash_gguf,
    )
    if args.out:
        write_receipt(Path(args.out), receipt)
    print(json.dumps({"status": receipt["status"], "summary": receipt["summary"], "prompts": receipt["prompts"]}, indent=2))
    return 0 if receipt["status"] == "PASS" else 2


def cmd_run(args: argparse.Namespace) -> int:
    cfg = ProgramConfig(
        program_id=args.program_id,
        gguf_path=Path(args.gguf),
        llama_server_exe=Path(args.llama_server),
        goose_exe=Path(args.goose_exe) if args.goose_exe else None,
        output_dir=Path(args.out),
        artifact_cache_dir=Path(args.cache_dir),
        dev_roots_per_family=args.dev_roots,
        heldout_roots_per_family=args.heldout_roots,
        goose_cases_per_family=args.goose_cases_per_family,
        seed=args.seed,
        device=args.device,
    )
    manifest = run_mechinterp_program(cfg)
    print(json.dumps(manifest["headline"], indent=2))
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    bundle_dir = Path(args.bundle)
    receipts = sorted(bundle_dir.glob("*.json"))
    if not receipts:
        print(json.dumps({"status": "ERROR", "message": f"No JSON receipts found in {bundle_dir}"}))
        return 1
    results = []
    all_ok = True
    for rpath in receipts:
        ok, digest = verify_receipt(rpath)
        all_ok = all_ok and ok
        results.append({"file": rpath.name, "valid": ok, "sha256": digest})
    print(json.dumps({"status": "PASS" if all_ok else "FAIL", "n_receipts": len(results), "receipts": results}, indent=2))
    return 0 if all_ok else 2


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tracefixer", description="TraceFixer Deterministic MechInterp CLI")
    sub = p.add_subparsers(dest="command", required=True)

    pw = sub.add_parser("workflows", help="Inspect or verify registered workflow corpora")
    pw.add_argument("subcmd", choices=["list", "verify"])
    pw.add_argument("--dev-roots", type=int, default=8)
    pw.add_argument("--heldout-roots", type=int, default=4)
    pw.set_defaults(func=cmd_workflows)

    pp = sub.add_parser("parity", help="Verify exact logit parity between PyTorch engine and llama-server")
    pp.add_argument("--gguf", required=True)
    pp.add_argument("--llama-server", required=True)
    pp.add_argument("--port", type=int, default=18193)
    pp.add_argument("--device", default="cuda")
    pp.add_argument("--hash-gguf", action="store_true")
    pp.add_argument("--out", default=None)
    pp.set_defaults(func=cmd_parity)

    pr = sub.add_parser("run", help="Run the full standardized TraceFixer Goose + Bonsai 9B mechinterp program")
    pr.add_argument("--program-id", default="bitagent-bonsai9b-goose-v1")
    pr.add_argument("--gguf", required=True)
    pr.add_argument("--llama-server", required=True)
    pr.add_argument("--goose-exe", default=None)
    pr.add_argument("--out", required=True)
    pr.add_argument("--cache-dir", default=r"E:\tracefixer-runs\bitagent-bonsai9b")
    pr.add_argument("--dev-roots", type=int, default=8)
    pr.add_argument("--heldout-roots", type=int, default=4)
    pr.add_argument("--goose-cases-per-family", type=int, default=4)
    pr.add_argument("--seed", type=int, default=42)
    pr.add_argument("--device", default="cuda")
    pr.set_defaults(func=cmd_run)

    pa = sub.add_parser("audit", help="Verify SHA-256 integrity of a TraceFixer receipt bundle")
    pa.add_argument("--bundle", required=True)
    pa.set_defaults(func=cmd_audit)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
