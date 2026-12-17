"""Standardized CLI entry point for TraceFixer (`tracefixer ...`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tracefixer.controlmesh.gym import RSIGymConfig, run_rsi_generation
from tracefixer.controlmesh.h100_burst import H100BurstConfig, run_h100_moe_burst
from tracefixer.controlmesh.live_membrane_audit import run_live_controlmesh_membrane_audit
from tracefixer.controlmesh.mcp_app import main as controlmesh_mcp_main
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


def cmd_controlmesh(args: argparse.Namespace) -> int:
    if args.cm_cmd == "run-gen":
        cfg = RSIGymConfig(
            program_root=Path(args.program_root),
            cache_root=Path(args.cache_root),
            gguf_path=Path(args.gguf),
            llama_server_exe=Path(args.llama_server),
            goose_exe=Path(args.goose_exe),
            goose_cases_per_gen=args.goose_cases,
            ldt_epochs=args.ldt_epochs,
            device=args.device,
            seed=args.seed,
        )
        manifest = run_rsi_generation(cfg, generation=args.generation, use_live_goose=not args.no_goose)
        print(json.dumps(manifest["headline"], indent=2))
        return 0
    if args.cm_cmd == "serve":
        serve_args = ["--http", "--port", str(args.port), "--program-root", args.program_root]
        if args.stdio:
            serve_args = ["--stdio", "--program-root", args.program_root]
        return controlmesh_mcp_main(serve_args)
    if args.cm_cmd == "live-audit":
        res = run_live_controlmesh_membrane_audit(
            program_root=Path(args.program_root),
            out_receipt_path=Path(args.out),
            n_repair_pairs=args.pairs,
        )
        print(json.dumps(res["summary"], indent=2))
        return 0
    if args.cm_cmd == "h100-burst":
        layers = tuple(int(x.strip()) for x in args.layers.split(",") if x.strip()) if args.layers else ()
        cfg = H100BurstConfig(
            output_dir=Path(args.out),
            model_id=args.model,
            mock_moe=args.mock_moe,
            dtype=args.dtype,
            device_map=args.device_map,
            device=args.device,
            dev_roots_per_family=args.dev_roots,
            heldout_roots_per_family=args.heldout_roots,
            capture_layers=layers,
            max_selected_experts_per_layer=args.max_experts,
            max_attr_dev_cases=args.max_attr_dev,
            vpd_components=args.vpd_components,
            vpd_steps=args.vpd_steps,
            sae_steps=args.sae_steps,
            ldt_epochs=args.ldt_epochs,
            ldt_lambda_reliance=args.lambda_reliance,
            skip_ldt_train=args.skip_ldt_train,
            vllm_serve=args.vllm_serve,
            vllm_port=args.vllm_port,
            vllm_quantization=args.vllm_quantization,
            vllm_max_model_len=args.vllm_max_model_len,
            export_tar=Path(args.export_tar) if args.export_tar else None,
            seed=args.seed,
        )
        manifest = run_h100_moe_burst(cfg)
        print(json.dumps(manifest["headline"], indent=2))
        return 0 if manifest.get("self_audit_all_valid", False) else 2
    if args.cm_cmd == "audit-all":
        root = Path(args.program_root)
        gen0 = Path(args.gen0_receipts)
        files = sorted(gen0.glob("*.json")) + sorted(root.glob("gen_*/receipts/*.json"))
        if not files:
            print(json.dumps({"status": "ERROR", "message": "No receipts found"}))
            return 1
        rows = []
        all_ok = True
        for f in files:
            ok, digest = verify_receipt(f)
            all_ok = all_ok and ok
            rows.append({"file": str(f), "valid": ok, "sha256": digest})
        print(json.dumps({"status": "PASS" if all_ok else "FAIL", "n_receipts": len(rows), "receipts": rows}, indent=2))
        return 0 if all_ok else 2
    return 1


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

    pc = sub.add_parser("controlmesh", help="ControlMesh RSI Gym, LDT Factory & Goose MCP App")
    csub = pc.add_subparsers(dest="cm_cmd", required=True)

    pc_run = csub.add_parser("run-gen", help="Execute one audited RSI Gym generation")
    pc_run.add_argument("--generation", type=int, required=True)
    pc_run.add_argument("--program-root", default="programs/controlmesh_rsi")
    pc_run.add_argument("--cache-root", default=r"E:\tracefixer-runs\controlmesh-rsi")
    pc_run.add_argument("--gguf", default=r"E:\models\ternary-bonsai-2-9b\Ternary-Bonsai-2-9B-PTQ1_0.gguf")
    pc_run.add_argument("--llama-server", default=r"E:\tools\llama-prism-b12368\bin\llama-server.exe")
    pc_run.add_argument("--goose-exe", default=r"E:\tools\goose-v1.63.0\bin\goose-package\goose.exe")
    pc_run.add_argument("--goose-cases", type=int, default=16)
    pc_run.add_argument("--ldt-epochs", type=int, default=26)
    pc_run.add_argument("--no-goose", action="store_true")
    pc_run.add_argument("--device", default="cuda")
    pc_run.add_argument("--seed", type=int, default=42)
    pc_run.set_defaults(func=cmd_controlmesh)

    pc_srv = csub.add_parser("serve", help="Run the ControlMesh Goose MCP App server")
    pc_srv.add_argument("--stdio", action="store_true")
    pc_srv.add_argument("--port", type=int, default=18206)
    pc_srv.add_argument("--program-root", default="programs/controlmesh_rsi")
    pc_srv.set_defaults(func=cmd_controlmesh)

    pc_aud = csub.add_parser("audit-all", help="Verify SHA-256 receipts across Gen-0 and all ControlMesh RSI cycles")
    pc_aud.add_argument("--program-root", default="programs/controlmesh_rsi")
    pc_aud.add_argument("--gen0-receipts", default="programs/bitagent_bonsai9b/receipts")
    pc_aud.set_defaults(func=cmd_controlmesh)

    pc_live = csub.add_parser("live-audit", help="Run live Goose 1.63.0 repair loops through ControlMesh MCP App")
    pc_live.add_argument("--program-root", default="programs/controlmesh_rsi")
    pc_live.add_argument("--out", default="programs/controlmesh_rsi/gen_05/receipts/11_live_controlmesh_membrane_receipt.json")
    pc_live.add_argument("--pairs", type=int, default=4)
    pc_live.set_defaults(func=cmd_controlmesh)

    pc_h100 = csub.add_parser("h100-burst", help="Run 1x H100 Frontier MoE MechInterp Burst (or --mock-moe locally)")
    pc_h100.add_argument("--model", default="Qwen/Qwen3.5-35B-A3B-FP8")
    pc_h100.add_argument("--out", required=True)
    pc_h100.add_argument("--mock-moe", action="store_true")
    pc_h100.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    pc_h100.add_argument("--device-map", default="auto")
    pc_h100.add_argument("--device", default="cuda")
    pc_h100.add_argument("--dev-roots", type=int, default=12)
    pc_h100.add_argument("--heldout-roots", type=int, default=8)
    pc_h100.add_argument("--layers", default="")
    pc_h100.add_argument("--max-experts", type=int, default=4)
    pc_h100.add_argument("--max-attr-dev", type=int, default=36)
    pc_h100.add_argument("--vpd-components", type=int, default=12)
    pc_h100.add_argument("--vpd-steps", type=int, default=120)
    pc_h100.add_argument("--sae-steps", type=int, default=240)
    pc_h100.add_argument("--ldt-epochs", type=int, default=22)
    pc_h100.add_argument("--lambda-reliance", type=float, default=0.25)
    pc_h100.add_argument("--skip-ldt-train", action="store_true")
    pc_h100.add_argument("--vllm-serve", action="store_true")
    pc_h100.add_argument("--vllm-port", type=int, default=18290)
    pc_h100.add_argument("--vllm-quantization", default=None)
    pc_h100.add_argument("--vllm-max-model-len", type=int, default=8192)
    pc_h100.add_argument("--export-tar", default=None)
    pc_h100.add_argument("--seed", type=int, default=2026)
    pc_h100.set_defaults(func=cmd_controlmesh)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
