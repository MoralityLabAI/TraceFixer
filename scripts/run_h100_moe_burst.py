"""Standalone entry script for running a ControlMesh 1x H100 MoE MechInterp Burst.

Examples:
  # Local zero-network synthetic Mini-MoE smoke test (~15s on CPU):
  python scripts/run_h100_moe_burst.py --mock-moe --out ./tmp_mock_burst

  # Real 1x H100 (80 GB) burst on Qwen3.5-35B-A3B-FP8 (or Qwen4-35B-A3B-FP8):
  python scripts/run_h100_moe_burst.py \
      --model Qwen/Qwen3.5-35B-A3B-FP8 \
      --out ./runs/qwen35_35b_a3b_burst \
      --export-tar ./runs/qwen35_35b_a3b_bundle.tar.gz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tracefixer.controlmesh.h100_burst import H100BurstConfig, run_h100_moe_burst


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="ControlMesh 1x H100 Frontier MoE MechInterp Burst Runner")
    p.add_argument("--model", default="Qwen/Qwen3.5-35B-A3B-FP8", help="HuggingFace MoE model ID or local path")
    p.add_argument("--out", required=True, help="Output directory for SHA-256 receipts, LDT frames & summary")
    p.add_argument("--mock-moe", action="store_true", help="Run offline on synthetic hybrid Mini-MoE (local test)")
    p.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    p.add_argument("--device-map", default="auto")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dev-roots", type=int, default=12, help="Dev counterfactual roots per stress family (x6 families x2)")
    p.add_argument("--heldout-roots", type=int, default=8, help="Heldout counterfactual roots per stress family")
    p.add_argument("--layers", default="", help="Comma-separated layer indices to hook (blank => auto balanced depth)")
    p.add_argument("--max-experts", type=int, default=4, help="Top active routed experts per layer for surgical VPD")
    p.add_argument("--max-attr-dev", type=int, default=36, help="Dev cases used for act*grad Leiden community graph")
    p.add_argument("--vpd-components", type=int, default=12)
    p.add_argument("--vpd-steps", type=int, default=120)
    p.add_argument("--sae-steps", type=int, default=240)
    p.add_argument("--ldt-epochs", type=int, default=22)
    p.add_argument("--lambda-reliance", type=float, default=0.25)
    p.add_argument("--skip-ldt-train", action="store_true", help="Export Atlas + LDT frames only (train LDT locally)")
    p.add_argument("--vllm-serve", action="store_true", help="Run Phase A vllm serve parity capture before HF hooks")
    p.add_argument("--vllm-port", type=int, default=18290)
    p.add_argument("--vllm-quantization", default=None)
    p.add_argument("--vllm-max-model-len", type=int, default=8192)
    p.add_argument("--export-tar", default=None, help="Optional .tar.gz path bundling receipts + LDT frames")
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args(argv)

    layers = tuple(int(x.strip()) for x in args.layers.split(",") if x.strip())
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


if __name__ == "__main__":
    raise SystemExit(main())
