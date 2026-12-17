# ControlMesh 1× H100 (80 GB) Frontier MoE MechInterp Burst Runbook

This runbook turns a rented **1× H100 80 GB** (~20–45 minutes of compute) into a complete, SHA-256 verified **Frontier MoE Mechanistic Interpretability Atlas + Compiled LDT Dataset + Post-Shaping Monitorability Audit**, with zero silent drift and zero wasted VRAM.

## 1. Recommended Target Models on 1× H100 80 GB

| Model ID | Active / Total | Precision on 1× H100 80 GB | Weight VRAM | Hook / VPD / SAE Headroom |
| --- | --- | --- | --- | --- |
| `Qwen/Qwen3.5-35B-A3B-FP8` *(or `Qwen4-35B-A3B-FP8`)* | 3B / 35B | FP8 (`weight_scale_inv` auto-dequantized for VPD) | ~38 GB | **~42 GB** (ideal for full hooks + act×grad + LDT) |
| `Qwen/Qwen3-30B-A3B` | 3B / 30B | Full BF16 | ~60 GB | ~20 GB (ideal for pure un-quantized BF16 VPD) |
| `Qwen/Qwen3.5-35B-A3B` | 3B / 35B | BF16 | ~70 GB | ~10 GB (use `--skip-ldt-train` & offload LDT locally) |

> **Why we never overlap `vllm serve` and `HFMoEHookEngine`:** Both need 38–70 GB of H100 VRAM. When `--vllm-serve` is passed, `run_h100_moe_burst` runs **Phase A** (`vllm serve` parity reference capture at `temperature=0`), terminates `vllm serve` cleanly, empties CUDA cache, and then enters **Phase B** (`HFMoEHookEngine` full hook extraction + parity verification).

## 2. One-Shot H100 Environment Setup (~3 minutes)

```bash
# On the rented H100 Linux host:
git clone <your-tracefixer-remote-or-rsync-dir> TraceFixer
cd TraceFixer
python3 -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install -U torch "transformers>=4.52" accelerate safetensors scikit-learn scipy pytest
# Optional (only if passing --vllm-serve for Phase A vLLM parity capture):
pip install -U vllm
pip install -e .
```

## 3. Execute the Burst (~15–30 minutes total on 1× H100)

### Option A — Full Burst (Atlas + Surgical MoE VPD + Leiden Communities + LDT + Refit Audit)
```bash
tracefixer controlmesh h100-burst \
  --model Qwen/Qwen3.5-35B-A3B-FP8 \
  --out ./runs/qwen35_35b_a3b_h100 \
  --dev-roots 16 \
  --heldout-roots 10 \
  --max-experts 6 \
  --max-attr-dev 48 \
  --vpd-components 16 \
  --sae-steps 360 \
  --ldt-epochs 28 \
  --lambda-reliance 0.25 \
  --export-tar ./runs/qwen35_35b_a3b_h100_bundle.tar.gz
```

### Option B — With Phase A `vllm serve` Logit Parity Gate
```bash
tracefixer controlmesh h100-burst \
  --model Qwen/Qwen3.5-35B-A3B-FP8 \
  --vllm-serve \
  --vllm-max-model-len 8192 \
  --out ./runs/qwen35_35b_a3b_h100_vllm_parity \
  --export-tar ./runs/qwen35_35b_a3b_h100_bundle.tar.gz
```

### Option C — Max-Speed Extraction Only (Train LDTs Back Home on RTX 3050)
```bash
tracefixer controlmesh h100-burst \
  --model Qwen/Qwen3-30B-A3B \
  --dtype bfloat16 \
  --skip-ldt-train \
  --out ./runs/qwen3_30b_a3b_h100 \
  --export-tar ./runs/qwen3_30b_a3b_h100_bundle.tar.gz
```

## 4. What the Burst Produces (7 SHA-256 Signed Receipts)

1. `receipts/01_multi_repo_corpus_receipt.json` — 3-repo hard stress suite (`BitAgent` multi-invariant off-by-one/clock traps + `VEIL-TRACE` concrete finite clause-graph BFS & 2-coloring SAT + `LoopedTransformers/TheySing` exact Dijkstra reachability & graduated enforcement membrane), zero root overlap, 100% exact host authority agreement.
2. `receipts/02_moe_arch_parity_receipt.json` — Auto-discovered hybrid GDN/Full layer spec, routed/shared expert layout, and HF-vs-vLLM logit parity status.
3. `receipts/03_moe_router_topology_receipt.json` — Bare MoE held-out accuracy/AUC by stress family, router sparsity & top-K active expert selection, Router ↔ Workflow Family NMI, and `RSITopology` 2D grid holonomy (`family × {constraint_pos, last_pos}`).
4. `receipts/04_moe_surgical_vpd_sae_receipt.json` — 3-way surgical real-weight VPD (**Attention/GDN Heads** vs **Shared Expert** vs **Top-K Active Routed Experts**) + nested `MatryoshkaTopKSAE` (`256 / 512 / 2048`) on the primary hub layer.
5. `receipts/05_moe_communities_causal_receipt.json` — Goodfire Nov–Dec 2026 upgrades:
   - Heterogeneous Leiden community discovery (`arXiv:2611.23112`) over `(heads + shared + routed experts)`,
   - Community **Necessity AND Sufficiency** (`keep_only_heads`) verification vs matched-cardinality shams,
   - **Proactive (`[CONSTRAINTS_END]`) vs Retroactive (verdict token)** two-position causal patching (`arXiv:2612.21907`),
   - **CORE Alignment** mechanistic insight filter (`Dec 13, 2026`) gating candidate rules by circuit alignment minus decoy leakage & holonomy curvature.
6. `receipts/06_moe_ldt_frames_and_audit_receipt.json` — Compiled Atlas-to-LDT frame manifest + Reliance-Shaped LDT benchmark + Goodfire **Post-Shaping Monitorability Refit Audit** (`arXiv:2611.07071`: fresh linear vs 2-layer MLP probes on $h_K$ distinguishing *erasure* vs *linear drift* vs *nonlinear product-code obfuscation*).
7. `receipts/07_h100_burst_manifest.json` + `BURST_SUMMARY.md` + `ldt_frames_bundle.json`.

## 5. Pull Back to Local Windows Workstation & Verify

```powershell
# Copy the single compact bundle (<20 MB) back from the H100:
scp user@h100-host:~/TraceFixer/runs/qwen35_35b_a3b_h100_bundle.tar.gz E:\tracefixer-runs\h100-bursts\

# Extract & cryptographically audit all 7 receipts locally:
tar -xzf E:\tracefixer-runs\h100-bursts\qwen35_35b_a3b_h100_bundle.tar.gz -C E:\tracefixer-runs\h100-bursts\qwen35\
D:\venvs\jrpg-voice\Scripts\python.exe -m tracefixer.cli audit --bundle E:\tracefixer-runs\h100-bursts\qwen35\receipts
```
