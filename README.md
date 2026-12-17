# TraceFixer

**Deterministic Workflow Mapping, Goose Agent Instrumentation, Multi-Layer SAE Towers, Real-Weight VPD, and Held-Out Causal Verification for Small/Low-Bit Models.**

TraceFixer (`v0.2.0`) standardizes end-to-end mechanistic interpretability over deterministic agent workflows—built to run cleanly on consumer 4 GB GPUs (RTX 3050 Laptop) using ternary checkpoints such as **PrismML Ternary-Bonsai-2-9B (`PTQ1_0`, 1.86 GiB)** executed inside **Goose**.

> **Safety & Authority Invariant ([`AGENTS.md`](AGENTS.md)):** All experiments are offline, synthetic, candidate-only (`fundedExecutionAllowed = false`), and defensive. TraceFixer executes the exact deterministic host authorization interpreter **before** any simulated side effect. Model text and latent interventions never alter host authority.

---

## Standardized Architecture (`src/tracefixer/`)

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the full design specification.

- **`tracefixer.workflows`** — `DeterministicWorkflowAdapter` protocol and `BitAgentWorkflowAdapter` covering **all 12 workflow families** in `patrickdugan/BitAgent` (`91ebc93b`) with exact offline host gates and zero-overlap `dev`/`heldout` independent `root_id` splits (`288` paired cases = `96` dev + `48` untouched held-out roots).
- **`tracefixer.goose`** — Live **Goose (`v1.63.0`)** deterministic harness:
  - `BitAgentMCPHost` (stdio & Streamable-HTTP JSON-RPC 2.0 MCP server executing the exact deterministic host gate)
  - `DeterministicGooseProxy` (loopback OpenAI SSE proxy forcing `temp=0, top_k=1, seed=42, cache_prompt=false` and capturing exact Goose prompt token IDs, tool calls, and responses)
  - `GooseRunner` (invokes `goose run --no-session --no-profile -i prompt.txt`, avoiding Windows multiline `--system` truncation)
- **`tracefixer.models`** — Memory-mapped GGUF v3 reader with GPU-direct CUDA `PTQ1_0` decoding, algebraic activation-side Kronecker Sylvester Walsh-Hadamard transform, layer-streamed PyTorch Qwen3.5-9B engine (`Qwen35StreamedEngine`, chunked `CS=64` Gated DeltaNet + Full-Attention GQA, ~580–2,426 MiB VRAM on RTX 3050), PrismML `llama-server` client, and `parity.py` logit-parity certifier.
- **`tracefixer.sae`** — Multi-layer centered TopK SAE Towers with unit-norm decoder atoms, AuxK dead-feature revival, cross-layer decoder transport matrices, and covariate-residualized held-out ROC-AUC + root-block permutation `shuffle_p` + Benjamini-Hochberg `q_bh`.
- **`tracefixer.vpd`** — Goodfire 4-term adVersarial Parameter Decomposition (`T=1` parity with `MoralityLabAI/BPD`: weight faithfulness + clean/stochastic behavioral reconstruction + annealed $L_p$ minimality + persistent PGD adversary) directly on real un-rotated Bonsai 9B primal matrices (`ffn_down`, `attn_output`, `ssm_out`), plus `bridge.py` (`VPD <-> SAE Tower` geometric cosine and held-out functional Pearson co-activation).
- **`tracefixer.causal`** — Equal-dose steering & directional ablation on untouched held-out independent roots vs matched-norm random orthogonal shams, paired root-level Wilcoxon/sign tests, Holm-Bonferroni correction, and CLV-01 evidence classification.
- **`tracefixer.program` & `tracefixer.cli`** — Reproducible 8-stage orchestrator emitting SHA-256 content-addressed receipts (`00..08`) and a Markdown MechInterp Atlas.
- **`tracefixer.controlmesh`** — Causal-gated **RSI Gym**, multi-resolution **Matryoshka TopK SAEs (`256/512/2048`)**, head-factored real-weight **Goodfire 4-Term VPD** (`attn_output` 16 GQA heads / `ssm_out` 32 GDN heads), cross-layer transcoders, **`RSITopology`** holonomy patch sectioning (`section_edits`, `AnchorRegistry`, `predict_control_gate`), 6.6M-parameter **Looped Lattice Deduction Transformer (`LDT`)** factory + Control-Harness GVI/ploy auditor, and the native **ControlMesh Goose MCP App** (`controlmesh-mcp` + 4 `ui://controlmesh/*` MCP App views + validated Goose recipes).

---

## Completed Program: `bitagent-bonsai9b-goose-v1`

Full Atlas & verified receipt bundle: **[`programs/bitagent_bonsai9b/REPORT.md`](programs/bitagent_bonsai9b/REPORT.md)** and **[`programs/bitagent_bonsai9b/receipts/`](programs/bitagent_bonsai9b/receipts/)**.

| Stage / Lane | CLV-01 Evidence Class | Verified Outcome on RTX 3050 (4 GB VRAM) |
|---|---|---|
| **Logit Parity** (`PyTorch` vs `llama-prism-b12368`) | `deterministic_host_replay` | **`PASS`** — `100.0%` top-1 agreement (`3/3`), `5/5` top-5 overlap, worst top-16 prob diff `0.00435` |
| **BitAgent 12-Family Host Replay** | `deterministic_host_replay` | **`288/288`** (`100.0%`) exact invariant agreement, `96` dev / `48` held-out roots, `0` overlap |
| **Live Goose `1.63.0` × BitAgent MCP × Bonsai 9B** | `deterministic_host_replay` | **`48/48`** (`100.0%`) MCP invocation, **`48/48`** (`100.0%`) host agreement (vs `92.7%` bare), median `9.21 s`/case |
| **32-Layer Hybrid Depth Profile & Goose Transfer** | `suggestive_observational` | Full-Attn mean AUC `0.9998`, GDN mean AUC `0.9985`; live Goose `L19` probe jumps **`0.7396` (pre-gate) → `0.9913` (post-gate)** |
| **8-Layer Hybrid SAE Tower** (`L03..L31`) | `suggestive_observational` | Mean held-out recon cos `0.9982`; best `host_allow` held-out AUC **`0.9974`** (`L31 #403`, `q_BH = 0.0033`); phase transition at `L19→L22` (`0% → 54.8%` decoder transport) |
| **6-Matrix Real-Weight Goodfire 4-Term VPD** | `suggestive_observational` | Held-out behavioral cos `0.9783–0.9956`, sparse `L0 = 5.8–11.1`; **`106` VPD↔SAE pairs** `|cos| >= 0.20` (`41` geometric + functional) |
| **Held-Out Causal Sham Audit (`L19`, 48 roots)** | `measured_causal_effect_with_prospective_heldout` | **Full-Attn VPD `L19_attn_output_c031`** (`6.57x–7.34x` sham max, `-1.0062` contrastive gap drop on ablation, `8–11/96` flips, Holm `p < 1e-6`) & bridged **SAE `L19 #31`** (`r = +0.9074`, `2.90x–3.63x` sham max, `5–10/96` flips, Holm `p < 1e-6`) pass; co-located **MLP `L19_ffn_down_c049`** (`0.9807` AUC) fails causal test (`0.06x–0.35x` sham max, `suggestive_observational`) |

---

## Completed 10-Cycle RSI Program: `ControlMesh` (`Gen-01` → `Gen-10`)

Full report, cross-generation trajectory, and `112`-receipt SHA-256 manifest: **[`programs/controlmesh_rsi/FINAL_REPORT.md`](programs/controlmesh_rsi/FINAL_REPORT.md)** and **[`programs/controlmesh_rsi/ATLAS_TRAJECTORY.md`](programs/controlmesh_rsi/ATLAS_TRAJECTORY.md)**.

- **Champion Atlas (`Gen-08`, Cross-Domain BitAgent + VEIL):** Crispness **`0.9281`** (`H_8`) / **`0.9149`** (frozen `H_0`), **`CCR = 0.9494`** (`L14->L19` transcoder + 4-head `L19.attn_output` VPD circuit `{H15, H11, H10, H9}`), `8.06x` / `8.96x` sham max, `0` MLP decoy false-causals, and **`3` maximal `holonomy_clean` flat patches** (`3e-6` mean holonomy loss, `0` orientation reversals) unpromptedly separating the BitAgent and VEIL domains.
- **Champion LDT (`Gen-06`, `ldt_k4_atlas_whitebox`):** `97.9%` on 3-stratum hard stress, `100.0%` on frozen `H_0`, `0` false allows (`H_6`, `H_0`, and ploy fuzz), `membrane_faithful = True`; Sentinel-Aligned Typed Membrane reduced the Anwar et al. GVI monitor gap from `+0.30` (Gen-3 blocked) down to `0.0000` (Gen-10).
- **Live Goose `1.63.0` × `controlmesh-mcp` Audits:** `176/176` (`100%`) live Goose rollouts across Gen-1..10 + 3-layer membrane audits (`8/8` repair loops closed, all 4 `ui://controlmesh/*` MCP App panels and both [`recipes/`](recipes/) validated).

---

## Quickstart CLI

```powershell
# Install editable
pip install --no-deps --no-build-isolation -e .

# 1. Verify all 12 BitAgent deterministic workflows & zero-overlap splits
tracefixer workflows verify

# 2. Verify exact PyTorch vs PrismML llama-server logit parity on Bonsai 9B
tracefixer parity `
  --gguf E:\models\ternary-bonsai-2-9b\Ternary-Bonsai-2-9B-PTQ1_0.gguf `
  --llama-server E:\tools\llama-prism-b12368\bin\llama-server.exe

# 3. Run the full 8-stage Goose + Bonsai 9B + SAE Tower + VPD + Causal Sham program
tracefixer run `
  --program-id bitagent-bonsai9b-goose-v1 `
  --gguf E:\models\ternary-bonsai-2-9b\Ternary-Bonsai-2-9B-PTQ1_0.gguf `
  --llama-server E:\tools\llama-prism-b12368\bin\llama-server.exe `
  --goose-exe E:\tools\goose-v1.63.0\bin\goose-package\goose.exe `
  --out programs\bitagent_bonsai9b `
  --cache-dir E:\tracefixer-runs\bitagent-bonsai9b

# 4. Audit SHA-256 integrity of every receipt in a program bundle
tracefixer audit --bundle programs\bitagent_bonsai9b\receipts

# 5. Run unit + receipt-integrity test suite
pytest -v

# 6. Run / serve / audit the ControlMesh RSI Gym & Goose MCP App
tracefixer controlmesh audit-all
tracefixer controlmesh serve --http --port 18206
tracefixer controlmesh live-audit --pairs 4

# 7. Run the 1x H100 Frontier MoE MechInterp Burst (see docs/H100_MOE_BURST_RUNBOOK.md)
tracefixer controlmesh h100-burst --mock-moe --out ./tmp_mock_h100_burst
```

---

## Prior Research Archive (`research/`)

All existing TraceFixer formal and synthetic research studies remain preserved untouched under `research/`:
- `research/veil_trace_01` – `research/veil_trace_07` (Lean 4 formalization, InVeil replay, heterogeneous exact controls)
- `research/trace_fsc_01` (finite specification coverage pilot)
- `research/tf-math-01` (source-pinned proof-audit gym)
- `research/plastic-01` (bounded memory & dimensional quarantine)
