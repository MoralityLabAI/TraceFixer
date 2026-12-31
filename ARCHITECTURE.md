# TraceFixer Standardized Architecture (`v0.2.0`)

TraceFixer standardizes deterministic workflow mapping, mechanistic interpretability (multi-layer SAE towers + real-weight Goodfire 4-term VPD), and held-out causal sham verification for small/low-bit local models operating under agent harnesses such as **Goose**.

## 1. Core Design Principle: Separation of Authority and Interpretation

Per [`AGENTS.md`](AGENTS.md) and MoralityLabAI's control boundary:

```text
User / Workflow Context
   │
   ▼
[Goose Agent Runtime]  ◄──(OpenAI SSE)──► [TraceFixer Deterministic Recording Proxy] ◄──► [PrismML llama-server (Bonsai 9B CUDA)]
   │                                                      │
   │ (MCP JSON-RPC 2.0)                                   │ Records exact messages, tools,
   ▼                                                      │ rendered prompt, token IDs & responses
[TraceFixer Deterministic Host MCP]                       ▼
   │ Runs exact offline authorization             [Layer-Streamed PyTorch Bonsai 9B Engine]
   │ interpreter BEFORE any simulated               ├── Exact logit-parity verified vs llama-server
   │ side effect (fundedExecutionAllowed=false)     ├── 32-layer residual depth profile (24 GDN + 8 Full-Attn)
   ▼                                                ├── Multi-layer Hybrid TopK SAE Tower
[Canonical SHA-256 HostVerdict]                     ├── Real-weight Goodfire 4-term VPD (ffn_down, attn_output, ssm_out)
                                                    ├── VPD <-> SAE Tower Cosine & Functional Bridge
                                                    └── Held-out Causal Interventions vs Matched-Norm Random Shams
```

- **Model text and latent states NEVER alter host authority.** Every candidate action is gated by the deterministic authorization host before any simulated side effect.
- **No live signing, private keys, seed phrases, WIFs, or funded execution.** All workflows are offline, synthetic, and defensive.

## 2. Standardized Package Modules (`src/tracefixer/`)

| Module | Responsibility |
|---|---|
| `tracefixer.schema` | Canonical JSON serialization, SHA-256 content addressing, `WorkflowCase`, `HostVerdict`, `DeterministicTrace`, and CLV-01 `EvidenceClass` enum. |
| `tracefixer.thermal` | RTX 3050 VRAM/temperature telemetry via `nvidia-smi`, configurable thermal cooldown guard, deterministic RNG lock, hardware fingerprint. |
| `tracefixer.workflows` | `DeterministicWorkflowAdapter` protocol and `BitAgentWorkflowAdapter` covering all 12 BitAgent repository workflow families with strict `dev`/`heldout` independent `root_id` separation. |
| `tracefixer.goose` | `BitAgentMCPHost` (stdio + Streamable-HTTP JSON-RPC 2.0 MCP server), `DeterministicGooseProxy` (forces `temp=0, top_k=1, seed=42`, records exact Goose prompt token IDs & SSE responses), and `GooseRunner` (drives `goose.exe --no-session --no-profile -i prompt.txt`). |
| `tracefixer.models` | Bit-exact mmap GGUF v3 reader (`PTQ1_0`/`PQ2_0`/`Q1_0`/`Q2_0`/`Q4_0`/`Q8_0`) with GPU-direct CUDA LUT decoding, activation-side Kronecker Sylvester Walsh-Hadamard transform, `Qwen35StreamedEngine` (~580 MiB peak VRAM on RTX 3050), `LlamaServerClient`, and `parity.py` logit-parity certifier. |
| `tracefixer.sae` | Multi-layer centered `TopKSAE` tower with unit-norm decoder atoms, AuxK dead-feature revival, cross-layer decoder transport matrices, and covariate-residualized held-out ROC-AUC + root-block permutation `shuffle_p` + Benjamini-Hochberg `q_bh`. |
| `tracefixer.vpd` | Real-weight Goodfire 4-term VPD (`T=1` parity with `MoralityLabAI/BPD`: weight faithfulness + clean/stochastic behavioral reconstruction + annealed $L_p$ minimality + persistent PGD adversary) and `bridge.py` (`VPD <-> SAE Tower` geometric cosine + held-out functional Pearson co-activation). |
| `tracefixer.causal` | Equal-dose steering & directional ablation on untouched held-out independent roots vs matched-norm random orthogonal sham controls, paired root-level Wilcoxon/sign tests, Holm-Bonferroni correction, and CLV-01 evidence grading. |
| `tracefixer.program` | 8-stage end-to-end orchestrator (`pipeline.py`) emitting hash-chained receipts (`00..08`) and a standardized Markdown Atlas (`report.py`). |
| `tracefixer.cli` | Standardized CLI (`tracefixer workflows`, `tracefixer parity`, `tracefixer run`, `tracefixer audit`). |

## 3. Memory & Compute Engineering for 4 GB RTX 3050 GPUs

1. **Inference via PrismML `llama-server`:** `Ternary-Bonsai-2-9B-PTQ1_0.gguf` (1.86 GiB) with `-ngl 99 -ctk q8_0 -ctv q8_0 -fa on` fits completely in VRAM (~2.62 GiB used / 1.34 GiB free) at ~60 tok/s decode.
2. **Activation-Side Walsh-Hadamard Identity:** Because $H_B^\top = H_B$ and $D^\top = D$, for folded weights $W_{\text{primal}} = (W_{\text{folded}} H_B) D$,
   $$x W_{\text{primal}}^\top = \text{FWHT}_B(x \odot d) W_{\text{folded}}^\top.$$
   This avoids un-rotating multi-million-element weight matrices during forward sweeps.
3. **GPU-Direct `PTQ1_0` Streaming:** Each layer's compact ~50 MB raw `PTQ1_0` payload transfers to CUDA and decodes directly on GDDR6 into `float16`, streaming 1 decoder block at a time (~580 MiB peak VRAM) across the entire workflow corpus and chunking the 248,320-row LM head in 32K-row slices.
4. **Cached-Prefix Causal Interventions:** Prefix hidden states are cached at the preregistered intervention layer $\ell^*$; all SAE features, VPD components, and matched-norm shams stream only layers $\ell^*+1 \dots 31$ in a single batched pass.

## 4. Scientific Rigor & Claim-Level Evidence Classes (CLV-01)

Every TraceFixer receipt declares an explicit `evidence_class`:
- `exact_finite_domain` — Exhaustive finite-state or Lean kernel-checked claims.
- `deterministic_host_replay` — Exact host gate execution, live Goose deterministic traces, and PyTorch vs `llama-server` logit parity.
- `suggestive_observational` — SAE/VPD reconstruction, covariate-residualized held-out AUCs, permutation $p$/BH $q$, and VPD↔SAE cosine alignment.
- `measured_causal_effect_with_prospective_heldout` — Assigned **only** when a dev-selected intervention beats the matched-norm random sham max envelope and passes Holm-Bonferroni $p < 0.05$ on untouched held-out independent roots.
- `power_limited` / `refuted` — Reported transparently whenever causal effects fall inside or below the sham/scientific floor.
