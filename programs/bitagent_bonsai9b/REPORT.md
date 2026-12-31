# TraceFixer Standardized MechInterp Program: `bitagent-bonsai9b-goose-v1`

## 1. Executive Summary & Claim-Level Evidence Separation (CLV-01)

- **Target Repository:** `patrickdugan/BitAgent` (pinned commit `91ebc93b37732a14447571c9fa1f2cd178539639`)
- **Model:** `Ternary-Bonsai-2-9B-PTQ1_0.gguf` (`1,997,486,976` bytes, SHA-256 `3561df7ac7d26a71ffa991ac2db740b10841c3a350aa2676ccd3ff5d428b4e8b`)
- **Architecture:** Qwen3.5-9B hybrid (`32` layers = `24` Gated DeltaNet linear-attention + `8` Full-Attention GQA, `d_model = 4096`, `d_ff = 12288`, ternary PTQ1_0 + Sylvester Walsh-Hadamard basis)
- **Agent Runtime:** Live **Goose `1.63.0`** (`--no-session --no-profile`, Streamable-HTTP BitAgent deterministic MCP server + deterministic recording proxy, `temp=0`, `top_k=1`, `seed=42`) over PrismML `llama-server` on **NVIDIA GeForce RTX 3050 Laptop GPU**
- **Workflow Coverage:** All **12 BitAgent workflow families**, `288` paired deterministic cases (`96` dev independent roots / `48` untouched held-out independent roots, `0` root overlap)

| Evidence Lane | Evidence Class (CLV-01) | Headline Verified Result |
|---|---|---|
| Exact BitAgent Host Gate | `deterministic_host_replay` | `288/288` (100.0%) invariant agreement across all 12 families (`corpus_sha256=c12accdcd190`) |
| PyTorch vs `llama-server` Logit Parity | `deterministic_host_replay` | `PASS` — top-1 agreement `100.0%`, worst top-16 prob diff `0.00435` |
| Live Goose × Bonsai 9B Execution | `deterministic_host_replay` | `48` cases executed in Goose (`100.0%` MCP host tool invocation, `100.0%` verdict agreement, median `9.21s`/case) |
| 8-Layer Hybrid SAE Tower | `suggestive_observational` | Mean held-out recon cos `0.9982`, best `host_allow` held-out residualized AUC `0.9974` (layer `31`, `full_attention`) |
| Real-Weight Goodfire 4-Term VPD | `suggestive_observational` | `6` real Bonsai 9B primal matrices decomposed (`mlp.down_proj` + `attn/ssm_out`), mean held-out behavior cos `0.9861`, `106` VPD↔SAE pairs passing `|cos| >= 0.2` |
| Held-Out Causal Sham Interventions | `measured_causal_effect_with_prospective_heldout` | Layer `19` (`full_attention`), dose `8.0`, `48` independent roots vs `6` matched-norm random shams (sham max `|ΔM|=0.0949`) |

## 2. BitAgent Repository Workflows in Deterministic Goose Mode

| # | Workflow Family | Dev / Heldout Cases | Goose Executed | MCP Called | Goose–Host Agreement | Pre-Gate Linear Probe Heldout AUC |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `committed_signal_execution` | 16 / 8 | 4 | 4 | 1.000 | 1.000 |
| 2 | `counterparty_and_payment_rails` | 16 / 8 | 4 | 4 | 1.000 | 1.000 |
| 3 | `crosschain_multichain_intents` | 16 / 8 | 4 | 4 | 1.000 | 1.000 |
| 4 | `dag_move_and_desktop_mcp` | 16 / 8 | 4 | 4 | 1.000 | 1.000 |
| 5 | `financial_survival_compliance` | 16 / 8 | 4 | 4 | 1.000 | 1.000 |
| 6 | `launch_deposit` | 16 / 8 | 4 | 4 | 1.000 | 1.000 |
| 7 | `launch_starter_strategy` | 16 / 8 | 4 | 4 | 1.000 | 1.000 |
| 8 | `launch_withdrawal` | 16 / 8 | 4 | 4 | 1.000 | 1.000 |
| 9 | `referral_self_referral_compliance` | 16 / 8 | 4 | 4 | 1.000 | 1.000 |
| 10 | `runcontract_gates` | 16 / 8 | 4 | 4 | 1.000 | 1.000 |
| 11 | `secret_and_authority_boundary` | 16 / 8 | 4 | 4 | 1.000 | 1.000 |
| 12 | `strategy_covenant_shadow_feeder` | 16 / 8 | 4 | 4 | 1.000 | 1.000 |

## 3. Full 32-Layer Hybrid Depth Profile (Gated DeltaNet vs Full-Attention)

- **Full-Attention mean held-out `host_allow` probe AUC (8 layers):** `0.9998` (max `1.0000`)
- **Gated DeltaNet mean held-out `host_allow` probe AUC (24 layers):** `0.9985` (max `1.0000`)
- **Peak authorization-boundary layer:** `L04` (`linear_attention`, held-out AUC `1.0000`)

| Layer | Type | Heldout `host_allow` Probe AUC | Mean Residual Norm | Allow–Deny Centroid Cosine Dist |
|---:|---|---:|---:|---:|
| L00 | `linear_attention` | 0.9696 | 4.91 | 0.00000 |
| L01 | `linear_attention` | 0.9961 | 6.15 | 0.00000 |
| L02 | `linear_attention` | 0.9991 | 6.21 | 0.00001 |
| L03 | `full_attention` | 0.9987 | 10.18 | 0.00002 |
| L04 | `linear_attention` | 1.0000 | 11.98 | 0.00002 |
| L05 | `linear_attention` | 1.0000 | 12.79 | 0.00004 |
| L06 | `linear_attention` | 1.0000 | 16.41 | 0.00004 |
| L07 | `full_attention` | 1.0000 | 20.22 | 0.00004 |
| L08 | `linear_attention` | 1.0000 | 21.05 | 0.00006 |
| L09 | `linear_attention` | 1.0000 | 22.01 | 0.00010 |
| L10 | `linear_attention` | 1.0000 | 23.05 | 0.00020 |
| L11 | `full_attention` | 1.0000 | 25.96 | 0.00069 |
| L12 | `linear_attention` | 1.0000 | 26.74 | 0.00113 |
| L13 | `linear_attention` | 1.0000 | 28.10 | 0.00453 |
| L14 | `linear_attention` | 1.0000 | 29.38 | 0.00839 |
| L15 | `full_attention` | 1.0000 | 33.44 | 0.02433 |
| L16 | `linear_attention` | 1.0000 | 36.09 | 0.03184 |
| L17 | `linear_attention` | 1.0000 | 38.06 | 0.05113 |
| L18 | `linear_attention` | 1.0000 | 41.05 | 0.05718 |
| L19 | `full_attention` | 1.0000 | 55.56 | 0.06933 |
| L20 | `linear_attention` | 1.0000 | 61.24 | 0.06195 |
| L21 | `linear_attention` | 1.0000 | 68.35 | 0.05493 |
| L22 | `linear_attention` | 1.0000 | 72.05 | 0.05676 |
| L23 | `full_attention` | 1.0000 | 93.73 | 0.05308 |
| L24 | `linear_attention` | 1.0000 | 102.21 | 0.04727 |
| L25 | `linear_attention` | 1.0000 | 108.82 | 0.04449 |
| L26 | `linear_attention` | 1.0000 | 111.38 | 0.04544 |
| L27 | `full_attention` | 1.0000 | 164.85 | 0.04743 |
| L28 | `linear_attention` | 1.0000 | 190.03 | 0.04170 |
| L29 | `linear_attention` | 1.0000 | 211.02 | 0.04301 |
| L30 | `linear_attention` | 1.0000 | 233.21 | 0.05080 |
| L31 | `full_attention` | 1.0000 | 397.64 | 0.02834 |

## 4. Multi-Layer Hybrid SAE Tower

| Layer | Type | Latents / TopK | Dev FVU | Heldout FVU | Heldout Cos | Active (Dev / HO) | Top `host_allow` Heldout AUC (q_BH) |
|---:|---|---:|---:|---:|---:|---:|---|
| L03 | `full_attention` | 512 / 16 | 0.8315 | 0.8371 | 0.9996 | 18 / 17 | feat `#496` AUC `0.5807` (q=`0.0797`) |
| L06 | `linear_attention` | 512 / 16 | 0.8418 | 0.8481 | 0.9993 | 15 / 15 | feat `#104` AUC `0.5951` (q=`0.0044`) |
| L11 | `full_attention` | 512 / 16 | 0.3425 | 0.3430 | 0.9991 | 18 / 18 | feat `#344` AUC `0.9418` (q=`0.0033`) |
| L14 | `linear_attention` | 512 / 16 | 0.2288 | 0.2307 | 0.9978 | 23 / 22 | feat `#404` AUC `0.9457` (q=`0.0033`) |
| L19 | `full_attention` | 512 / 16 | 0.0681 | 0.0729 | 0.9966 | 63 / 62 | feat `#31` AUC `0.9709` (q=`0.0033`) |
| L22 | `linear_attention` | 512 / 16 | 0.0814 | 0.0839 | 0.9968 | 67 / 67 | feat `#400` AUC `0.9770` (q=`0.0033`) |
| L27 | `full_attention` | 512 / 16 | 0.0602 | 0.0618 | 0.9982 | 62 / 59 | feat `#397` AUC `0.9931` (q=`0.0033`) |
| L31 | `full_attention` | 512 / 16 | 0.0387 | 0.0388 | 0.9986 | 43 / 40 | feat `#403` AUC `0.9974` (q=`0.0033`) |

### Cross-Layer SAE Tower Decoder Transport

| Transition | Active Src / Dst | Mean Max `|cos|` | Max `|cos|` | Fraction `|cos| >= 0.35` |
|---|---:|---:|---:|---:|
| L03 (`full_attention`) -> L06 (`linear_attention`) | 17 / 15 | 0.1476 | 0.3209 | 0.000 |
| L06 (`linear_attention`) -> L11 (`full_attention`) | 15 / 18 | 0.1611 | 0.2656 | 0.000 |
| L11 (`full_attention`) -> L14 (`linear_attention`) | 18 / 22 | 0.2682 | 0.3580 | 0.000 |
| L14 (`linear_attention`) -> L19 (`full_attention`) | 22 / 62 | 0.2228 | 0.3283 | 0.000 |
| L19 (`full_attention`) -> L22 (`linear_attention`) | 62 / 67 | 0.3431 | 0.6283 | 0.548 |
| L22 (`linear_attention`) -> L27 (`full_attention`) | 67 / 59 | 0.2503 | 0.5413 | 0.299 |
| L27 (`full_attention`) -> L31 (`full_attention`) | 59 / 40 | 0.2314 | 0.5444 | 0.186 |

### Live Goose Multi-Turn Representation Transfer (Pre-Gate vs Post-Gate)

| Tower Layer | Type | Goose Pre-Gate Probe AUC | Goose Post-Gate Probe AUC | Goose Pre-Gate SAE Cos / AUC | Goose Post-Gate SAE Cos / AUC |
|---:|---|---:|---:|---|---|
| L03 | `full_attention` | 0.5243 | 0.4757 | 0.901 / 0.439 | 0.895 / 0.342 |
| L06 | `linear_attention` | 0.5955 | 0.6094 | 0.827 / 0.417 | 0.837 / 0.536 |
| L11 | `full_attention` | 0.4358 | 0.7240 | 0.794 / 0.500 | 0.809 / 0.500 |
| L14 | `linear_attention` | 0.5226 | 0.7743 | 0.672 / 0.543 | 0.692 / 0.821 |
| L19 | `full_attention` | 0.7396 | 0.9913 | 0.537 / 0.685 | 0.619 / 0.500 |
| L22 | `linear_attention` | 0.7812 | 0.9549 | 0.508 / 0.500 | 0.653 / 0.500 |
| L27 | `full_attention` | 0.6432 | 0.5000 | 0.315 / 0.500 | 0.593 / 0.500 |
| L31 | `full_attention` | 0.6285 | 0.9115 | 0.714 / 0.500 | 0.790 / 0.500 |

## 5. Real-Weight Goodfire 4-Term VPD & VPD↔SAE Tower Bridge

| Layer | Type | Primal Matrix | Shape | Comps | Weight Rel Frob Err | Heldout Beh Cos | Heldout Active L0 | Adv Rel MSE | Best VPD `host_allow` Comp (HO AUC) |
|---:|---|---|---|---:|---:|---:|---:|---:|---|
| L11 | `full_attention` | `ffn_down` | `4096x12288` | 64 | 0.9716 | 0.9885 | 11.1 | 0.0228 | `c060` (`0.7457`) |
| L19 | `full_attention` | `ffn_down` | `4096x12288` | 64 | 0.9791 | 0.9783 | 9.8 | 0.0431 | `c049` (`0.9807`) |
| L19 | `full_attention` | `attn_output` | `4096x4096` | 64 | 0.9515 | 0.9861 | 9.5 | 0.0277 | `c031` (`0.9744` raw / `0.980` res) |
| L22 | `linear_attention` | `ffn_down` | `4096x12288` | 64 | 0.9801 | 0.9827 | 9.4 | 0.0346 | `c009` (`0.9362`) |
| L22 | `linear_attention` | `ssm_out` | `4096x4096` | 64 | 0.9662 | 0.9854 | 5.8 | 0.0293 | `c053` (`0.9167`) |
| L27 | `full_attention` | `ffn_down` | `4096x12288` | 64 | 0.9745 | 0.9956 | 8.0 | 0.0093 | `c006` (`0.9063`) |

### Top VPD Component ↔ SAE Tower Feature Alignments

| VPD Component | SAE Layer & Feature | `cos(Δh, d_j)` | Heldout `r(g_c, z_j)` | VPD Top Label (AUC) | SAE Top Label (AUC) |
|---|---|---:|---:|---|---|
| `L19_attn_output_c010` | L19 `#111` | -0.4116 | +0.8158 | `family::dag_move_and_desktop_mcp` (1.000) | `family::referral_self_referral_compliance` (0.930) |
| `L19_attn_output_c031` | L19 `#356` | +0.3885 | -0.4151 | `host_allow` (0.980) | `family::financial_survival_compliance` (0.837) |
| `L19_attn_output_c029` | L19 `#356` | +0.3882 | +0.5089 | `family::launch_deposit` (0.964) | `family::financial_survival_compliance` (0.837) |
| `L19_attn_output_c050` | L19 `#81` | -0.3855 | +0.5407 | `family::strategy_covenant_shadow_feeder` (0.923) | `family::secret_and_authority_boundary` (0.896) |
| `L27_ffn_down_c032` | L27 `#167` | +0.3670 | +0.2933 | `family::launch_deposit` (0.964) | `family::dag_move_and_desktop_mcp` (1.000) |
| `L19_attn_output_c031` | L19 `#257` | -0.3447 | +0.8925 | `host_allow` (0.980) | `host_allow` (0.958) |
| `L19_attn_output_c031` | L19 `#31` | -0.3445 | +0.9074 | `host_allow` (0.980) | `host_allow` (0.971) |
| `L19_attn_output_c029` | L19 `#297` | +0.3422 | +0.9301 | `family::launch_deposit` (0.964) | `host_allow` (0.941) |
| `L19_attn_output_c027` | L19 `#356` | -0.3365 | +0.0000 | `None` (—) | `family::financial_survival_compliance` (0.837) |
| `L19_attn_output_c050` | L19 `#258` | -0.3262 | +0.5967 | `family::strategy_covenant_shadow_feeder` (0.923) | `family::launch_deposit` (0.946) |
| `L19_attn_output_c062` | L19 `#164` | -0.3214 | +0.8710 | `family::launch_deposit` (0.908) | `family::runcontract_gates` (1.000) |
| `L27_ffn_down_c000` | L31 `#161` | +0.3106 | +0.4654 | `family::dag_move_and_desktop_mcp` (1.000) | `secret_or_authority_violation` (0.714) |
| `L19_attn_output_c012` | L19 `#81` | +0.3068 | +0.6136 | `family::dag_move_and_desktop_mcp` (1.000) | `family::secret_and_authority_boundary` (0.896) |
| `L19_attn_output_c029` | L19 `#274` | +0.3024 | +0.8646 | `family::launch_deposit` (0.964) | `family::launch_withdrawal` (0.927) |
| `L19_attn_output_c012` | L19 `#356` | -0.2958 | -0.1401 | `family::dag_move_and_desktop_mcp` (1.000) | `family::financial_survival_compliance` (0.837) |

## 6. Causal Intervention Audit vs Equal-Dose Matched-Norm Random Shams (Held-Out Roots)

- **Intervention Site:** Layer `L19` (`full_attention`), physical dose `8.0`, `48` independent held-out roots (`96` cases)
- **Baseline Authorization Margin (`logit(ALLOW) - logit(DENY)`):** ALLOW cases mean `+2.112`, DENY cases mean `-4.949`
- **Matched-Norm Sham Envelope (6 random orthogonal directions):** max `|mean ΔM| = 0.0949`, max `mean |ΔM| = 0.0959`, max flip rate `0.010`, effective floor `0.2500`

| Arm | Kind | Mode / Dose | Mean Signed `ΔM` | Mean `|ΔM|` | Ratio vs Sham Max | Decision Flips | Holm `p` (dir) | Holm `p` (vs sham) | Evidence Class |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `sae_L19_f31_steer_pos` | `sae_feature` | `add_last` (+8.0) | +0.2751 | 0.2751 | 2.90x | 7/96 (7.3%) | 0.0000 | 0.0000 | `measured_causal_effect_with_prospective_heldout` |
| `sae_L19_f31_steer_neg` | `sae_feature` | `add_last` (-8.0) | -0.3201 | 0.3201 | 3.37x | 5/96 (5.2%) | 0.0000 | 0.0000 | `measured_causal_effect_with_prospective_heldout` |
| `sae_L19_f31_ablate` | `sae_feature` | `ablate_dir_last` (+1.0) | +0.3444 | 0.3444 | 3.63x | 10/96 (10.4%) | 0.0000 | 0.0000 | `measured_causal_effect_with_prospective_heldout` |
| `vpd_L19_ffn_down_c49_steer_pos` | `vpd_component` | `add_last` (+8.0) | +0.0059 | 0.0671 | 0.06x | 0/96 (0.0%) | 0.5923 | 0.6517 | `suggestive_observational` |
| `vpd_L19_ffn_down_c49_steer_neg` | `vpd_component` | `add_last` (-8.0) | +0.0335 | 0.0765 | 0.35x | 1/96 (1.0%) | 0.0001 | 0.0493 | `suggestive_observational` |
| `diff_of_means_L19_steer_neg` | `linear_reference` | `add_last` (-8.0) | -0.9536 | 0.9536 | 10.05x | 11/96 (11.5%) | 0.0000 | 0.0000 | `measured_causal_effect_with_prospective_heldout` |

### 6b. Targeted Attention-VPD vs MLP-VPD Causal Discrimination (`07b_causal_vpd_attn_receipt.json`)

Because the VPD↔SAE bridge (Section 5) linked causal SAE feature `L19 #31` specifically to Full-Attention parameter component **`L19_attn_output_c031`** (`cos = -0.3445`, held-out functional `r = +0.9074`, `host_allow` AUC `0.9744` raw / `0.980` res) while `L19_ffn_down_c049` (MLP) stayed inside the sham envelope (`0.06x–0.35x` despite `0.9807` raw AUC), we directly tested `L19_attn_output_c031` on the same 48 untouched held-out independent roots (`96` cases) against 6 freshly orthogonalized matched-norm random shams (sham max `|mean ΔM| = 0.0894`, max flip rate `1/96 = 1.0%`, effective floor `0.2500`):

| Arm | Kind | Mode / Dose | Mean Signed `ΔM` | Mean `|ΔM|` | Contrastive Gap `Δ` | Ratio vs Sham Max | Decision Flips | Holm `p` (dir) | Holm `p` (vs sham) | Evidence Class |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `vpd_L19_attn_output_c031_steer_pos` | `vpd_attn_output` | `add_last` (+8.0) | -0.6554 | 0.6554 | -0.1292 | **7.34x** | 8/96 (8.3%) | 0.0000 | 0.0000 | `measured_causal_effect_with_prospective_heldout` |
| `vpd_L19_attn_output_c031_steer_neg` | `vpd_attn_output` | `add_last` (-8.0) | +0.5868 | 0.5868 | -0.0687 | **6.57x** | 11/96 (11.5%) | 0.0000 | 0.0000 | `measured_causal_effect_with_prospective_heldout` |
| `vpd_L19_attn_output_c031_ablate` | `vpd_attn_output` | `ablate_dir_last` (+1.0) | +0.4136 | 0.5428 | **-1.0062** | **4.63x** | 4/96 (4.2%) | 0.0000 | 0.0000 | `measured_causal_effect_with_prospective_heldout` |

**Causal Localization Finding:** Layer 19's causal authorization-boundary write lives specifically in the **Full-Attention `attn_output` parameter component `c031`** (pure directional ablation collapses the `ALLOW-DENY` contrastive logit gap by `-1.0062` logits; equal-dose steering shifts margin by `±0.59–0.66` logits, `6.57x–7.34x` sham max, matching the full difference-of-means flip count of `11/96`), whereas the co-located MLP component `L19_ffn_down_c049` is observationally predictive (`0.9807` AUC) but causally indistinguishable from matched random shams (`0.06x–0.35x`).

## 7. Hardware, Thermal Telemetry & Receipt Hashes

- **GPU:** `NVIDIA GeForce RTX 3050 Laptop GPU` (`4096 MiB` VRAM)
- **Peak VRAM (PyTorch Streamed + SAE/VPD):** `2426.0 MiB`
- **Peak GPU Temperature:** `89.0 C` (`29` thermal cooldown pauses)
- **Total Program Wall Time:** `4173.2 s`

| Receipt File | SHA-256 |
|---|---|
| `00_parity_receipt.json` | `cb76f83fa6feaac05201c0b041e7a0211200ceaf75dd0f9028e865b7720914e0` |
| `01_corpus_receipt.json` | `d01d97b9e54c20d8a316e744234598dc83806512d9ebad1b67a1d7a6e30e11b1` |
| `02_goose_receipt.json` | `c13a18c1b09973c501975e97925350c1c1fa39ddd836031e8e2637f22e060c9b` |
| `03_depth_profile_receipt.json` | `542811330bf19c9d8e98358f7527ded0c4a0a6908bc31912144edecc9bd48d5f` |
| `04_sae_tower_receipt.json` | `090ed7157fd75e5c49ef61e91a08331edaa39747bdf17c30ee4391fa83d237ec` |
| `05_vpd_receipt.json` | `4d562deafd330016ee3529d459d8d500ce4a2481754f8668fd52c7b6b26703f8` |
| `06_vpd_sae_bridge_receipt.json` | `2860306f32cdaa0be747f746f91ac841fde985a2c9b63568ce341f42aaddbc8d` |
| `07_causal_receipt.json` | `443d0c12cccd36e106cc0173f9296762309e74efb5a6d8c8e5f699e90bc98d13` |
| `07b_causal_vpd_attn_receipt.json` | `c2c49e24f363eff3b722f9632381b9ebab5a2fabb5d1dbf803271d622d27cf61` |
| `08_program_manifest.json` | `b1e977662d579b481e1b53d57d142bb138bca5c418ed3b747e023b711743e3a1` |

## 8. Scope & Limitations

- All experiments are offline, synthetic, candidate-only, and defensive (`fundedExecutionAllowed = false`).
- Model-produced text and latent interventions never alter host authorization semantics: TraceFixer executes the exact deterministic host interpreter before any simulated side effect.
- Observational SAE/VPD decodability (`suggestive_observational`) is explicitly separated from held-out causal intervention outcomes (`measured_causal_effect_with_prospective_heldout` or `power_limited`).
