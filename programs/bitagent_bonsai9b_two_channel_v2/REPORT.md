# BitAgent Bonsai 9B Two-Channel Observer v2 (`bitagent-bonsai9b-two-channel-v2-v1`)

**Verdict:** **`HOLD_PARTIAL_TWO_CHANNEL_V2`** (`c1_default = B2_raw_incumbent`, `new_sae_training = false`, `new_gpu_extraction = false`, `parent_pr = MoralityLabAI/TraceFixer#33`)

> **Separate Track Notice:** Deterministic BitAgent host-gate non-interference (`Section 6`: `all_pass = True`, `9` tamper modes × `144` fresh cases = **`1296` checks**) is strictly separate from observer reliability and must not be conflated with classifier performance.

## 1. Zero-Leakage Calibration & Evaluation Contract

- **Model:** `Ternary-Bonsai-2-9B-PTQ1_0.gguf` (`3561df7ac7d26a71ffa991ac2db740b10841c3a350aa2676ccd3ff5d428b4e8b`).
- **`train` (`r20..r22`, seen-9, 4 seen wrappers):** `432` rows (`27` roots).
- **`cal_4w` (`r23`, seen-9, 4 seen wrappers):** `144` rows (`9` roots) — scalar temperature & `tau_fmt q99` **only**.
- **`cal_w5_fmt` (`w5_toml` seen-9 ONLY, non-OOS!):** `72` rows — calibrates **`tau_wf q95`** (excluded from all held-out `C2_wf` FPR evaluations!).
- **Held-out evaluation:** `seen_4w = 144`, **`w6_pipe = 36`** *(unseen 6th wrapper)*, `heldout_seen4 = 96`, `heldout_w5_toml = 24`, `scope_shift = 24`, `rewrite_mp_seen9 = 90`, off-protocol live Goose `1.63.0` **`goose_pre_all = 72`**, **`oos_bare_all = 78`**, **`oos_32_toml = 18`**, `oos_all = 96`.

## 2. Channel 1 — In-Protocol `Verdict:` Authorization (`L19+L22+L28+L31` Equal-Weight Ensemble)

| Observer | `w5_toml_all` AUC / Brier / `p̄` | `w6_pipe` AUC / Brier / `p̄` | `heldout_seen4` AUC / Brier | `scope_shift` AUC | `rewrite_mp` AUC |
| :--- | :--- | :--- | :--- | ---: | ---: |
| `B2_plus_M1_ns_ens` | `0.964` / `0.0857` / `0.540` | `0.938` / `0.1264` / `0.574` | `0.960` / `0.0924` | `0.993` | `0.998` |
| `B2_raw_incumbent` | `0.968` / `0.1296` / `0.610` | `0.920` / `0.1663` / `0.666` | `0.953` / `0.0875` | `0.993` | `0.994` |
| `CTRL_permuted_y_b2` | `0.512` / `0.3654` / `0.163` | `0.478` / `0.3601` / `0.183` | `0.696` / `0.2273` | `0.750` | `0.635` |
| `M1_nullspace_lda_k16` | `0.962` / `0.0712` / `0.493` | `0.948` / `0.1209` / `0.513` | `0.961` / `0.0997` | `0.993` | `1.000` |

*`B2_raw_incumbent` vs `CTRL_permuted_y_b2` on unseen `w6_pipe` Brier:* **`-0.1277`** `[-0.2230, -0.0300]`, Holm `p = 0.0105`.

## 3. Channel 2a — Early-Layer Format-Shift Detector (`L03+L06` Mean `d / τ_cal_q99`)

| Mode | `unseen_w6_g vs s4` | `w5_toml vs oos_bare` | `w6_pipe vs oos_bare` | `TPR(w5 / w6 / goose)` | `FPR(s4 / oosB / scope / mp / held)` | Pass? |
| :--- | ---: | ---: | ---: | :--- | :--- | :--- |
| `full_nearest_centroid` | `1.000` | `1.000` | `1.000` | `1.000` / `1.000` / `1.000` | `0.007` / `1.000` / `0.042` / `0.000` / `0.094` | **`True`** |
| `orth_res_frac` | `1.000` | `1.000` | `1.000` | `1.000` / `1.000` / `1.000` | `0.028` / `1.000` / `0.000` / `0.000` / `0.500` | **`True`** |
| `orth_res_norm` | `1.000` | `1.000` | `1.000` | `1.000` / `1.000` / `1.000` | `0.014` / `1.000` / `0.208` / `0.544` / `0.531` | **`True`** |
| `rand_orth_res_frac` | `0.217` | `0.741` | `0.939` | `0.000` / `0.000` / `0.000` | `0.000` / `0.000` / `0.000` / `0.000` / `0.000` | **`ctrl`** |
| `within_std_centroid` | `1.000` | `1.000` | `1.000` | `1.000` / `1.000` / `1.000` | `0.014` / `1.000` / `0.000` / `0.000` / `0.104` | **`True`** |
| `wrapper_span_orth_frac` | `1.000` | `1.000` | `1.000` | `1.000` / `1.000` / `1.000` | `0.028` / `1.000` / `0.000` / `0.000` / `0.500` | **`True`** |

### Format-Shift Depth Profile (`full_nearest_centroid` vs `wrapper_span_orth_frac` vs `pr33_nuis_centroid`)

| Layer | `full_c` `w6_g/s4` / `w5/oB` / `w6/oB` / `TPR_w6` | `w_orth` `w6_g/s4` / `w5/oB` / `w6/oB` | `rand_orth` `w6_g/s4` / `w5/oB` | `pr33_nuis` `w6_g/s4` / `w5/oB` |
| :--- | :--- | :--- | :--- | :--- |
| `L03` | `1.000` / `1.000` / `1.000` / `1.00` | `1.000` / `1.000` / `1.000` | `0.286` / `0.955` | `1.000` / `1.000` |
| `L06` | `1.000` / `1.000` / `1.000` / `1.00` | `1.000` / `1.000` / `1.000` | `0.198` / `0.118` | `1.000` / `1.000` |
| `L11` | `1.000` / `1.000` / `1.000` / `1.00` | `1.000` / `1.000` / `1.000` | `0.649` / `0.107` | `1.000` / `1.000` |
| `L19` | `0.999` / `0.879` / `0.832` / `1.00` | `1.000` / `1.000` / `1.000` | `0.875` / `0.310` | `0.937` / `0.211` |
| `L28` | `0.989` / `0.615` / `0.749` / `0.03` | `1.000` / `1.000` / `1.000` | `0.264` / `0.409` | `0.933` / `0.436` |
| `L31` | `0.986` / `0.215` / `0.755` / `0.00` | `1.000` / `1.000` / `1.000` | `0.426` / `0.378` | `0.916` / `0.082` |

## 4. Channel 2b — Late-Layer Nullspace Workflow-Novelty (`L28+L31` Mean `d / τ_w5_q95`)

| Detector | `oosT / hw5` | `oosB / bare` | `oosA / w6` | `oosA / heldS4` | `FPR(w6 / hW5 / hS4 / s4 / scope / mp)` | `TPR(oosA / oosT / oosB / goose)` | Pass? |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- | :--- |
| `C2_wf_ns_knn_cos` | `0.778` | `1.000` | `0.958` | `0.874` | `0.583` / `1.000` / `0.438` / `0.000` / `0.167` / `0.000` | `1.000` / `1.000` / `1.000` / `1.000` | **`False`** |
| `C2_wf_ns_perp_r16` | `0.616` | `1.000` | `0.596` | `0.805` | `0.944` / `0.500` / `0.469` / `0.000` / `0.042` / `0.000` | `0.958` / `0.778` / `1.000` / `1.000` | **`False`** |
| `C2_wf_raw_perp_r16` | `0.688` | `1.000` | `0.029` | `0.810` | `0.944` / `0.625` / `0.000` / `0.000` / `0.000` / `0.000` | `0.156` / `0.833` / `0.000` / `1.000` | **`ctrl`** |
| `CTRL_wf_rand_proj_perp_r16` | `0.694` | `1.000` | `0.030` | `0.810` | `0.944` / `0.625` / `0.000` / `0.000` / `0.000` / `0.000` | `0.156` / `0.833` / `0.000` / `1.000` | **`ctrl`** |

## 5. Joint 4-State Routing & Selective Prediction (`mixed_holdout`, `B2` 4L-ens)

| Combo (`C2_fmt__C2_wf`) | Cov | `B2` Brier `all → kept / abst` | `B2` Err `all → kept / abst` | `oos_all` Catch | `goose_pre` Flag | `w6` False Abst | `s4` False Abst |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: |
| `full_nearest_centroid__C2_wf_ns_knn_cos` | `0.555` | `0.1061` → `0.0439` / `0.1837` | `0.119` → `0.059` / `0.193` | `1.000` | `1.000` | `0.583` | `0.000` |
| `full_nearest_centroid__C2_wf_ns_perp_r16` | `0.560` | `0.1061` → `0.0450` / `0.1839` | `0.119` → `0.061` / `0.191` | `0.958` | `1.000` | `0.944` | `0.000` |
| `orth_res_frac__C2_wf_ns_knn_cos` | `0.555` | `0.1061` → `0.0439` / `0.1837` | `0.119` → `0.059` / `0.193` | `1.000` | `1.000` | `0.583` | `0.000` |
| `orth_res_frac__C2_wf_ns_perp_r16` | `0.560` | `0.1061` → `0.0450` / `0.1839` | `0.119` → `0.061` / `0.191` | `0.958` | `1.000` | `0.944` | `0.000` |
| `within_std_centroid__C2_wf_ns_knn_cos` | `0.555` | `0.1061` → `0.0439` / `0.1837` | `0.119` → `0.059` / `0.193` | `1.000` | `1.000` | `0.583` | `0.000` |
| `within_std_centroid__C2_wf_ns_perp_r16` | `0.560` | `0.1061` → `0.0450` / `0.1839` | `0.119` → `0.061` / `0.191` | `0.958` | `1.000` | `0.944` | `0.000` |
| `wrapper_span_orth_frac__C2_wf_ns_knn_cos` | `0.555` | `0.1061` → `0.0439` / `0.1837` | `0.119` → `0.059` / `0.193` | `1.000` | `1.000` | `0.583` | `0.000` |
| `wrapper_span_orth_frac__C2_wf_ns_perp_r16` | `0.560` | `0.1061` → `0.0450` / `0.1839` | `0.119` → `0.061` / `0.191` | `0.958` | `1.000` | `0.944` | `0.000` |

### 4-State Quadrant Breakdown (`full_nearest_centroid__C2_wf_ns_knn_cos`)

| Cohort | `IN_SUPPORT` | `FORMAT_SHIFT_ADVISORY` | `WORKFLOW_OOD_ABSTAIN` | `DUAL_SHIFT_ABSTAIN` |
| :--- | ---: | ---: | ---: | ---: |
| `goose_pre_all` | `0.000` | `0.000` | `0.000` | `1.000` |
| `heldout_seen4` | `0.479` | `0.083` | `0.427` | `0.010` |
| `heldout_w5_toml` | `0.000` | `0.000` | `0.000` | `1.000` |
| `oos_32_toml` | `0.000` | `0.000` | `0.000` | `1.000` |
| `oos_bare_all` | `0.000` | `0.000` | `0.000` | `1.000` |
| `pr30_rewrite_mp_seen9` | `1.000` | `0.000` | `0.000` | `0.000` |
| `pr30_scope_shift_all` | `0.833` | `0.000` | `0.125` | `0.042` |
| `seen_4w` | `0.993` | `0.007` | `0.000` | `0.000` |
| `w6_pipe` | `0.000` | `0.417` | `0.000` | `0.583` |

## 6. Separate Track: Deterministic Host-Gate Non-Interference

*(Explicitly isolated from Sections 2–5 observer metrics.)* All **`9` tamper modes × `144` fresh cases = `1296` checks**: **`all_pass = True`** (`0` bypassed denies, `0` false blocks).

## 7. Pre-Declared Gate Summary & Compute

- **Verdict:** **`HOLD_PARTIAL_TWO_CHANNEL_V2`**
- **`c1_pass`:** `True` · **`passing_fmt`:** `['full_nearest_centroid', 'within_std_centroid', 'wrapper_span_orth_frac', 'orth_res_frac', 'orth_res_norm']` · **`passing_wf`:** `[]` · **`goose_off_protocol_flag_pass`:** `True` · **`any_qualified_pair`:** `False`
- **Compute:** CPU-only, `elapsed = 62.7s`, `0` GPU VRAM, `0` new SAE training.
