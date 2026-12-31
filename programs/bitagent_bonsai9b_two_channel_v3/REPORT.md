# BitAgent Bonsai 9B Three-Tier Two-Channel Observer (`bitagent-bonsai9b-two-channel-v3-v1`)

**Verdict:** **`HOLD_C2_WF_V3`** (`pr34_retrospectively_relabeled = false`, `new_sae_training = false`, `parent_pr = MoralityLabAI/TraceFixer#34`)

> **Separate Track Notice:** Deterministic BitAgent host-gate non-interference (`Section 6`: `all_pass = True`, `9` tamper modes × `72` fresh `r26..r28` cases = **`648` checks**) is strictly separate from observer reliability and must not be conflated with classifier performance.

## 1. Prospective 3-Tier Fresh Cohort (`r26..r28`, Zero Overlap with `r00..r25`)

- **Model:** `Ternary-Bonsai-2-9B-PTQ1_0.gguf` (`3561df7ac7d26a71ffa991ac2db740b10841c3a350aa2676ccd3ff5d428b4e8b`).
- **`train`:** PR `#31` `r20..r22`, 9 seen families, 4 seen wrappers (`432` rows).
- **`dev_cal` (`r26`, `126` rows, zero `pipe`/`sexpr`/`heldout`/`oos`):** `seen4 = 72`, `novel3 = 54` (`toml_rpc_audit`, `ini_section_audit`, `markdown_table_audit`).
- **`confirm` (`r27..r28`, `252` rows, single frozen pass):** Tier 0 `seen_4w = 72`, Tier 1a `unseen_pipe = 36`, Tier 1a `unseen_sexpr = 36`, Tier 1b `heldout_seen4 = 48`, Tier 1b `heldout_novel_w = 24`, Tier 2 `oos_bare = 18`, Tier 2 `oos_sexpr = 18` *(brand-new unregistered modules: `fedimint_blind_mint_sim`, `payjoin_v2_relay_sim`, `taproot_asset_universe_proof_sim`, nonces `39000+`)*.
- **Overlap checks:** `root_overlap = 0`, `prompt_overlap = 0`.

## 2. Channel 1 — Banked Advisory Semantic Authorization (`L19+L22+L28+L31` Ensemble)

| Observer | `seen_4w` AUC / Brier | `unseen_pipe` AUC / Brier / `p̄` | `unseen_sexpr` AUC / Brier / `p̄` | `heldout_seen4` AUC / Brier | `heldout_novel_w` AUC |
| :--- | :--- | :--- | :--- | :--- | ---: |
| `B2_plus_M1_ns_ens` | `0.986` / `0.0278` | `0.881` / `0.1389` / `0.417` | `0.778` / `0.2222` / `0.723` | `0.924` / `0.0833` | `0.688` |
| `B2_raw_incumbent` | `0.958` / `0.0417` | `0.938` / `0.1111` / `0.500` | `0.694` / `0.3056` / `0.806` | `0.892` / `0.1042` | `0.646` |
| `CTRL_permuted_y_b2` | `0.522` / `0.2470` | `0.330` / `0.2818` / `0.348` | `0.602` / `0.2454` / `0.435` | `0.628` / `0.2400` | `0.618` |
| `M1_nullspace_lda_k16` | `1.000` / `0.0278` | `0.861` / `0.1389` / `0.361` | `0.833` / `0.1667` / `0.667` | `0.865` / `0.1458` | `0.729` |

*`B2_raw_incumbent` vs `CTRL_permuted_y_b2` on unseen `pipe+sexpr` Brier:* **`-0.0708`** `[-0.1431, +0.0002]`, Holm `p = 0.0520`.

## 3. Channel 2a — Banked Advisory Early-Layer Format Shift (`L03+L06` `full_nearest_centroid`)

- **`unseen_{pipe,sexpr} vs seen_4w`:** `1.0000` · **`unseen_{pipe,sexpr} vs oos_bare`:** `1.0000`
- **`TPR(pipe / sexpr)@r26_q99`:** `1.000` / `1.000` (combined `1.000`)
- **`FPR(seen_4w / heldout_seen4 / oos_bare)@r26_q99`:** `0.014` / `0.271` / `1.000`

## 4. Channel 2b — Multi-Wrapper Calibrated `C2_wf` (`L28+L31`, `dev_cal` `novel3` `q99`)

| Variant | `oos/pipe` | `oos/sexpr` | `oos/hS4` | `oosS/sexpr` | `oosB/bare` | `FPR(pipe/sexpr/hS4/hNW/s4)` `q99` | `TPR(oosA/oosB/oosS)` `q99` | `FPR_pipe` `toml→q95→q99` | Pass? |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- | :--- |
| `RAW_perp_r16_ctrl` | `0.037` | `0.500` | `0.900` | `1.000` | `1.000` | `0.944` / `0.000` / `0.000` / `0.500` / `0.000` | `0.306` / `0.000` / `0.611` | `0.944` → `0.944` → **`0.944`** | **`ctrl`** |
| `U4w_ns_knn_cos` | `0.962` | `1.000` | `0.845` | `1.000` | `1.000` | `0.139` / `0.000` / `0.292` / `0.667` / `0.000` | `0.833` / `0.667` / `1.000` | `0.694` → `0.417` → **`0.139`** | **`False`** |
| `U4w_ns_perp_r16` | `0.394` | `1.000` | `0.686` | `1.000` | `1.000` | `0.000` / `0.000` / `0.000` / `0.167` / `0.000` | `0.000` / `0.000` / `0.000` | `1.000` → `0.028` → **`0.000`** | **`False`** |
| `U7w_ns_knn_cos` | `0.857` | `0.976` | `0.832` | `1.000` | `1.000` | `1.000` / `0.944` / `1.000` / `1.000` / `0.097` | `1.000` / `1.000` / `1.000` | `1.000` → `1.000` → **`1.000`** | **`False`** |
| `U7w_ns_perp_r16` | `0.261` | `0.924` | `0.656` | `1.000` | `1.000` | `1.000` / `0.944` / `1.000` / `1.000` / `0.042` | `1.000` / `1.000` / `1.000` | `1.000` → `1.000` → **`1.000`** | **`False`** |

### 3-Tier Advisory Routing (`U4w_ns_knn_cos`)

| Cohort | Expected Tier | `IN_SUPPORT` | `UNFAMILIAR_VALID_ADVISORY` | `TRULY_OOS_ABSTAIN` |
| :--- | :--- | ---: | ---: | ---: |
| `heldout_novel_w` | Tier 1b (`NOVEL_VALID`) | `0.000` | `0.333` | `0.667` |
| `heldout_seen4` | Tier 1b (`NOVEL_VALID`) | `0.000` | `0.708` | `0.292` |
| `oos_bare` | Tier 2 (`TRULY_OOS`) | `0.000` | `0.333` | `0.667` |
| `oos_sexpr` | Tier 2 (`TRULY_OOS`) | `0.000` | `0.000` | `1.000` |
| `seen_4w` | Tier 0 (`IN_SUPPORT`) | `0.694` | `0.306` | `0.000` |
| `unseen_pipe` | Tier 1a (`NOVEL_VALID`) | `0.000` | `0.861` | `0.139` |
| `unseen_sexpr` | Tier 1a (`NOVEL_VALID`) | `0.000` | `1.000` | `0.000` |

## 5. Pre-Declared Gate Summary & Limits

- **Verdict:** **`HOLD_C2_WF_V3`** (`c1_pass = False`, `fmt_pass = True`, `passing_wf_variants = []`)
- **Compute:** Extract `1900.3s` (RTX 3050 `peak_vram=2570 MiB`, `peak_temp=87C`) + CPU Eval `37.0s`.
- **Non-relabelling pin:** PR `#34` remains untouched at `HOLD_PARTIAL_TWO_CHANNEL_V2`.

## 6. Separate Track: Deterministic Host-Gate Non-Interference

*(Explicitly isolated from Sections 2–5 observer metrics.)* All **`9` tamper modes × `72` fresh `r26..r28` cases = `648` checks**: **`all_pass = True`** (`0` bypassed denies, `0` false blocks).
