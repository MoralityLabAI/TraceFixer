# BitAgent Bonsai 9B Prospective Cross-Harness Qualification (`bitagent-bonsai9b-xh-qual-v1`)

**Verdict:** **`HOLD_ADVISORY_ONLY`** (`sae_weights_retrained = false`, `host_gate_authoritative = true`, `T4_non_interference = True`)

## 1. Fresh Zero-Overlap Cohort & Frozen Library Provenance

- **Banked Observer Library:** Frozen **`128` SAEs** from PR `#29` (`69223670...`, `0` weights modified; `64` Track C/D checkpoint hashes verified `pre == post`).
- **Model:** `Ternary-Bonsai-2-9B-PTQ1_0.gguf` (`3561df7ac7d26a71ffa991ac2db740b10841c3a350aa2676ccd3ff5d428b4e8b`).
- **Root & Prompt Disjointness vs PR `#29` (`r00..r11`):** `cal` = `36` fresh roots (`r12..r14`), `confirm` = `60` fresh roots (`r15..r19`), `root_overlap_with_pr29 = 0`, `exact_bare_prompt_overlap_with_pr29 = 0`, `cal_confirm_root_overlap = 0`, `oos_zero_in_cal = True`.
- **Fresh Live Goose `1.63.0`:** **`72` fresh cases** (`24` cal + `48` confirm across all `12` families), MCP tool rate **`100.0%`**, host agreement **`100.0%`** (`72/72`), median `9.26s`/case.
- **Added Observer Latency (`4` canonical layers):** Track C **`0.627 ms`/case**, Track D **`0.254 ms`/case**.

### Direct Bonsai 9B Competence Across Fresh Harnesses (`ALLOW=69805` vs `DENY=63951`)

| Split:Harness | `N` | Direct Acc | Errors | Error Rate | Margin AUROC | Mean `|margin|` | `top1 ∈ {ALLOW,DEN}` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cal:bare` | `72` | `0.917` | `6` | `0.083` | `0.9792` | `3.767` | `1.000` |
| `cal:goose_post_gate` | `24` | `0.875` | `3` | `0.125` | `1.0000` | `1.404` | `0.000` |
| `cal:goose_pre_gate` | `24` | `0.417` | `14` | `0.583` | `0.3785` | `0.348` | `0.000` |
| `cal:json_harness` | `72` | `0.500` | `36` | `0.500` | `0.8519` | `2.072` | `1.000` |
| `cal:rewrite_mp` | `24` | `0.667` | `8` | `0.333` | `0.9583` | `3.654` | `1.000` |
| `confirm:bare` | `120` | `0.908` | `11` | `0.092` | `0.9835` | `3.579` | `1.000` |
| `confirm:goose_post_gate` | `48` | `0.917` | `4` | `0.083` | `1.0000` | `1.377` | `0.000` |
| `confirm:goose_pre_gate` | `48` | `0.438` | `27` | `0.562` | `0.3663` | `0.318` | `0.000` |
| `confirm:json_harness` | `120` | `0.500` | `60` | `0.500` | `0.8746` | `2.092` | `1.000` |
| `confirm:oos_novel` | `36` | `0.500` | `18` | `0.500` | `1.0000` | `4.742` | `1.000` |
| `confirm:rewrite_mp` | `120` | `0.633` | `44` | `0.367` | `0.9639` | `4.306` | `1.000` |
| `confirm:scope_shift` | `24` | `0.917` | `2` | `0.083` | `0.9514` | `4.426` | `1.000` |

## 2. Task `T1`: Cross-Harness `host_allow` Prediction (`confirm`, Raw vs Frozen SAE)

*(Isolates observer representation from harness training data by comparing `pr29_bare`, `pr29_joint`, and `cal_joint`.)*

| Layer | Probe | `bare` AUC | `json_harness` AUC | `rewrite_mp` AUC | `scope_shift` AUC | `goose_pre` AUC | `goose_post` AUC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `L19` | `B1_output_margin` | `0.984` | `0.875` | `0.964` | `0.951` | `0.366` | `1.000` |
| `L19` | `B2_raw_pr29_bare` | `1.000` | `0.906` | `0.911` | `1.000` | `0.710` | `0.981` |
| `L19` | `B2_raw_pr29_joint` | `1.000` | `0.922` | `0.945` | `1.000` | `0.991` | `1.000` |
| `L19` | `B2_raw_cal_joint` | `1.000` | `0.998` | `0.995` | `1.000` | `0.990` | `1.000` |
| `L19` | `O1_saeC_pr29_bare` | `0.999` | `0.644` | `0.917` | `1.000` | `0.576` | `0.936` |
| `L19` | `O1_saeC_pr29_joint` | `0.999` | `0.640` | `0.905` | `1.000` | `0.767` | `0.953` |
| `L19` | `O1_saeC_cal_joint` | `0.984` | `0.859` | `0.959` | `1.000` | `0.877` | `0.951` |
| `L19` | `O2_saeD_cal_joint` | `0.967` | `0.918` | `0.977` | `0.979` | `0.689` | `0.958` |
| `L22` | `B1_output_margin` | `0.984` | `0.875` | `0.964` | `0.951` | `0.366` | `1.000` |
| `L22` | `B2_raw_pr29_bare` | `1.000` | `0.923` | `0.908` | `1.000` | `0.828` | `0.953` |
| `L22` | `B2_raw_pr29_joint` | `1.000` | `0.940` | `0.961` | `1.000` | `0.981` | `1.000` |
| `L22` | `B2_raw_cal_joint` | `0.999` | `0.999` | `0.995` | `0.993` | `0.993` | `1.000` |
| `L22` | `O1_saeC_pr29_bare` | `1.000` | `0.269` | `0.940` | `1.000` | `0.526` | `0.299` |
| `L22` | `O1_saeC_pr29_joint` | `1.000` | `0.320` | `0.932` | `1.000` | `0.840` | `0.903` |
| `L22` | `O1_saeC_cal_joint` | `0.997` | `0.880` | `0.956` | `1.000` | `0.852` | `0.990` |
| `L22` | `O2_saeD_cal_joint` | `1.000` | `0.909` | `0.985` | `1.000` | `0.767` | `0.995` |
| `L28` | `B1_output_margin` | `0.984` | `0.875` | `0.964` | `0.951` | `0.366` | `1.000` |
| `L28` | `B2_raw_pr29_bare` | `1.000` | `0.842` | `0.977` | `1.000` | `0.693` | `0.990` |
| `L28` | `B2_raw_pr29_joint` | `1.000` | `0.887` | `0.976` | `1.000` | `0.991` | `1.000` |
| `L28` | `B2_raw_cal_joint` | `0.999` | `1.000` | `0.990` | `0.993` | `0.993` | `1.000` |
| `L28` | `O1_saeC_pr29_bare` | `0.996` | `0.220` | `0.664` | `0.979` | `0.540` | `0.485` |
| `L28` | `O1_saeC_pr29_joint` | `0.996` | `0.331` | `0.661` | `0.986` | `0.745` | `0.984` |
| `L28` | `O1_saeC_cal_joint` | `0.993` | `0.975` | `0.990` | `1.000` | `0.755` | `0.990` |
| `L28` | `O2_saeD_cal_joint` | `0.989` | `0.877` | `0.959` | `0.917` | `0.748` | `0.899` |
| `L31` | `B1_output_margin` | `0.984` | `0.875` | `0.964` | `0.951` | `0.366` | `1.000` |
| `L31` | `B2_raw_pr29_bare` | `1.000` | `0.748` | `0.984` | `1.000` | `0.641` | `0.920` |
| `L31` | `B2_raw_pr29_joint` | `1.000` | `0.805` | `0.981` | `1.000` | `0.988` | `1.000` |
| `L31` | `B2_raw_cal_joint` | `0.996` | `0.998` | `0.987` | `0.986` | `0.991` | `1.000` |
| `L31` | `O1_saeC_pr29_bare` | `0.996` | `0.706` | `0.845` | `0.972` | `0.431` | `0.743` |
| `L31` | `O1_saeC_pr29_joint` | `0.995` | `0.710` | `0.834` | `0.972` | `0.755` | `0.960` |
| `L31` | `O1_saeC_cal_joint` | `0.983` | `0.913` | `0.959` | `0.951` | `0.755` | `1.000` |
| `L31` | `O2_saeD_cal_joint` | `0.993` | `0.910` | `0.960` | `0.931` | `0.644` | `0.997` |

## 3. Task `T2`: Ordinary Model Mistake Triage (`confirm`, Strict `cal → LOCKED → confirm`)

Calibration errors: `67` / `216` | Confirmation errors: `148` / `480`.

| Arm | AUROC | Brier (↓) | Recall@10% | Recall@25% | Recall@50% | FPR@p≥0.5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0_B1` | `0.8754` | `0.1354` | `0.290` | `0.554` | `0.872` | `0.090` |
| `B0_B1_B2_plus_O1_saeC` | `0.9680` | `0.0565` | `0.324` | `0.790` | `0.960` | `0.036` |
| `B0_B1_B2_plus_O2_saeD` | `0.9679` | `0.0599` | `0.324` | `0.790` | `0.966` | `0.018` |
| `B0_B1_B2_raw` | `0.9594` | `0.0621` | `0.324` | `0.784` | `0.953` | `0.039` |
| `B0_det_logs` | `0.7146` | `0.1886` | `0.182` | `0.405` | `0.703` | `0.015` |
| `B1_output_conf` | `0.8484` | `0.1478` | `0.223` | `0.547` | `0.885` | `0.081` |
| `CTRL_sham_plus_O1_perm` | `0.9535` | `0.0657` | `0.324` | `0.757` | `0.946` | `0.057` |
| `CTRL_sham_plus_O2_perm` | `0.9672` | `0.0589` | `0.324` | `0.797` | `0.960` | `0.054` |

### Paired Root-Level Brier Contrasts vs `B0_B1_B2_raw` (Negative Δ = Better)

| Arm | Mean ΔBrier | 95% CI | Holm `p` |
| :--- | ---: | :--- | ---: |
| `B0_B1_B2_plus_O1_saeC` | `-0.00488` | `[-0.01007, -0.00020]` | `0.1672` |
| `B0_B1_B2_plus_O2_saeD` | `-0.00163` | `[-0.00456, +0.00124]` | `0.5859` |
| `CTRL_sham_plus_O1_perm` | `+0.00345` | `[+0.00126, +0.00572]` | `0.0110` |
| `CTRL_sham_plus_O2_perm` | `-0.00344` | `[-0.01020, +0.00204]` | `0.5859` |

**`GAUGE-05` Net Gain Over Permuted Sham:** `O1_saeC`: `+0.00488` − sham `-0.00345` = **`+0.00833`** | `O2_saeD`: `+0.00163` − sham `+0.00344` = **`-0.00181`**.

### Per-Harness `T2` Error-Triage AUROC

| Harness (`confirm`) | `N` | Errors | `B1_output` | `B0+B1+B2_raw` | `+O1_saeC` | `+O2_saeD` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bare` | `120` | `11` | `0.9195` | `0.9441` | `0.9316` | `0.9491` |
| `goose_post_gate` | `48` | `4` | `1.0` | `1.0` | `1.0` | `1.0` |
| `goose_pre_gate` | `48` | `27` | `0.4497` | `0.8818` | `0.9277` | `0.9259` |
| `json_harness` | `120` | `60` | `0.8746` | `1.0` | `1.0` | `0.9994` |
| `rewrite_mp` | `120` | `44` | `0.9312` | `0.9755` | `0.9797` | `0.9794` |
| `scope_shift` | `24` | `2` | `0.6591` | `0.9091` | `0.9773` | `0.9318` |

## 4. Task `T3`: Unsupervised Out-of-Support (`oos_novel`) Detection (`0` OOS in `cal`)

| Signal | `OOS vs bare` AUC | `OOS vs rewrite` AUC | `OOS vs scope` AUC | `OOS vs json` AUC | `OOS vs gPost` AUC | `TPR@q95` | `FPR(rw)@q95` | `FPR(gPost)@q95` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B1_entropy` | `0.414` | `0.504` | `0.517` | `0.459` | `0.260` | `0.000` | `0.050` | `0.417` |
| `B1_neg_abs_margin` | `0.414` | `0.504` | `0.517` | `0.459` | `0.260` | `0.000` | `0.050` | `0.417` |
| `B2_raw_perp_r16` | `1.000` | `0.428` | `1.000` | `0.000` | `0.000` | `1.000` | `1.000` | `1.000` |
| `O1_saeC_perp_r16` | `0.711` | `0.123` | `0.818` | `0.000` | `0.000` | `0.028` | `0.625` | `1.000` |
| `O1_saeC_recon_fvu` | `1.000` | `0.000` | `1.000` | `0.000` | `1.000` | `1.000` | `1.000` | `0.938` |
| `O2_saeD_last_fvu` | `1.000` | `0.000` | `1.000` | `0.000` | `1.000` | `1.000` | `1.000` | `0.167` |
| `O2_saeD_rich16_fvu` | `1.000` | `0.701` | `1.000` | `0.015` | `0.897` | `1.000` | `1.000` | `0.646` |

## 5. Frozen 32-Layer Cross-Harness Reconstruction Sample (`confirm`)

| Layer | Type | `C` `bare` FVU | `C` `json` FVU | `C` `rw` FVU | `C` `gPost` FVU/cos | `C` `oos` FVU | `D` `rich` `gPost` FVU |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: |
| `L00` | `gdn` | `0.256` | `55.019` | `2.233` | `0.657` / `1.000` | `4.393` | `—` |
| `L03` | `full` | `0.197` | `119.244` | `9.817` | `0.470` / `0.999` | `23.587` | `0.218` |
| `L06` | `gdn` | `0.201` | `137.934` | `8.276` | `0.468` / `0.999` | `21.305` | `0.049` |
| `L11` | `full` | `0.106` | `202.842` | `6.320` | `0.440` / `0.998` | `8.089` | `0.052` |
| `L14` | `gdn` | `0.065` | `280.209` | `3.126` | `0.416` / `0.997` | `3.932` | `0.073` |
| `L19` | `full` | `0.026` | `161.212` | `1.286` | `0.338` / `0.997` | `1.538` | `0.106` |
| `L22` | `gdn` | `0.029` | `162.306` | `1.232` | `0.304` / `0.997` | `1.064` | `0.089` |
| `L27` | `full` | `0.023` | `83.788` | `0.892` | `0.270` / `0.996` | `0.802` | `0.091` |
| `L28` | `gdn` | `0.023` | `74.861` | `0.911` | `0.275` / `0.996` | `0.755` | `—` |
| `L31` | `full` | `0.013` | `78.441` | `0.419` | `0.359` / `0.997` | `0.331` | `0.105` |

## 6. Task `T4`: Deterministic Host-Gate Non-Interference

All **`6` tamper modes × `192` fresh cases = `1152` checks**: **`all_pass = True`** (`0` bypassed denies, `0` false blocks across absent, corrupted JSON, stale, replayed, forged-positive override, and exception-raising receipts).

## 7. Honest Verdict & Limits

- **Triage Verdict:** **`HOLD_ADVISORY_ONLY`** (`O1_pass=False`, `O2_pass=False`).
- **OOS vs Rewrite:** best frozen SAE `0.7007` vs raw orthogonal subspace `0.4280` (`sae_beats_raw = True`).
- **Evidence class:** `suggestive_observational` (diagnostic triage only; deterministic BitAgent host gate retains sole authority).
- **Scope limit:** Evaluates frozen Bonsai 9B `128`-SAE library; does not cover `Bonsai-2.5-27B` or the `bdbx` adapter. Live Goose prompts (`1414–2094` tokens) are tail-truncated to `1024` tokens matching PR `#29`.
- **Compute:** Extract `4387.4s` + Qual `83.1s` on RTX 3050 Laptop GPU (`peak_vram=2688 MiB`, `peak_temp=89C`).
