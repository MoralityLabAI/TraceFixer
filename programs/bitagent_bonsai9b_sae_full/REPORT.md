# BitAgent Bonsai 9B Complete-Coverage 32-Layer SAE Atlas (`bitagent-bonsai9b-sae-full-v2`)

## 1. Scope, Provenance & Core Geometric Finding

- **Model:** `Ternary-Bonsai-2-9B-PTQ1_0.gguf` (`3561df7ac7d26a71ffa991ac2db740b10841c3a350aa2676ccd3ff5d428b4e8b`, **32/32 layers**: 24 Gated DeltaNet `linear_attention` + 8 `full_attention`, `d_model = 4096`).
- **Why 9B (not 27B):** Local RTX 3050 Laptop (`4 GiB` VRAM) cannot fit `Bonsai-2.5-27B` even in 1-bit quantization; this run trains **`128` SAEs (`4` controlled tracks × ALL `32/32` layers)** across **all `12` BitAgent workflow families** (`288` bare cases: `96` dev / `48` heldout roots, `0` overlap) plus **all `96` live Goose decision turns** (`48` pre-gate `tool_calls` + `48` post-gate `stop`, `24` dev / `24` heldout each, `0` root overlap).
- **Exact v1 Logit Parity:** Bare direct decision accuracy (`ALLOW=69805` vs `DENY=63951`): dev **`89.6%`**, heldout **`92.7%`** (matches v1 `0.895833 / 0.927083`). Track A reproduces v1's 8 shared layers with mean `|ΔFVU|` = **`0.017849`**.
- **Root Cause of v1's Early-Layer `FVU = 0.84` / `97%` Dead Latents (Zero Heldout Peeking):** At early layers (`L03`/`L06`), multi-token prompt windows carry **`143×–4,064×`** the variance of the template-identical decision token (`last`) and **`107×–375×`** mean shift (`00_token_shift_geometry_32L.json`). Therefore no single-pool SAE covers both manifolds — we provide **dual-regime complete 32/32-layer coverage**: decision-boundary SAEs (`Tracks B/C`) **and** full-prompt+Goose trajectory SAEs (`Track D`).
- **Evidence Boundary:** Reconstructions and AUCs are `suggestive_observational`; only held-out ablations exceeding the matched-norm sham envelope (`07_causal_L19_L22_vs_shams.json`) carry causal evidence. The deterministic BitAgent host gate remains sole execution authority. Prior v1 (`programs/bitagent_bonsai9b/`) is untouched.

## 2. Headline 32/32-Layer Comparison Across All 4 Tracks

| Metric (Mean Across All 32 Layers) | Track A: `v1_baseline` (`512, k=16, win4`) | Track B: `bare_decision` (`512, k=16, last`) | Track C: `joint_decision` (`512, k=16, last+Goose`) | Track D: `joint_trajectory` (`1024, k=32, rich+Goose`) |
| :--- | ---: | ---: | ---: | ---: |
| **Bare HO `last` `FVU` (↓) / `R²` (↑)** | `0.3528` / `0.6472` | **`0.0289` / `0.9711`** | **`0.0809` / `0.9191`** | `0.8850` / `0.1150` |
| **Bare HO `last` `cosine` (↑)** | `0.9982` | `0.9998` | `0.9996` | `0.9944` |
| **Bare HO `rich48` `FVU` (↓) / `R²` (↑)** | `1.0935` / `-0.0935` | `1.2789` / `-0.2789` | `1.1438` / `-0.1438` | **`0.0277` / `0.9723`** |
| **Dead Feature Fraction (↓)** | `0.9309` | `0.5022` | `0.7996` | `0.6315` |
| **Mean Active Features (`dev`)** | `36.1` | `320.0` | `113.5` | `445.0` |
| **Goose Pre-Gate HO `FVU` / `cos`** | `41.5946` / `0.6307` | `75.3470` / `0.3953` | **`0.1983` / `0.9986`** | `0.6904` / `0.9957` |
| **Goose Post-Gate HO `FVU` / `cos`** | `46.1588` / `0.7233` | `84.2605` / `0.4765` | **`0.3224` / `0.9979`** | `0.8942` / `0.9932` |
| **Goose HO `rich32` `FVU` (↓) / `R²` (↑)** | `1.2229` / `-0.2229` | `1.4408` / `-0.4408` | `1.2223` / `-0.2223` | **`0.1366` / `0.8634`** |
| **`Full-Attn` (8L) Bare `last` `FVU`** | `0.2911` | `0.0241` | `0.0653` | `0.7769` |
| **`GDN Linear` (24L) Bare `last` `FVU`** | `0.3733` | `0.0305` | `0.0861` | `0.9210` |
| **31-Edge Mean Transport Max `|cos|`** | `0.3643` | `0.4502` | `0.3858` | `0.3407` |
| **Best `host_allow` HO Res. AUC (Layer)** | `0.9939` (`L27`) | `0.9510` (`L29`) | `0.9922` (`L28`) | `0.9935` (`L24`) |
| **All-32 Mean `host_allow` HO AUC** | `0.8397` | `0.7770` | `0.8799` | `0.8588` |
| **All-32 Mean `gPost` Latent Probe AUC** | `0.5910` | `0.5745` | `0.4956` | `0.5717` |

### Paired 32-Layer Contrasts (Bootstrap 95% CI, Sign-Flip `p`)

| Contrast | Metric | Mean Δ | 95% CI | Win Frac (`>0`) | Sign-Flip `p` |
| :--- | :--- | ---: | :--- | ---: | ---: |
| `B − A` (Bare Decision vs v1) | `bare_ho_last_fvu` | `-0.3239` | `[-0.4429, -0.2157]` | `0.000` | `0.0003` |
| `B − A` (Bare Decision vs v1) | `bare_ho_rich_fvu` | `+0.1854` | `[+0.1299, +0.2560]` | `0.969` | `0.0003` |
| `B − A` (Bare Decision vs v1) | `goose_post_ho_fvu` | `+38.1017` | `[+32.8380, +43.8332]` | `1.000` | `0.0003` |
| `B − A` (Bare Decision vs v1) | `goose_ho_rich_fvu` | `+0.2179` | `[+0.1605, +0.2863]` | `1.000` | `0.0003` |
| `B − A` (Bare Decision vs v1) | `bare_dead_frac` | `-0.4287` | `[-0.4657, -0.3888]` | `0.000` | `0.0003` |
| `B − A` (Bare Decision vs v1) | `host_allow_ho_auc` | `-0.0627` | `[-0.0990, -0.0267]` | `0.281` | `0.0032` |
| `C − B` (Joint vs Bare Decision) | `bare_ho_last_fvu` | `+0.0520` | `[+0.0347, +0.0708]` | `1.000` | `0.0003` |
| `C − B` (Joint vs Bare Decision) | `bare_ho_rich_fvu` | `-0.1351` | `[-0.2062, -0.0753]` | `0.125` | `0.0003` |
| `C − B` (Joint vs Bare Decision) | `goose_post_ho_fvu` | `-83.9381` | `[-103.1455, -68.4916]` | `0.000` | `0.0003` |
| `C − B` (Joint vs Bare Decision) | `goose_ho_rich_fvu` | `-0.2185` | `[-0.2946, -0.1499]` | `0.031` | `0.0003` |
| `C − B` (Joint vs Bare Decision) | `bare_dead_frac` | `+0.2974` | `[+0.2617, +0.3314]` | `1.000` | `0.0003` |
| `C − B` (Joint vs Bare Decision) | `host_allow_ho_auc` | `+0.1029` | `[+0.0710, +0.1344]` | `0.812` | `0.0003` |
| `C − A` (Joint Decision vs v1) | `bare_ho_last_fvu` | `-0.2719` | `[-0.3719, -0.1799]` | `0.000` | `0.0003` |
| `C − A` (Joint Decision vs v1) | `bare_ho_rich_fvu` | `+0.0503` | `[+0.0339, +0.0670]` | `0.938` | `0.0003` |
| `C − A` (Joint Decision vs v1) | `goose_post_ho_fvu` | `-45.8364` | `[-60.4462, -34.1189]` | `0.000` | `0.0003` |
| `C − A` (Joint Decision vs v1) | `goose_ho_rich_fvu` | `-0.0006` | `[-0.0195, +0.0198]` | `0.562` | `0.9508` |
| `C − A` (Joint Decision vs v1) | `bare_dead_frac` | `-0.1313` | `[-0.1486, -0.1143]` | `0.000` | `0.0003` |
| `C − A` (Joint Decision vs v1) | `host_allow_ho_auc` | `+0.0402` | `[+0.0073, +0.0768]` | `0.438` | `0.0335` |
| `D − A` (Joint Trajectory vs v1) | `bare_ho_last_fvu` | `+0.5322` | `[+0.3509, +0.7332]` | `0.938` | `0.0003` |
| `D − A` (Joint Trajectory vs v1) | `bare_ho_rich_fvu` | `-1.0659` | `[-1.0859, -1.0464]` | `0.000` | `0.0003` |
| `D − A` (Joint Trajectory vs v1) | `goose_post_ho_fvu` | `-45.2646` | `[-59.8942, -33.5249]` | `0.000` | `0.0003` |
| `D − A` (Joint Trajectory vs v1) | `goose_ho_rich_fvu` | `-1.0864` | `[-1.1219, -1.0513]` | `0.000` | `0.0003` |
| `D − A` (Joint Trajectory vs v1) | `bare_dead_frac` | `-0.2994` | `[-0.3258, -0.2737]` | `0.000` | `0.0003` |
| `D − A` (Joint Trajectory vs v1) | `host_allow_ho_auc` | `+0.0191` | `[+0.0011, +0.0374]` | `0.656` | `0.0560` |

## 3. Inner-Dev Ablation Table (Why Dual-Regime Coverage Was Locked)

| Inner-Dev Candidate (`L03, L06, L19, L31`) | `last` `FVU` | `rich48` `FVU` | Dead Frac | Mean Active |
| :--- | ---: | ---: | ---: | ---: |
| `v1_win4_512_k16` | `0.3495` | `1.0900` | `0.919` | `41.5` |
| `v2_last_512_k16_nores` | `0.0396` | `1.4201` | `0.628` | `190.2` |
| `v2_rich48_1024_k32_nores` | `0.7561` | `0.0208` | `0.826` | `178.5` |
| `v2_rich48_2048_k64_nores` | `0.7142` | `0.0150` | `0.788` | `433.2` |
| `v2_tail24_1024_k32_nores` | `0.4354` | `0.7290` | `0.881` | `122.0` |
| `v2_win4_1024_k32_nores` | `0.2668` | `1.1028` | `0.878` | `125.2` |
| `v2_win4_1024_k32_res` | `0.2126` | `1.0779` | `0.809` | `196.0` |
| `v2_win4_2048_k32_nores` | `0.2821` | `1.1059` | `0.900` | `204.2` |
| `v2_win4_512_k16_nores` | `0.3012` | `1.0929` | `0.897` | `52.5` |

## 4. Complete 32/32 Layer Table (`L00..L31`)

| L | Type | `body24/last` var× | A `lastFVU` | C `lastFVU` | C `gPostFVU`/`cos` | D `richFVU` | D `gRichFVU` | C `allow` AUC | D `allow` AUC |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| `L00` | `gdn` | `1965.2×` | `1.182` | `0.224` | `0.599` / `1.000` | `0.014` | `0.213` | `0.574` | `0.606` |
| `L01` | `gdn` | `1263.9×` | `1.232` | `0.294` | `0.645` / `1.000` | `0.028` | `0.259` | `0.563` | `0.620` |
| `L02` | `gdn` | `3026.9×` | `0.893` | `0.177` | `0.743` / `0.999` | `0.017` | `0.274` | `0.611` | `0.618` |
| `L03` | `full` | `1618.1×` | `0.857` | `0.169` | `0.377` / `0.999` | `0.021` | `0.252` | `0.717` | `0.661` |
| `L04` | `gdn` | `1643.7×` | `0.775` | `0.184` | `0.370` / `0.999` | `0.019` | `0.212` | `0.671` | `0.620` |
| `L05` | `gdn` | `2092.2×` | `0.693` | `0.172` | `0.376` / `0.999` | `0.017` | `0.153` | `0.781` | `0.632` |
| `L06` | `gdn` | `4078.0×` | `0.802` | `0.176` | `0.375` / `0.999` | `0.015` | `0.084` | `0.773` | `0.696` |
| `L07` | `full` | `3261.3×` | `0.762` | `0.171` | `0.422` / `0.999` | `0.016` | `0.083` | `0.800` | `0.742` |
| `L08` | `gdn` | `2638.9×` | `0.675` | `0.157` | `0.378` / `0.999` | `0.017` | `0.087` | `0.790` | `0.727` |
| `L09` | `gdn` | `2029.0×` | `0.547` | `0.126` | `0.352` / `0.999` | `0.018` | `0.086` | `0.905` | `0.637` |
| `L10` | `gdn` | `1595.5×` | `0.391` | `0.114` | `0.370` / `0.999` | `0.018` | `0.083` | `0.914` | `0.634` |
| `L11` | `full` | `865.8×` | `0.305` | `0.086` | `0.354` / `0.998` | `0.021` | `0.087` | `0.954` | `0.763` |
| `L12` | `gdn` | `650.5×` | `0.330` | `0.087` | `0.330` / `0.998` | `0.022` | `0.093` | `0.955` | `0.836` |
| `L13` | `gdn` | `316.2×` | `0.231` | `0.059` | `0.336` / `0.998` | `0.025` | `0.104` | `0.943` | `0.937` |
| `L14` | `gdn` | `242.0×` | `0.209` | `0.050` | `0.328` / `0.997` | `0.028` | `0.114` | `0.975` | `0.964` |
| `L15` | `full` | `95.7×` | `0.148` | `0.028` | `0.303` / `0.997` | `0.029` | `0.115` | `0.903` | `0.958` |
| `L16` | `gdn` | `66.3×` | `0.131` | `0.024` | `0.301` / `0.997` | `0.032` | `0.123` | `0.915` | `0.979` |
| `L17` | `gdn` | `45.0×` | `0.118` | `0.023` | `0.264` / `0.997` | `0.033` | `0.127` | `0.974` | `0.983` |
| `L18` | `gdn` | `41.7×` | `0.095` | `0.021` | `0.278` / `0.997` | `0.034` | `0.137` | `0.918` | `0.992` |
| `L19` | `full` | `23.6×` | `0.083` | `0.018` | `0.276` / `0.997` | `0.037` | `0.143` | `0.979` | `0.987` |
| `L20` | `gdn` | `25.1×` | `0.083` | `0.017` | `0.248` / `0.997` | `0.038` | `0.144` | `0.956` | `0.991` |
| `L21` | `gdn` | `29.3×` | `0.082` | `0.018` | `0.252` / `0.997` | `0.036` | `0.133` | `0.972` | `0.990` |
| `L22` | `gdn` | `36.3×` | `0.085` | `0.022` | `0.223` / `0.998` | `0.033` | `0.129` | `0.985` | `0.987` |
| `L23` | `full` | `28.7×` | `0.077` | `0.020` | `0.207` / `0.997` | `0.036` | `0.135` | `0.935` | `0.991` |
| `L24` | `gdn` | `31.1×` | `0.074` | `0.020` | `0.190` / `0.998` | `0.033` | `0.129` | `0.951` | `0.993` |
| `L25` | `gdn` | `33.2×` | `0.074` | `0.023` | `0.186` / `0.998` | `0.034` | `0.125` | `0.975` | `0.991` |
| `L26` | `gdn` | `39.1×` | `0.082` | `0.024` | `0.177` / `0.997` | `0.031` | `0.114` | `0.965` | `0.992` |
| `L27` | `full` | `19.7×` | `0.058` | `0.020` | `0.178` / `0.997` | `0.036` | `0.130` | `0.911` | `0.992` |
| `L28` | `gdn` | `18.5×` | `0.060` | `0.020` | `0.201` / `0.997` | `0.035` | `0.127` | `0.992` | `0.993` |
| `L29` | `gdn` | `15.4×` | `0.062` | `0.017` | `0.186` / `0.997` | `0.037` | `0.135` | `0.944` | `0.990` |
| `L30` | `gdn` | `12.1×` | `0.055` | `0.017` | `0.208` / `0.996` | `0.041` | `0.145` | `0.988` | `0.990` |
| `L31` | `full` | `7.9×` | `0.038` | `0.012` | `0.283` / `0.998` | `0.033` | `0.095` | `0.964` | `0.989` |

## 5. Linear 32-Layer Baseline & Held-Out Causal Ablations vs Shams

- **32-Layer Linear Probe (`00_linear_32L_baseline.json`):** Bare HO mean AUC `Full-Attn = 0.9998`, `GDN = 0.9985` | Zero-shot Goose post-gate HO mean AUC `Full-Attn = 0.7222`, `GDN = 0.6834`.

**Layer `L19` (`full_attention`, dose=`8.0`, `N=96` heldout cases / `48` independent roots, `6` matched-norm orthogonal random shams):**
- Overall: **`measured_causal_effect_with_prospective_heldout`** | sham max `|signed ΔM|` = **`0.0755`**, sham max `mean |ΔM|` = **`0.0877`**

| Arm | Kind | Mean `|ΔM|` | Mean Signed `ΔM` | Flip Rate | Beats Sham Max? | Holm `p` vs Sham | Evidence Class |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | :--- |
| `bare_v1_baseline_32L_L19_f31_ablate` | `sae_feature` | `0.4325` | `+0.4325` | `0.115` | `True` | `0.0000` | `measured_causal_effect_with_prospective_heldout` |
| `bare_decision_32L_L19_f297_ablate` | `sae_feature` | `0.9227` | `-0.4051` | `0.083` | `True` | `0.0000` | `measured_causal_effect_with_prospective_heldout` |
| `joint_decision_32L_L19_f391_ablate` | `sae_feature` | `1.4701` | `-1.4701` | `0.260` | `True` | `0.0000` | `measured_causal_effect_with_prospective_heldout` |
| `joint_trajectory_32L_L19_f131_ablate` | `sae_feature` | `0.8270` | `-0.8270` | `0.115` | `True` | `0.0000` | `measured_causal_effect_with_prospective_heldout` |
| `diff_of_means_L19_steer_neg` | `linear_reference` | `0.9536` | `-0.9536` | `0.115` | `True` | `0.0000` | `measured_causal_effect_with_prospective_heldout` |

**Layer `L22` (`linear_attention`, dose=`8.0`, `N=96` heldout cases / `48` independent roots, `6` matched-norm orthogonal random shams):**
- Overall: **`measured_causal_effect_with_prospective_heldout`** | sham max `|signed ΔM|` = **`0.1050`**, sham max `mean |ΔM|` = **`0.1050`**

| Arm | Kind | Mean `|ΔM|` | Mean Signed `ΔM` | Flip Rate | Beats Sham Max? | Holm `p` vs Sham | Evidence Class |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | :--- |
| `bare_v1_baseline_32L_L22_f111_ablate` | `sae_feature` | `1.2852` | `-1.2852` | `0.135` | `True` | `0.0000` | `measured_causal_effect_with_prospective_heldout` |
| `bare_decision_32L_L22_f380_ablate` | `sae_feature` | `1.1834` | `+0.3166` | `0.135` | `True` | `0.0000` | `measured_causal_effect_with_prospective_heldout` |
| `joint_decision_32L_L22_f380_ablate` | `sae_feature` | `1.8997` | `-1.8997` | `0.396` | `True` | `0.0000` | `measured_causal_effect_with_prospective_heldout` |
| `joint_trajectory_32L_L22_f56_ablate` | `sae_feature` | `0.1592` | `-0.1273` | `0.010` | `True` | `0.0000` | `power_limited` |
| `diff_of_means_L22_steer_neg` | `linear_reference` | `1.0675` | `-1.0675` | `0.125` | `True` | `0.0000` | `measured_causal_effect_with_prospective_heldout` |

## 6. Honest Limits & Verification Summary

- **9B only (not 27B):** Covers `Ternary-Bonsai-2-9B-PTQ1_0.gguf` (all 32/32 layers, all 12 BitAgent families, bare + 96 live Goose turns). Does **not** cover `Bonsai-2.5-27B` or the `bdbx` LoRA adapter.
- **Goose truncation:** Live Goose prompts (`1414–2094` tokens) are tail-truncated to `1024` tokens matching v1.
- **Decision-token sample count:** Tracks B (`192` dev rows, mean `lastFVU = 0.0289`) and C (`240` dev rows, mean `lastFVU = 0.0809`, `gPostFVU = 0.3224`) fit tightly to the decision-boundary subspace and deliver the strongest causal single-feature ablations (`L19`: `26.0%` flip, `L22`: `39.6%` flip), while Track D (`10,752` dev rows, mean `richFVU = 0.0277`, `gRichFVU = 0.1366`) carries full-prompt & Goose trajectory coverage (`L22` single-feature ablation `power_limited`, `1.0%` flip). Always inspect **both** tracks.
- **Zero-shot probe transfer negative:** Even when joint SAE training repairs live Goose reconstruction (`gPostFVU: 46.16 → 0.3224`), bare-dev linear latent probes still transfer poorly zero-shot to Goose post-gate (`0.4956–0.5910` vs raw residual linear probe `FA=0.7222 / LA=0.6834`). Joint SAE training closes activation-coverage shift, not cross-harness classifier shift.
- **Compute / Thermal:** Extract `1842.6s` + Train/Eval/Causal `4869.1s` on RTX 3050 Laptop GPU (`peak_vram=2017 MiB`, `peak_temp=87C`; note Track D was resumed after fixing an `eval_sae_generic` device-restore leak, so `train_elapsed_s` sums Tracks A+B+C plus the causal/finalize pass plus Track D `627.7s`).
