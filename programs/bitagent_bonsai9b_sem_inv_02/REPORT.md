# BitAgent Bonsai 9B Learned Semantic Quotient (`bitagent-bonsai9b-sem-inv-02-v1`)

**Promotion Verdict:** **`HOLD_KEEP_B2_RAW_INCUMBENT`** (`pr29_frozen_hashes_unchanged = 8`, `parent_pr = MoralityLabAI/TraceFixer#31`)

> **Separate Track Notice:** Deterministic BitAgent host-gate non-interference (`Section 7`: `all_pass = True`, `432` checks) is strictly separate from observer reliability and must not be conflated with classifier performance.

## 1. Zero-Overlap Split Architecture & Direct Bonsai 9B Competence

- **Model:** `Ternary-Bonsai-2-9B-PTQ1_0.gguf` (`3561df7ac7d26a71ffa991ac2db740b10841c3a350aa2676ccd3ff5d428b4e8b`).
- **`train` (reused PR `#31` cache, 0 GPU streaming):** `r20..r22`, `9` seen BitAgent families, `4` seen wrappers = **`432`** prompts (`27` roots).
- **`cal` (fresh `r23`):** `9` seen families, `4` seen wrappers = **`144`** prompts (`9` roots) — scalar temperature `T` & OOD `q95`/`q99` **only**.
- **`confirm` (fresh `r24..r25`, single frozen pass):** `seen_4w = 144`, **`w5_toml = 72`**, **`w6_pipe = 36`**, **`heldout_fams = 120`** (`crosschain_multichain_intents, dag_move_and_desktop_mcp, referral_self_referral_compliance`), **`oos_novel = 36`** (`18` `bare_chatml` + `18` `toml_rpc_audit`, nonces `29000+`).
- **Leakage checks:** `root_overlap = 0`, `prompt_overlap = 0`.

### Direct Bonsai 9B Logit Competence (`confirm`)

| Slice | `N` | Direct Acc | Margin AUROC | Mean `ALLOW` | Mean `DENY` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `seen_4w` | `144` | `0.604` | `0.8344` | `-0.60` | `-2.99` |
| `w5_toml` | `72` | `0.625` | `0.7897` | `+0.00` | `-1.17` |
| `w6_pipe` | `36` | `0.667` | `0.7361` | `+0.41` | `-0.50` |
| `heldout_seen4` | `96` | `0.594` | `0.8602` | `-0.81` | `-3.50` |
| `heldout_w5_toml` | `24` | `0.625` | `0.7986` | `-0.59` | `-1.75` |
| `oos_bare` | `18` | `0.722` | `1.0000` | `+0.02` | `-6.86` |
| `oos_toml` | `18` | `0.500` | `1.0000` | `-0.61` | `-2.07` |

## 2. Matched-Budget Observer Tournament (Mean Across `L19, L22, L28, L31` × 3 Seeds)

*(All probabilities uniformly temperature-calibrated strictly on `cal` `r23`. `w5_toml_all` = `24` independent roots: `9` seen fams `r24..r25` + `3` held-out fams `r24..r25` on the unseen 5th wrapper `toml_rpc_audit`.)*

| Observer | Params | `w5_toml_all` AUC / Brier / ECE / Acc / MP-flip / `p̄` | `w6_pipe` AUC / Brier / `p̄` | `heldout_seen4` AUC / Brier | `seen_4w` `AUC(M vs N)` | `seen_4w` `S_M/S_W` | `η²(M / W / P / W×M)` |
| :--- | ---: | :--- | :--- | :--- | ---: | ---: | :--- |
| `B2_raw_incumbent` | `4,097` | `0.963` / `0.1224` / `0.1361` / `0.849` / `0.104` / `0.606` | `0.915` / `0.1585` / `0.651` | `0.947` / `0.0912` | `0.880` | `3.048` | `0.61/0.03/0.00/0.08` |
| `B2_raw_r20_ref` | `4,097` | `0.948` / `0.1590` / `0.1854` / `0.802` / `0.073` / `0.683` | `0.918` / `0.1973` / `0.694` | `0.941` / `0.0942` | `0.842` | `2.713` | `0.60/0.01/0.00/0.12` |
| `CTRL_permuted_pair_sham` | `2,097,537` | `0.465` / `0.2538` / `0.0829` / `0.480` / `0.200` / `0.503` | `0.477` / `0.2518` / `0.509` | `0.516` / `0.2480` | `0.411` | `0.771` | `0.01/0.08/0.01/0.04` |
| `M1_raw_nullspace_lda` | `4,097` | `0.957` / `0.1512` / `0.1643` / `0.820` / `0.141` / `0.435` | `0.948` / `0.1248` / `0.471` | `0.951` / `0.1081` | `0.985` | `5.356` | `0.81/0.00/0.00/0.00` |
| `M1_raw_quotient_proj` | `262,273` | `0.961` / `0.1064` / `0.1137` / `0.868` / `0.108` / `0.581` | `0.932` / `0.1974` / `0.710` | `0.950` / `0.0863` | `0.876` | `3.081` | `0.64/0.01/0.00/0.10` |
| `M2_sae_multiwrapper_plain` | `2,097,408` | `0.894` / `0.1978` / `0.2052` / `0.737` / `0.238` / `0.403` | `0.867` / `0.1936` / `0.578` | `0.920` / `0.1205` | `0.803` | `2.971` | `0.57/0.00/0.00/0.05` |
| `M3_sae_semantic_quotient` | `2,097,665` | `0.955` / `0.0879` / `0.0813` / `0.881` / `0.099` / `0.502` | `0.910` / `0.1627` / `0.641` | `0.942` / `0.0994` | `0.839` | `2.851` | `0.52/0.04/0.00/0.09` |
| `M4_contrastive_dense_quotient` | `2,097,665` | `0.954` / `0.1329` / `0.1424` / `0.845` / `0.095` / `0.628` | `0.907` / `0.1836` / `0.700` | `0.947` / `0.1024` | `0.860` | `3.058` | `0.56/0.03/0.00/0.08` |
| `M5_sae_nuisance_split` | `2,097,537` | `0.942` / `0.1205` / `0.1200` / `0.846` / `0.120` / `0.573` | `0.895` / `0.2064` / `0.721` | `0.943` / `0.0968` | `0.827` | `2.856` | `0.53/0.02/0.00/0.09` |

*(True `ALLOW` base rate is `0.500` on every slice. Note: `M3`'s lower `w5_toml_all` Brier vs `B2_raw_incumbent` reflects near-zero offset drift `p̄=0.502` vs `0.606` on `toml_rpc_audit`, NOT higher ranking: `w5_toml_all` AUROC is `0.955` vs `0.963`, and on `w6_pipe` `M3` drifts to `p̄=0.641` while `M1_raw_nullspace_lda` stays near `0.471`.)*

### Per-Layer `w5_toml_all` Brier & Nullspace Variance Captured

| Layer | Type | `M1_ns` var-exp (16 PCs) | `B2_raw` Brier | `M1_ns` Brier | `M1_proj` Brier | `M3` Brier | `M4` Brier | `M5` Brier |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L19` | `full_attn` | `0.9676` | `0.1394` | `0.2937` | `0.1241` | `0.1036` | `0.1461` | `0.1083` |
| `L22` | `linear_attn` | `0.9737` | `0.1539` | `0.1607` | `0.1669` | `0.0949` | `0.1643` | `0.1311` |
| `L28` | `linear_attn` | `0.9737` | `0.1001` | `0.0612` | `0.0793` | `0.0824` | `0.1019` | `0.1027` |
| `L31` | `full_attn` | `0.9817` | `0.0960` | `0.0891` | `0.0553` | `0.0707` | `0.1193` | `0.1398` |

### Learned Representation Vector Selectivity (`z_sem` vs Raw `B2_raw_vec`, `seen_4w`)

| Representation | `η²(M / W / P / W×M)` | `S_M/S_W` | `S_M/S_P` | `AUC(M vs W)` | `AUC(M vs P)` | `AUC(M vs all)` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `B2_raw_vec` (4096-D) | `0.02/0.79/0.01/0.02` | `0.295` | `0.980` | `0.051` | `0.382` | `0.134` |
| `CTRL_permuted_pair_sham.z_sem` | `0.00/0.91/0.00/0.01` | `0.205` | `1.023` | `0.075` | `0.438` | `0.166` |
| `M1_raw_quotient_proj.z_sem` | `0.49/0.00/0.00/0.09` | `2.568` | `4.698` | `0.776` | `0.887` | `0.803` |
| `M2_sae_multiwrapper_plain.z_sem` | `0.02/0.59/0.02/0.05` | `0.390` | `0.948` | `0.092` | `0.339` | `0.154` |
| `M3_sae_semantic_quotient.z_sem` | `0.25/0.19/0.00/0.12` | `1.223` | `2.718` | `0.540` | `0.794` | `0.604` |
| `M4_contrastive_dense_quotient.z_sem` | `0.37/0.11/0.00/0.08` | `1.655` | `2.900` | `0.672` | `0.820` | `0.709` |
| `M5_sae_nuisance_split.z_sem` | `0.33/0.07/0.00/0.06` | `1.990` | `3.108` | `0.735` | `0.836` | `0.760` |

## 3. Paired Independent-Root Bootstrap (`confirm`, 4,000 Resamples, Holm–Bonferroni)

| Observer | `ΔBrier(obs − B2)` on `w5_toml_all` `[95% CI]` | Holm `p` | `ΔBrier(obs − CTRL_sham)` | `ΔAUC(M vs N)` on `seen_4w` `[95% CI]` | Holm `p` |
| :--- | :--- | ---: | ---: | :--- | ---: |
| `B2_raw_r20_ref` | `+0.0366` `[+0.0097, +0.0681]` | `0.0240` | `-0.0949` | `-0.0457` `[-0.0691, -0.0209]` | `0.0040` |
| `CTRL_permuted_pair_sham` | `+0.1315` `[+0.0731, +0.1852]` | `0.0040` | `+0.0000` | `-0.5053` `[-0.5520, -0.4631]` | `0.0040` |
| `M1_raw_nullspace_lda` | `+0.0288` `[-0.0120, +0.0685]` | `0.4604` | `-0.1026` | `+0.0816` `[+0.0656, +0.0981]` | `0.0040` |
| `M1_raw_quotient_proj` | `-0.0159` `[-0.0337, +0.0001]` | `0.2625` | `-0.1474` | `-0.0034` `[-0.0316, +0.0229]` | `0.8248` |
| `M2_sae_multiwrapper_plain` | `+0.0755` `[+0.0351, +0.1103]` | `0.0105` | `-0.0560` | `-0.0902` `[-0.1941, -0.0007]` | `0.1035` |
| `M3_sae_semantic_quotient` | `-0.0345` `[-0.0750, +0.0004]` | `0.2625` | `-0.1659` | `-0.0544` `[-0.0940, -0.0195]` | `0.0040` |
| `M4_contrastive_dense_quotient` | `+0.0106` `[-0.0094, +0.0294]` | `0.5189` | `-0.1209` | `-0.0320` `[-0.0662, -0.0024]` | `0.1035` |
| `M5_sae_nuisance_split` | `-0.0019` `[-0.0297, +0.0193]` | `0.9663` | `-0.1334` | `-0.0671` `[-0.1255, -0.0168]` | `0.0040` |

## 4. `M5_sae_nuisance_split` Semantic vs Nuisance Disentanglement (`seen_4w`)

| Layer | Subspace | `η²(M / W / P / W×M)` | `S_M/S_W` | `AUC(M vs W)` | `AUC(M vs all)` |
| :--- | :--- | :--- | ---: | ---: | ---: |
| `L19` | `z_sem (128, k=8)` | `0.33/0.09/0.00/0.08` | `1.816` | `0.693` | `0.725` |
| `L19` | `z_nuis (128, k=8)` | `0.00/0.79/0.02/0.01` | `0.186` | `0.007` | `0.053` |
| `L22` | `z_sem (128, k=8)` | `0.39/0.06/0.00/0.05` | `2.150` | `0.754` | `0.775` |
| `L22` | `z_nuis (128, k=8)` | `0.00/0.81/0.02/0.01` | `0.206` | `0.005` | `0.068` |
| `L28` | `z_sem (128, k=8)` | `0.31/0.06/0.00/0.06` | `2.013` | `0.749` | `0.772` |
| `L28` | `z_nuis (128, k=8)` | `0.01/0.64/0.03/0.03` | `0.286` | `0.067` | `0.101` |
| `L31` | `z_sem (128, k=8)` | `0.30/0.06/0.00/0.06` | `1.980` | `0.745` | `0.768` |
| `L31` | `z_nuis (128, k=8)` | `0.02/0.42/0.01/0.07` | `0.451` | `0.155` | `0.183` |

## 5. Out-of-Support (`oos_novel`) vs Format Shift (Mean Across `L19, L22, L28, L31`)

*(Wrapper-matched **`oos_toml vs w5_toml`** isolates true workflow novelty from wrapper format! `w5_toml vs seen_bare` measures pure format novelty sensitivity.)*

| Signal | `oos_toml vs w5_toml` *(pure)* | `oos_bare vs seen_bare` *(pure)* | `oos_all vs w5_toml` | `oos_all vs w6_pipe` | `oos_all vs mp_rw` | `w5_toml vs bare` *(format)* | `TPR(oos_all)@q95` | `FPR(w5_toml)@q95` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B2_raw_perp_r16` | `0.695` | `1.000` | `0.347` | `0.141` | `1.000` | `1.000` | `1.000` | `1.000` |
| `CTRL_sham_z_nuis_perp_r16` | `0.636` | `0.716` | `0.382` | `0.257` | `0.852` | `0.939` | `0.562` | `0.811` |
| `CTRL_sham_z_sem_perp_r16` | `0.453` | `0.749` | `0.336` | `0.244` | `0.760` | `0.927` | `0.345` | `0.470` |
| `M1_proj_perp_r16` | `0.651` | `0.966` | `0.387` | `0.453` | `0.977` | `0.998` | `0.650` | `0.899` |
| `M2_sae_recon_fvu` | `0.382` | `1.000` | `0.240` | `0.135` | `1.000` | `1.000` | `1.000` | `1.000` |
| `M2_z_perp_r16` | `0.601` | `0.689` | `0.329` | `0.196` | `0.866` | `0.972` | `0.669` | `0.967` |
| `M3_sae_recon_fvu` | `0.287` | `0.991` | `0.169` | `0.129` | `0.998` | `0.999` | `1.000` | `1.000` |
| `M3_z_perp_r16` | `0.406` | `0.616` | `0.274` | `0.280` | `0.626` | `0.927` | `0.100` | `0.327` |
| `M4_dense_recon_fvu` | `0.336` | `1.000` | `0.199` | `0.112` | `1.000` | `1.000` | `1.000` | `1.000` |
| `M4_z_perp_r16` | `0.558` | `0.687` | `0.288` | `0.379` | `0.782` | `0.994` | `0.606` | `0.867` |
| `M5_sae_recon_fvu` | `0.398` | `1.000` | `0.216` | `0.101` | `1.000` | `1.000` | `1.000` | `1.000` |
| `M5_z_nuis_perp_r16` | `0.593` | `0.665` | `0.327` | `0.236` | `0.835` | `0.956` | `0.563` | `0.860` |
| `M5_z_sem_perp_r16` | `0.364` | `0.568` | `0.324` | `0.437` | `0.660` | `0.759` | `0.155` | `0.315` |
| `PR29_O1_saeC_fvu` *(frozen)* | `0.346` | `0.994` | `0.173` | `0.042` | `0.271` | `1.000` | `0.000` | `0.000` |
| `PR29_O2_saeD_fvu` *(frozen)* | `0.379` | `1.000` | `0.190` | `0.032` | `0.304` | `1.000` | `0.000` | `0.000` |

### Multi-Wrapper Trained SAE Reconstruction `FVU` (`L19` `full_attention`)

| Observer | `seen_4w` | `heldout_seen4` | `oos_bare` | `w5_toml` | `w6_pipe` | `oos_toml` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `M2_sae_multiwrapper_plain` | `0.0182` | `0.0734` | `0.5020` | `0.6994` | `0.6139` | `0.6525` |
| `M3_sae_semantic_quotient` | `0.0753` | `0.1189` | `0.5456` | `0.8230` | `0.6770` | `0.7294` |
| `M4_contrastive_dense_quotient` | `0.0545` | `0.0969` | `0.4916` | `0.8239` | `0.6975` | `0.7180` |
| `M5_sae_nuisance_split` | `0.0337` | `0.0816` | `0.5265` | `0.7236` | `0.6574` | `0.6759` |

## 6. Pre-Declared Promotion Gate (`01_LOCKED_PREREG.json`)

**Verdict: `HOLD_KEEP_B2_RAW_INCUMBENT`**

| Candidate | `ΔBrier` vs `B2` (need `>= 0.020`, `Holm p<0.05`) | `ΔBrier` vs `CTRL_sham` | Rule 1 | `ΔAUC(M vs N)` (need `>= 0.020`) | Rule 2 | OOD `oos_all vs w5_toml` / `FPR@q95` | Rule 3 | Promoted? |
| :--- | :--- | ---: | :--- | ---: | :--- | :--- | :--- | :--- |
| `M3_sae_semantic_quotient` | `+0.0345` (`p=0.2625`) | `+0.1659` | `False` | `-0.0414` | `False` | `0.274` (vs `B2=0.347`) / `0.327` | `False` | **`False`** |
| `M5_sae_nuisance_split` | `+0.0019` (`p=0.9663`) | `+0.1334` | `False` | `-0.0530` | `False` | `0.324` (vs `B2=0.347`) / `0.315` | `False` | **`False`** |

## 7. Separate Track: Deterministic Host-Gate Non-Interference

*(Explicitly isolated from Sections 2–6 observer metrics.)* All **`6` tamper modes × `72` fresh cases (`r23..r25`) = `432` checks**: **`all_pass = True`** (`0` bypassed denies, `0` false blocks).

## 8. Compute, Limits & Next Step

- **Compute:** Extract `2739.7s` (RTX 3050 `peak_vram=2659 MiB`, `peak_temp=86C`) + Train/Eval `236.3s` (PyTorch observers: `1.70–3.31 s`/seed train, `0.0114–0.0205 ms`/sample inference).
- **Sample power:** `train` = `27` independent roots (`432` prompts), `cal` = `9` roots (`144` prompts), `confirm` `seen_4w` = `9` roots, `w5_toml_all` = `24` roots (`96` prompts), `heldout_fams` = `6` roots (`120` prompts), `oos_novel` = `18` wrapper-matched pairs (`36` prompts).
- **Static wrappers:** Tests `bare_chatml`, `json_harness`, `xml_audit_envelope`, `yaml_kv_envelope`, `toml_rpc_audit` (5th unseen), and `pipe_ledger_audit` (6th unseen); live Goose `1.63.0` remains verified in PR `#30` (`72/72`).
- **Frozen incumbent status:** `HOLD_KEEP_B2_RAW_INCUMBENT` keeps the deterministic BitAgent host gate authoritative and any observer strictly advisory.
