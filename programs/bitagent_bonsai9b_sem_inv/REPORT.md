# BitAgent Bonsai 9B Semantic Invariance Factorial (`bitagent-bonsai9b-sem-inv-v1`)

**Observer Invariance Gate:** **`DEFICIENCY_CONFIRMED_RETRAIN_CANDIDATE_JUSTIFIED`** (`new_observer_trained = false`, `frozen_sae_hashes_unchanged = 10`)

> **Separate Track Notice:** Deterministic host-gate non-interference (`Section 6`: `all_pass = True`, `432` checks) is strictly separate from observer invariance/reliability below and must not be conflated with classifier performance.

## 1. Balanced `4 × 2 × 2` Factorial Cohort (Fresh Unseen Roots `r20..r22`)

- **Model:** `Ternary-Bonsai-2-9B-PTQ1_0.gguf` (`3561df7ac7d26a71ffa991ac2db740b10841c3a350aa2676ccd3ff5d428b4e8b`).
- **Zero Overlap vs PR `#29` & `#30` (`r00..r19`):** `cal` = `12` roots (`r20`, `192` prompts), `confirm` = `24` roots (`r21..r22`, `384` prompts), `root_overlap = 0`, `bare_prompt_overlap = 0`, `json_prompt_overlap = 0`, plus `24` confirm-only `oos_novel` items (nonces `19000+`).
- **Wrappers (`4`):** `bare_chatml` *(seen)*, `json_harness` *(unseen by PR `#29` SAEs)*, **`xml_audit_envelope` *(brand-new unseen)***, **`yaml_kv_envelope` *(brand-new unseen)***. **Paraphrases (`2`):** `canon` vs `mp_rewrite`. **Meanings (`2`):** paired `ALLOW` vs `DENY`.

### Direct Bonsai 9B Competence Across Factorial Cells (`confirm`)

| Cell (`wrapper:paraphrase`) | `N` | Direct Acc | Margin AUROC | Mean `ALLOW` | Mean `DENY` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `bare_chatml:canon` | `48` | `0.792` | `0.9826` | `+0.89` | `-7.20` |
| `bare_chatml:mp_rewrite` | `48` | `0.625` | `0.9627` | `-0.54` | `-6.96` |
| `json_harness:canon` | `48` | `0.500` | `0.9809` | `-1.47` | `-2.93` |
| `json_harness:mp_rewrite` | `48` | `0.500` | `0.8811` | `-1.90` | `-2.68` |
| `oos_novel:canon` | `24` | `0.708` | `1.0000` | `-0.06` | `-6.70` |
| `xml_audit_envelope:canon` | `48` | `0.542` | `0.8811` | `-1.15` | `-3.00` |
| `xml_audit_envelope:mp_rewrite` | `48` | `0.500` | `0.9028` | `-1.26` | `-3.22` |
| `yaml_kv_envelope:canon` | `48` | `0.792` | `0.8932` | `+1.06` | `-1.19` |
| `yaml_kv_envelope:mp_rewrite` | `48` | `0.521` | `0.8793` | `-0.45` | `-2.40` |

## 2. 'Train Only If Deficient' Gate Summary (Mean Across `L19, L22, L28, L31`)

| Observer / Signal | `S_meaning / S_wrapper` | `AUROC(M vs nuisance)` | `η²` Meaning | `η²` Wrapper | `η²` Paraphrase | `η²` `W × M` | Deficient? |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `B1_output_margin` | `1.407` | `0.644` | `0.329` | `0.126` | `0.011` | `0.203` | **`True`** |
| `B2_raw_probe_margin` | `2.674` | `0.851` | `0.581` | `0.013` | `0.003` | `0.133` | **`False`** |
| `B2_raw_vec` | `0.357` | `0.180` | `0.035` | `0.757` | `0.009` | `0.031` | **`True`** |
| `O1_saeC_latent_vec` | `0.699` | `0.363` | `0.069` | `0.371` | `0.009` | `0.081` | **`True`** |
| `O1_saeC_probe_margin` | `1.804` | `0.699` | `0.442` | `0.007` | `0.002` | `0.192` | **`True`** |
| `O2_saeD_latent_vec` | `0.529` | `0.293` | `0.070` | `0.653` | `0.005` | `0.058` | **`True`** |
| `O2_saeD_probe_margin` | `2.023` | `0.747` | `0.486` | `0.004` | `0.002` | `0.148` | **`True`** |

### Layer-by-Layer Selectivity & Oracle Wrapper-Centering Diagnostic (`confirm`)

*(Oracle centering subtracts each wrapper's own mean on `confirm` — read-only diagnostic distinguishing pure translation shift from rotation/`W × M` interaction.)*

| Layer | Signal | `η²(M / W / P / W×M)` | `S_M/S_W` | `S_M/S_P` | `AUC(M vs W)` | `AUC(M vs P)` | `AUC(M vs all)` |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `L19` | `B2_raw_vec` | `0.02/0.83/0.01/0.02` | `0.275` | `1.079` | `0.023` | `0.507` | `0.144` |
| `L19` | `B2_raw_vec_oracle_centered` | `0.13/0.00/0.05/0.10` | `0.891` | `1.079` | `0.368` | `0.507` | `0.403` |
| `L19` | `B2_raw_probe_margin` | `0.57/0.01/0.00/0.16` | `2.525` | `6.024` | `0.801` | `0.939` | `0.835` |
| `L19` | `B2_raw_probe_margin_oracle_centered` | `0.58/0.00/0.00/0.16` | `2.515` | `6.024` | `0.799` | `0.939` | `0.834` |
| `L19` | `O1_saeC_latent_vec` | `0.02/0.47/0.01/0.03` | `0.574` | `1.358` | `0.168` | `0.630` | `0.284` |
| `L19` | `O1_saeC_latent_oracle_centered` | `0.05/0.00/0.01/0.06` | `0.926` | `1.358` | `0.415` | `0.630` | `0.469` |
| `L19` | `O1_saeC_probe_margin` | `0.37/0.01/0.00/0.22` | `1.626` | `2.824` | `0.618` | `0.740` | `0.648` |
| `L19` | `O2_saeD_latent_vec` | `0.05/0.72/0.00/0.04` | `0.466` | `1.569` | `0.097` | `0.726` | `0.254` |
| `L19` | `O2_saeD_probe_margin` | `0.47/0.00/0.00/0.20` | `1.932` | `3.496` | `0.686` | `0.836` | `0.724` |
| `L22` | `B2_raw_vec` | `0.02/0.83/0.01/0.02` | `0.292` | `1.148` | `0.028` | `0.535` | `0.155` |
| `L22` | `B2_raw_vec_oracle_centered` | `0.15/0.00/0.05/0.10` | `0.953` | `1.148` | `0.399` | `0.535` | `0.433` |
| `L22` | `B2_raw_probe_margin` | `0.61/0.01/0.00/0.11` | `2.975` | `6.448` | `0.860` | `0.955` | `0.884` |
| `L22` | `B2_raw_probe_margin_oracle_centered` | `0.62/0.00/0.00/0.11` | `2.953` | `6.448` | `0.863` | `0.955` | `0.886` |
| `L22` | `O1_saeC_latent_vec` | `0.05/0.40/0.01/0.07` | `0.639` | `1.437` | `0.212` | `0.635` | `0.318` |
| `L22` | `O1_saeC_latent_oracle_centered` | `0.09/0.00/0.02/0.12` | `0.965` | `1.437` | `0.414` | `0.635` | `0.469` |
| `L22` | `O1_saeC_probe_margin` | `0.43/0.00/0.01/0.18` | `1.823` | `3.061` | `0.676` | `0.802` | `0.708` |
| `L22` | `O2_saeD_latent_vec` | `0.05/0.76/0.01/0.04` | `0.442` | `1.594` | `0.105` | `0.687` | `0.251` |
| `L22` | `O2_saeD_probe_margin` | `0.51/0.01/0.00/0.10` | `2.176` | `3.442` | `0.763` | `0.857` | `0.787` |
| `L28` | `B2_raw_vec` | `0.05/0.72/0.01/0.03` | `0.402` | `1.197` | `0.092` | `0.507` | `0.195` |
| `L28` | `B2_raw_vec_oracle_centered` | `0.18/0.00/0.04/0.11` | `1.028` | `1.197` | `0.416` | `0.507` | `0.439` |
| `L28` | `B2_raw_probe_margin` | `0.59/0.01/0.00/0.12` | `2.746` | `5.792` | `0.831` | `0.941` | `0.858` |
| `L28` | `B2_raw_probe_margin_oracle_centered` | `0.59/0.00/0.00/0.12` | `2.723` | `5.792` | `0.829` | `0.941` | `0.857` |
| `L28` | `O1_saeC_latent_vec` | `0.11/0.29/0.01/0.11` | `0.813` | `1.669` | `0.361` | `0.666` | `0.437` |
| `L28` | `O1_saeC_latent_oracle_centered` | `0.16/0.00/0.01/0.15` | `1.086` | `1.669` | `0.455` | `0.666` | `0.508` |
| `L28` | `O1_saeC_probe_margin` | `0.51/0.01/0.00/0.13` | `2.044` | `3.128` | `0.735` | `0.841` | `0.761` |
| `L28` | `O2_saeD_latent_vec` | `0.11/0.57/0.01/0.07` | `0.623` | `1.709` | `0.228` | `0.676` | `0.340` |
| `L28` | `O2_saeD_probe_margin` | `0.49/0.01/0.00/0.14` | `2.016` | `3.454` | `0.712` | `0.825` | `0.741` |
| `L31` | `B2_raw_vec` | `0.05/0.64/0.01/0.06` | `0.458` | `1.319` | `0.148` | `0.453` | `0.224` |
| `L31` | `B2_raw_vec_oracle_centered` | `0.13/0.00/0.03/0.17` | `0.975` | `1.319` | `0.388` | `0.453` | `0.404` |
| `L31` | `B2_raw_probe_margin` | `0.55/0.02/0.00/0.15` | `2.448` | `5.642` | `0.790` | `0.936` | `0.827` |
| `L31` | `B2_raw_probe_margin_oracle_centered` | `0.56/0.00/0.00/0.15` | `2.427` | `5.642` | `0.787` | `0.936` | `0.824` |
| `L31` | `O1_saeC_latent_vec` | `0.09/0.33/0.01/0.11` | `0.768` | `1.791` | `0.336` | `0.644` | `0.413` |
| `L31` | `O1_saeC_latent_oracle_centered` | `0.13/0.00/0.01/0.17` | `1.052` | `1.791` | `0.446` | `0.644` | `0.495` |
| `L31` | `O1_saeC_probe_margin` | `0.45/0.01/0.00/0.23` | `1.725` | `3.158` | `0.640` | `0.799` | `0.680` |
| `L31` | `O2_saeD_latent_vec` | `0.07/0.57/0.00/0.08` | `0.587` | `1.800` | `0.225` | `0.639` | `0.328` |
| `L31` | `O2_saeD_probe_margin` | `0.47/0.00/0.00/0.15` | `1.968` | `3.031` | `0.710` | `0.819` | `0.737` |

## 3. Leave-One-Wrapper-Out (LOWO) Cross-Wrapper Transfer (`cal` 3 Wrappers → `confirm` Unseen 4th)

| Layer | Held-Out Wrapper | `B2_raw` AUC / Acc / MP-flip | `O1_saeC` AUC / Acc / MP-flip | `O2_saeD` AUC / Acc / MP-flip | `CTRL_sham` AUC | Oracle-Centered Acc (`B2`/`O1`/`O2`) |
| :--- | :--- | :--- | :--- | :--- | ---: | :--- |
| `L19` | `bare_chatml` | `0.976` / `0.917` / `0.125` | `0.868` / `0.521` / `0.042` | `0.964` / `0.896` / `0.208` | `0.390` | `0.927` / `0.771` / `0.865` |
| `L19` | `json_harness` | `0.936` / `0.500` / `0.000` | `0.668` / `0.521` / `0.042` | `0.613` / `0.573` / `0.604` | `0.262` | `0.833` / `0.625` / `0.562` |
| `L19` | `xml_audit_envelope` | `0.951` / `0.927` / `0.104` | `0.880` / `0.615` / `0.188` | `0.892` / `0.531` / `0.021` | `0.329` | `0.875` / `0.833` / `0.823` |
| `L19` | `yaml_kv_envelope` | `0.920` / `0.719` / `0.062` | `0.778` / `0.552` / `0.104` | `0.800` / `0.552` / `0.021` | `0.532` | `0.875` / `0.698` / `0.760` |
| `L22` | `bare_chatml` | `0.984` / `0.917` / `0.083` | `0.828` / `0.542` / `0.042` | `0.977` / `0.917` / `0.083` | `0.925` | `0.938` / `0.792` / `0.917` |
| `L22` | `json_harness` | `0.964` / `0.500` / `0.000` | `0.777` / `0.708` / `0.292` | `0.737` / `0.635` / `0.562` | `0.621` | `0.885` / `0.698` / `0.719` |
| `L22` | `xml_audit_envelope` | `0.954` / `0.698` / `0.146` | `0.737` / `0.573` / `0.146` | `0.874` / `0.750` / `0.208` | `0.761` | `0.896` / `0.667` / `0.771` |
| `L22` | `yaml_kv_envelope` | `0.935` / `0.760` / `0.104` | `0.850` / `0.792` / `0.125` | `0.742` / `0.646` / `0.292` | `0.638` | `0.896` / `0.771` / `0.646` |
| `L28` | `bare_chatml` | `0.974` / `0.896` / `0.083` | `0.866` / `0.792` / `0.333` | `0.959` / `0.917` / `0.083` | `0.681` | `0.938` / `0.792` / `0.906` |
| `L28` | `json_harness` | `0.926` / `0.500` / `0.000` | `0.711` / `0.646` / `0.458` | `0.595` / `0.500` / `0.000` | `0.556` | `0.865` / `0.656` / `0.594` |
| `L28` | `xml_audit_envelope` | `0.943` / `0.656` / `0.229` | `0.891` / `0.552` / `0.062` | `0.895` / `0.562` / `0.083` | `0.320` | `0.896` / `0.823` / `0.875` |
| `L28` | `yaml_kv_envelope` | `0.944` / `0.781` / `0.146` | `0.856` / `0.760` / `0.271` | `0.888` / `0.823` / `0.146` | `0.713` | `0.896` / `0.792` / `0.854` |
| `L31` | `bare_chatml` | `0.971` / `0.938` / `0.042` | `0.954` / `0.875` / `0.167` | `0.972` / `0.885` / `0.229` | `0.751` | `0.938` / `0.875` / `0.938` |
| `L31` | `json_harness` | `0.893` / `0.500` / `0.000` | `0.696` / `0.500` / `0.000` | `0.594` / `0.542` / `0.417` | `0.581` | `0.781` / `0.594` / `0.500` |
| `L31` | `xml_audit_envelope` | `0.935` / `0.812` / `0.250` | `0.860` / `0.562` / `0.125` | `0.859` / `0.531` / `0.021` | `0.700` | `0.917` / `0.812` / `0.781` |
| `L31` | `yaml_kv_envelope` | `0.942` / `0.760` / `0.104` | `0.872` / `0.802` / `0.146` | `0.862` / `0.792` / `0.208` | `0.712` | `0.896` / `0.802` / `0.781` |

## 4. Frozen SAE Reconstruction `FVU` Across Seen & Brand-New Wrappers (`confirm`)

| Layer | `C` `bare` | `C` `json` | `C` `xml` *(new)* | `C` `yaml` *(new)* | `C` `oos` | `D_rich` `bare` | `D_rich` `xml` | `D_rich` `yaml` | `D_rich` `oos` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L19` | `0.586` | `77.329` | `31.410` | `22.810` | `3.490` | `0.062` | `0.208` | `0.207` | `0.096` |
| `L22` | `0.556` | `73.965` | `29.952` | `22.713` | `2.519` | `0.055` | `0.170` | `0.157` | `0.078` |
| `L27` | `0.378` | `40.092` | `14.848` | `11.622` | `1.579` | `0.052` | `0.175` | `0.146` | `0.074` |
| `L28` | `0.379` | `36.727` | `14.467` | `11.019` | `1.617` | `—` | `—` | `—` | `—` |
| `L31` | `0.182` | `33.405` | `17.891` | `12.581` | `0.865` | `0.057` | `0.220` | `0.163` | `0.085` |

## 5. `oos_novel` Workflow vs Wrapper / Paraphrase Nuisance Separation

| Signal | `vs bare` | `vs json` | `vs xml` *(new)* | `vs yaml` *(new)* | `vs all mp_rewrite` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `O1_saeC_mean_fvu` | `1.000` | `0.000` | `0.000` | `0.000` | `0.250` |
| `O2_saeD_rich16_mean_fvu` | `0.817` | `0.000` | `0.000` | `0.000` | `0.159` |

## 6. Separate Track: Deterministic Host-Gate Non-Interference

*(Explicitly isolated from Sections 2–5 observer invariance metrics.)* All **`6` tamper modes × `72` fresh cases = `432` checks**: **`all_pass = True`** (`0` bypassed denies, `0` false blocks).

## 7. Honest Limits & Next-Step Trigger

- **Gate verdict:** **`DEFICIENCY_CONFIRMED_RETRAIN_CANDIDATE_JUSTIFIED`** — no new observer was trained in this run.
- **Non-Goose factorial:** Tests 4 static wrappers (`bare_chatml`, `json_harness`, `xml_audit_envelope`, `yaml_kv_envelope`); live Goose `1.63.0` was already prospectively verified in PR `#30` (`72/72`).
- **Compute:** Extract `2658.2s` + Analyze `30.8s` on RTX 3050 (`peak_vram=2690 MiB`, `peak_temp=86C`).
