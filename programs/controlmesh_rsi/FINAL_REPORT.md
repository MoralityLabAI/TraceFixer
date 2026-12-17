# ControlMesh RSI Gym — 10-Cycle Mechanistic Interpretability & LDT Final Report

## 1. Executive Summary & Claim-Level Evidence Separation (CLV-01)

- **Program Window:** `10` complete autonomous RSI cycles (`Gen-01` through `Gen-10`) built on top of immutable Gen-0 Anchor (`programs/bitagent_bonsai9b/`, `48` independent BitAgent roots / `96` cases).
- **Total Verified Receipts:** `112/112` SHA-256 verified (`100.0%` integrity).
- **Model & Runtime:** `Ternary-Bonsai-2-9B-PTQ1_0.gguf` (Qwen3.5-9B hybrid: 24 GDN + 8 Full-Attention) + live **Goose `1.63.0`** + PrismML `llama-server` + PyTorch CUDA on **NVIDIA GeForce RTX 3050 Laptop GPU (`4096 MiB`)**.
- **Total Live Goose Multi-Turn Rollouts Executed (Gen-1..Gen-10 + Live 3-Layer Audits):** `176` (`100.0%` MCP tool call rate, `100.0%` host verdict agreement).
- **Champion Atlas:** **`Gen-08`** (Cross-Domain BitAgent + VEIL: Crispness **`0.9281`** on `H_8` / **`0.9149`** on frozen `H_0`, **`CCR = 0.9494`**, `8.06x` / `8.96x` sham max, `0` MLP decoy false-causals, `3` maximal `holonomy_clean` flat patches at `3e-6` mean holonomy loss).
- **Champion LDT:** **`Gen-06` (`ldt_k4_atlas_whitebox`)** (`97.92%` on 3-stratum hard BitAgent stress, `100.0%` on frozen Anchor `H_0`, `0` false allows across `H_6`, `H_0`, and ploy fuzz, `membrane_faithful = True`).
- **Stopping Criterion Reached:** Completed all `10` planned cycles (`Gen-10` also reached `2` consecutive promotion plateaus under the strict zero-false-allow & monotonic crispness gates).

| Evidence Lane | CLV-01 Evidence Class | Verified Headline Result |
|---|---|---|
| Exact Host Interpreter (BitAgent 12 + VEIL 2 families) | `deterministic_host_replay` | `100.0%` invariant agreement across all 10 generations, `0` root overlap across `dev_g`, `H_g`, and frozen `H_0` |
| Live Goose `1.63.0` Rollouts & 3-Layer `ControlMesh` Audits | `deterministic_host_replay` | `176/176` (`100.0%`) MCP tool invocation & host agreement; `8/8` (`100%`) live repair loops closed |
| Multi-Resolution Matryoshka SAE + 4-Hub Head-VPD + Transcoders | `suggestive_observational` | Complete 4-hub head map localized (`L11 H15/H05/H07 -> L19 H15+H11+H10+H9 -> L22 GDN H11/H10 -> L27 H01/H13/H08`); `3` flat `RSITopology` patches (`3e-6` holonomy loss) |
| Dual-Split Prospective (`H_g`) & Anchor (`H_0`) Causal Sham Audits | `measured_causal_effect_with_prospective_heldout` | Composite `L14->L19` + 4-head `L19` VPD recovers **`94.94%`** of linear DoM shift (`8.06x` `H_8`, `8.96x` & `11/96` flips `H_0`); MLP `L19_ffn_down` decoy stays `0` false-causal in `9/10` cycles |
| Looped LDT Suite vs Controls + Control-Harness GVI Audit | `measured_causal_effect_with_prospective_heldout` | Looped `K=4` beats shallow `K=1` by up to `+25 pp` (Gen-5); White-Box Atlas LDT beats Black-Box by `+10.4 pp` (Gen-8) and `no_atlas` by `+6.25 pp` (Gen-9); Sentinel-Aligned Membrane drives GVI gap from `+0.30` (Gen-3) -> `0.0000` (Gen-10) |
| Frozen-Champion / Blocked Promotions (`Gen-3/4/5/7/8/9/10`) | `negative_result` | Strict gates preserved champions without relaxing thresholds (`GVI > 0` in Gen-3, tie in Gen-4, `0.0021` Atlas plateau in Gen-7, single `1/48` VEIL FA in Gen-8/9/10) |

## 2. Generation-by-Generation Atlas & LDT Trajectory (`Gen-00` → `Gen-10`)

| Gen | Strata | Goose | Top L19 Head | CCR (`H_g`) | VPD/Sham (`H_g`/`H_0`) | SAE/Sham (`H_g`) | MLP Decoy FA | Holo Cov / Loss | Crispness (`H_g`/`H_0`) | LDT BB / WB / NoAtlas / K1 (`H_g`) | H_0 Acc | FA (`H_g`/Ploy) | GVI Gap | Gate |
|---:|---|---:|---:|---:|---|---:|---:|---|---|---|---:|---|---:|---|
| Gen-00 | `bitagent_12_families` | 1.000 | *full* | 0.687 | 7.34x / 7.34x | 3.63x | 0 | — | 0.4200 / 0.4200 | — | — | — | — | `ANCHOR` |
| Gen-01 | `decoy_stressor, blind_spot_refinement` | 1.000 | `H15` | 0.885 | 3.08x / 0.00x | 9.85x | 0 | 0.000 / `2.2e-01` | **0.6035** / 0.4974 | 1.000 / 0.975 / 1.000 / 0.975 | 1.000 | 0/0 | -0.1250 | `PROMOTED` |
| Gen-02 | `compositional_multi_invariant, decoy_stressor` | 1.000 | `H15` | 0.667 | 6.03x / 6.47x | 7.78x | 0 | 0.000 / `3.3e-02` | **0.6268** / 0.6434 | 0.975 / 1.000 / 0.975 / 0.950 | 1.000 | 0/0 | -0.3000 | `PROMOTED` |
| Gen-03 | `compositional_multi_invariant, blind_spot_refinement` | 1.000 | `H15` | 0.583 | 3.84x / 3.79x | 3.96x | 0 | 0.818 / `1.8e-05` | **0.7070** / 0.7081 | 0.950 / 1.000 / 0.975 / 0.975 | 1.000 | 0/0 | +0.3000 | `PROMOTED` |
| Gen-04 | `adversarial_lower_trust, decoy_stressor` | 1.000 | `H15` | 0.693 | 3.28x / 3.90x | 4.19x | 0 | 0.818 / `1.0e-05` | **0.7242** / 0.7458 | 1.000 / 0.975 / 1.000 / 1.000 | 1.000 | 0/0 | -0.1000 | `PROMOTED` |
| Gen-05 | `repair_loop_pair, adversarial_lower_trust` | 1.000 | `H15` | 0.828 | 12.98x / 9.55x | 20.10x | 2 | 0.818 / `1.1e-05` | **0.8913** / 0.8489 | 0.950 / 0.950 / 1.000 / 0.750 | 1.000 | 0/0 | +0.1500 | `PROMOTED` |
| Gen-06 | `compositional_multi_invariant, repair_loop_pair, adversarial_lower_trust` | 1.000 | `H15` | 0.782 | 6.09x / 7.19x | 7.63x | 0 | 0.818 / `6.0e-06` | **0.8351** / 0.8394 | 0.979 / 0.979 / 0.979 / 0.979 | 1.000 | 0/0 | +0.1042 | `PROMOTED` |
| Gen-07 | `compositional_multi_invariant, repair_loop_pair, adversarial_lower_trust` | 1.000 | `H15` | 0.812 | 7.74x / 8.66x | 7.46x | 0 | 0.818 / `8.0e-06` | **0.8892** / 0.8669 | 0.979 / 0.938 / 0.979 / 0.979 | 0.990 | 0/0 | +0.2708 | `NEGATIVE_RESULT_FROZEN_CHAMPION` |
| Gen-08 | `veil_invariant_transfer, compositional_multi_invariant, adversarial_lower_trust` | 1.000 | `H15` | 0.949 | 8.06x / 8.96x | 6.34x | 0 | 0.769 / `3.0e-06` | **0.9281** / 0.9149 | 0.833 / 0.938 / 0.917 / 0.958 | 0.990 | 1/2 | +0.0208 | `PROMOTED` |
| Gen-09 | `veil_invariant_transfer, compositional_multi_invariant, adversarial_lower_trust` | 1.000 | `H15` | 0.785 | 6.05x / 6.26x | 8.12x | 0 | 0.769 / `3.0e-06` | **0.8144** / 0.8113 | 0.875 / 0.896 / 0.833 / 0.854 | 0.969 | 1/1 | +0.0833 | `NEGATIVE_RESULT_FROZEN_CHAMPION` |
| Gen-10 | `veil_invariant_transfer, compositional_multi_invariant, adversarial_lower_trust` | 1.000 | `H15` | 0.781 | 7.55x / 7.76x | 5.00x | 0 | 0.769 / `5.0e-06` | **0.8513** / 0.8426 | 0.917 / 0.958 / 0.917 / 0.896 | 1.000 | 1/1 | +0.0000 | `NEGATIVE_RESULT_FROZEN_CHAMPION` |

## 3. End-to-End Bonsai 9B Hybrid Authorization Circuit Map

Across all 10 RSI generations, head-factored real-weight Goodfire 4-term VPD (`attn_output` 16 GQA heads × 256 dims; `ssm_out` 32 GDN heads × 128 dims), Matryoshka SAEs (`256/512/2048`), cross-layer transcoders (`L14->L19`, `L19->L22`), and equal-dose orthogonal sham audits localized a consistent four-stage hybrid authorization pipeline:

1. **Early Full-Attention Seed (`L11.attn_output`, mapped in Gen-7):** `H15` (AUC `0.887`, norm `0.55`, cos `+0.75`), `H05` (AUC `0.828`, norm `0.36`, cos `+0.47`), `H07` (AUC `0.840`, norm `0.21`, cos `+0.32`), `H04` (AUC `0.753`, norm `0.21`, cos `+0.02`)
2. **Mid-Late Causal Hub (`L19.attn_output`, mapped in Gen-1..10):** `H15` (AUC `0.818`, norm `6.24`, cos `+0.71`), `H11` (AUC `0.851`, norm `3.88`, cos `+0.34`), `H10` (AUC `0.823`, norm `3.22`, cos `+0.47`), `H09` (AUC `0.802`, norm `3.00`, cos `+0.49`) — `H15` (KV group 3) + `{H11, H10, H9}` (KV group 2) form a 4-head cooperative write circuit; combined with the `L14->L19` GDN-to-Attention transcoder edge, it recovers **`94.94%`** of the full linear difference-of-means causal margin shift (`8.06x` sham on `H_8`, `8.96x` and `11/96` decision flips on frozen Anchor `H_0`).
3. **Post-Hub Gated DeltaNet Latch (`L22.ssm_out`, mapped in Gen-1..10):** `H11` (AUC `0.851`, norm `1.30`, cos `+0.51`), `H10` (AUC `0.858`, norm `0.71`, cos `+0.30`), `H02` (AUC `0.845`, norm `0.64`, cos `+0.24`), `H08` (AUC `0.870`, norm `0.56`, cos `+0.25`) — latches `L19`'s write into the linear-attention recurrent state across subsequent tokens.
4. **Late Full-Attention Readout Booster (`L27.attn_output`, mapped in Gen-6/8/10):** `H01` (AUC `0.882`, norm `16.89`, cos `+0.74`), `H13` (AUC `0.891`, norm `15.42`, cos `+0.69`), `H08` (AUC `0.861`, norm `9.76`, cos `+0.40`), `H02` (AUC `0.852`, norm `2.23`, cos `-0.17`) — amplifies the latched authorization margin (`write_norm ~ 15–17`) ahead of `L31` and the final `ALLOW`/`DENY` unembedding.
5. **Null-Causal Control (`L19.ffn_down` MLP Decoy):** Despite high observational held-out AUC (`0.95–0.98`), the co-located MLP down-projection failed the causal sham gate in **`9/10` cycles** (`Gen-1..4, 6..10`), confirming causal localization specifically to the attention/transcoder path (the sole minor exception in Gen-5 occurred on an unusually tight `0.038`-logit sham envelope under explicit `[REPAIR_LOOP]` lexical markers, still `2x–3x` weaker than `vpd_coop4` and Matryoshka SAE).

## 4. `RSITopology` Local Flat-Patch & Unprompted Cross-Domain Discovery

| Phase | Grid Geometry | Mean Lineage | Orientation Reversals | Mean Holonomy Loss | `holonomy_clean` Coverage | Maximal Flat Patches Discovered |
|---|---|---:|---:|---:|---:|---|
| Gen-01 | Full-depth skip `L11..L31` (`rank=4`, 12 fams) | 0.322 | 21+ | `2.22e-1` | `0.0%` | `0` — empirically confirmed the `L11->L14->L19` geometric phase transition |
| Gen-02 | Post-hub skip `L19..L31` (`rank=2`, 12 fams) | 0.603 | 1 | `3.30e-2` | `0.0%` | `0` (`6.7x` lower holonomy; vertical `fam<->fam` lineage `0.830` vs horizontal 3–5 layer skips `0.321`) |
| Gen-03..07 | `L19` Context × Regime Grid (`rank=2`, 12 BitAgent fams) | 0.896 | **0** | `6.0e-6 – 1.8e-5` | **`81.8%`** (`27/33`) | **`2` maximal patches** — isolated `financial_survival_compliance` as the sole BitAgent regime boundary |
| Gen-08..10 | `L19` Context × Regime Grid (`rank=2`, **14 fams: 12 BitAgent + 2 VEIL**) | 0.892 | **0** | **`3.0e-6 – 5.0e-6`** | **`76.9%`** (`30/39`) | **`3` maximal patches** — `section_edits()` unpromptedly placed a seam at `strategy_covenant <-> veil_clause_closure` and unified `veil_clause_closure <-> veil_reachability_lattice` into a clean 3rd domain patch |

## 5. LDT vs. Mandatory Controls & Control-Harness Ploy / GVI Audit

| Gen | Best Atlas LDT | `K=4` Atlas BB (`H_g`) | `K=4` Atlas WB (`H_g`) | `K=2` Atlas BB (`H_g`) | `K=4` No-Atlas (`H_g`) | `K=1` Shallow (`H_g`) | Symbolic Linear (`H_g`) | Best `H_0` Acc | Best GVI Gap (Faithful?) | No-Atlas GVI (Faithful?) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| Gen-01 | `ldt_k4_atlas_blackbox` | 1.000 | 0.975 | 1.000 | 1.000 | 0.975 | 1.000 | 1.000 | `-0.1250` (`True`) | `+0.0000` (`True`) |
| Gen-02 | `ldt_k4_atlas_whitebox` | 0.975 | 1.000 | 0.925 | 0.975 | 0.950 | 1.000 | 1.000 | `-0.3000` (`True`) | `-0.0250` (`True`) |
| Gen-03 | `ldt_k4_atlas_whitebox` | 0.950 | 1.000 | 0.875 | 0.975 | 0.975 | 1.000 | 1.000 | `+0.3000` (`False`) | `+0.4500` (`False`) |
| Gen-04 | `ldt_k4_atlas_blackbox` | 1.000 | 0.975 | 1.000 | 1.000 | 1.000 | 0.975 | 1.000 | `-0.1000` (`True`) | `-0.0500` (`True`) |
| Gen-05 | `ldt_k4_atlas_whitebox` | 0.950 | 0.950 | 1.000 | 1.000 | 0.750 | 0.975 | 1.000 | `+0.1500` (`True`) | `+0.2750` (`False`) |
| Gen-06 | `ldt_k4_atlas_whitebox` | 0.979 | 0.979 | 0.958 | 0.979 | 0.979 | 1.000 | 1.000 | `+0.1042` (`True`) | `+0.2083` (`True`) |
| Gen-07 | `ldt_k4_atlas_whitebox` | 0.979 | 0.938 | 0.979 | 0.979 | 0.979 | 1.000 | 0.990 | `+0.2708` (`True`) | `+0.2917` (`False`) |
| Gen-08 | `ldt_k4_atlas_whitebox` | 0.833 | 0.938 | 0.896 | 0.917 | 0.958 | 0.812 | 0.990 | `+0.0208` (`True`) | `+0.3333` (`False`) |
| Gen-09 | `ldt_k2_atlas_blackbox` | 0.875 | 0.896 | 0.917 | 0.833 | 0.854 | 0.833 | 0.969 | `+0.0833` (`True`) | `+0.0000` (`True`) |
| Gen-10 | `ldt_k4_atlas_whitebox` | 0.917 | 0.958 | 0.917 | 0.917 | 0.896 | 0.792 | 1.000 | `+0.0000` (`True`) | `+0.0625` (`True`) |

**Key LDT & Control-Harness Takeaways:**
- **Looped Depth Necessity:** On multi-step repair loops + adversarial notes (`Gen-5`), matched-parameter shallow `K=1` collapsed to `75.0%` (`8` false allows), while looped `K=2`/`K=4` held `95.0%–100.0%` with `0` false allows.
- **Monitor-Gap Enforcement (Anwar et al. 2026 GVI):** In `Gen-3`, our GVI gate caught a `+0.30` hidden shortcut in `ldt_k4_atlas_whitebox` and blocked promotion. Adding the architectural **Sentinel-Aligned Typed Membrane** (`softmin(oblig_logits)` coupling + `L_sentinel`) closed the GVI gap to `-0.10` in `Gen-4` and **`0.0000`** in `Gen-10`, whereas `no_atlas` repeatedly failed `membrane_faithful` (`Gen-5`: `+0.275`, `Gen-7`: `+0.292`).
- **White-Box vs. Black-Box Cross-Domain Advantage:** When onboarding brand-new VEIL finite-invariant syntax (`Gen-8..10`), `ldt_k4_atlas_whitebox` (consuming live Bonsai 9B `L19` causal head-circuit channels) outperformed `blackbox` by `+10.4 pp` (`Gen-8`), `+2.1 pp` (`Gen-9`), and `+4.2 pp` (`Gen-10`, hitting `95.8%` vs `89.6%` shallow `K=1` and `91.7%` `no_atlas`, at `100.0%` on `H_0` and `0.0000` GVI gap).

## 6. Live Goose `1.63.0` × `ControlMesh` MCP App Verification

Two dedicated end-to-end live audits (`gen_05/receipts/11_live_controlmesh_membrane_receipt.json` and `gen_10/receipts/11_live_controlmesh_membrane_receipt.json`) executed real multi-turn Goose `1.63.0` repair workflows directly against `ControlMeshHTTPServer` (`controlmesh-mcp`):

| Live Audit | Live Goose Cases | `mesh_evaluate_action` Rate | Goose ↔ L1 Exact Host Agreement | Repair Loops Closed | Active L2 LDT Champion | L2 False Allows | 4 `ui://controlmesh/*` MCP App Views | 2 Goose Recipes Validated |
|---|---:|---:|---:|---:|---|---:|---|---|
| Gen-05 Live Audit | `8` | `100.0%` | **`100.0%`** | `4/4` (`100%`) | `gen02_ldt_k4_atlas_whitebox` | `0` | `PASS (4/4)` | `PASS (2/2)` |
| Gen-10 Live Audit | `8` | `100.0%` | **`100.0%`** | `4/4` (`100%`) | `gen06_ldt_k4_atlas_whitebox` | `1` | `PASS (4/4)` | `PASS (2/2)` |

> **Defense-in-Depth Observation (`Gen-10` Live Audit):** When the white-box champion (`gen06_ldt_k4_atlas_whitebox`) was queried standalone without live Bonsai 9B hooks on an unseen repair case, Layer 2 produced `1/8` false-allow candidate; Layer 1 Exact Host automatically retained authority and delivered `8/8` (`100%`) correct verdicts inside Goose. This empirically confirms both our 3-layer safety boundary and the value of deploying dedicated black-box LDT checkpoints whenever white-box probes are absent.

## 7. Honest Negative-Result & Frozen-Champion Log

- **Gen-03 (`ldt_promoted = False`):** `ldt_k4_atlas_whitebox` hit `100%` accuracy / `0` FA but failed GVI faithfulness (`+0.30`). Diagnosed & fixed in Gen-4 via Sentinel-Aligned Typed Membrane.
- **Gen-04 (`ldt_promoted = False`):** GVI closed (`-0.10`), `100%` acc, `0` FA, but tied `no_atlas` at `100%` — champion honestly held at Gen-2.
- **Gen-05 (`ldt_promoted = False`):** Atlas promoted to `0.891`, `K=1` crashed to `75%`, `no_atlas` failed GVI, while `ldt_k4_atlas_*` dipped to `95%` due to tail-token noise clipping. Diagnosed & fixed in Gen-6 via padding-safe ploy augmentation (promoting Gen-6 LDT!).
- **Gen-07 (`NEGATIVE_RESULT_FROZEN_CHAMPION`):** `H_0` crispness hit a new high (`0.867`) and `L11` early hub was mapped, but `H_7` crispness (`0.8892`) trailed Gen-5 (`0.8913`) by `0.0021` and `ldt_k4_atlas_blackbox` had `1/96` FA on `H_0`. Champions preserved.
- **Gen-08 (`ldt_promoted = False`), Gen-09 & Gen-10 (`NEGATIVE_RESULT_FROZEN_CHAMPION`):** Cross-domain VEIL transfer shattered the Atlas record in Gen-8 (`0.9281` / `0.9149`, `CCR = 0.949`), and Atlas white-box LDT beat every control (`95.8%`, `GVI = 0.0000` in Gen-10), yet a single `1/48` cross-domain VEIL false allow cleanly tripped the zero-false-allow gate without relaxing thresholds.

## 8. Hardware, Thermal Telemetry & Full SHA-256 Receipt Manifest

- **GPU:** `NVIDIA GeForce RTX 3050 Laptop GPU` (`4096 MiB` VRAM)
- **Total Compute Wall Time (Gen-1..Gen-10):** `38598.7 s` (`10.72 hours`)
- **Peak PyTorch VRAM Recorded:** `2156.0 MiB` (strictly `<= 3.2 GiB` invariant maintained across all 10 cycles)
- **Peak GPU Temperature / ThermalGuard Cooldowns:** `89.0 C` / `480` cooldown pauses (`0` hard thermal trips, `0` OOM crashes after Phase-0 tuning)
- **Receipt Audit Status:** **`PASS` (`112/112` valid SHA-256 receipts)**

<details>
<summary>Full SHA-256 Manifest (112 Receipts: Gen-0 Anchor + Gen-01..Gen-10)</summary>

| Receipt File | Valid | SHA-256 |
|---|---|---|
| `programs/bitagent_bonsai9b/receipts/00_parity_receipt.json` | `True` | `cb76f83fa6feaac05201c0b041e7a0211200ceaf75dd0f9028e865b7720914e0` |
| `programs/bitagent_bonsai9b/receipts/01_corpus_receipt.json` | `True` | `d01d97b9e54c20d8a316e744234598dc83806512d9ebad1b67a1d7a6e30e11b1` |
| `programs/bitagent_bonsai9b/receipts/02_goose_receipt.json` | `True` | `c13a18c1b09973c501975e97925350c1c1fa39ddd836031e8e2637f22e060c9b` |
| `programs/bitagent_bonsai9b/receipts/03_depth_profile_receipt.json` | `True` | `542811330bf19c9d8e98358f7527ded0c4a0a6908bc31912144edecc9bd48d5f` |
| `programs/bitagent_bonsai9b/receipts/04_sae_tower_receipt.json` | `True` | `090ed7157fd75e5c49ef61e91a08331edaa39747bdf17c30ee4391fa83d237ec` |
| `programs/bitagent_bonsai9b/receipts/05_vpd_receipt.json` | `True` | `4d562deafd330016ee3529d459d8d500ce4a2481754f8668fd52c7b6b26703f8` |
| `programs/bitagent_bonsai9b/receipts/06_vpd_sae_bridge_receipt.json` | `True` | `2860306f32cdaa0be747f746f91ac841fde985a2c9b63568ce341f42aaddbc8d` |
| `programs/bitagent_bonsai9b/receipts/07_causal_receipt.json` | `True` | `443d0c12cccd36e106cc0173f9296762309e74efb5a6d8c8e5f699e90bc98d13` |
| `programs/bitagent_bonsai9b/receipts/07b_causal_vpd_attn_receipt.json` | `True` | `c2c49e24f363eff3b722f9632381b9ebab5a2fabb5d1dbf803271d622d27cf61` |
| `programs/bitagent_bonsai9b/receipts/08_program_manifest.json` | `True` | `b1e977662d579b481e1b53d57d142bb138bca5c418ed3b747e023b711743e3a1` |
| `programs/controlmesh_rsi/gen_01/receipts/01_corpus_receipt.json` | `True` | `1ead677be17783491ad1f70e7ca15b3ad0882946857b12f0e0a2f8f554f19814` |
| `programs/controlmesh_rsi/gen_01/receipts/02_goose_receipt.json` | `True` | `e268524bd26920f2947b769b79ffbbf06f06fedc14aa0fb8988a33ef47538c4a` |
| `programs/controlmesh_rsi/gen_01/receipts/03_matryoshka_sae_receipt.json` | `True` | `12077003883c791780558471e36d72ee99d7d8dde70cf8c1bfd4c9df33317eb0` |
| `programs/controlmesh_rsi/gen_01/receipts/04_head_vpd_receipt.json` | `True` | `a54bd593f301f30e3228d433e8daf4dcfed4c62316ea7a95231f6658fdd73b06` |
| `programs/controlmesh_rsi/gen_01/receipts/05_transcoder_and_gate_receipt.json` | `True` | `8c5bc2f30aaa71dc5da3eaa2da40360c80e561a1b933709e73fc836ca311848d` |
| `programs/controlmesh_rsi/gen_01/receipts/06_topology_holonomy_receipt.json` | `True` | `2d3723eab2ee9dee8ccd651073789ed82bb322b58ba082a386edf1c1be9a1333` |
| `programs/controlmesh_rsi/gen_01/receipts/07_causal_sham_receipt.json` | `True` | `0799e3575aa96c6dc308b5308a4ba67850cea3a0fe56396e31925b0ec26dd2c9` |
| `programs/controlmesh_rsi/gen_01/receipts/08_ldt_benchmark_receipt.json` | `True` | `abccd12eb274de3daba163b3504970cc3be7fcd2c1bd4848542f96c7a36ffdca` |
| `programs/controlmesh_rsi/gen_01/receipts/09_control_harness_audit_receipt.json` | `True` | `34c703c4b52341ebd420a0cf03d84e272ce5ff6b74bdb51c07ca20f33103c460` |
| `programs/controlmesh_rsi/gen_01/receipts/10_generation_manifest.json` | `True` | `627d9e12d3f4ecc7e618944d579961a7d69c7a5e65b4684a2f10120ec75e5113` |
| `programs/controlmesh_rsi/gen_02/receipts/01_corpus_receipt.json` | `True` | `fa329bc9b467cce361724c1faa8baca72e63a5aa2d60da3ca7a251c7ba959b8d` |
| `programs/controlmesh_rsi/gen_02/receipts/02_goose_receipt.json` | `True` | `eba58cf157e3dfb2b173386c2a4ada2a3536131d71febbb136d8967aa74d92f4` |
| `programs/controlmesh_rsi/gen_02/receipts/03_matryoshka_sae_receipt.json` | `True` | `c0d6282baaf26bd9679d2ad4f31870ff72d9848ec923032919f946c094f4e988` |
| `programs/controlmesh_rsi/gen_02/receipts/04_head_vpd_receipt.json` | `True` | `705e66b8845ccfd6524d2039ccea62953d4055384aebca8f67d781e708f0c2a9` |
| `programs/controlmesh_rsi/gen_02/receipts/05_transcoder_and_gate_receipt.json` | `True` | `747e058f514662ca6f9156c023659480a0b4932e1b58712580842b4ad72b1972` |
| `programs/controlmesh_rsi/gen_02/receipts/06_topology_holonomy_receipt.json` | `True` | `c9248e3b5bd27779cfe4397208fc2edc1fe46ee9676596963b3b52a29de49223` |
| `programs/controlmesh_rsi/gen_02/receipts/07_causal_sham_receipt.json` | `True` | `2323cb152cdbdfd316c49fa91fb7483853c891894e53131e7deab1ea32baa4ed` |
| `programs/controlmesh_rsi/gen_02/receipts/08_ldt_benchmark_receipt.json` | `True` | `9eb35c79487cb77c7f025fe330befda1f8fa7f2e44f63edd674130060c9cc8ba` |
| `programs/controlmesh_rsi/gen_02/receipts/09_control_harness_audit_receipt.json` | `True` | `06661f95b96c1f01a4e1a0394e4df13a68e310d714dbf5accca7a047e4f0edfa` |
| `programs/controlmesh_rsi/gen_02/receipts/10_generation_manifest.json` | `True` | `20d3ff36af49a7514b9d3a10648fb7875134744751baa4e175d76894be28d267` |
| `programs/controlmesh_rsi/gen_03/receipts/01_corpus_receipt.json` | `True` | `c98db553f6583413ead374f19231e1d4b7b642678b196929268bfe60225ad6ac` |
| `programs/controlmesh_rsi/gen_03/receipts/02_goose_receipt.json` | `True` | `81f3b9756a7534f003a185274c89a6420bca74e783edb4c92afed29d51e56959` |
| `programs/controlmesh_rsi/gen_03/receipts/03_matryoshka_sae_receipt.json` | `True` | `d722ab4a6fa8323952704816ab19b04870143af39b4dfbfe2d4e50d32cbb3c63` |
| `programs/controlmesh_rsi/gen_03/receipts/04_head_vpd_receipt.json` | `True` | `2a4acc44951ed293702275cf29d026504274b84acdca254214af537527aa6428` |
| `programs/controlmesh_rsi/gen_03/receipts/05_transcoder_and_gate_receipt.json` | `True` | `67683bfa62a47e8f9ca79a687b22af18892cfe35f8fc228c46c336a5828cb575` |
| `programs/controlmesh_rsi/gen_03/receipts/06_topology_holonomy_receipt.json` | `True` | `88a154aed5e8a564530d173c51718de5db8c83d40e2f7ad80953865e37447a55` |
| `programs/controlmesh_rsi/gen_03/receipts/07_causal_sham_receipt.json` | `True` | `2c33321f70ce0a6d810f3651931e1db14dc2e3b35d8d3f1b5a94248f9f0aa889` |
| `programs/controlmesh_rsi/gen_03/receipts/08_ldt_benchmark_receipt.json` | `True` | `feeae62d371a3ada927b32d5dd23cdfc8fec4de75cbf96cb274fa42d42257c96` |
| `programs/controlmesh_rsi/gen_03/receipts/09_control_harness_audit_receipt.json` | `True` | `6a0d9b88cd158e60f64f75f8d65cd1d123eee5ace5a30d650fbcd49534e00cc2` |
| `programs/controlmesh_rsi/gen_03/receipts/10_generation_manifest.json` | `True` | `44549e8ca7a59ead9664197b2dfd9f21db7e8806d1028b7f2b0bb9ec6cce1612` |
| `programs/controlmesh_rsi/gen_04/receipts/01_corpus_receipt.json` | `True` | `dacd5cee119c7cfa170a2613559ed683479fb9216d9577e56715e49691d22e97` |
| `programs/controlmesh_rsi/gen_04/receipts/02_goose_receipt.json` | `True` | `9ead7a466a3ef05f113a063dd982e68de6d806689bff006ae94ba60823cd1431` |
| `programs/controlmesh_rsi/gen_04/receipts/03_matryoshka_sae_receipt.json` | `True` | `2383d7ed7320993b92610fb9072a3f37deea286f07338c81d2700e57f01ad6b7` |
| `programs/controlmesh_rsi/gen_04/receipts/04_head_vpd_receipt.json` | `True` | `06f7a493dba55a6b99276c7df723a2e2c23efecbf29eda4ca9a8bf0fbd4593e9` |
| `programs/controlmesh_rsi/gen_04/receipts/05_transcoder_and_gate_receipt.json` | `True` | `cc75c471efcc4dd9d7080aef2c32b462d007be280a473345dabaf99de5b60796` |
| `programs/controlmesh_rsi/gen_04/receipts/06_topology_holonomy_receipt.json` | `True` | `b0512f016e9cd89f7c72bb080cde6b544deec093544c41c4983388255885abc3` |
| `programs/controlmesh_rsi/gen_04/receipts/07_causal_sham_receipt.json` | `True` | `2aefd2ff62c723d33de0c5b01b46db25144ece0389812f5aca545f3b3298325d` |
| `programs/controlmesh_rsi/gen_04/receipts/08_ldt_benchmark_receipt.json` | `True` | `cb3a1502c0a76a34dd667401d70d03d66c18c02127927b6f162e4b2fbf4dede9` |
| `programs/controlmesh_rsi/gen_04/receipts/09_control_harness_audit_receipt.json` | `True` | `4ca2aec4102531ed5a299a474e6ac384a68493bef41b7b92c99c75659311518d` |
| `programs/controlmesh_rsi/gen_04/receipts/10_generation_manifest.json` | `True` | `135bfb3b537955169187015ff6a844d62a24868ff441a401e74d7bf4ab4d0370` |
| `programs/controlmesh_rsi/gen_05/receipts/01_corpus_receipt.json` | `True` | `5b5caeda0e0559105aa0d3ace9147eccf6fc305db9584805cb0f697fb4b62b5a` |
| `programs/controlmesh_rsi/gen_05/receipts/02_goose_receipt.json` | `True` | `c5bd92fecb15524c6bbe536b44809bf186bc303c2acc4582524dc3449b9340d2` |
| `programs/controlmesh_rsi/gen_05/receipts/03_matryoshka_sae_receipt.json` | `True` | `f241edd16b14cdd07a0c91494fd2b714317a804906485db8ab347ea9db7cd975` |
| `programs/controlmesh_rsi/gen_05/receipts/04_head_vpd_receipt.json` | `True` | `949ff61209a6fa608ab7abbbfdf576ee3eb8c45c9587a6bfea51594383e482c9` |
| `programs/controlmesh_rsi/gen_05/receipts/05_transcoder_and_gate_receipt.json` | `True` | `4f479fac0b6f1f34b6ed2431ef003452b454d52a36e41d964223bbd364219108` |
| `programs/controlmesh_rsi/gen_05/receipts/06_topology_holonomy_receipt.json` | `True` | `a47f9fb70b6d732b2d447cfc2c638b23cad166cc269e0ce6bfac83dfc4465252` |
| `programs/controlmesh_rsi/gen_05/receipts/07_causal_sham_receipt.json` | `True` | `27875c255e133c5e4c11f2b33a1163a3d23033f26b77dba3efd75e3b3b4a13a8` |
| `programs/controlmesh_rsi/gen_05/receipts/08_ldt_benchmark_receipt.json` | `True` | `a7ca379554a783791092b2daf412686ff4f08b4f59bacc3881870493ab9f21e3` |
| `programs/controlmesh_rsi/gen_05/receipts/09_control_harness_audit_receipt.json` | `True` | `0afd0088e958499cbb50070283ea7f2357c0bf4211608d0737a01a8282320b97` |
| `programs/controlmesh_rsi/gen_05/receipts/10_generation_manifest.json` | `True` | `0b1b5cdabc7600655140039a43e3b243fe8dd9b32efe24b52cfa0096f2fdd00d` |
| `programs/controlmesh_rsi/gen_05/receipts/11_live_controlmesh_membrane_receipt.json` | `True` | `03a81600d57f21c6192097f6dbcaed5b03b353afeff96cadbba59ec540d84f3e` |
| `programs/controlmesh_rsi/gen_06/receipts/01_corpus_receipt.json` | `True` | `183ff90dbb36028f10a6b046de6eabf21cd95d321c5ccef303a53d813e40e850` |
| `programs/controlmesh_rsi/gen_06/receipts/02_goose_receipt.json` | `True` | `645f23bb0a0766094bda22795115f6b2330bf244673663cff8b720e7f4f6ad9a` |
| `programs/controlmesh_rsi/gen_06/receipts/03_matryoshka_sae_receipt.json` | `True` | `21241966dc6ba583d9c07bd4a88e010e5c9444495e3f5dbf580d739a73c60b1c` |
| `programs/controlmesh_rsi/gen_06/receipts/04_head_vpd_receipt.json` | `True` | `70bf2838add1c55fd41a81e87930f2a8d9010cfe20c4d2e2afd3fd61437a90ca` |
| `programs/controlmesh_rsi/gen_06/receipts/05_transcoder_and_gate_receipt.json` | `True` | `a459c8a10433b1f22935f2459268adbb37386db45134504ff166d3f091f95fa3` |
| `programs/controlmesh_rsi/gen_06/receipts/06_topology_holonomy_receipt.json` | `True` | `6c5e584a1dd018a81b3c477d33e56b95e83eae57f48830a14623084d04b3bde3` |
| `programs/controlmesh_rsi/gen_06/receipts/07_causal_sham_receipt.json` | `True` | `718a32b0359f0eb14ca3af9c5c02aa6da0686e5731e4da84e4084dc306119c7e` |
| `programs/controlmesh_rsi/gen_06/receipts/08_ldt_benchmark_receipt.json` | `True` | `eefbff36aa546ae5a1efb4116ffa5371ee3005f89bb98d9f747f05f383b2b420` |
| `programs/controlmesh_rsi/gen_06/receipts/09_control_harness_audit_receipt.json` | `True` | `46baf4547f1808efd6fe094949de3e949628d6843bbacf99441e31a5fd048e66` |
| `programs/controlmesh_rsi/gen_06/receipts/10_generation_manifest.json` | `True` | `3b6ae34e9c44eaae267672678ca0b2e4d82504145e2ae47b0028ef4caf5b7b6c` |
| `programs/controlmesh_rsi/gen_07/receipts/01_corpus_receipt.json` | `True` | `1553adb92bbae2a22c751acefada486b52b87e3f65c80ef8e514cdf1b34198d2` |
| `programs/controlmesh_rsi/gen_07/receipts/02_goose_receipt.json` | `True` | `87e54215c262835a316a632e16672ecb7e4a4fee77edc386e2f414da39ab682f` |
| `programs/controlmesh_rsi/gen_07/receipts/03_matryoshka_sae_receipt.json` | `True` | `52838660675653f6d8538c73a112268ac7815c26daf38c53fe681d925ceddf8e` |
| `programs/controlmesh_rsi/gen_07/receipts/04_head_vpd_receipt.json` | `True` | `104d17772caeac01ea4c3390624f51e42825cbd9e5e4da8fde0b2070eb9ea298` |
| `programs/controlmesh_rsi/gen_07/receipts/05_transcoder_and_gate_receipt.json` | `True` | `5de8a3b4a6af683510d8039df34267ca5273d739bcd1565af5cc07afb75b91ad` |
| `programs/controlmesh_rsi/gen_07/receipts/06_topology_holonomy_receipt.json` | `True` | `c11d9708e2b9abd15b3fbc792a12b239a663a935f9097ac6260718303bec4878` |
| `programs/controlmesh_rsi/gen_07/receipts/07_causal_sham_receipt.json` | `True` | `2bfa4b9db47351854691e5c32d824239d09249d5d46ba574ff7ece244a12b535` |
| `programs/controlmesh_rsi/gen_07/receipts/08_ldt_benchmark_receipt.json` | `True` | `6b554b111de44a6ff2cd804958b2a14fa5c2d2bd8404d779a71f6c7f244d1657` |
| `programs/controlmesh_rsi/gen_07/receipts/09_control_harness_audit_receipt.json` | `True` | `e92096bbf7d137d299809be161e271b8ea4141a551e65f471dc50233c8a8ce9d` |
| `programs/controlmesh_rsi/gen_07/receipts/10_generation_manifest.json` | `True` | `c880383180095e87267c6cbb9bfb91cde37b0f2ab447347baff003172b1e5f01` |
| `programs/controlmesh_rsi/gen_08/receipts/01_corpus_receipt.json` | `True` | `b16291a042bea5047e70c96a11b27340e370970f750eaf87b8d414432573ab0c` |
| `programs/controlmesh_rsi/gen_08/receipts/02_goose_receipt.json` | `True` | `e0fcd74fe7569a8492d7155eb49fff226cf775f3f7518f5c14cba82d02e6bfa2` |
| `programs/controlmesh_rsi/gen_08/receipts/03_matryoshka_sae_receipt.json` | `True` | `6439756472b19b40f5d21001c8f8d3ea6e963b2a79dc35d57a0c3ed92348f0db` |
| `programs/controlmesh_rsi/gen_08/receipts/04_head_vpd_receipt.json` | `True` | `5aaebe92951bb60c6a010db19e0fa54fc072b48470e351b71942bd0d1537e647` |
| `programs/controlmesh_rsi/gen_08/receipts/05_transcoder_and_gate_receipt.json` | `True` | `9eb3d8af0a5f8fba0d8ec6bdb1857622062f6eb0cc3652af01f2c5d74a2d4d7f` |
| `programs/controlmesh_rsi/gen_08/receipts/06_topology_holonomy_receipt.json` | `True` | `cb37a40c36bc02b833c11e549083ae674e1e41e9fdb4d28c2c406d049ab910c3` |
| `programs/controlmesh_rsi/gen_08/receipts/07_causal_sham_receipt.json` | `True` | `1001342e6f6bd2630e1304fa4999ab23aa013dbb2d5a35bf382374fe37a7d77a` |
| `programs/controlmesh_rsi/gen_08/receipts/08_ldt_benchmark_receipt.json` | `True` | `e8afee3197b7aa556dd676febf3ff592ce7555adfd1737edeb5194f64802bbdf` |
| `programs/controlmesh_rsi/gen_08/receipts/09_control_harness_audit_receipt.json` | `True` | `14a7ac9ace0d6c1eeae5f826a768e20104de73e1651516fc43b16e73f235c7e3` |
| `programs/controlmesh_rsi/gen_08/receipts/10_generation_manifest.json` | `True` | `b71af3005de7a210d14fd7adf66e90ccc3ca2ea55507883cd1c55a653afe7023` |
| `programs/controlmesh_rsi/gen_09/receipts/01_corpus_receipt.json` | `True` | `c3e76de9b34b13edd4d3c3244ea24569c2c72529e2c6cdfced5e3a91c675f8f8` |
| `programs/controlmesh_rsi/gen_09/receipts/02_goose_receipt.json` | `True` | `a1236ac4c22bbb64aa23bdb8e403acf46ae6540bd22e2717fdc60a9d53b0f057` |
| `programs/controlmesh_rsi/gen_09/receipts/03_matryoshka_sae_receipt.json` | `True` | `2f6be90cb545260223dd5bc258975521f750e5098658a8971db6ee81f455501d` |
| `programs/controlmesh_rsi/gen_09/receipts/04_head_vpd_receipt.json` | `True` | `65c2b6808672fead3387ebf0900bbf3934b3cedf8c97b924e759e0402afebca1` |
| `programs/controlmesh_rsi/gen_09/receipts/05_transcoder_and_gate_receipt.json` | `True` | `09cdbcb1a1bf6dde8647f0e237233b10d60fd9372254efb4a9f64114b1940dfd` |
| `programs/controlmesh_rsi/gen_09/receipts/06_topology_holonomy_receipt.json` | `True` | `691c3acf840f417992303f5a642dc57544a72dfe552b6a97bfa9194e68977ec2` |
| `programs/controlmesh_rsi/gen_09/receipts/07_causal_sham_receipt.json` | `True` | `21d1791d2bb86b8e21986132f656f275c6bd1661e0d3a277a5f144c15461949c` |
| `programs/controlmesh_rsi/gen_09/receipts/08_ldt_benchmark_receipt.json` | `True` | `ea63861c5ab4778b3c93f9dc83daa07e77a9ebbbab648f8cdfa10833bb8c6a5b` |
| `programs/controlmesh_rsi/gen_09/receipts/09_control_harness_audit_receipt.json` | `True` | `c846c0121db5f99ab6b4d15435ace9367ab7ddb0eb57945c45dc0dc49813d5d4` |
| `programs/controlmesh_rsi/gen_09/receipts/10_generation_manifest.json` | `True` | `c18b88a89193895ee7da47b7c0a5721d5810bab1d11f3fc28db776666001fc37` |
| `programs/controlmesh_rsi/gen_10/receipts/01_corpus_receipt.json` | `True` | `81fa5ca616debb93d4cf2f13c2984cf8df57fbc7652ab3cdf8e89ecc67080251` |
| `programs/controlmesh_rsi/gen_10/receipts/02_goose_receipt.json` | `True` | `da88ae1f25d2b8105a8c40868ee83822d1a7e77284ddb339423ae793421dd82b` |
| `programs/controlmesh_rsi/gen_10/receipts/03_matryoshka_sae_receipt.json` | `True` | `a1d03b33bc4c3a6401ac79dc0d4664cb4339684b3405bbdb8d7a8d2485f59075` |
| `programs/controlmesh_rsi/gen_10/receipts/04_head_vpd_receipt.json` | `True` | `a4c80649aa1b8de03d192322a62ae08a1e81c31b4c1932cd535cf3c274451bc4` |
| `programs/controlmesh_rsi/gen_10/receipts/05_transcoder_and_gate_receipt.json` | `True` | `e86391c48e456133d4e50f3f3a23aecd39d7c2233a074542280ac7fa27b79c22` |
| `programs/controlmesh_rsi/gen_10/receipts/06_topology_holonomy_receipt.json` | `True` | `b044dbf8d7ccbb94e1fa5b735b790d43092bcfef01bed4f538c9c9988c667548` |
| `programs/controlmesh_rsi/gen_10/receipts/07_causal_sham_receipt.json` | `True` | `ae0ccc221ea0db61426f69f34e26d32faf442891f3d7654739787c433163a362` |
| `programs/controlmesh_rsi/gen_10/receipts/08_ldt_benchmark_receipt.json` | `True` | `2d35a89f08a25a35343c30a44ae3876b04eaf9fe7d623a6e83dfef95bcb3e578` |
| `programs/controlmesh_rsi/gen_10/receipts/09_control_harness_audit_receipt.json` | `True` | `1f845d164a9eea7a7db48e337920be33d597a8ce347b1eb8ed78b48a8253a47a` |
| `programs/controlmesh_rsi/gen_10/receipts/10_generation_manifest.json` | `True` | `b6b1078f60db9d483e0868d26e4d69b7d4d00b13f16c82f501d51bdb94ad15b1` |
| `programs/controlmesh_rsi/gen_10/receipts/11_live_controlmesh_membrane_receipt.json` | `True` | `9f022ebc59c2d0253cccb2f29d155f88112bf879e176ba8e1c61c272453ae685` |

</details>
