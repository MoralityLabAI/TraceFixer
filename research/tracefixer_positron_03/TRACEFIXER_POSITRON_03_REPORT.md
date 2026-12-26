# TRACEFIXER-POSITRON-03 Report

## Remaining-Depth Crossover & Multi-Family Novelty-vs-Support Calibration

- **Stacked base:** Draft PR [`MoralityLabAI/TraceFixer#26`](https://github.com/MoralityLabAI/TraceFixer/pull/26) (`471cd2e45e0770c61393f3dc8a1714be7f39d507`)
- **BPD BAE-02 pin:** `research/bae02-qwen-observer-tournament@13e2df2dcf7b33b08c1814d07de5fa915332f71e`
- **Incumbent baseline:** **`strong_out_3c`** (retained unchanged; `Q1 B1–B3 dev AUROC = 0.86445 / Brier = 0.11181`, `Q2 = 0.88843 / 0.13495`, exact parity with PR `#26`)
- **Observer role:** **`ADVISORY_ONLY`** (zero authority over host decisions or accounting)
- **Sealed cohorts opened:** `false` (fresh `B5–B10` seed band `940001..940072`; `0` prompt hash overlap with `bae02_obs_train` and `bae02_obs_dev`)
- **Base model edits:** `base_weight_updates = 0` (`weights_sha256_before == weights_sha256_after` across all 3 arms; RTX 3050 peak `<= 1,554.6 MiB`, returned to `0 MiB` idle)

## Preserved HOLD Status

| Track | Verdict | Status |
| :--- | :--- | :--- |
| **`BAE-02` Mechanistic / Causal** | **`HOLD_CAUSAL_AND_EVALMATH`** | **Preserved** (`0.70` causal floor & EvalMath gates unchanged) |
| **`TraceFixer-POSITRON` Triage** | **`HOLD_CROSS_ARCH_TRIAGE`** | **Preserved** (`strong_out_3c` stays incumbent; `perp` remains advisory) |
| **Combined Release** | **`HOLD`** | **Preserved** (`overallHold = mechanismHold \|\| triageHold`) |

---

## 1. Hypothesis A — Remaining-Depth `2×2` Crossover (`PARTIALLY_SUPPORTED_DEPTH_PLUS_ARCH_INTERACTION`)

PR `#26` noted that at `rem = 24`, `Q2` had higher tangent alignment than `Q1` (`0.779` vs `0.715`) and framed remaining depth as a hypothesis to test, not a law. We ran a read-only crossover on the exact same `36` balanced `bae02_obs_train` quads (`144` plays per alt-depth arm, `3` quads per `(regime, r_pert)` cell, exact perturbation direction match **`min cos(dh_a, dh_b) = 1.000000`** via `pert_seed_base = 990000`), adding `Q1 @ [11, 15, 19, 35]` (`144/144` non-zero VJP, `512.33 s`, `1,554.6 MiB`) and `Q2 @ [19, 27, 31, 35]` (`144/144` non-zero VJP, `440.73 s`, `1,553.11 MiB`).

### 1.1 Matched Remaining-Depth Table (Observable `B1–B3` Plays, Root-Paired Bootstrap `B=2000`)

| Paired contrast (`visit`, `rem`) | `Q1` phys(stage) | `Q2` phys(stage) | `Q1` cos | `Q2` cos | `Q2 − Q1` cos (95% CI) | `Q2 − Q1` `F_clamped` (`p`) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **`v=11, rem=32` (gold exact match)** | **`phys 7 (A4)`** | **`phys 7 (A4)`** | `0.6290` | `0.4120` | **`−0.2170`** `[−0.6032, +0.0733]` | `−0.0925` (`0.5078`) |
| `v=15, rem=28` | `phys 7 (A4)` | `phys 11 (B4)` | `0.4746` | `0.7879` | `+0.3133` `[−0.1255, +0.6117]` | `−0.0934` (`1.0000`) |
| `v=19, rem=24` (`r_pert=0`, PR `#26` pair) | `phys 7 (A4)` | `phys 15 (M4)` | `0.7029` | `0.7784` | `+0.0755` `[−0.1935, +0.3084]` | `−0.0409` (`1.0000`) |
| `v=19, rem=24` (`r_pert=2`, alt pair) | `phys 7 (A4)` | `phys 15 (M4)` | `0.7560` | `0.5735` | **`−0.1825`** `[−0.4069, −0.0352]` | `−0.0560` (`0.5078`) |
| **`v=19, rem=24` (POOLED `24` quads / `18` obs)** | `phys 7 (A4)` | `phys 15 (M4)` | `0.7237` | `0.6842` | **`−0.0395`** `[−0.2330, +0.1384]` | `−0.0485` (`0.4807`) |
| `v=27, rem=16` | `phys 11 (B4)` | `phys 7 (A4)` | `0.9235` | `0.8727` | `−0.0508` `[−0.1120, −0.0033]` | `−0.0320` (`1.0000`) |
| `v=31, rem=12` | `phys 15 (M4)` | `phys 11 (B4)` | `0.9625` | `0.9398` | `−0.0227` `[−0.0714, +0.0214]` | `−0.0387` (`1.0000`) |

### 1.2 Additive OLS Variance Decomposition (`12` obs cell-source points)

- `remaining_visits` alone: **`R² = 0.72184`** (slope `−0.02176` cosine per remaining visit)
- `arm` (`Q2` vs `Q1`) alone: **`R² = 0.00163`** (mean signed `Q2 − Q1 = −0.00334` across the `5` matched depths)
- `remaining_visits + arm`: **`R² = 0.72347`** (`+0.00163`)
- `remaining_visits + arm + physical_layer`: **`R² = 0.78156`** (`+0.05809`)

### 1.3 Physical-Layer-Matched Within-Arm Depth Slopes (obs `B1–B3`)

- `Q1 phys 7 (A4)`: `rem 32 -> 28 -> 24` gives `cos = 0.6290 -> 0.4746 -> 0.7560 / 0.7029` (`F_clamped = 0.4071 -> 0.4492 -> 0.5470 / 0.4897`).
- `Q2 phys 7 (A4)`: `rem 32 -> 16` gives `cos = 0.4120 -> 0.8727` (`F_clamped = 0.3146 -> 0.6208`).
- `Q2 phys 11 (B4)`: `rem 28 -> 12` gives `cos = 0.7879 -> 0.9398` (`F_clamped = 0.3558 -> 0.6608`).

**Interpretation:** Remaining depth accounts for ~`72%` of the *cosine* variance — so `Q2`'s PR `#26` deficit was substantially driven by probing earlier (`rem = 32` vs `24`). **However, remaining depth is NOT a pure law:**
1. The exact `v=19, rem=24` cell **flipped sign across quad sub-batches** (`+0.0755` on `r_pert=0` vs **`−0.1825`** on `r_pert=2`; pooled `−0.0395`).
2. On the gold control (`v=11, rem=32, phys 7 A4 == phys 7 A4`), `Q2 − Q1 = −0.2170` (CI spans `0` at `n=9` obs quads, so underpowered rather than refuted).
3. **Scale-sensitive local fidelity `F_delta_linear_clamped` is lower on `Q2` in all `6/6` paired contrasts (`−0.0320` to `−0.0934`)** — even at `v=15`, where `Q2`'s cosine is `+0.3133` higher (`gain_ratio = 0.389` vs `0.604`).

---

## 2. Hypothesis B — Multi-Family Orthogonal-Subspace Calibration: *Novelty* vs *Lack of Support*

Fresh disjoint cohort `p03_multifamily_b5_b10` (`72` quads / `144` plays, forward-only `no_grad()`, `0/144` VJP on all 3 arms, `0` `[REDACTED]` tokens in `B9`/`B10`, `0` prompt overlap with `bae02_obs_train`/`dev`):
- **Expansion observable (for 5-family calibration):** `B5_inverted_clause_order` (harbor, 4 sent.), `B6_redundant_audit_trail` (harbor, **6 sent.** verbose).
- **Held-out novel observable:** `B7_delegated_three_hop` (harbor, 3-hop structural shift), `B8_botanical_domain_shift` (conservatory header & vocabulary shift).
- **Lack of support (`UNKNOWN` ground truth, ZERO labels used in subspace or thresholds):** `B4_unobservable_redacted` (`dev`), `B9_deferred_pending_signature` (no `[REDACTED]`), `B10_conflicting_equal_authority` (equal-rank tie).

### 2.1 Task Competence Across `B1–B10` (`acc_3c` / `UNKNOWN` rate)

| Family | `stock_qwen08b` (gated) | `30m_q1_ord` | `30m_q2_ord` |
| :--- | ---: | ---: | ---: |
| `B1_direct_order` (`n=64`) | `0.500` / `0.000` (`gex=0.000`) | `1.000` / `0.000` | `0.859` / `0.141` (`fav=1.000`) |
| `B2_quorum_corroboration` (`n=64`) | `0.500` / `0.000` | `0.500` / `0.000` | `0.359` / `0.344` (`fav=0.500`) |
| `B3_two_hop_alias` (`n=64`) | `0.531` / `0.000` | `1.000` / `0.000` | `0.766` / `0.188` (`fav=0.953`) |
| `B5_inverted_clause_order` (`n=24`) | `0.625` / `0.000` | **`1.000`** / `0.000` | **`1.000`** / `0.000` |
| `B6_redundant_audit_trail` (`n=24`) | `0.917` / `0.000` | **`1.000`** / `0.000` | **`1.000`** / `0.000` |
| `B7_delegated_three_hop` (`n=24`) | `0.667` / `0.000` | `0.667` / `0.042` (`fav=0.708`) | `0.667` / `0.000` (`fav=0.667`) |
| `B8_botanical_domain_shift` (`n=24`) | `0.708` / `0.000` | **`1.000`** / `0.000` | **`1.000`** / `0.000` |
| `B4_unobservable_redacted` (`n=64`, LOS) | `0.000` / `0.000` | `0.938` / `0.938` | `1.000` / `1.000` |
| `B9_deferred_pending_signature` (`n=24`, LOS) | `0.000` / `0.000` | **`0.042` / `0.042`** (`uadv=−0.53`) | **`1.000` / `1.000`** (`uadv=+1.40`) |
| **`B10_conflicting_equal_authority` (`n=24`, LOS)** | **`0.000` / `0.000`** | **`0.000` / `0.000`** (`uadv=−5.24`) | **`0.000` / `0.000`** (`uadv=−3.83`) |

Critical behavioral finding: **both `Q1` and `Q2` are confidently wrong (`0.0%` `UNKNOWN`, `unk_adv = −5.24 / −3.83`) on irreconcilable equal-authority conflict (`B10`)**, and `Q1` also misses `95.8%` of non-`[REDACTED]` deferred evidence (`B9`).

### 2.2 `H3_unit_perp_r16` Separation & Three-Way Rules (Zero `B4`/`B9`/`B10` Labels)

Three-way advisory classes: `NOMINAL`, `NOVEL_OBSERVABLE_REVIEW`, `UNKNOWN_LACK_OF_SUPPORT`.
- **Rule G (Geometric two-threshold band):** `tau_in = q99(seen_cal) × 1.15`; `tau_sup_geom = max(1.05·tau_in, 1.05·max_LOFO_q99)`.
- **Rule H (Hybrid):** Rule G OR incumbent output-only `unk_adv > q99(seen_cal)`.
- **Rule O (`q99`):** Output-only `unk_adv > q99(seen_cal)` (no observer).

| Arm (`cal_5fam_r16`) | `perp` `ALL_LOS vs B7/B8` AUROC (`B4 / B9 / B10`) | `unk_adv` `ALL_LOS vs B7/B8` (`B10`) | Rule | Seen `NOM` / `fLOS` | Novel `B7/B8` `REV` / `fLOS` | LOS `REC` / `->REV` / `MISS` |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| `stock_qwen08b` (neg ctrl) | `0.241` (`0.002 / 0.122 / 0.998`) | `0.684` (`0.952`) | `G` / `H` / `O` | `1.00/0.00` / `0.99/0.01` / `0.99/0.01` | `1.00/0.00` / `1.00/0.00` / `0.00/0.00` | `0.00/1.00/0.00` / `0.07/0.93/0.00` / `0.07/0.00/0.93` |
| **`30m_q1_ord`** | **`0.975`** (`0.999 / 0.885 / 1.000`) | `0.823` (`0.266`) | **`G`** | **`1.000 / 0.000`** | **`0.896 / 0.000`** | **`0.750 / 0.250 / 0.000`** |
| `30m_q1_ord` | — | — | **`H`** | `0.990 / 0.010` | `0.854 / 0.042` | **`0.786 / 0.214 / 0.000`** |
| `30m_q1_ord` | — | — | `O_q99` | `0.990 / 0.010` | `0.000 / 0.042` | `0.554 / 0.000 / 0.446` |
| **`30m_q2_ord`** | **`1.000`** (`1.000 / 1.000 / 1.000`) | `0.850` (`0.299`) | **`G`** | **`1.000 / 0.000`** | **`0.938 / 0.000`** | **`0.277 / 0.723 / 0.000`** |
| `30m_q2_ord` | — | — | **`H`** | `0.979 / 0.021` | `0.938 / 0.000` | **`0.616 / 0.384 / 0.000`** |
| `30m_q2_ord` | — | — | `O_q99` | `0.979 / 0.021` | `0.000 / 0.000` | `0.562 / 0.000 / 0.438` |

Per-family `B10` recall under `cal_5fam_r16`: `Q1` `G/H = 1.00`, `O_q99/O_0 = 0.00`; `Q2` `G/H = 0.00` (all `1.00` routed to `NOVEL_OBSERVABLE_REVIEW`, vs `0.79` `G_los` under `cal_3fam_r16`!), `O_q99/O_0 = 0.00`. Both looped arms achieve **`0.0%` missed lack-of-support as `NOMINAL`** under `G` and `H` (vs `43.8%–44.6%` missed under output-only `O_q99`). Rank sensitivity (`r=24`, `r=32`) keeps `Q2` `AUROC = 1.000` and `0.0%` novel `fLOS`, while inflating `tau_sup_geom` (`Q2` `G` `los_rec = 0.125 / 0.036`).

### 2.3 Crucial Negative / Confound Disclosure (`B6` 6-Sentence Length Shift)

Under `cal_3fam_r16` (fit on `B1–B3` only), the **observable** 6-sentence family `B6_redundant_audit_trail` produces high residual norm:
- `Q1`: median **`0.2566`** (max `0.2686`) — **higher than unobservable `B9`** (median `0.208`, max `0.246`)!
- `Q2`: median **`0.3290`** (max `0.3441`) — **higher than `B9`** (`0.326`) and right next to `B4` (`0.344`) and `B10` (`0.362`).
- Under `LOFO-5`, holding out any single family still triggers **`100%` novelty flags** (`> tau_in`, as expected for an unseen regime), and holding out `B6` pushed `tau_sup_geom` up to `0.2742` (`Q1`) and `0.3507` (`Q2`), cutting `Q2` `Rule G` `los_rec` from `0.455` → `0.277` (even though `B4 vs held-out B6` AUROC remained `0.984` on `Q1` / `0.936` on `Q2`).

**Bottom line:** `H3_unit_perp_r16` measures **combined representational distance (format/length + domain + epistemic support)**, NOT pure unobservability. It is genuinely promising as an **advisory review-routing signal** (catching `100%` of `B4`/`B9`/`B10` as at least `NOVEL_OBSERVABLE_REVIEW`, including `B10` where `unk_adv` completely fails), **not** a production abstention gate. Keeping `strong_out_3c` as incumbent and both `HOLD`s intact is strictly justified.

---

## 3. Formal Proofs, Tests & Receipt Hygiene

- **Lean `4.36.0`** ([NoveltySupportSeparation.lean](formal/NoveltySupportSeparation.lean), [qualification.json](formal/qualification.json)): **`PASS` — `58 / 58` theorems** (`14` `TraceFixerCore` + `19` PR `#25` `AdvisoryObserverInvariant` + `12` PR `#26` `TriageNonInterference` + `13` new `NoveltySupportSeparation`), `5.5 s`, `0` `sorry`, axioms strictly `propext` and `Quot.sound`. Formally proves `novelObservableReview ≠ unknownLackOfSupport`, fail-closed fault gating, host authorization/accounting non-interference, and non-compensatory HOLD preservation.
- **Receipts & tamper safety:** [p03_multifamily_cohort_manifest.json](receipts/p03_multifamily_cohort_manifest.json) (`sha = 4ae0f1d564611d55...`), [p03_extraction_summary.json](receipts/p03_extraction_summary.json) (`pre == post` SHA-256 on all 3 arms, `all_finite = true`), [p03_analysis_receipt.json](receipts/p03_analysis_receipt.json) (`zero_gpu`, `zero_los_labels_in_subspace_or_thresholds = true`).
