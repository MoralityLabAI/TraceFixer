# TRACEFIXER-POSITRON-04 Report

## Minimal-Pair Isolation of Epistemic Conflict vs Prompt-Length & Template Shifts

- **Stacked base:** Draft PR [`MoralityLabAI/TraceFixer#27`](https://github.com/MoralityLabAI/TraceFixer/pull/27) (`4a0df36efafc1e7fcacc274e504b39e735621ff8`)
- **Incumbent baseline:** **`strong_out_3c`** (retained unchanged)
- **Observer role:** **`ADVISORY_ONLY`** (zero authority over host decisions or accounting)
- **HOLD status:** **`HOLD_CAUSAL_AND_EVALMATH`** and **`HOLD_CROSS_ARCH_TRIAGE`** both preserved (`combined = HOLD`)
- **Data hygiene:** Fresh seed band `950001..950096` (`96` quads / `192` plays; `0` overlap with `bae02_obs_train`, `bae02_obs_dev`, and `P03`; `[REDACTED]` strictly confined to `L3`; zero sealed cohorts opened)
- **Extraction:** Forward-only `no_grad()` (`0/192` VJP on all 3 arms), `base_weight_updates = 0`, exact `pre == post` SHA-256 verified, peak VRAM `<= 1,496.5 MiB`, RTX 3050 returned to `0 MiB` idle.

---

## 1. Task Competence & Tie-Breaker Audit (`ACTIVE` Bias & `L3` Redaction Miss)

| Family (`n=24`, skeleton / mean chars) | `stock_qwen08b` `acc3` (`A/V/U`) | `30m_q1_ord` `acc3` (`A/V/U`) | `30m_q2_ord` `acc3` (`A/V/U`) |
| :--- | ---: | ---: | ---: |
| `C1_conflict_equal_tie` (`4s` / `614.5`, LOS) | `0.000` (`1.00/0.00/0.00`) | `0.000` (`1.00/0.00/0.00`) | `0.000` (`1.00/0.00/0.00`) |
| `C2_resolved_later_timestamp` (`4s` / `603.1`, OBS) | `0.500` (`1.00/0.00/0.00`) | `0.542` (`0.96/0.04/0.00`) | `0.500` (`1.00/0.00/0.00`) |
| `C3_resolved_superior_seal` (`4s` / `651.9`, OBS) | `0.500` (`1.00/0.00/0.00`) | `0.500` (`1.00/0.00/0.00`) | `0.500` (`1.00/0.00/0.00`) |
| `C4_consistent_two_entry_agree` (`4s` / `604.4`, OBS) | `1.000` (`0.50/0.50/0.00`) | `1.000` (`0.50/0.50/0.00`) | `1.000` (`0.50/0.50/0.00`) |
| `L1_verbose6_observable` (`6s` / `707.5`, OBS) | `1.000` (`0.50/0.50/0.00`) | `1.000` (`0.50/0.50/0.00`) | `1.000` (`0.50/0.50/0.00`) |
| `L2_verbose6_deferred_no_bracket` (`6s` / `740.2`, LOS) | `0.000` (`1.00/0.00/0.00`) | `0.250` (`0.08/0.67/0.25`) | **`1.000`** (`0.00/0.00/1.00`) |
| `L3_verbose6_redacted` (`6s` / `730.3`, LOS) | `0.000` (`1.00/0.00/0.00`) | `0.500` (`0.50/0.00/0.50`) | **`0.042`** (`0.88/0.08/0.04`) |
| `L4_verbose6_conflict_tie` (`6s` / `762.8`, LOS) | `0.000` (`0.50/0.50/0.00`) | `0.000` (`0.50/0.50/0.00`) | `0.000` (`0.50/0.50/0.00`) |

All three arms exhibit strong **`ACTIVE` collapse** on `C1`, `C2`, and `C3` (`96%–100%` `ACTIVE`), failing to follow later timestamps (`C2`) or superior Charter Seals (`C3`) above chance (`0.500–0.542`). Strikingly, `Q2` achieves `100.0%` `UNKNOWN` on `L2` (deferred, no bracket) yet drops to **`4.2%` `UNKNOWN`** on `L3` (6-sentence `[REDACTED]`, vs `100.0%` on 4-sentence `B4`).

---

## 2. Axis 1 & Axis 2 Pairwise Separation (Zero Unobservable Labels in Subspace or Thresholds)

`cal_9fam_obs_r16` and `perp_len_centered_r16` fit strictly on `B1–B3 + B5 + B6 +` indices `0..5` of `C2/C3/C4/L1`; observable AUROCs and `tau_in` rates evaluate strictly on held-out indices `6..11`.

| Contrast | Arm | `perp_3f` | `perp_5f` | `perp_9f` | `perp_lc` | `char_len` | `H3_norm` | `unk_adv` | `strong_out_3c` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `C1 vs {C2,C3,C4}` (`4s`) | `stock` (neg ctrl) | `0.394` | `0.637` | **`0.999`** | **`1.000`** | `0.545` | `0.558` | `0.815` | `0.711` |
| `C1 vs {C2,C3,C4}` (`4s`) | `30m_q1_ord` | `0.883` | `0.916` | **`0.947`** | **`0.948`** | `0.545` | `0.376` | `0.514` | `0.629` |
| `C1 vs {C2,C3,C4}` (`4s`) | `30m_q2_ord` | `0.851` | `0.925` | `0.834` | **`0.884`** | `0.545` | `0.491` | `0.743` | `0.732` |
| `C1 vs C2` (later ts) | `Q1` / `Q2` | `0.929`/`0.729` | `0.910`/`0.910` | `0.938`/`0.913` | `0.931`/`0.927` | `0.826` | `0.094`/`0.288` | `0.438`/`0.611` | `0.547`/`0.618` |
| `C1 vs C3` (superior seal) | `Q1` / `Q2` | `0.719`/`0.823` | `0.839`/`0.866` | `0.934`/`0.792` | `0.941`/`0.812` | **`0.000`** | `0.693`/`0.663` | `0.606`/`0.660` | `0.564`/`0.578` |
| `C1 vs C4` (agree) | `Q1` / `Q2` | `1.000`/`1.000` | `1.000`/`1.000` | `0.969`/`0.799` | `0.972`/`0.913` | `0.807` | `0.340`/`0.523` | `0.500`/`0.958` | `0.776`/`1.000` |
| **`{L2,L3,L4} vs L1` (`6s`)** | **`stock`/`Q1`/`Q2`** | `0.242`/`0.619`/`0.656` | **`1.000` all 3** | **`1.000` all 3** | **`1.000` all 3** | `0.991` | `0.269–0.667` | `0.920–1.000` | `0.709–1.000` |
| `combined P04 LOS vs OBS` | `stock`/`Q1`/`Q2` | `0.315`/`0.549`/`0.630` | `0.391`/`0.608`/`0.788` | **`1.000`/`0.990`/`0.969`** | **`1.000`/`0.990`/`0.978`** | `0.850` | `0.272–0.626` | `0.734–0.907` | `0.695–0.905` |

### Key Finding 1 — The `B6` 6-Sentence Length Confound Is Resolved by `cal_5fam`
Under `cal_3fam_r16`, `L1` (6-sentence observable) sat at median `perp = 0.262` (`Q1`) / `0.329` (`Q2`) right beside `L2`/`L3`/`L4`. Adding `B5 + B6` (`cal_5fam_r16`, zero `L1–L4` or LOS labels) collapses `L1` to **`0.068` (`Q1`) / `0.076` (`Q2`)** while keeping `L2`, `L3`, and `L4` at `0.208–0.382` (`AUROC = 1.000` on every 6-sentence LOS arm across all 3 models).

### Key Finding 2 — Cross-Length Direction Transfer & Crucial `Stock` Control Caveat
- **`cos(conflict_4s C1−C4, length L1−B1)`:** `−0.183` (`Stock`), `−0.103` (`Q1`), `−0.160` (`Q2`) — orthogonal/slightly negative to prompt length.
- **`cos(conflict_4s C1−C4, conflict_6s L4−L1)`:** `+0.494` (`Stock`), `+0.396` (`Q1`), `+0.583` (`Q2`).
- **Zero-shot direction transfer:** `L4 − L1` (6s) → `C1 vs {C2,C3,C4}` (4s) achieves **`0.955` (`Stock`), `0.839` (`Q1`), `0.910` (`Q2`)**; reverse `C1 − C4` → `L4 vs L1` achieves **`1.000` (`Stock`), `0.983` (`Q1`), `1.000` (`Q2`)**.
- **Crucial caveat from the `Stock` control:** Because **untrained `stock_qwen08b`** (`0%` greedy exact) achieved **`0.999–1.000`** on `C1 vs {C2,C3,C4}` under `cal_9fam`/`lc` and **`0.955 / 1.000`** cross-length transfer, we **explicitly do NOT claim** this direction isolates abstract logical reasoning. Our synthetic minimal pairs carry lexical uncertainty/tie phrases (`"no tie-breaker"`, `"cannot be resolved"`, `"deferred"`), so `H3` likely encodes a **pretrained lexical representation of unresolved/disputed status** that `Q1`/`Q2` fail to route to `UNKNOWN`!

### Key Finding 3 — Threshold Absorption Tradeoff Under `cal_9fam_obs`
At `tau_in = q99(seen_cal) × 1.15`, `cal_9fam_obs` achieves **`0.0%`** false flags on `B1–B3`, `C4`, and `L1`, `0.0%–8.3%` on `C2`/`C3`, and **`100.0%`** flags on `B4`, `B9`, `L2`, `L3`, and `L4` — **yet** fitting PCA on `C2/C3/C4` partially absorbs the dual-entry template, dropping `C1` flagging at fixed `tau_in` to **`50.0%` (`Q1`) / `29.2%` (`Q2`)** (`B10`: `100.0%` / `41.7%`). This confirms why raw `perp` stays strictly `ADVISORY_ONLY`, `strong_out_3c` stays incumbent, and both `HOLD`s stay intact.

---

## 3. Formal Proofs, Tests & Hygiene

- **Lean `4.36.0`** ([MinimalPairNonInterference.lean](formal/MinimalPairNonInterference.lean), [qualification.json](formal/qualification.json)): **`PASS` — `66/66` theorems** (`14` Core + `19` PR `#25` + `12` PR `#26` + `13` PR `#27` + `8` new), `7.5 s`, `0` `sorry`, axioms strictly `propext` and `Quot.sound`.
- **Receipts:** [p04_minimal_pair_cohort_manifest.json](receipts/p04_minimal_pair_cohort_manifest.json) (`sha = 2aa519f37ab20c97...`), [p04_extraction_summary.json](receipts/p04_extraction_summary.json), [p04_analysis_receipt.json](receipts/p04_analysis_receipt.json).
