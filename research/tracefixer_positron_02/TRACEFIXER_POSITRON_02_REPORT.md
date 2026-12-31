# TRACEFIXER-POSITRON-02: Improving Cross-Architecture Triage Fidelity Without Weakening the Host Gate

**Branch:** `research/tracefixer-positron-02` (stacked cleanly on PR `#25` `research/tracefixer-positron-01@d3e9066a21795ace008b250986a2887f42ca9457`)  
**Upstream Pins:** `MoralityLabAI/BPD@13e2df2dcf7b33b08c1814d07de5fa915332f71e` (`BAE-02`), `TraceFixer v0.1@c8ee09cb29787030cca4d2fa3748165dc8129635` (PR `#21`), `evalmath_preflight.py` blob `bc45006d675378ab963aae42dd3270939e25e150`.  
**Execution Envelope:** `100%` CPU-pure (`0 MiB` GPU VRAM), strict `bae02_obs_train` (`fit < 64`, `inner_val >= 64`) -> single frozen `bae02_obs_dev` evaluation, zero base-model edits, zero sealed cohorts opened.

---

## 1. Two Distinct `HOLD` Verdicts (Non-Compensatory)

| Track | Verdict | Exact Blocking Reason |
| :--- | :--- | :--- |
| **`BAE-02` Mechanistic / Causal** | **`HOLD_CAUSAL_AND_EVALMATH`** | Neither looped arm clears the `0.70` causal floor (`Q1: 0.545`, `Q2: 0.392`), low-rank curvature correction fails to lift either arm, `Q2` probes span `32->8` vs `Q1` `24->8` remaining visits, and `6/6` EvalMath preflights return `BLOCKED` (exit `2`). |
| **`TraceFixer-POSITRON` Cross-Arch Triage** | **`HOLD_CROSS_ARCH_TRIAGE`** | On `Q1`, `combo_strong_out_plus_dual`'s `+0.0303` Brier gain over `strong_out_3c` is **`92.4%` reproduced by `CTRL_permuted_intrinsic_sham` (`+0.0280`, EvalMath `CALIBRATE_SHAMS`)** — a textbook `GAUGE-05` regularization-attenuation artifact. On `Q2`, `dual` genuinely beats the permuted sham (`+0.0188` net Brier), yet stays below the `0.030` floor (`+0.0086`, `Holm p=0.557`). On `LORO` unseen-regime OOD, tight `q99×1.15` produces `100%` false abstention on held-out observable families. |
| **Combined Release Decision** | **`HOLD`** | Formalized in Lean `overallHold = mechanismHold \|\| triageHold` — clearing one track cannot clear release. Deterministic TraceFixer host gate remains untouched. |

---

## 2. Concrete Verified Triage Improvements Banked Under `HOLD`

1. **Upgraded 3-class + full-vocab output baseline (`strong_out_3c`) closes `Q2`'s `UNKNOWN` blind spot:** `out_margin_av` (`|logit_A - logit_V|`) ignored `logit_UNKNOWN`, hurting `30m_q2_ord` (`22.4%` `B1`–`B3` over-abstention). `strong_out_3c` lifts `Q2` `A1` mistakes from **`AUROC 0.8453 → 0.8884` (`Brier 0.1684 → 0.1349`, `r@50% 9.4% → 4.2%`, `+5` defects)** and `A2` rewrite flips from **`0.7792 → 0.8483` (`Brier 0.2099 → 0.1756`, `+7` defects)**.
2. **Zero-shot cross-architecture transfer (`Q1 ↔ Q2`) eliminates sign flips (vs `AGENCY-CODA-02` `0.29–0.48`):**
   - `Q1 → Q2`: `strong_out_3c` `0.8694` (within `0.8884`), `sign_inv_m_trend` `0.8355` (within `0.8351`), `combo_strong_out_plus_sign_inv` `0.8647` (`rank = 0.8657`).
   - `Q2 → Q1`: `out_margin_av` `0.9168` (within `0.9168`), `sign_inv_m_trend` `0.8486` (within `0.8438`), `strong_out_3c` `0.8365` (`rank = 0.8473`).
   - **Negative transfer control:** `readout_pullback_js` drops from within-arch `0.882–0.928` to **`0.638–0.644`** raw transfer (`0.623–0.732` rank-aligned) — JS trajectory shapes are NOT architecture-portable.
   - `stock_qwen08b` (`0.0%` greedy exact `< 0.60` floor) is automatically gated to **`UNKNOWN_COMPETENCE_GATE_FAILED`**.
3. **Unsupervised `B4` orthogonal-subspace support (`H3_unit_perp_r16`, zero `B4` labels used in fitting or thresholds):**
   - **Seen-family `B4` abstention jumps from `0.0% / 12.5% / 0.0%` → `100.0% / 100.0% / 100.0%`** (`AUROC = 1.000` on all 3 arms), with **`0.0% / 1.0% / 0.0%`** `B1`–`B3` false abstention at `q99×1.15` (and `0.0%–2.1%` on meaning-preserving rewrites at `q95×1.15`).
   - **`LORO` unseen-regime stress test (critical limitation):** Holding out any single observable regime (`B1`, `B2`, `B3`) causes `100%` false abstention at tight `q99×1.15`, **yet true `B4` separates cleanly from novel observable families on BOTH looped models** (`B4 vs unseen obs AUROC`: **`Q1 = 0.999–1.000`**, **`Q2 = 0.946–0.999`**, vs `Stock` failing at **`0.112–0.451`**). Broad multi-family calibration is needed before setting production `tau_perp`.
4. **Exact visit-span tangent law & negative curvature result (`Exp 4`):**
   - `Q1` `probe_0` (`phys 7`, `24` visits remaining: `cos=0.7145`) tracks `Q2` `probe_2` (`phys 15`, `24` remaining: **`0.7794`**), whereas `Q2` `probe_0` (`32` remaining) collapses to **`0.4124`**.
   - Low-rank bilinear/quadratic curvature correction fit strictly on `train` failed to lift either looped arm (`Q1`: `0.5453 → 0.5394`, `Q2`: `0.3920 → 0.3910`).

---

## 3. Experiment 1 Summary — Within-Arch Strict `train → dev` (`B1`–`B3`, `N = 48` Quads)

| Arm (`Target`) | Method | AUROC | AURC | Brier | ECE | `r@50%` | `ΔBrier` vs `strong_out_3c` (95% CI) | Holm $p$ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **`Q1` (`A1`, `32/192`)** | `out_margin_av` | `0.9168` | `0.0294` | `0.1138` | `0.1009` | `0.000` | `-0.0020 [-0.0091, +0.0048]` | `0.942` |
| **`Q1` (`A1`)** | `strong_out_3c` *(base)* | `0.8645` | `0.0387` | `0.1118` | `0.0825` | `0.000` | `0.0000` | — |
| **`Q1` (`A1`)** | `combo_strong_out_plus_dual` | `0.9484` | `0.0237` | `0.0815` | `0.0909` | `0.000` | `+0.0303 [+0.0231, +0.0377]` | `<1e-6` |
| **`Q1` (`A1`)** | **`CTRL_permuted_intrinsic_sham`** | **`0.9414`** | `0.0250` | **`0.0838`** | `0.0887` | `0.000` | **`+0.0280 [+0.0208, +0.0357]`** *(TRAP!)* | `<1e-6` |
| **`Q2` (`A1`, `65/192`)** | `out_margin_av` | `0.8453` | `0.1205` | `0.1684` | `0.1146` | `0.094` | `-0.0334 [-0.0459, -0.0213]` | `0.017` |
| **`Q2` (`A1`)** | `strong_out_3c` *(base)* | `0.8884` | `0.1029` | `0.1349` | `0.0871` | `0.042` | `0.0000` | — |
| **`Q2` (`A1`)** | **`combo_strong_out_plus_dual`** | **`0.9064`** | **`0.0966`** | **`0.1264`** | `0.1042` | **`0.021`** | **`+0.0086 [+0.0042, +0.0131]`** | `0.557` |
| **`Q2` (`A1`)** | `CTRL_permuted_intrinsic_sham` | `0.8740` | `0.1088` | `0.1452` | `0.0959` | `0.062` | `-0.0102 [-0.0210, -0.0002]` | `0.942` |

*(Full `stock_qwen08b`, `Q2 A2` rewrite flips, `CTRL_shuffled_visit_js`, and `6/6` unmodified `evalmath_preflight.py` `BLOCKED` outputs live in [`receipts/tracefixer_positron_02_receipt.json`](receipts/tracefixer_positron_02_receipt.json).)*

---

## 4. Formal Lean `4.36.0` Verification & `v0.2` Tamper Suite

- **Lean `4.36.0` ([`formal/qualification.json`](formal/qualification.json)):** **`PASS` — `45 / 45` theorems kernel-checked** (`14` unmodified `TraceFixerCore` + `19` unmodified PR `#25` `AdvisoryObserverInvariant` + `12` new `TriageNonInterference`), `0` `sorry`, `0` unexpected axioms (`propext`, `Quot.sound` only). Proves: `competence_fail_forces_unknown`, `perp_ood_forces_unknown`, `adapter_mismatch_forces_unknown`, `triage_recalibration_cannot_alter_auth`, `triage_v2_cannot_grant_or_bypass`, `perp_ood_cannot_weaken_host_block`, `mechanism_hold_cannot_be_cleared_by_triage_pass`, `triage_hold_cannot_be_cleared_by_mechanism_pass`, `release_requires_both_tracks_cleared`, `distinct_hold_reasons_witness`, and `triage_v2_preserves_step_and_accounting`.
- **`v0.2` Tamper & Non-Interference Suite (`Exp 5`):** **`9 / 9` passed** (valid nominal, positive-on-REJECTED, competence fail -> `UNKNOWN`, perp OOD on `REJECTED` stays blocked, cross-arch adapter mismatch, within-arch wrong source model, invalid `remaining_visits_to_readout`, invalid `vjp_cos_by_probe_train`, absent on `REJECTED`), with inert `channel: "note"` verified both prepended and appended.
- **Unmodified Host Gate:** Zero edits to `src/*`, `bin/*`, `demo/*`, `fixtures/*`, `research/veil_trace_07/*`, or `research/tracefixer_positron_01/*`.
