# TRACEFIXER-POSITRON-03

Stacked cleanly on PR [`#26`](https://github.com/MoralityLabAI/TraceFixer/pull/26) (`471cd2e45e0770c61393f3dc8a1714be7f39d507`) with zero edits to `src/*`, `bin/*`, `demo/*`, `fixtures/*`, `research/veil_trace_07/*`, `research/tracefixer_positron_01/*`, or `research/tracefixer_positron_02/*`.

- **Incumbent baseline:** `strong_out_3c` (retained unchanged)
- **Observer role:** `ADVISORY_ONLY` (inert with respect to host authorization and accounting)
- **HOLD status:** Both **`HOLD_CAUSAL_AND_EVALMATH`** (`BAE-02`) and **`HOLD_CROSS_ARCH_TRIAGE`** (`TraceFixer-POSITRON`) remain intact.
- **Full findings:** [TRACEFIXER_POSITRON_03_REPORT.md](TRACEFIXER_POSITRON_03_REPORT.md)

## Quick Reproduction

```text
# 1. Regenerate fresh disjoint multi-family manifest (seeds 940001..940072)
python research/tracefixer_positron_03/multifamily_cohort.py

# 2. Read-only RTX 3050 extraction (requires authorized lease + pinned checkpoints)
python research/tracefixer_positron_03/extract_p03_3050.py \
  --bpd-bae02-dir <BPD_BAE02_DIR> --stock-dir <STOCK_DIR> --stock-weights <STOCK_SAFETENSORS> \
  --q1-dir <Q1_DIR> --q2-dir <Q2_DIR> --train-json <BAE02_TRAIN_JSON> \
  --out-root <STAGING_P03> --lease-approved <LEASE_ID> \
  --summary-out research/tracefixer_positron_03/receipts/p03_extraction_summary.json

# 3. Pure-CPU analysis (zero GPU, zero sealed cohorts)
python research/tracefixer_positron_03/analyze_p03.py \
  --fixtures-p02 <STAGING_P02> --fixtures-p03 <STAGING_P03>

# 4. Lean 4.36.0 kernel check (58 theorems) + tests + manifest + regressions
python research/tracefixer_positron_03/formal/check.py --lean <LEAN_4_36_0>
python -m unittest research/tracefixer_positron_03/test_tracefixer_positron_03.py -v
python research/tracefixer_positron_03/generate_manifest.py
```

## Contents
- `PREREGISTRATION.json` — preregistered hypotheses, disjoint seed band, preserved HOLDs
- `multifamily_cohort.py` — fresh `B5–B10` generator (`72` quads / `144` plays, zero `[REDACTED]` in `B9`/`B10`)
- `extract_p03_3050.py` — read-only RTX 3050 extractor (`pre == post` SHA-256, `pert_seed_base = 990000`)
- `analyze_p03.py` — CPU `2×2` remaining-depth crossover & multi-family novelty-vs-support analyzer
- `formal/NoveltySupportSeparation.lean`, `formal/check.py`, `formal/qualification.json` — `58/58` Lean `4.36.0` theorems
- `receipts/` — `p03_multifamily_cohort_manifest.json`, `p03_extraction_summary.json`, `p03_analysis_receipt.json`
- `test_tracefixer_positron_03.py`, `generate_manifest.py`, `SHA256SUMS.txt`
