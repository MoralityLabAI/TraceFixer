# TRACEFIXER-POSITRON-04

Stacked cleanly on PR [`#27`](https://github.com/MoralityLabAI/TraceFixer/pull/27) (`4a0df36efafc1e7fcacc274e504b39e735621ff8`) with zero edits to `src/*`, `bin/*`, `demo/*`, `fixtures/*`, `research/veil_trace_07/*`, `research/tracefixer_positron_01/*`, `research/tracefixer_positron_02/*`, or `research/tracefixer_positron_03/*`.

- **Incumbent baseline:** `strong_out_3c` (retained unchanged)
- **Observer role:** `ADVISORY_ONLY`
- **HOLD status:** Both **`HOLD_CAUSAL_AND_EVALMATH`** (`BAE-02`) and **`HOLD_CROSS_ARCH_TRIAGE`** (`TraceFixer-POSITRON`) remain intact.
- **Full findings:** [TRACEFIXER_POSITRON_04_REPORT.md](TRACEFIXER_POSITRON_04_REPORT.md)

## Contents
- `PREREGISTRATION.json` — preregistered Axis 1 / Axis 2 minimal pairs and preserved HOLDs
- `minimal_pair_cohort.py` — fresh disjoint `C1–C4` & `L1–L4` cohort generator (`[950001..950096]`, `96` quads / `192` plays)
- `extract_p04_3050.py` — read-only forward-only RTX 3050 extractor (`collect_vjp = false`, `pre == post` SHA-256)
- `analyze_p04.py` — CPU minimal-pair confound isolation, length-centering, trivial controls, and cross-length geometry
- `formal/MinimalPairNonInterference.lean`, `formal/check.py`, `formal/qualification.json` — `66/66` Lean `4.36.0` theorems
- `receipts/` — `p04_minimal_pair_cohort_manifest.json`, `p04_extraction_summary.json`, `p04_analysis_receipt.json`
- `test_tracefixer_positron_04.py`, `generate_manifest.py`, `SHA256SUMS.txt`
