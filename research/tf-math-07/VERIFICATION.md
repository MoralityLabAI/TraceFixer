# TF-MATH-07 verification

Result commit: [617e256a1532f2dade7c3d718a3864e61082978c](https://github.com/MoralityLabAI/TraceFixer/tree/617e256a1532f2dade7c3d718a3864e61082978c/research/tf-math-07). See summary.json for all 15 receipt blob identities.

- Main frozen qualification, including 121,056 target checks, 484,224 action-gate checks, 60,528 layout pairs, 60,528 note pairs, 26,271 canonical append pairs, 150 count/ordinal cells and 1,201 uncached comparisons, reproduced exactly from remote source. All 121,056 valid admissions passed.
- Exact control and evidence algebra receipts replayed byte-identically.
- All six main-model receipts (shared and factorized, seeds 17/29/43) independently replayed byte-identically from the pinned result commit. All fifteen receipt identities matched the final report commit's Git tree before this verification update.
- Prefix exact control and all six prefix model receipts replayed byte-identically. Each prefix gradient check used 16 coordinates. The source qualifies exact label, local collision and layout checks on all 5,632 prefix rows.
- Runtime for training/replay: V8 tool isolate, Float64, no dependencies. Shell Node v22.16.0 present. Actual shell `git ls-remote https://github.com/MoralityLabAI/TraceFixer.git HEAD` returned exit 128, `Could not resolve host: github.com`. No fresh Git clone, standalone bundle, or Node CLI replay qualification. The commit-pinned code and receipts are the reproducibility package.
- `lean`, `lake` and `elan` were absent. No Lean kernel or axiom check claimed. Independent author/reviewer unavailable. Contextual-necessity arm is pure mathematical pooling on a separate self-authored fixture. Real verification and mechanistic repair remain open.
