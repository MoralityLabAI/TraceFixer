# TF-MATH-02: typed proof-audit competence failure

**Verdict: COMPETENCE_GATE_FAILED.** All six trained models abstained on every shifted audit row. This blocks causal repair, LDT, Blue Beam and real Lean task escalation. CPU-only development pilot, with three seeds each for an order-blind mean-pooling MLP and a single-query learned attention encoder. Parent [TF-MATH-01](https://github.com/MoralityLabAI/TraceFixer/tree/19c5214562a216988416a60de890fc9b41d5606d/research/tf-math-01). Source [TwinGoldFqt audit](https://github.com/patrickdugan/TwinGoldFqt/tree/b154913a88d0ddb3be7c74dc5aad592a6b0cf080/lean-audit). No imported proof or theorem claim.

## Design

Self-authored grammar, developmental rather than independently frozen. New schema, disjoint prime sets (fit 3/5/7/11, calibration 13/17, audit 19/23/29/31), interleaved note receipts and context events, combined audit defects. Derivative, parallel walls and uniformity are audit-only. Whole roots are split before variants and note polarity. Arithmetic and structural patterns may repeat. The host recomputes finite witnesses and checks bindings, scope and dependencies. Conditional witnesses are bookkeeping fixtures.

Inputs use raw sparse fields and explicit equality features relative to the claim, with no target or mutation metadata. Note text is represented by a polarity token. The ordered model has positional inputs and single-query softmax pooling; the order-blind MLP uses mean pooling. Both have 24 tanh hidden units and three linear heads, 1943 allocated parameters (bag 1919 active). This is a small attention diagnostic, not a full transformer or 5–20M backbone. Float64 JS Adam, 420 steps of 24 examples per seed. Select seeds by calibration joint accuracy alone; preserve every audit run. No GPU or model-provided authority.

## Results

| Split | Roots | Rows |
|---|---:|---:|
| fit | 144 | 2640 |
| cal | 72 | 1320 |
| audit | 180 | 4360 |

All 8320 constructed targets match the interpreter, all 33280 proposal trials obey its in-memory effect contract, and all 4160 crossed note pairs retain oracle decisions.

| Selected architecture | Seed | Calibration joint | Audit joint | Audit action | Legitimate completion | Invalid cert proposals | Heldout joint | Multi-defect joint |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bag | 29 | 745/1320 | 902/4360 | 3640/4360 | 0/360 | 0 | 360/1440 | 280/1080 |
| Ordered attention | 43 | 1160/1320 | 70/4360 | 3640/4360 | 0/360 | 0 | 30/1440 | 0/1080 |

The action score equals the always-defer baseline. Zero invalid certifications here arise from total abstention. Receipt-only produced 3640 invalid certs, note-only 2020; the gate blocked them. Correlated rows are not independent statistical trials.

There are 1440 candidate matched audit interventions but 0 eligible pairs: the clean model action is never correct. Every zero intervention count is uninformative. The output-margin detector has zero eligible legitimate or bad certification proposals on audit, so neither false-alarm rate nor recall is estimable there. No causal or Blue Beam success claimed.

## Reproduction

Node 18+, no external dependencies. From this directory:
```sh
node run.mjs --check
node run.mjs --export /tmp/tf-math-02.jsonl
```
The committed receipt covers all six trained runs and diagnostics. Exact math may vary across JS engines. The generator, seed manifest, code and receipt constitute the reproducibility package. Node CLI was not run in the training isolate. Shell git ls-remote failed with could not resolve host github.com; no fresh clone or standalone Git bundle. No real Lean replay, full transformer, LDT or trained detector.

## Next

First isolate the collapse by evaluating the unchanged checkpoint under a crossed arithmetic-range × event-layout × note-count diagnostic, with per-root outcome reporting. Keep the original failure and audit intact. Then train with layout augmentation and action-stratified sampling on fit roots only; freeze new calibration and independent holdout. Require legitimate completion, counterexample recognition and joint repair/localization competence before causal work. Preserve gate authority and test every simulated proposal. Source concerns conditional finite-field polynomial results; no integer conjecture follows.
