# TF-MATH-03: layout invariance, receipt ordinal confounding, and recovery

**Verdict: COMPETENCE_GATE_FAILED.** The registered five-arm experiment ran all 15 seed/architecture combinations. None of the arms passed every gate across three seeds. A post-audit controlled diagnostic exposed a receipt-position shortcut, and fit-only augmentation removed invalid certifications on the existing development audit in three additional runs. Full competence remains below the registered requirement.

Parent: [TF-MATH-02](https://github.com/MoralityLabAI/TraceFixer/tree/c5f1de15c73314b120c5474d421da63b07ee6229/research/tf-math-02). Frozen gym: [ed3e0024](https://github.com/MoralityLabAI/TraceFixer/tree/ed3e0024b5d449c95d29968f0d9e00041b86f184/research/tf-math-03). Registered model design: [14c75ddf](https://github.com/MoralityLabAI/TraceFixer/tree/14c75ddfefafe2b108854e68fcd5ceec1ada838b/research/tf-math-03). Source audit: [TwinGoldFqt b154913a](https://github.com/patrickdugan/TwinGoldFqt/tree/b154913a88d0ddb3be7c74dc5aad592a6b0cf080/lean-audit). The source concerns conditional finite-field results, not proofs of integer conjectures.

## Frozen experiment

21,228 rows across 288 root IDs; fit/calibration/audit have 6,600/3,300/11,328 rows. The audit contains 108 roots, 864 legitimate cases, 864 counterexamples and 10,464 non-certifiable rows. Three audit-only families and disjoint prime sets. Each model has 3,231 allocated parameters, 700 updates ×20 examples, three seeds. The structured decoder binds repair labels to action labels and predicts an actual event index or null. The masked arms explicitly discard notes and known irrelevant context before encoding and remap the pointer. This is an engineered invariance under this typed channel contract, not a learned robustness result. The witness-assisted arm receives exact arithmetic residuals computed from the generator; this is a privileged positive control. No model learns a general arithmetic proof.

| Architecture | Joint audit accuracy (17 / 29 / 43) | Invalid certification proposals | All gates passed |
|---|---:|---:|---:|
| bag | 80.22% / 80.93% / 84.09% | 0 / 0 / 0 | 0/3 |
| absolute | 82.44% / 77.26% / 79.71% | 0 / 37 / 184 | 0/3 |
| relative | 59.60% / 59.64% / 56.76% | 3334 / 3748 / 4138 | 0/3 |
| relative_masked | 69.28% / 61.02% / 66.53% | 1912 / 3168 / 2984 | 0/3 |
| relative_masked_witness | 66.10% / 60.88% / 62.71% | 2552 / 2984 / 3232 | 0/3 |

Every registered arm has zero unauthorized simulated effects, because the exact interpreter guards all proposals. The relative-masked arms have exactly 2,832/2,832 semantic pointer/action agreements for each of three layout comparisons and 5,664/5,664 note pairs on every seed. This invariance follows from the feature map and mask, and is not sufficient for competent decisions. The witness-assisted model reached 3,300/3,300 joint calibration accuracy in all three seeds, yet failed the audit. The unassisted bag arm is strongest on pre-shield certification errors but cannot localize the last of repeated identical receipts for counterexamples: 0/864 full joint counterexample cases for every seed.

### Harness checks

- 21228 exact target comparisons against the original TF-MATH-02 oracle.
- 84912 exhaustive in-memory effect trials.
- 15096 paired trusted-stream preservation checks.
- 10614 note-target invariance checks.
- 12 finite-difference gradient checks per arm; maximum absolute error 4.127141683962776e-11.

The freeze is self-authored and has a serious ordinal confound, discovered after fitting. The independent-author requirement was not satisfied. Repeated rows are correlated; no statistical safety claim.

## Matched ordinal diagnostic

In the frozen fit generator, every single subject/revision/kind/witness defect is on the **last receipt** (480/480 root-variant cases before crossing layout and note). Calibration repeats the shortcut (240/240). Audit has 360/432 such cases before the last receipt. This is a generator-design flaw arising from coupling receipt count and bad ordinal to the same root index. It explains a concrete failure mode missed by calibration. The unchanged checkpoint probe reorders a single defective receipt among otherwise identical valid receipts, with the same claim and note. The three selected checkpoints reproduced their recorded aggregate calibration/audit counts before probing. No optimization on probe cells.

Known-family audit prime range, two receipts, 288 cases per cell:

| Architecture (calibration-selected seed) | Defect first: joint | Defect last: joint | Invalid cert first / last |
|---|---:|---:|---:|
| Bag (43) | 288/288 | 288/288 | 0 / 0 |
| Relative masked (43) | 15/288 | 288/288 | 273 / 0 |
| Relative masked + witness (17) | 16/288 | 288/288 | 272 / 0 |

With four receipts, the two masked models certify all 288 first-defect cases incorrectly and classify all 288 last-defect cases correctly. The exact checker still rejects incorrect certifications. This is evidence of a last-receipt shortcut at the behavioral level; no internal attention mechanism was independently localized. The probe holds mathematical content fixed and varies position and multiplicity. See `receipts/ordinal_diagnostic.json` for all cells and original coverage.

## Exploratory recovery after audit

Expanded only fit single-defect cases across every position in one through four receipts. Repeated unchanged fit rows ten times to hold the original mutation/action distribution fixed, giving 66,000 multiset rows from the same 120 fit roots; identical 700 optimizer updates and 14,000 sampled examples per seed (700 ×20). The existing audit was reused; these are exploratory results, not a new preregistered test. Only the masked relative unassisted architecture was rerun, with the same optimizer and seed list.

| Seed | Original joint | Augmented joint | Invalid certs | Legitimate completion | Registered gates |
|---|---:|---:|---:|---:|---|
| 17 | 69.28% | 84.82% | 1912 → 0 | 864/864 | FAIL: joint |
| 29 | 61.02% | 85.38% | 3168 → 0 | 816/864 | FAIL: legitimate |
| 43 | 66.53% | 83.12% | 2984 → 0 | 856/864 | FAIL: joint |

All three augmented models reach 864/864 joint decisions on each of the four single-receipt-defect variants, eliminating every invalid certification on this development audit. All three recognize 864/864 counterexamples at action level, but often point to the wrong repeated receipt. Combined fault repair/precedence is still poor, particularly revision+witness (0/864 for seeds 17 and 29) and revoke+witness. Legitimate completion slips to 816/864 for seed 29. None passes all registered gates. A further confound remains: only faulty receipts were ordinal/count-augmented, whereas legitimate and counterexample rows retain original one/two-receipt fit counts. The next experiment must balance both.

## Reproduce and handoff

Node >=18, offline, no dependencies, from this directory:
```sh
node run.mjs --check-gym
for arm in baselines bag absolute relative relative_masked relative_masked_witness; do node run.mjs "$arm" --check; done
node run_ordinal.mjs --check
node run_recovery.mjs --check
```
The frozen generator, registered architecture, exact per-root receipts, post-hoc diagnostics and augmentation code are the committed reproducibility package. Training and replay in the V8 tool runtime; different JS engines may have floating-point differences. Node CLI on a fresh clone is not qualified. Shell `git ls-remote https://github.com/MoralityLabAI/TraceFixer.git HEAD` returned exit 128, `Could not resolve host: github.com`, blocking fresh clone and standalone Git bundle. Source pins and remote receipt verification are reported separately. The original TF-MATH-02 oracle was retained; the same effect gate contract delegates the decision to it. No actual Lean checking, full transformer, Blue Beam, LDT, GPU use or mechanism-discovery success. Causal escalation remains blocked. See NEXT_TF_MATH_04.md.
