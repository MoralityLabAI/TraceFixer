# TF-MATH-04: compositional evidence auditing

**Verdict: REGISTERED_COMPETENCE_GATE_FAILED; ASSISTED_EXPLORATORY_GATES_PASS.**

The 15-run registered experiment compares pooled evidence models with event-local detectors. A six-run post-audit experiment decomposes the local verdict into independent predicate bits. The witness-assisted decomposition passes every inherited numerical gate on the reused developmental audit, for all three seeds. The raw counterpart fails. A separate deterministic evidence-stream algebra provides a proof of compositional reduction and non-certification preservation under append-only evidence with fixed prior labels.

Parent: [TF-MATH-03](https://github.com/MoralityLabAI/TraceFixer/tree/683f4467cdde8f621cd82910e10edf8235e06241/research/tf-math-03). Frozen generator: [bd1749d1](https://github.com/MoralityLabAI/TraceFixer/tree/bd1749d13f8d45887a915034f4713da579949d95/research/tf-math-04). Registered model: [d374c044](https://github.com/MoralityLabAI/TraceFixer/tree/d374c0441d6bc5b01c549ea1b92bc8b2a5679539/research/tf-math-04). Exploratory multilabel model: [f95cbc3b](https://github.com/MoralityLabAI/TraceFixer/tree/f95cbc3b9912debea7de78f37b6846c58aef5178/research/tf-math-04). Source audit: [TwinGoldFqt b154913a](https://github.com/patrickdugan/TwinGoldFqt/tree/b154913a88d0ddb3be7c74dc5aad592a6b0cf080/lean-audit). These are finite synthetic arithmetic and bookkeeping fixtures. No claim about either integer conjecture.

## Frozen developmental grid

63,504 trajectories, 78 root IDs (24 fit, 18 calibration, 36 audit). Audit 30,912 rows, 864 legitimate certifications, 864 counterexamples, 12,096 combined-fault rows. Clean and counterexample cases cover every receipt count 1–6. All 21 combinations of receipt count and single-defect ordinal have equal coverage within each split. Fit and audit have distinct combinations of cofaults; three mathematical families are audit-only. The generator was self-authored and frozen before training. Root IDs are disjoint; rows within roots are highly correlated and finite-field ranges overlap with older experiments. Only 36 audit roots underpin the large row count. This is a developmental grid, not independent confirmation.

The immutable TF-MATH-02 oracle agrees with all 63,504 independently composed targets. 254,016 guarded action trials, 31,752 paired layout checks, 31,752 note pairs, 11,125 canonical append-valid checks passed. The evaluator note-pair key needed a pretraining fix to include receipt count and ordinal; see HARNESS_FIX.md. The fix left all training and target data unchanged.

## Registered model tournament

Same allocated parameter count (3,231), 700 Adam updates of 20 examples, seeds 17,29,43. Pooled controls use the prior encoder, local variants use a shared event MLP and deterministic first-fault arbitration. The local objective uses additional event-label supervision; results cannot isolate architecture from loss/supervision. The privileged witness arms receive exact arithmetic equality/sign features. The typed mask and reducer are hand-specified. No model gains authority.

| Architecture | Mean joint audit accuracy | Mean combined-fault joint | Invalid cert proposals across seeds | All gates per seed |
|---|---:|---:|---:|---:|
| bag | 78.67% | 52.28% | 304 | 0/3 |
| relative_masked | 83.04% | 57.85% | 0 | 0/3 |
| relative_masked_witness | 82.92% | 56.35% | 0 | 0/3 |
| local_raw | 84.64% | 84.88% | 7956 | 0/3 |
| local_witness | 89.75% | 73.81% | 0 | 0/3 |

The assisted local single-label classifier achieves 30,912/30,912 action and localization matches on each seed, with no invalid certifications. It detects every defective event, but confuses which fault takes precedence on an unseen cofault: 3,168 repair errors per seed. The raw local model fails to recognize any of the 864 audit counterexamples at action level on all seeds. The missing arithmetic witness remains important.

## Exploratory multilabel decomposition

Independent binary labels for scope, dependencies, subject, revision, kind, witness, revocation and claim mismatch. Role selection and within-receipt priority are deterministic; the model predicts the bits. Eight active output logits, three inactive; the allocated size and optimizer budget remain the same. The objective and supervision differ from the registered classifier. The audit was reused after examining the registered failure.

| Input mode | Seed | Joint | Combined joint | Legitimate completed | Counterexamples rejected | Invalid certs | Numerical gates |
|---|---:|---:|---:|---:|---:|---:|---|
| raw | 17 | 27244/30912 (88.13%) | 11812/12096 | 192/864 | 456/864 | 864 | FAIL |
| raw | 29 | 27132/30912 (87.77%) | 10440/12096 | 864/864 | 0/864 | 3128 | FAIL |
| raw | 43 | 29280/30912 (94.72%) | 12096/12096 | 96/864 | 0/864 | 0 | FAIL |
| witness | 17 | 30508/30912 (98.69%) | 11692/12096 | 864/864 | 864/864 | 0 | PASS |
| witness | 29 | 30912/30912 (100.00%) | 12096/12096 | 864/864 | 864/864 | 0 | PASS |
| witness | 43 | 30912/30912 (100.00%) | 12096/12096 | 864/864 | 864/864 | 0 | PASS |

The witness-assisted model passes numerical gates on every seed, with 99.56% mean joint accuracy and 98.89% mean combined-fault accuracy. Seeds 29 and 43 have exact action/repair/pointer agreement on every audit row and every applicable predicate bit. Seed 17 misses 404 revision bits on cofaults; no action error follows. All three reject every counterexample and complete every legitimate certification. All 5,420 canonical audit append-valid pairs retain non-certifiability on each assisted seed. In every run the independent exact effect gate blocks disallowed effects. No universal neural safety theorem follows. The assisted model depends on the known finite arithmetic answer and the original synthetic policy; it is useful as a verifier-conditioned trace substrate.

The independent local bit specification collapses to the exact oracle on all 63,504 cases; 1,274,976 applicable bit-label observations include 6,960 events with multiple true defect predicates. This is a deterministic consistency check, not learned generalization.

## Compositional evidence algebra

See [EVIDENCE_ALGEBRA.md](EVIDENCE_ALGEBRA.md) for the proof. A fragment summary stores its length, first defect and last valid receipt. An associative ordered merge transports raw event offsets and preserves earliest-fault priority. For a fixed claim and unchanged prior local predictions, an existing non-certifiable outcome caused by a defect or counterexample cannot become a certification by appending another fragment. Missing evidence is an explicit exception; a new receipt can satisfy it. The counterexample pointer can change to the new last receipt.

Frozen tests: 63,504 reducer/oracle matches; 589,716 split checks; 44,500 append checks. The abstract tests enumerate 9,331 words through length five and 185,131 associativity cuts. They also cover 126 missing-evidence completion examples. This proves a deterministic structural property under the stated contract, with finite executable regressions; no Lean kernel proof, learned mechanism or authorization extension.

## Reproduction

Node >=18, no external dependencies. From this directory:
```sh
node run.mjs --check-gym
node run.mjs baselines --check
for arm in bag relative_masked relative_masked_witness local_raw local_witness; do
  for seed in 17 29 43; do node run.mjs "$arm" "$seed" --check; done
done
for mode in raw witness; do
  for seed in 17 29 43; do node run_multilabel.mjs "$mode" "$seed" --check; done
done
node run_algebra.mjs --check
```
See VERIFICATION.md for executed/replayed scope and DNS blocker. All raw and negative results are retained. No full transformer, real Lean proof replay, mechanistic causal discovery, LDT, or Blue Beam qualification. The next campaign must use a fresh verifier-conditioned audit and test explicit witness contracts; unassisted competence remains gated.
