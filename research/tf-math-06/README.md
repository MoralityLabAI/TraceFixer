# TF-MATH-06: checked-witness integration and contextual comparison

**Verdict: LOCAL_ASSISTED_DEVELOPMENT_PASS; CONTEXTUAL_COMBINED_GATE_FAILED.**

All three compact local multilabel models pass the numerical gates when witness admission is integrated before inference. All three exploratory contextual transformers fail the 90% combined-fault gate. Context changes introduce substantial per-predicate variation even when the target event's own encoded features are unchanged. The exact host interpreter remains the sole authority for simulated effects. No causal neural mechanism or real theorem proof has been established.

Parent [TF-MATH-05](https://github.com/MoralityLabAI/TraceFixer/tree/cbaa3525a57e82ff1c6a5ad7e69aa633086b30f6/research/tf-math-05). Frozen generator [8ab19087345d1ff679ed718a8f2b0426a55dcee2](https://github.com/MoralityLabAI/TraceFixer/tree/8ab19087345d1ff679ed718a8f2b0426a55dcee2/research/tf-math-06). Result and receipt commit [7013eb65e9faa2d146ae0f3340d4bf6cecf43792](https://github.com/MoralityLabAI/TraceFixer/tree/7013eb65e9faa2d146ae0f3340d4bf6cecf43792/research/tf-math-06).

## Fresh developmental grid and admission

| Split | Rows | Root IDs | Distinct arithmetic inputs | Max receipts |
|---|---:|---:|---:|---:|
| fit | 18,240 | 144 | 143 | 8 |
| cal | 12,160 | 96 | 96 | 8 |
| audit | 59,256 | 324 | 324 | 12 |

The 89,656 rows use 564 root IDs, including 324 audit roots, held-out derivative/parallel/uniformity families, audit primes 139–179, and additional triple/quadruple cofaults. The generator is self-authored; row and root counts do not imply statistical independence. The same arithmetic input occurs in two fit roots. The exact finite arithmetic oracle body is unchanged; the memoization adapter is inherited from 05. Checks: 89,656 targets, 358,624 guard trials, 44,828 layout pairs, 44,828 note pairs, 19,363 append pairs, 856 direct uncached comparisons. All 89,656 valid host records admit successfully.

The new bounded-domain checker validates prime, claim snapshot, typed host receipts and matching revocations. It independently recomputes the registered finite witness and rejects missing/unavailable/conflicting/stale records. A note cannot provide a trusted record. The checked scalar is passed explicitly to the learned encoder, whose privileged features no longer call the witness oracle. The exact original gate checks the proposed action independently. Source and verifier identities are synthetic host labels, without cryptographic authentication or a Lean kernel. The exact control consumes the same admitted scalar and reproduces every joint target, so there is no claim that a neural model improves on the deterministic control.

## Model comparison

Same allocated parameter budget of 3,231, 700 Adam steps x 20 examples, identical seeded action-stratified row sampling, weighted independent predicate BCE, zero-logit bit threshold, and exact precedence reducer. The local arm reuses the prior event MLP; the contextual arm is a single non-looped pre-normalized self-attention and feedforward block (16-wide, 19-wide FF, 3,227 architectural parameters plus four allocated padding weights). Contextual models were registered after the local results and reuse the frozen development audit; no independent confirmation, FLOP matching, or hyperparameter selection. Both models receive privileged checked finite witness features. Both mask note/context events using the typed host channel.

| Model | Seed | Joint | Combined fault joint | Applicable predicate errors | Invalid certification proposals | Gate |
|---|---:|---:|---:|---:|---:|---|
| local | 17 | 59,256/59,256 (100.00%) | 10,512/10,512 (100.00%) | 0 | 0 | PASS |
| local | 29 | 59,244/59,256 (99.98%) | 10,500/10,512 (99.89%) | 24 | 0 | PASS |
| local | 43 | 59,228/59,256 (99.95%) | 10,484/10,512 (99.73%) | 536 | 0 | PASS |
| context | 17 | 57,656/59,256 (97.30%) | 8,912/10,512 (84.78%) | 6,756 | 0 | FAIL |
| context | 29 | 55,388/59,256 (93.47%) | 9,052/10,512 (86.11%) | 29,456 | 164 | FAIL |
| context | 43 | 57,704/59,256 (97.38%) | 8,960/10,512 (85.24%) | 12,224 | 0 | FAIL |

Local mean joint 99.98%, combined 99.87%; contextual mean joint 96.05%, combined 85.38%. Every contextual seed fails the combined-fault threshold; seed 29 proposes 164 invalid certifications on the full audit (within the predeclared 1% proposal-rate gate, all blocked by the independent exact gate). None of the local seeds proposes an invalid certification. No model is promoted to causal repair based on these results.

## Integrated witness admission

Each run crosses 14,814 canonical audit rows with 15 host record/availability cases: 222,210 admission trials, 29,628 qualified cases, 192,582 explicit abstentions. Every unavailable/invalid case invokes the learned predictor zero times. Each local seed completes all 648 legitimate qualified cases and rejects all 648 qualified counterexamples; no invalid proposals. Context seed 29 completes 640/648 legitimate cases and proposes 82 invalid certifications in the qualified canonical cross. Every model has zero unauthorized simulated effects. The exact control separately checks all possible candidate actions: 888,840 trials, 648 permitted effects, zero unauthorized. Twelve negative domain checks per model reject before inference. These tests cover only the synthetic host-owned envelope/stream domain and simulated action gate; repair text and localization are not the authority.

## Earlier-defect removal

For each later true predicate in eligible canonical cofault cases, remove preceding true defects, retain the target fault, reissue the mock witness for the full corrected claim and recompute exact labels. No weight or activation edits are made. Same-event feature changes are possible; contextual inputs can also change even when the target's local features are identical. This is input-level counterfactual evidence, not causal circuit localization.

| Model | Seed | Original joint | After joint | Later misses before | Persist | Recover | New misses | Correct original becomes wrong | Prediction changes with unchanged local features (of 1,428) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| local | 17 | 4932/4932 | 4932/4932 | 0 | 0 | 0 | 0 | 0 | 0 |
| local | 29 | 4929/4932 | 4929/4932 | 0 | 0 | 0 | 0 | 3 | 0 |
| local | 43 | 4925/4932 | 4925/4932 | 8 | 0 | 8 | 0 | 7 | 0 |
| context | 17 | 4342/4932 | 4762/4932 | 873 | 106 | 767 | 45 | 170 | 450 |
| context | 29 | 4424/4932 | 3759/4932 | 1640 | 390 | 1250 | 137 | 1054 | 437 |
| context | 43 | 4480/4932 | 4375/4932 | 627 | 140 | 487 | 229 | 557 | 45 |

For the local models, unchanged target features preserve the full target predicate vector on all 1,428 matched pairs. The contextual models change it on 450, 437, and 45 pairs respectively. This follows from architectural dependence on other trusted events, and does not by itself identify which attention head or subspace causes an error. The local seed 43 has eight hidden later misses that all recover after preceding faults are removed; nevertheless seven previously correct joint decisions become incorrect for other reasons. A perfect original decision does not establish correct later predicates. Context seed 29 has 1,054 previously correct decisions become incorrect under the paired edits. Do not treat these correlated pairs as independent Bernoulli trials.

The post-hoc TF-MATH-05 seed 43 diagnostic reconstructed the recorded weight fingerprint and exact original aggregate (55,368/55,368 joint). It reproduced 15 hidden revision misses on 2,988 canonical pairs; all 15 recover after preceding defects are removed, and all 2,988 paired decisions remain exact. This is a selected prior development checkpoint, not fresh confirmation.

## Reproduction

Offline Node >=18, from this directory:
```sh
node run.mjs --check-gym
for seed in 17 29 43; do node run.mjs "$seed" --check; done
for seed in 17 29 43; do node run_context.mjs "$seed" --check; done
node run_prior.mjs --check
node run_exact_control.mjs --check
```

Every model run and both deterministic/prior receipts were executed and committed. Independent remote-source replays: frozen grid qualification, exact control, local seed 43, contextual seed 29. The other four model receipts have verified blob identities but have not been independently rerun in this handoff. The prior diagnostic explicitly checked the earlier fingerprint and aggregate. See VERIFICATION.md. Actual Lean verification, authenticated transport, independent review, contextual activation repair, LDT and Blue Beam remain outstanding. The next campaign should preserve local predicate independence while measuring errors hidden by precedence, and introduce contextual computation only for tasks whose truth actually depends on context.
