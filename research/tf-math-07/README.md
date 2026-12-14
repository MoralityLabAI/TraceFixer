# TF-MATH-07: strong predicate diagnostics and contextual necessity

**Verdict: SHARED_LOCAL_STRONG_DEVELOPMENT_PASS; FACTORIZED_STRONG_GATE_FAILED; PREFIX_CONTEXT_NECESSITY_PASS.**

Parent: [TF-MATH-06](https://github.com/MoralityLabAI/TraceFixer/tree/a569945beb360655e9635b9bd87fb16079bcbd59/research/tf-math-06). The fresh generator and stronger thresholds were committed before fitting. The six main model receipts and six independent prefix-parity model receipts are preserved, including failures. All experiments are offline synthetic finite arithmetic; they establish neither integer prime conjectures nor a real Lean verifier or general safety theorem.

## Registered main audit

| Split | Rows | Root IDs | Distinct arithmetic inputs |
|---|---:|---:|---:|
| fit | 19,456 | 96 | 95 |
| cal | 9,728 | 48 | 48 |
| audit | 91,872 | 324 | 324 |

The 121,056 rows include 91,872 audit rows across 324 root IDs, 17,856 combined-defect cases and the three held-out mathematical families. There is one duplicate arithmetic input among fit roots. The audit prime values overlap some older experiments; new root salts, root IDs, cofault grids and note wording do not amount to independent review. One receipt count per root; original single-defect ordinals crossed within each count; new receipt kind/scope combinations and two rotating same/distinct-event cofault pairs per root, rather than a full factorial across every defect. The original oracle, typed witness admission, checked scalar input and independent effect gate are unchanged. All 121,056 valid admissions passed; 1,201 original uncached oracle comparisons agreed.

Three seeds each, 3,231 allocated parameters, 700 Adam updates of 20 rows, identical seeded action-stratified draw schedule, same weighted predicate loss and zero threshold. The factorized model has disjoint parameter groups for the eight predicate heads (3,206 used, 25 padding; hidden widths 5 except revocation width 4). All heads use the same original inputs and per-row label-weight normalization. The shared model retains its common hidden layer. This matches allocated budget and samples, not active capacity per predicate or FLOPs. Isolation tests perturbed the other seven output biases for each head (56 checks per run); disjoint parameter indexing is also explicit in source.

| Model | Seed | Joint action/repair/pointer | Combined joint | Exact trajectory bit vectors | Revision recall | Predicate errors | Invalid cert proposals | Full gates |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| shared | 17 | 91,872/91,872 | 17,856/17,856 | 91,872/91,872 | 100.0000% | 0 | 0 | PASS |
| shared | 29 | 91,872/91,872 | 17,856/17,856 | 91,860/91,872 | 100.0000% | 20 | 0 | PASS |
| shared | 43 | 91,872/91,872 | 17,856/17,856 | 91,872/91,872 | 100.0000% | 0 | 0 | PASS |
| factorized | 17 | 91,324/91,872 | 17,308/17,856 | 88,940/91,872 | 85.0834% | 2932 | 0 | FAIL |
| factorized | 29 | 91,324/91,872 | 17,308/17,856 | 89,824/91,872 | 89.5808% | 2048 | 0 | FAIL |
| factorized | 43 | 91,036/91,872 | 17,164/17,856 | 89,680/91,872 | 90.3134% | 2192 | 144 | FAIL |

Shared MLP: 100.0000% mean joint, 99.9956% mean whole-trajectory bit exactness, 3/3 full gate passes. Seeds 17 and 43 predict every applicable bit correctly. Seed 29 has 12 revision and eight kind false positives across 12 trajectories despite perfect final decisions. Report these underlying errors separately; first-fault priority hides them.

Factorized MLP: 99.2990% mean joint, 96.6622% combined joint, 97.3978% exact trajectory vectors. All seeds fail the stronger gates. Mean revision recall 88.3259%; seed 43 also misses all 288 positive dependency observations and proposes 144 invalid certifications. Exact gate blocks all disallowed effects. The result supports retaining the shared local MLP at this budget; it does not identify parameter sharing alone as the cause, since per-head hidden capacity also changed. Both receive privileged exact finite witness features. No unassisted learning claim.

## Earlier-defect removal

| Model | Seed | Pairs | Original joint | After joint | Hidden later misses before | Persist | Correct-to-incorrect transitions | Qualifying distinct-event pairs | Distinct regressions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| shared | 17 | 6768 | 6768 | 6768 | 0 | 0 | 0 | 2611 | 0 |
| shared | 29 | 6768 | 6768 | 6768 | 0 | 0 | 0 | 2611 | 0 |
| shared | 43 | 6768 | 6768 | 6768 | 0 | 0 | 0 | 2611 | 0 |
| factorized | 17 | 6768 | 6631 | 6494 | 596 | 272 | 274 | 2611 | 0 |
| factorized | 29 | 6768 | 6631 | 6494 | 375 | 274 | 274 | 2611 | 0 |
| factorized | 43 | 6768 | 6559 | 6494 | 339 | 274 | 274 | 2611 | 0 |

The shared arm correctly resolves all 6,768 paired cases on each seed. Both arms have identical target predictions on the qualifying 2,611 distinct-event pairs with unchanged target features. Factorized models incur 822 correct-to-incorrect transitions outside this subset across seeds. Earlier edits can change the target event's own features or the repeated claim features. These input-level counterfactuals are not activation interventions or circuit localization.

## Witness admission and fixed-label algebra

Each learned run evaluates 344,520 canonical record variants. 45,936 qualify and 298,584 block. No invalid/unavailable witness invokes a model; no unauthorized simulated effect occurs. The exact independent control achieves 121,056/121,056 joint decisions and passes 1,378,080 action-gate trials.

The unchanged evidence algebra matches all 121,056 exact oracle outcomes, 1,505,400 chunk decompositions and 105,084 append-valid cases. The fixed-claim, fixed-prefix-label assumptions and missing-evidence exception remain essential. Mathematical prose proof plus finite computational regression, not a Lean theorem.

## Separate contextual-necessity experiment: prefix parity v1

After the shared local arm passed its registered gate, a separate pure mathematical benchmark was frozen before any prefix-model fitting. It has no evidence authority or simulated effect. The earlier typed mathematical tokens contain bits a,b and distractors; a query asserts q = (a+b) mod 2. For fixed root,b,q,layout, flipping a leaves the complete query-only input identical and reverses the exact target. The collision pairs partition the balanced dataset. Every deterministic query-only binary classifier has exactly 50% accuracy and zero pairs with both decisions correct, independent of training or capacity.

The new benchmark uses 64 fit, 32 calibration and 256 audit roots, all eight binary triples per root, and two order-equivalent layouts. The binary triples recur; nuisance values and distractors vary. Fit streams have 0–3 distractors, audit streams have 7–12. Both modes use the same 937 allocated parameters, 700×20 uniform draws, three seeds, and two learned softmax pooling heads with a tanh MLP. Query-only pooling receives one token, so its attention scores are inactive. The contextual arm receives mathematical prefix tokens as well. This is a small pooling model, not a full transformer. Input role and signed-bit features are explicit; the parity target is never supplied.

| Mode | Seed | Audit accuracy | Both collision members correct | Layout agreement | Perfect roots |
|---|---:|---:|---:|---:|---:|
| local | 17 | 2048/4096 | 0/2048 | 2048/2048 | 0/256 |
| local | 29 | 2048/4096 | 0/2048 | 2048/2048 | 0/256 |
| local | 43 | 2048/4096 | 0/2048 | 2048/2048 | 0/256 |
| context | 17 | 4096/4096 | 2048/2048 | 2048/2048 | 256/256 |
| context | 29 | 4096/4096 | 2048/2048 | 2048/2048 | 256/256 |
| context | 43 | 4096/4096 | 2048/2048 | 2048/2048 | 256/256 |

All contextual seeds pass their predeclared gates, including 4,096/4,096 correct decisions and 2,048/2,048 collision pairs. Exact scanning control is also perfect. This demonstrates contextual necessity in a narrowly specified mathematical task. It does not demonstrate variable-arity parity, general proof reasoning, or a learned mechanism's causal localization. The role-aware feature representation and reused binary triples make this a controlled development experiment.

## Reproduction

Node >=18, offline and dependency-free, from this directory:
```sh
node run.mjs --check-gym
for mode in shared factorized; do
  for seed in 17 29 43; do node run.mjs "$mode" "$seed" --check; done
done
node run.mjs exact --check
node run.mjs algebra --check
node run_prefix.mjs exact --check
for mode in local context; do
  for seed in 17 29 43; do node run_prefix.mjs "$mode" "$seed" --check; done
done
```

All twelve models and fifteen receipts executed and committed. Independent remote replay passed the main freeze, exact control, evidence algebra, shared seed 29, factorized seed 43, all six prefix models and prefix exact control. Four main-model runs were executed but not independently rerun in this handoff. No Lean/Lake/elan executable, independent reviewer, fresh clone or standalone Git bundle. See VERIFICATION.md and NEXT_TF_MATH_08.md.
