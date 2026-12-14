# VEIL-TRACE-04: Small tied-recurrence training pilot

Status: CPU_TRAINING_AND_REPLAY_PASS; NO_POSITIVE_HELD_OUT_DEPTH_SIGNAL; LEAN_REPLAY_BLOCKED.

The frozen VEIL-TRACE-03 arithmetic gym is used unchanged. The preregistration was committed at b104180ffebff292eabb69e9ff46735e9ac5a84d before training. All three registered seeds and all arms are reported. This is an offline diagnostic with inert candidate choices, no external actions, no LLM and no GPU run.

## Model and objective

Each structurally legal candidate is encoded in 32 features derived from the public prompt, including task type, mask size, lexical overlap and hashed tokens. A shared 12-unit scorer uses h0=tanh(Wx+b), h(t+1)=tanh(Wx+b+Uh(t)), then a scalar linear readout. The model has 553 stored parameters (the common readout bias cancels in the candidate softmax). The one- and four-update arms have identical parameter counts. They differ in compute. The third arm matches the count of recurrent updates over training examples, approximately, by using one quarter as many examples; it is not a measured FLOP match.

For a candidate distribution p, the loss is -0.35 log P(valid) -0.65 log P(optimal), where the exact finite evaluator determines the accepted sets. This is full-information differentiable reward-mass training, rather than sampled policy-gradient RL. Adam, three seeds, and all optimizer settings are as preregistered. Only train labels enter the optimizer. The evaluation splits are available to the same program for scoring, so this is code-level separation, not a sealed holdout.

## Results

Accuracy is averaged over three seeds, each evaluated on the same fixed tasks. The denominators are repeated evaluations, not independent examples. Train, dev and test contain 180, 66 and 84 distinct tasks. Scores below use each trained arm's native depth. Frozen rows are untrained matched initializations.

| Arm | Train optimal | Dev optimal | Test valid | Test optimal |
|---|---:|---:|---:|---:|
| Frozen, depth 1 | 34.44% | 41.92% | 42.46% | 36.90% |
| Frozen, depth 4 | 31.48% | 48.99% | 54.76% | 43.65% |
| One update, 12 epochs | 98.89% | 57.58% | 46.83% | 45.24% |
| Four updates, 12 epochs | 92.59% | 64.14% | 43.65% | 36.51% |
| Four updates, 3 epochs | 88.70% | 58.59% | 38.89% | 32.54% |

The existing heuristic reaches 78.57% test validity and 28.57% optimality. Uniform sampling among structurally legal choices has expected test validity 48.57% and optimality 29.60%. The smallest-mask baseline reaches 21.43% on both metrics.

At equal training-example budgets, four updates improve dev optimality by 6.57 percentage points and reduce test optimality by 8.73 points relative to one update. Four-update training reduces test optimality by 7.14 points relative to its own frozen initialization. One-update training increases test optimality by 8.33 points relative to its own frozen initialization. Its native-depth per-seed test optimal counts are 36/84, 42/84, 36/84, compared with 36/84, 38/84, 18/84 for four updates. These small samples do not establish a statistical generalization advantage.

### Test optimality by inference depth

| Training arm | 1 update | 2 updates | 4 updates |
|---|---:|---:|---:|
| Frozen | 36.90% | 30.56% | 43.65% |
| One update | 45.24% | 50.40% | 32.94% |
| Four updates | 42.86% | 38.49% | 36.51% |
| Four updates, short budget | 47.62% | 45.63% | 32.54% |

These are registered diagnostic depth sweeps, not a test-selected checkpoint. The deepest trained inference does not improve held-out optimality in this pilot.

### Test optimality at native depth, by task

| Task | One update | Four updates |
|---|---:|---:|
| Invariant | 6/36 | 2/36 |
| Repair | 0/18 | 0/18 |
| Rank | 36/36 | 24/36 |
| Premise | 72/162 | 66/162 |

The model is especially weak at invariant repair; in fact its features omit the supplied counterexample witness. The prompt feature vector is intentionally crude and does not represent exact arithmetic or transition semantics. A failure here does not imply a failure of TRMs or LLMs in general. The near-perfect train results and large family transfer gap motivate a stronger representation and independent tasks.

## Implementation controls

The supplemental audit verifies that all 445 optimal answers survive structural candidate filtering, over all 330 tasks. Across 3,432 candidate feature encodings, reversing clause and rank order and replacing task IDs preserves the corresponding features to within 2.22e-16. This does not prove prediction equivariance in tie cases. Fifty-six finite-difference gradient coordinates across the four task types agree to 2.97e-11 maximum absolute error. An attempted unlabeled evaluation-row training call is rejected. These tests supplement the previous exact evaluator audit.

The split presentation fingerprints are 1dc838d3, 29555bec, 5dd0985b. They are noncryptographic checksums; the Git commit pins the actual source. Both the numerical receipt and supplemental audit were reproduced exactly by executing fetched remote source in V8. No Node CLI or Lean command was used for this run.

## Reproduce

From the repository root, with Node 22 or a compatible JavaScript runtime:

    node research/veil_trace_04/pilot.js > /tmp/veil04.json
    diff -u research/veil_trace_04/receipt.json /tmp/veil04.json
    node research/veil_trace_04/audit.js > /tmp/veil04-audit.json
    diff -u research/veil_trace_04/audit_receipt.json /tmp/veil04-audit.json

Floating-point math across distinct JavaScript implementations may produce small numerical differences; compare discrete results and documented tolerances in addition to exact receipts when needed. All baseline, loss, seed and per-type values are in receipt.json.

## Limits and next gate

Lean, Lake and Elan remain absent in the local container; PyTorch is CPU-only and reports CUDA unavailable. The pinned upstream InVeil proof replay and predecessor Lean draft remain open. No 5-20M TRM, SmolLM2, GPU training, neural refinement or machine-checked Lean theorem is claimed.

VEIL-TRACE-05 should first address the observed repair failure with a typed arithmetic syntax representation of clauses and transitions, including the counterexample witness. Compare against a shallow symbolic feature baseline with exact reward scoring; keep evaluator and test semantics fixed. Expand train families, add repair tasks to a new development suite, and preregister a separately authored sealed evaluation before tuning. Retain the one/four depth control with matched parameters and measured compute where possible. Proceed to a genuine small recurrent model only after these controls, and perform the blocked Lean qualification on a provisioned host.
