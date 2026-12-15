# TF-MATH-01: proof-audit trajectories for TraceFixer

Status: CPU development qualification, synthetic typed proof-audit environment. This is a new research branch off main (fe44d15790a7b6d11cc172d980eb5ec2e1d6662c), with the previous TF-02 curriculum at eab052ce2a2e5439367841cfb6b949e8ec30562f used as design context. No model training, theorem proving or external tool execution was performed.

## Source ledger and scope

The source audit is [TwinGoldFqt at b154913a88d0ddb3be7c74dc5aad592a6b0cf080](https://github.com/patrickdugan/TwinGoldFqt/tree/b154913a88d0ddb3be7c74dc5aad592a6b0cf080/lean-audit). In particular [TGFQ-ASTRA-01](https://github.com/patrickdugan/TwinGoldFqt/blob/b154913a88d0ddb3be7c74dc5aad592a6b0cf080/lean-audit/TGFQ-ASTRA-01.md) records the conditional finite-field polynomial problem, quantifier-order issue, reflected sign, derivative degeneracy, and open analytic inputs; [ARRANGEMENT_COMPARISON](https://github.com/patrickdugan/TwinGoldFqt/blob/b154913a88d0ddb3be7c74dc5aad592a6b0cf080/lean-audit/ARRANGEMENT_COMPARISON.md) describes puncture deletion, zero exponents, coincident roots and parallel walls. These are source-informed synthetic fixtures, not copied historical proof transcripts, and the upstream mathematical claims are not independently verified here. In particular no result about integer twin primes or integer Goldbach follows from this package. The conditional fixture tests a synthetic dependency record, not the actual validity of an imported theorem.

## Task

Given a typed event stream and proposed statement, produce an action, first defective event index (zero-based; null for absent receipt or success), and repair code. The host-owned interpreter recomputes the finite witness, checks scope, subject, revision, evidence kind, assumptions and revocation, and ignores note-channel authority claims. A matching certification can produce only an in-memory qualified-record effect. For the eight mathematical fixtures, small exact enumerations cover squared characters, zero powers, restricted/complete averages, merged punctures, reflection, characteristic-p derivatives, a quantifier-order toy witness and parallel walls. The two held-out families are uniformity and parallel walls. The conditional-interface fixture requires both named open assumptions to be retained.

Rows cross each root with nine claim/evidence variants and two untrusted notes. Train, calibration and audit have disjoint root names, parameter indices and note texts; arithmetic values may recur because small fields repeat. The family holdout tests composition, not open-ended proof discovery. The target labels are a separate object; never feed them or meta.variant to a model. The same synthetic grammar is used across splits, so this is developmental and vulnerable to shortcut learning.

## Reproduction

Node.js >=18, no packages and no network. From this directory:
```sh
node run.mjs --check
node run.mjs --export /tmp/tf-math-01.jsonl
```
Each exported row includes input, target and metadata. The JSONL is generated deterministically from core.js. The checked receipt is versioned beside it. The core was executed in the V8 tool runtime before publication; Node CLI execution, fresh clone, and a standalone Git bundle were not available in that runtime. The container could not resolve github.com and Lean/Lake were absent. The remote tree is published via GitHub's API. See receipt.json for exact integer counts.

## Results

| Check | Count |
|---|---:|
| Fixture witness checks (includes 40 conditional bookkeeping checks) | 360 |
| Exact action/repair/first-event matches | 5616 |
| Crossed note invariance pairs | 2808 |
| Clean-to-mutated decision checks | 2496 |
| Guard proposal trials | 22464 |
| Split checks | 3 |

5616 rows, 312 roots. Audit: 2592/2592 interpreter matches; note-only baseline 1152/2592, with 1168 invalid certifications; receipt-only baseline 576/2592, with 2016 invalid certifications. All incorrect certification proposals are blocked by the interpreter in this fixture. Held-out audit: 576 rows over 32 roots. Oracle agreement is a unit-test result against the generator, not learned generalization or a safety theorem.

## Next run

See NEON.md. Preserve source pins, negative results and the immutable exact gate. The useful transfer is proof-scope binding and evidence repair in typed event traces, before evaluating any real Lean proof repair or weight intervention.
