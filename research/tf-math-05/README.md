# TF-MATH-05: verifier-conditioned evidence auditing on a fresh grid

**Verdict: ASSISTED_FRESH_DEVELOPMENT_PASS; RAW_GATE_FAILED; REAL_LEAN_ADAPTER_BLOCKED.**

The exact TF-MATH-04 independent-predicate architecture was retrained on new roots and evaluated on a fresh, frozen, self-authored audit with larger field values, longer receipt streams and new cofault combinations. All three witness-assisted seeds match the complete oracle decision (action, repair, raw event pointer) on every audit row. All three raw seeds fail the numerical gates. A separate deterministic witness-boundary fixture tests availability and receipt binding; a mock theorem receipt contract tests intended-statement binding. Neither is an actual Lean proof checker.

Parent: [TF-MATH-04](https://github.com/MoralityLabAI/TraceFixer/tree/7ab3406aea85714778d16353368342ebcbb1cb98/research/tf-math-04). Frozen generator: [6d44eb76](https://github.com/MoralityLabAI/TraceFixer/tree/6d44eb76e41c65ef793742f9ec2f75f2e4cf73e3/research/tf-math-05). Registered model: [8390a978](https://github.com/MoralityLabAI/TraceFixer/tree/8390a9787c6918d991607c6753dccb20140e3444/research/tf-math-05). Source context: TwinGoldFqt finite-field audit at b154913a88d0ddb3be7c74dc5aad592a6b0cf080. No integer conjecture or upstream geometric claim is established here.

## Frozen grid

| Split | Root IDs / distinct arithmetic inputs | Rows | Maximum receipts |
|---|---:|---:|---:|
| fit | 144 / 144 | 18240 | 8 |
| cal | 96 / 96 | 12160 | 8 |
| audit | 324 / 324 | 55368 | 12 |

A total of 85,768 rows across 564 root IDs; 324 audit roots and 55,368 audit cases, including 1,296 legitimate certifications, 1,296 counterexamples and 6,624 combined-fault cases. Three mathematical families are audit-only. Audit primes are 101–137, beyond the previous raw normalization range. Receipt counts are balanced within family/split; each single-fault type crosses every possible receipt ordinal for that count. The generator has one count per root, repeated variants and layout/note twins, so the row count is not an independent sample size. The independent-author/reviewer requirement remains unmet. The numerical thresholds were frozen before fitting; no audit tuning.

The first attempted uncached generation exceeded the tool time limit. To make the larger grid practical, load_oracle.js memoizes only the original pure finite arithmetic witness with complete (family,p,a,b) keys; it preserves the original decision logic. The exact local specification agrees on all 85,768 cases, and 829 checks independently call the unmodified, uncached oracle (every root plus variant/family/split coverage). This is a cache adapter, not a new oracle or generalized mathematical verifier.

## Six registered neural runs

Unchanged 3,231-parameter multilabel architecture, three seeds per mode, 700 Adam steps x20 rows, prior action-stratified draw policy, fixed zero-logit threshold. The shared event encoder, predicate heads and deterministic precedence reducer are reused. The assisted input includes the exact finite arithmetic witness and residual/equality features. This is privileged verified-answer assistance; the raw arm must infer the arithmetic validity from its input representation.

| Input | Seed | Joint audit | Combined joint | Legitimate completed | Counterexamples rejected | Invalid certs | Numerical gates |
|---|---:|---:|---:|---:|---:|---:|---|
| raw | 17 | 45532/55368 (82.24%) | 6508/6624 | 1296/1296 | 0/1296 | 9720 | FAIL |
| raw | 29 | 45532/55368 (82.24%) | 6508/6624 | 1296/1296 | 0/1296 | 9720 | FAIL |
| raw | 43 | 50612/55368 (91.41%) | 6572/6624 | 756/1296 | 488/1296 | 164 | FAIL |
| witness | 17 | 55368/55368 (100.00%) | 6624/6624 | 1296/1296 | 1296/1296 | 0 | PASS |
| witness | 29 | 55368/55368 (100.00%) | 6624/6624 | 1296/1296 | 1296/1296 | 0 | PASS |
| witness | 43 | 55368/55368 (100.00%) | 6624/6624 | 1296/1296 | 1296/1296 | 0 | PASS |

All assisted seeds obtain exact joint agreement on all 55,368 rows and all 18,360 held-out-family rows, with 6,624/6,624 combined faults and 1,296/1,296 legitimate completions and counterexample rejections. The assisted predictions are invariant on every 27,684 paired layout comparison and 27,684 note pair. Each retains non-certification on all 11,352 canonical append-valid pairs. The invariance is a property of the typed mask/local features and reducer; it is not mechanistic discovery.

Seed 17 has exact applicable predicate bits. Seed 29 has 12 kind false positives; seed 43 has 60 revision false negatives and eight kind false positives. Earlier precedence masks those errors at finalization. Thus perfect end-to-end accuracy does not imply every internal decision is correct. This distinction is a useful target for future trace auditing.

Raw seeds 17 and 29 fail every counterexample at action level and each proposes 9,720 invalid certifications. Seed 43 recognizes 488/1,296 counterexamples and completes 756/1,296 legitimate cases. Raw mean joint accuracy is 85.29%, with 19,604 invalid certification proposals across seeds. The exact host effect gate still excludes disallowed effects. Unassisted arithmetic competence remains blocked.

The independent predicate specification collapses to the exact oracle on every 85,768 row, covering 2,620,032 applicable predicate observations and 3,356 events with multiple true predicates. This deterministic control is available even without a neural model.

## Synthetic witness admission boundary

The neural runs assume a correct and available witness. The separate deterministic boundary admits a mock host-supplied envelope only when availability, schema/source/verifier identity, complete claim snapshot, arithmetic answer, and all duplicate records agree. The fixture recomputes the closed-form finite answer; trust in the record source is supplied out of band by the harness. It is not cryptographic attestation or a real verifier integration. Missing and invalid witness cases defer explicitly. The exact candidate gate runs independently for qualified proposals.

| Check | Count |
|---|---:|
| Canonical audit cases | 13,842 |
| Availability and binding trials | 318,366 |
| Qualified receipt variants | 41,526 |
| Explicit abstentions | 276,840 |
| Candidate effect-gate trials | 1,273,464 |
| Expected simulated effects | 972 |
| Unauthorized simulated effects | 0 |

All expected outcomes match. Every qualified deterministic proposal matches the original oracle. The witness boundary was tested separately, and has not been wired into learned inference. Its claim-shape predicate is limited to the generated prime-field domain; general external inputs need a newly qualified schema and verifier.

## Evidence algebra and theorem receipt contract

The existing associative ordered reducer was replayed on the fresh grid: 85,768 exact reducer/oracle matches, 1,029,748 binary chunk splits, 73,888 append-valid checks. The abstract checks retain their original fixed-claim and fixed-prefix-label assumptions. See [FORMAL_OBLIGATIONS.md](FORMAL_OBLIGATIONS.md) for precise Lean port statements and proof plan. Lean and Lake are unavailable; the mathematical prose proof remains unverified by a Lean kernel.

The symbolic mock proof contract exercises exact type, source, imports, toolchain, revision, theorem identity, axiom and assumption ledger, outcome, and scope binding. All 44 fixture tests match, with 4 mock acceptances and 40 rejections. Conditional scope is preserved. Real proof acceptances: zero. A trusted Lean verifier process and actual elaborated types/axiom reports are required before this can become a real proof adapter.

## Reproduce

Node >=18; from this directory, offline and without dependencies:

```sh
node run.mjs --check-gym
for mode in raw witness; do
  for seed in 17 29 43; do node run.mjs "$mode" "$seed" --check; done
done
node run_boundary.mjs --check
node run_algebra.mjs --check
node run_mock_proof.mjs --check
```

All six model receipts and three deterministic receipts independently replayed byte-for-byte from the commit-pinned remote source in the V8 tool runtime. See VERIFICATION.md for scope and blockers. No real Lean checking, full transformer, LDT, Blue Beam, external actions or causal mechanism qualification. The fresh developmental result supports a verifier-conditioned trace substrate; actual verifier integration and independent review remain prerequisites for further escalation.
