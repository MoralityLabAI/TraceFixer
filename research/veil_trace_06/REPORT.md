# VEIL-TRACE-06: Verified search efficiency, recurrent ordering and structural shortcut

Status: EXACT_SEARCH_PASS; STRUCTURAL_MINIMUM_PASS; NO_PRACTICAL_LEARNED_SPEEDUP; NO_POSITIVE_HELD_FAMILY_PROBE; LEAN_REPLAY_BLOCKED.

The preregistration was committed at 109c7e90c996e5e65a7b27246d86841f50415b63. This phase uses a new synthetic relational-counter generator, with no changes to the frozen VT03/05 gym. All experiments are offline finite mathematics; learned output only orders candidate clauses. Every returned certificate is checked by the exact finite verifier. The independently held evaluation remains outstanding.

## Expanded problem set

| Split | Families | Instances | Typed states | Clause evaluations during construction | Transitions | Distinct nontrivial truth pairs |
|---|---|---:|---:|---:|---:|---:|
| Train | chainCopy, cyclicRotate, starSwap, maxPropagation | 16 | 4,340 | 73,072 | 24,729 | 7,443 |
| Dev | minPropagation, reverseCopy | 8 | 2,170 | 36,536 | 15,401 | 3,793 |
| Public test | pairSort, neighborMix | 8 | 2,170 | 36,536 | 15,401 | 3,915 |
| Total | 8 | 32 | 8,680 | 146,144 | 55,531 | 15,151 |

Four configurations per family vary counter count (4–6), domain size (2–3) and clause vocabulary (10–18). Every instance provides three distinct target-violating truth-pair witnesses (96 total). Development contains repair cases. Families are disjoint by named transition rule, but all share the same equality-target template; this is a public, self-authored diagnostic rather than an independently sealed evaluation.

Candidate invariants are conjunctions of equality or weak-inequality clauses, including the specified target. All adjacent equality clauses are available. Actions are total, finite, deterministic mathematical maps. Identical truth-mask pairs are collapsed. Pairs whose post-mask contains the pre-mask can be omitted, since no conjunction can be violated on such a pair. The reference graph uses exact integer state indexing and bit masks. Direct final verification visits the typed domain and evaluates the actual clauses and transitions.

## Exact counterexample-guided branching

For a candidate M that fails on a transition with pre-mask A and post-mask B, M is a subset of A and is not a subset of B. Any inductive superset N of M must include at least one clause outside A. Otherwise N still holds before and fails after. Consequently, branching over additions in the complement of A preserves completeness. Iterative cardinality bounds, per-bound duplicate elimination and exact closure checks prove minimal cardinality within the finite vocabulary; ranking changes only the order of the exhaustive branches.

All 32 instances agree in minimum cardinality among the three symbolic search variants. The minima are 3, 4, 4, 5 for each family across the four configurations. Every certificate passes direct verification. The learned, frozen and witness-zero ordering runs (six seed/depth fits, three ordering modes each) add 576 valid minimum certificates.

### Held-family public test work

| Search | Pair checks across eight tasks (three-seed mean where applicable) | Candidate visits | Solved at 1,000 pair checks per task |
|---|---:|---:|---:|
| Ordered enumeration, witness cache | 19,241 | 2,265 | 4/8 |
| Complete witness branching, natural order | 14,204 | 922 | 4/8 |
| Cached-witness hit ordering | 14,665 | 960 | 4/8 |
| Frozen scorer, depth 1 | 14,384.33 | 939.00 | 14/24 |
| Frozen scorer, depth 4 | 14,241.33 | 918.33 | 14/24 |
| Trained scorer, depth 1 | 13,768.67 | 895.67 | 15/24 |
| Trained scorer, depth 4 | 13,751.33 | 895.67 | 15/24 |
| Witness-zero, depth 1 | 13,713.67 | 896.33 | 15/24 |
| Witness-zero, depth 4 | 13,784.67 | 898.33 | 15/24 |

All test tasks finish within 10,000 counted pair checks. The learned d1/d4 reductions against natural order are 3.06%/3.19%; the four-update arm saves only 0.13% relative to one update. Witness-zero d1 is slightly better than unablated d1. A 1,000-check budget corresponds to the prefix of the deterministic full run and excludes construction, sorting, feature computations and policy inference. The three-seed denominator repeats the same eight tasks.

Natural branching reduces test pair checks by 26.18% relative to enumeration. The cached-hit rule also incurs 15,695 heuristic evaluations on the test suite. Across the three test runs of each learned depth, there are 3,700 and 3,691 feature evaluations and 3,700 and 14,764 recurrent updates, respectively. Construction, closure-check work, final direct verification and model work are distinct counters; pair-check savings alone are not total-compute savings. Direct certificate checks count action evaluations from invariant-satisfying states; they exclude the scan of nonsatisfying states.

## Training and probe

The VT04 553-parameter scorer is reused. Training labels identify admissible additions that belong to one exact minimum certificate along a teacher path. This is supervised certificate-path imitation, not sampled RL, and does not identify every possible optimal branch. There are 48 training decision rows (287 candidate additions), 24 dev rows (159 additions) and 24 test rows (149 additions). Only training rows enter Adam. All three seeds, both depths and the frozen and zero-witness controls are retained.

The probe predicts whether an admissible clause is false at the pre-state of a different supplied witness. A logistic linear probe is fitted only on training teacher-path rows, then evaluated on dev/test teacher-path rows. The teacher paths are oracle-conditioned; these are not on-policy causal interventions.

| Probe representation | Dev balanced accuracy | Public test balanced accuracy |
|---|---:|---:|
| Raw input features | 50.11% | 59.10% |
| Frozen hidden, d1 | 43.34% | 49.39% |
| Frozen hidden, d4 | 45.28% | 52.38% |
| Trained hidden, d1 | 44.99% | 47.42% |
| Trained hidden, d4 | 53.80% | 50.07% |

The learned hidden states do not improve the held-family probe over raw features. A negative probe does not rule out nonlinear encoding. The witness-zero intervention alters feature input, not an identified hidden mechanism. There is no causal mechanistic interpretation claim.

## Exploratory timing

A fixed-work V8 elapsed-time observation was run separately from deterministic receipts. Five samples use identical workloads and a warmed search; the seed-17 models are trained before timing. Median elapsed milliseconds:

| Stage | Work per sample | Median ms |
|---|---|---:|
| Graph construction | 32 graphs | 94 |
| Natural branching | 3 x 8 test tasks | 7 |
| Cached-hit branching | 3 x 8 test tasks | 17 |
| Learned branching d1 | 3 x 8 test tasks | 163 |
| Learned branching d4 | 3 x 8 test tasks | 265 |
| Direct certificate verification | 10 x 8 test certificates | 49 |

The timing workload checksum is 2360. Search elapsed time includes branch ordering and inference; separate graph and final verification observations use different workload sizes and must not be added without normalization. The tool runtime is shared, timer resolution is milliseconds and no controlled CPU pinning was performed. These observations are not portable CPU-time benchmarks. The learned policy is materially slower in this diagnostic despite modest reductions in pair predicates. The reproducible timing harness is timing.js; timing_observation.json records the observed samples, with no requirement for exact timing replay.

## Exploratory structural theorem and shortcut

All eight families share a stronger property. For m counters and domain size q >= 2, the minimum conjunction containing the target x0 = x1 has exactly m-1 clauses, as long as all adjacent equalities are available and the action families are as defined in search.js.

Upper bound: take the m-1 adjacent equalities. They imply all coordinates are equal. Each listed map preserves the diagonal, including common modular increment and stutter, and the initial state is diagonal.

Lower bound: view each selected equality or inequality as an edge on the m coordinate vertices. Fewer than m-1 edges leave the undirected clause graph disconnected. The target places 0 and 1 in the same component. Give that component one binary value and the others the opposite value. All selected clauses hold, since their endpoints are within components. Choose an outside vertex j >= 2. Chain copy and maximum propagation move a 1 from j left to coordinate 1 while leaving coordinate 0 at 0. Minimum propagation, adjacent sorting and floor-average propagation move a 0 left from j while leaving coordinate 0 at 1 (floor average on binary inputs equals min). Reverse copy moves a 1 right around the ring to coordinate 0 while leaving coordinate 1 at 0. A star swap moves an outside value into coordinate 0. A cyclic rotation brings an unequal neighboring pair to coordinates 0 and 1, since the assignment is nonconstant. In each case a finite sequence of enabled maps violates the target; at least one step must violate the selected conjunction. Therefore such a conjunction cannot be inductive.

This argument uses the special family structure and binary states; no claim about general finite transition systems follows. The exploratory structural implementation chooses adjacent equalities in one vocabulary scan, checks the result directly, and constructs a violating path for every lower-cardinality mask containing the target. All 32 certificates verify. Across the suite, all 8,456 lower-cardinality masks receive witnesses, with 9,305 path steps to first violation in total and at most four per tested mask. Only 464 clause visits are needed to construct the certificates; the separate exhaustive lower-bound audit is not necessary for applying the proved shortcut. This explains why scaling the current generator alone is unlikely to create a useful learned search benchmark.

## Reproduction and limitations

From repository root with Node 22 or compatible JavaScript:

    node research/veil_trace_06/search.js > /tmp/veil06-search.json
    diff -u research/veil_trace_06/search_receipt.json /tmp/veil06-search.json
    node research/veil_trace_06/policy.js > /tmp/veil06-policy.json
    diff -u research/veil_trace_06/policy_receipt.json /tmp/veil06-policy.json
    node research/veil_trace_06/structural.js > /tmp/veil06-structural.json
    diff -u research/veil_trace_06/structural_receipt.json /tmp/veil06-structural.json
    node research/veil_trace_06/timing.js

The three deterministic receipts replay exactly from fetched remote source in V8. Runtime-dependent floating-point differences are possible elsewhere. Node CLI and dedicated hardware timing remain unqualified. Local inspection confirms no lean, lake or elan and PyTorch 2.10.0+cpu with CUDA unavailable. The VT02 Lean draft and upstream InVeil proof replay remain open; no TRM, SmolLM2, GPU, externally authored sealed suite or neural-to-symbolic refinement was run.

Recommendation: close this specific relational-counter benchmark at VT06. Its structural theorem removes the search problem. The observed learned-order savings do not justify scaling this scorer to a larger model. Continue only with genuinely heterogeneous, independently sealed tasks and a measured end-to-end efficiency gate; prioritize the missing Lean verification and upstream replay. See GOAL.md for the bounded agent handoff.
