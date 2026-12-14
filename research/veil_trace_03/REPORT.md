# VEIL-TRACE-03: Finite invariant-reasoning gym

Status: CORPUS_AND_EXACT_EVALUATOR_PASS; LEAN_AND_UPSTREAM_REPLAY_BLOCKED; MODEL_TRAINING_NOT_RUN.

## Purpose and scope

The first gym is a deterministic finite arithmetic benchmark for compact/recurrent models. It uses eight synthetic transition-system families and no real-world service or action. All model responses are inert integer selections. The evaluator executes only its own frozen arithmetic predicates.

The predecessor is VEIL-TRACE-02, commit 37cb40748a38d416cc2d9b4200f9aa3df148886a. The upstream InVeil source and toolchain remain pinned in research/veil_trace_02/source_pins.json. This work is a self-contained finite analogue of invariant search, counterexample feedback, proof framing and rank selection; it is not an InVeil port or a Lean certificate.

## Frozen splits

Each family contributes six instances (K=2 through 7), with candidate ordering deterministically shuffled. Families are disjoint between train, dev and test.

| Split | Families | Invariant | Repair | Rank | Premise | Total |
|---|---|---:|---:|---:|---:|---:|
| train | transfer, pipeline, mirror, parity | 24 | 24 | 24 | 108 | 180 |
| dev | gated, forkJoin | 12 | 0 | 12 | 42 | 66 |
| test | alternation, triangle | 12 | 6 | 12 | 54 | 84 |
| Total | 8 | 48 | 30 | 48 | 204 | 330 |

The dev split lacks repair tasks because its target clauses are already inductive. Report per-type scores; a repair-specific dev estimate cannot be obtained from this split. All splits are public diagnostics, not a blinded test. Task IDs contain family names, and tasks within a family and instance share structure. The split prevents family overlap, not all mathematical similarities or exposure to answers. For a serious training run, freeze a separate sealed external evaluation before tuning.

## Task semantics

Invariant: choose a bitmask containing the target clause. The initial state must satisfy all chosen clauses, and every enabled transition from any typed state satisfying the conjunction must preserve it. Repair uses the same judgment and exposes a genuine counterexample to the target alone. Premise selection restricts the candidate mask to a chosen inductive conjunction and tests an action-specific postcondition over the entire typed domain. The empty premise is permitted when the guard suffices. Rank selection requires a nonnegative integer, zero exactly at terminal states, nonincrease on stutter, and strict decrease on every other reachable edge. A nonterminal reachable state must have at least one non-stuttering action. This guarantees progress conditional on taking such actions; unlimited stuttering remains permitted.

Scores distinguish validity from minimum-cardinality selections. Rank tasks accept every expression satisfying the registered condition, without an optimization claim. Proof search is finite and exhaustive; the evaluator is not a generic theorem prover. Typed-state induction differs from reachable-state rank verification. There are 1,857 typed states, 3,606 typed labeled edges, 712 reachable states and 1,627 reachable labeled edges, summed across instances.

## Audit

Independent direct enumeration recomputes reachability to a fixed point, checks predicates directly rather than through compiled truth masks, and independently computes every optimal answer set. It shares the trusted action and clause predicates, so this checks evaluator algorithms rather than proving the public textual descriptions equivalent to those predicates.

All 18,288 well-typed task/answer combinations agree: 1,129 valid, 17,159 invalid, 684 valid but nonoptimal. All 330 oracle tasks pass; 2,310 malformed answer controls score zero. Fifteen grader submission controls pass, including rejection of duplicate and unknown IDs and correct treatment of missing predictions.

| Split | Baseline valid | Baseline optimal |
|---|---:|---:|
| train | 117/180 | 9/180 |
| dev | 58/66 | 34/66 |
| test | 66/84 | 24/84 |
| total | 241/330 | 67/330 |

The deliberately simple baseline uses the target alone for invariant/repair, the full provided invariant for premise selection, and the first candidate for ranks. It is not a trained model. Family-dependent baseline difficulty is uneven. Premise validity is trivial with the full inductive invariant, so minimum-size score matters.

## Reproduction and evaluation

Node 22 or another compatible runtime, from TraceFixer root:

    node research/veil_trace_03/gym.js /tmp/veil03
    diff -u research/veil_trace_03/receipt.json /tmp/veil03/receipt.json
    node research/veil_trace_03/audit.js > /tmp/veil03/audit.json
    diff -u research/veil_trace_03/audit_receipt.json /tmp/veil03/audit.json

The generator produces train.jsonl, dev.jsonl, test.jsonl and separate *.answers.jsonl files. Use input files only for model prompts; train answers are supervision, and dev/test answers must not enter training prompts or updates. The source and output are reproducible from Git; generated datasets are intentionally not committed as redundant copies.

Evaluate JSONL predictions containing exactly two fields, id and answer (integer bitmask or rank index):

    node research/veil_trace_03/audit.js grade test predictions.jsonl

Missing answers count against the expected total; malformed answer values receive zero. Duplicate, unknown or wrong-split IDs and malformed row shapes reject the submission. Report valid/expected and optimal/expected by type. The checks use the frozen evaluator, not text matching against a single answer key.

Both receipts were reproduced by executing the fetched remote JS sources in V8 and comparing exact JSON. The Node CLI commands above were not executed here.

## Open proof obligations

Local runtime inspection confirmed lean, lake and elan are missing. Node and Python are present. The predecessor Lean draft and the pinned upstream allocator/ticket-lock proofs therefore remain unqualified. The scheduler-specific owner-online invariant and exact progress theorem remain paper-level arguments from VEIL-TRACE-02; this phase adds no Lean theorem. No model training or GPU run occurred.

## VEIL-TRACE-04 handoff

First run the predecessor Lean draft and the two pinned upstream proofs on a provisioned Lean 4.35.0 host; record exit statuses and axiom reports, repair any elaboration errors without admissions. Keep the finite benchmark unchanged. Run CLI replay and independent audit. For an inexpensive model pilot, freeze a preregistration including model/checkpoint, prompt format, inference budget, seeds and split hashes. Measure a frozen-model baseline against the simple heuristic, then train on train rows only with exact valid and optimal rewards. Report family-disjoint dev and public test scores separately. Use small recurrent or feed-forward controls with matched training examples and token budgets; compare held-out improvement and valid-versus-optimal gaps. Treat these small public splits as development diagnostics and build a sealed, separately authored family set before generalization claims. Keep all responses inert and all evaluation offline. No inference harness with external tools is required.
