# VEIL-TRACE-05: Typed arithmetic and counterexample features

Status: DSL_PARITY_PASS; SYMBOLIC_BASELINE_PASS; REPRESENTATION_REPAIR_SIGNAL; DEPTH_EFFECT_MIXED; LEAN_REPLAY_BLOCKED.

This phase reuses the unchanged 330-task VEIL-TRACE-03 synthetic finite mathematics gym and the 553-parameter VEIL-TRACE-04 scorer. Preregistration was committed at 00516056881216a8ae2537f0d52853bab9f2e857 before the DSL and training runs. The public test results were already examined in VT04; this is a follow-up development diagnostic, not a confirmatory experiment. There are no external actions, model-generated code execution, or real-world service state.

## Typed public specification

dsl.js parses the existing public guard, update, clause, terminal and rank expressions into a closed integer/Boolean abstract syntax tree. It supports the registered arithmetic, comparison chains, implication, conjunction, min, abs and simultaneous tuple assignments. It uses checked safe integers and exact division. The parser rejects unsupported syntax; it does not execute arbitrary prompt text. Its scope is the frozen DSL and finite domains.

The audit checks the parsed expressions directly against the frozen executable reference, across all typed states (rank expressions included even off reachable paths).

| Check | Passed |
|---|---:|
| Instances | 48 |
| Typed states | 1,857 |
| Guard comparisons | 5,505 |
| Enabled tuple updates | 3,606 |
| Clause evaluations | 11,142 |
| Rank evaluations | 9,285 |
| Terminal predicate evaluations | 1,857 |
| Structurally legal task/answer judgments | 3,432 |
| Exact optimal answer sets | 330 |
| Malformed DSL controls | 9 |

All matched. This is finite correspondence between the public text and trusted evaluator over the registered domains, beyond the prior audit that shared executable predicates. It does not establish arbitrary-size semantics or Lean refinement.

## Prompt-only exact solver

The solver constructs the finite transition relation from the typed public specification and considers structurally legal candidate masks in increasing cardinality, then numeric order. It checks initiality and closure, or the relevant action postcondition for premise tasks. Rank tasks are evaluated on the reachable set. Every variant returns an optimal answer on all 330 tasks, including the six public test repairs.

For a closure candidate M, a transition s -> t is a counterexample if M holds at s and fails at t. A cached edge can be tested against any subsequent candidate. On repair tasks, the provided witness is a valid first cached edge. This witness can rule out 248 of 960 legal repair candidates across the corpus (25.83%); none of the excluded candidates is valid.

| Search variant | Candidate visits | New edge predicates | Cached predicates | Total edge predicates |
|---|---:|---:|---:|---:|
| Plain ordered enumeration | 734 | 14,984 | 0 | 14,984 |
| Reuse discovered edges | 734 | 13,791 | 388 | 14,179 |
| Reuse plus supplied witness | 734 | 13,177 | 418 | 13,595 |

Net reductions in counted edge predicate evaluations are 5.37% and 9.27% respectively. The counters exclude graph construction, rank verification, sorting and other work, and therefore do not measure elapsed time or end-to-end speedup. Candidate visits are identical; this implementation caches failed obligations rather than pruning the enumeration tree. No learned model is needed for the exact finite baseline.

## Representation ablation

The existing model, seeds, 12-epoch training budget, optimizer, loss and structurally legal candidate choices are unchanged. We replace the last 16 of 32 features with typed syntax statistics and initial-state probes; the last four of those slots are reserved for the public counterexample in the witness arm, or zero in the initial-only arm. The initial probes evaluate only the initial state and its immediate enabled non-stuttering transitions. The four witness features encode the fraction of selected clauses true before and after, whether all hold before, and whether the selected conjunction passes that one closure obligation. No exhaustive solver output, reachability graph, test answer or learned semantic parser enters the feature construction. The typed parser is engineered, so this study examines supplied semantic structure.

Each feature arm uses three seeds at depths one and four (12 trained runs total). The three seed evaluations repeat the same public examples; the counts are not independent samples. Native-depth optimality:

| Representation | Updates | Train | Dev | Test |
|---|---:|---:|---:|---:|
| VT04 lexical | 1 | 98.89% | 57.58% | 45.24% |
| VT04 lexical | 4 | 92.59% | 64.14% | 36.51% |
| Typed initial | 1 | 90.00% | 72.22% | 69.05% |
| Typed initial | 4 | 85.74% | 73.74% | 79.76% |
| Typed witness | 1 | 89.44% | 78.79% | 76.19% |
| Typed witness | 4 | 87.59% | 78.79% | 68.25% |

Test validity: typed initial at depth 1/4 is 69.05%/82.54%; typed witness is 76.19%/70.63%. Typed initial features reverse the negative depth pattern in VT04 on these public tasks: four updates improve optimality by 10.71 percentage points over one. Witness features improve shallow optimality by 7.14 points but reduce four-update optimality by 11.51 points. Thus no uniform depth or witness advantage follows.

### Test optimal answers by type

| Task | Typed initial d1 | Typed initial d4 | Typed witness d1 | Typed witness d4 |
|---|---:|---:|---:|---:|
| Invariant | 18/36 | 24/36 | 18/36 | 12/36 |
| Repair | 0/18 | 12/18 | 18/18 | 18/18 |
| Rank | 24/36 | 30/36 | 24/36 | 24/36 |
| Premise | 132/162 | 135/162 | 132/162 | 118/162 |

The VT04 lexical arms each scored 0/18 repair predictions. Both witness arms now solve all six public test repair tasks at each seed, without applying a hard witness filter at inference. The separate hard filter leaves the aggregate scores unchanged in these runs. The shallow comparison isolates four additional features (including an engineered local closure predicate), not autonomous inference of the counterexample's meaning. The 18/18 denominator is six tasks repeated three times, all from the same repair-bearing test family. There are no dev repair tasks, so transfer conclusions remain weak.

Paired feature audit: 3,432 candidates agree exactly in their first 28 feature slots between arms; all non-repair rows are identical. The 42 optimal repair answers all pass the witness predicate. Only train labels enter the optimizer. Evaluation is public and program-accessible, not sealed.

## Reproduction

From repository root with Node 22 or compatible JavaScript:

    node research/veil_trace_05/dsl.js > /tmp/veil05-dsl.json
    diff -u research/veil_trace_05/dsl_receipt.json /tmp/veil05-dsl.json
    node research/veil_trace_05/ablation.js > /tmp/veil05-model.json
    diff -u research/veil_trace_05/ablation_receipt.json /tmp/veil05-model.json

Both receipts were reproduced exactly from fetched remote source in V8. Node CLI was not invoked for this experiment. Minor floating-point differences across runtime implementations are possible. Preserve the discrete metrics, seed-level outcomes, and source pins.

## Next gate

VEIL-TRACE-06: freeze additional, separately authored arithmetic families with multiple repair witnesses per task, include repair in development, and reserve an independently held evaluation before further feature tuning. Scale candidate vocabulary and state domains until explicit enumeration costs dominate. Compare the typed exact solver with witness-guided candidate ordering and a learned recurrent proposal policy at equal verified work budgets. Count graph construction, certificate checks and wall-clock CPU cost separately. Inspect recurrent hidden state for witness truth and closure-violation probes with held-out families and ablation controls. Keep the exact verifier authoritative and model choices inert. The current 100% symbolic baseline means a learned model has no accuracy headroom here; any practical advantage must come from reducing search cost on larger tasks.

Lean, Lake and Elan are absent from the local runtime (checked again); PyTorch 2.10.0+cpu reports CUDA unavailable. The VT02 Lean draft, upstream InVeil proof replay, sealed evaluation, expansion of training families, and the 5–20M TRM/SmolLM2 experiment remain pending. No mechanistic causal intervention or machine-checked theorem is claimed.
