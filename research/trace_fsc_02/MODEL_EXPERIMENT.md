# Bounded follow-up for DataGoblin and LoopScope

## Question

Measure whether a compact model can identify a missing requirement and produce a
repair that passes a frozen checker. Record the recurrent step at which the first
valid requirement appears. TRACE-FSC-02 supplies the evaluator and initial format;
its public fixtures serve development.

## Prepare the evaluation

An independent author should reserve two new task families before model access.
Use 32 contract variants per family and keep every mutation lineage together.
Include equivalent formulations, contracts with omitted clauses, and candidates
that exclude required behavior. Add at least four unrealizable and four
utility-blocking cases per family. Review both the prose intent and its formal
reference. Freeze the reference source, examples, domain and task-family split.

The evaluator needs a restricted declarative contract language with a total
interpreter. Model output is data in that language. The parser reports malformed
outputs as failures and exposes no Python execution path. Freeze permitted edits
before evaluation. Clause addition and clause replacement should be separate
experimental conditions because they cover different repair classes.

Retain the existing exact checker as an oracle available to the evaluator. A
feedback condition can expose one validated counterexample per iteration. Seal
reference source and labels from the model prompt. The operator records which
files and examples the model could access.

## Initial budget

Choose one existing local frozen checkpoint and record its complete revision,
tokenizer, arithmetic precision and runtime. Freeze decoding before the holdout.
Use four generation rounds with at most 256 generated tokens each, for a total
of 1,024 generated tokens per case. Evaluate 64 cases using two fixed seeds and
two feedback conditions. This permits at most 262,144 generated tokens across
the 256 case-runs. Evaluator checks have their own wall-clock and pair budgets.

The conditions are direct repair without checker feedback and iterative repair
with one exact counterexample after each unsuccessful round. Give both conditions
the same token cap. Record actual tokens, elapsed time and recurrent iterations.
Any model comparison also needs matched parameter access, context allowance and
total forward-pass cost. Report realized differences instead of equating a token
budget with identical computation.

The current goal leaves checkpoint selection and inference execution for this
follow-up. Its results contain no trained or evaluated model.

## Outcomes

Count successful repairs over all attempted cases, with separate counts for
malformed outputs, budget exhaustion and requirements that remain refuted.
Check realizability and required behavior after every edit. A changed reference
invalidates the run. Report raw family-level counts and the result of each seed;
the hand-authored sample supports conclusions about that sample.

For LoopScope, attach the first iteration containing a well-formed proposed
requirement to a checker receipt showing the omission it resolves. Later edits
can remove useful constraints, so record both first discovery and final retained
coverage. Mechanistic intervention experiments should compare a fixed trajectory
with a sham intervention while preserving the input and compute allocation.

For DataGoblin, the checked repair paths can become supervised examples after
reference and split review. Keep unknown outcomes as censored labels. Reserve
the two new families for evaluation before selecting any training or distillation
procedure. A future training run should carry its own compute ceiling and a
checkpoint rollback point.

## Exit conditions

Complete one frozen evaluation, publish per-case receipts and report the budget.
If a reference control fails or the exact checker disagrees with an independent
oracle, preserve the discrepancy and repair the evaluator before interpreting
model scores. Broadening model size or adding training requires evidence from
the first run that identifies a specific failure class worth addressing.
