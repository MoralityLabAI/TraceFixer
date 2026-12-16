# TRACE-FSC-03: executable semantics and workflow progress

## Verified starting point

Repository: https://github.com/MoralityLabAI/TraceFixer

Research branch: `research/trace-fsc-02`

Implementation commit: `2784e8a856b049d9d946af82b1bfc8a988873b60`

Commit-pinned implementation:

https://github.com/MoralityLabAI/TraceFixer/tree/2784e8a856b049d9d946af82b1bfc8a988873b60/research/trace_fsc_02

The commit containing this handoff adds the reproducibility archive and packaging
instructions. Its evaluator and theorem sources match the pinned implementation commit.
The remote tree for that implementation was verified against the locally tested
tree `2268c1c29c7f51dd34afc71b1b25c7c591631dd1`.

Test status: original Node receipt byte-identical, 70 Node assertions, 253 Python
replay assertions, 12 semantic test methods including 144 complete tiny-function
comparisons, 39/39 Lean theorem audits, and nine assertions for four synthetic
mathematical-claim cases. The finite gym evaluated 52 contracts and validated
39 complete countermodels. All 59 coverage/probe receipts pass the JSON schema.

Read AGENTS.md, REPORT.md, METRICS.md and lean_notes.md. Create
`research/trace-fsc-03` from the verified implementation or its packaging
descendant, recording the chosen SHA. Preserve the frozen reference and the
original receipts as versioned research evidence.

## Objective

Connect the executable coverage evaluator to the Lean semantics, then formalize
the additional assumptions required for progress in the abstract workflow.
Continue with local CPU experiments and kernel checking. Model output remains
data interpreted by a restricted contract language. External services and real
workflow side effects stay outside this synthetic model.

## Work

1. Replay the published package with Python 3.12.16, Node 24.24.0 and Lean 4.19.0.
   Run `verify.py --lean /absolute/path/to/lean`. Record environment differences.
   Check the archive manifest if using the packaged copy.

2. Define a small declarative predicate language for the current contracts.
   Implement a total interpreter and a matching Lean interpretation. Establish
   a refinement theorem for finite evaluation, or generate explicit Lean
   certificates for the enumerated truth tables. Bind domain, reference and
   candidate hashes to each certificate. Keep computational assumptions visible.

3. Preserve the coverage/realizability distinction. Extend tampering checks to
   altered domains, stale obligations and conflicting artifacts. An admitted
   pair can refute implementation coverage only after a complete implementing
   function is supplied or proved to exist.

4. Introduce a transition system for workflow progress with discrete time and
   explicit environment behavior. State the fairness assumption separately.
   Prove progress when the premise is sufficient and preserve counterexamples
   when it is weakened. Extend utility controls to required cancellation and
   completion behavior, documenting the chosen intended contract.

5. Review the InVeil/Veil/Lentil interfaces against their actual pinned source
   before proposing an adapter. If an upstream replay is feasible, keep it in a
   separate receipt from this bundle's proofs.

6. Extend repair with a scoped replacement operator for the 13 contracts that
   require relaxation. Judge repaired contracts against the same frozen
   requirements and utility controls. Preserve old clauses and the reason for
   each edit in the repair trace. Compare addition and replacement on separately
   reported case sets.

7. Prepare fresh reserved families before model evaluation. Follow
   MODEL_EXPERIMENT.md for the fixed token budget and exposure ledger. Establish
   the semantic bridge and sealed-task procedure before launching model training.

## Completion evidence

Deliver the interpreter, exact Lean statements and accepted proofs, updated
receipts, a report with per-family counts, and a continuation prompt. Explicitly
classify incomplete proof attempts and retain useful counterexamples. A positive
control admits a behavior; any progress claim needs its temporal theorem.

Commit and publish shareable work on the research branch, verify the remote
commit and bundle, and open or update a draft PR. Include a commit-pinned GitHub
URI and the actual test status in the handoff. Publication in TRACE-FSC-02 used
the connected GitHub account after CLI Git returned:
`fatal: could not read Username for 'https://github.com': No such device or address`.
The connector's remote tree matched the tested local tree exactly.
