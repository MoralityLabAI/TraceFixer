# TRACE-FSC-02 Lean certificates

Lean 4.19.0 compiled `lean/Coverage.lean` and checked all 39 theorem declarations. The build audit records every theorem's dependencies in `receipts/lean_build.json`, with the compiler output in `lean/axioms.txt`. A statement inventory appears in `lean/statements.json`.

Twenty declarations use no axioms. Across the remaining declarations, the dependency union is `{propext, Classical.choice, Quot.sound}`. The checker requires an axiom audit for each declared theorem and rejects dependencies outside that set. All proofs use ordinary Lean kernel checking. The official release and observed archive digest are recorded in `lean/toolchain.json`.

## What the general coverage theorem establishes

For relations `P R : X → Y → Prop`, define:

- `Realizes P f`: every input `x` satisfies `P x (f x)`.
- `Realizable P`: some total function realizes `P`.
- `PointwiseCovers P R`: every pair satisfying `P` also satisfies `R`.
- `ImplementationCovers P R`: every total function realizing `P` realizes `R`.

With a realizing function and decidable equality on inputs, Lean proves

\[
\operatorname{ImplementationCovers}(P,R)
\iff
\operatorname{PointwiseCovers}(P,R).
\]

The proof exposes the construction used by finite enumeration. Start with a realizing function `f`. If `P x₀ y₀` holds while `R x₀ y₀` fails, change `f` only at `x₀`, setting its output to `y₀`. The patched function still realizes the complete candidate contract and violates the reference at that input.

The theorem applies to arbitrary input and output types under these assumptions, including infinite types. The corollary deriving a realizing function from `∀ x, ∃ y, P x y` uses `Classical.choice`; its axiom dependencies remain explicit. The Python checker uses constructive finite witnesses.

The realizability premise matters. The formal `partialSpec` permits only the `false` input of `Bool` and accepts the sole `Unit` output there. Its fiber at `true` is empty. Consequently, every total function fails the candidate, and implementation-level implication to `False` holds vacuously. A local pair at `false` still refutes pointwise implication. The executable checker must determine realizability before applying the equivalence.

| Declaration | Certified statement |
| --- | --- |
| `TraceFSC.implementation_covers_iff_pointwise` | Coverage over total implementations equals pairwise implication when a realizing function exists. |
| `TraceFSC.pointwise_countermodel` | A violating admissible pair extends to a total countermodel by patching a realizing function. |
| `TraceFSC.realizable_iff_fibers` | Existence of a total realizing function equals existence of an admissible output at every input, using classical choice in the reverse direction. |
| `TraceFSC.partial_vacuously_covers_false` | An unrealizable candidate can cover an impossible reference by logical vacuity. |
| `TraceFSC.stronger_candidate_covers` | Strengthening candidate constraints preserves coverage; realizability remains a separate question. |
| `TraceFSC.bundle_coverage_iff` | Covering every named obligation equals covering their conjunction. |

These declarations formalize pointwise contracts. Requirements comparing outputs from different inputs require a richer implementation predicate and a separate theorem.

## List contracts over all natural numbers

The sorting declarations quantify over arbitrary finite lists of natural numbers. `Reference` requires an ordered output and equal counts for every value. A candidate requiring an ordered output and a permutation of the input covers this reference by `permutation_contract_covers`.

Lean also checks the concrete witness

\[
[0,0,1]\longmapsto[0,1,1].
\]

It satisfies ordering, equal length and equal support. Its multiplicities differ. The theorem `weak_fails_reference` refutes coverage by the weaker conjunction. A separate witness preserves multiplicities while reversing `[0,1]`, which shows why ordering remains necessary.

## Workflow safety and completion

The workflow type has exactly the pilot's four events: `begin`, `review`, `finish` and `cancel`. One recursive predicate tracks whether a begin has preceded a review. A second remembers cancellation. Every finish checks the appropriate state, and `Once` limits the count of finish events to one. These predicates extend the pilot's intended semantics to traces of any finite length.

The theorem `no_finish_safe` establishes safety for every trace containing no finish. `blocked_completion` proves that this candidate admits no successful completion. Each single-obligation omission has a concrete Lean-checked counterexample matching the pilot's witnesses.

For progress, time is explicitly `Nat`, and an infinite execution is a function `Nat → Event`. `PrefixSafe` checks every finite prefix. Lean proves

\[
\operatorname{CanComplete}(\operatorname{Safe})
\land
\exists\tau,\
\operatorname{PrefixSafe}(\tau)
\land
\neg\operatorname{EventuallyFinish}(\tau).
\]

The completed trace is `[begin, review, finish]`. The infinite counterexample emits begin forever. Every prefix is safe, while eventual finish fails. This precisely separates admission of a completed trace from a guarantee of completion on executions. Any progress guarantee needs a transition model and explicit scheduling or fairness assumptions. The current theorem quantifies over streams with no such assumptions.

## Mathematical claim coverage examples

The `ClaimCoverage` namespace supplies mechanically checked examples for auditing changes to mathematical claims:

| Declaration | Result |
| --- | --- |
| `quantifier_change_fails` | `∀ n, ∃ m, n < m` fails to imply `∃ m, ∀ n, n < m`. |
| `finite_scope_witness` | For every bound, the statement `n ≤ bound` holds throughout its checked range and fails as a universal statement on `Nat`. |
| `explicit_assumption_bridge` | The implication from `p` to `q` is recorded under the explicit approved hypothesis `p → q`. |

The bridge checks the chosen formal statements. Validation that a formal reference expresses an intended informal claim remains an independent task.

## Reproduce

Install the version pinned in `lean/lean-toolchain`, or pass an existing Lean 4.19.0 binary:

```bash
python3 research/trace_fsc_02/lean/check.py --lean /absolute/path/to/lean
```

With the pinned compiler on `PATH`, the argument is optional. The build requires only the bundled `Std` library. It runs offline, compiles a temporary object, inspects all theorem dependencies and regenerates the statement inventory and receipt. Source hashes and the compiler binary hash are included in the receipt. Compiler output is retained for inspection.

The verified command in this environment used the official Linux binary at `/workspace/scratch/7c509a3e91d7/lean-fsc-toolchain/lean-4.19.0-linux/bin/lean`. The archive and extracted toolchain remain outside the repository. Their source URL and observed digest are sufficient to retrieve the same distribution.

## Open proof obligations

The relation between the Python/JavaScript implementations and these Lean predicates still needs a refinement proof. The present evidence consists of independent executable replay together with the separate kernel-checked declarations above. A proof of the enumeration code would connect them mechanically.

Reference authorship and review also remain outside the kernel: Lean establishes consequences of a stated contract. Additional workflow constraints, including reachability and fairness, require their own definitions and validation before a result can apply to a deployed workflow. InVeil integration remains a follow-up task.
