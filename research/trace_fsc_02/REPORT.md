# TRACE-FSC-02: finite coverage, total countermodels and Lean certificates

## Result

The evaluator now checks five independently authored reference families against
52 candidate contracts. It exports complete countermodels for refuted obligations,
preserves exhausted searches as unknown, and checks realizability before granting
coverage credit. A deterministic repair baseline fixes 26 contracts by adding
clauses from a declared vocabulary. Lean 4.19.0 compiles 39 accompanying theorems.

| Family | Candidates | Full finite coverage | Refuted | Inconsistent | Coverage and positive controls | Repaired by adding clauses |
|---|---:|---:|---:|---:|---:|---:|
| Sorting | 12 | 3 | 7 | 2 | 3 | 7 |
| Stable filtering | 10 | 2 | 6 | 2 | 2 | 6 |
| Stable deduplication | 10 | 2 | 6 | 2 | 2 | 5 |
| Bounded addition | 9 | 3 | 4 | 2 | 3 | 3 |
| Abstract workflow | 11 | 4 | 5 | 2 | 3 | 5 |
| Total | 52 | 14 | 28 | 10 | 13 | 26 |

All counts refer to the declared finite universes. Lists contain values from
`{0,1,2}` and have length at most three. Addition inputs range from zero through
three, with outputs zero through six. Workflow words contain at most five events.
The references collectively contain 6,277 input/output pairs and 137 inputs.
Every reference input admits an output; 17 positive and 21 negative controls pass.

The complete run examines 67,223 candidate pairs. Repair performs 37 additional
checker calls and examines 52,621 candidate pairs. Reference auditing has a
separate cost: the checker recomputes its truth table when rebinding an audit.
These counts measure candidate pair examinations, without implying end-to-end
performance or model quality.

## The mathematical condition behind the checker

Write `Realizes(P,f)` for the statement that `P(x,f(x))` holds for every input.
The bundle distinguishes these claims:

\[
\operatorname{PointwiseCovers}(P,R)
  \equiv \forall x,y,\; P(x,y)\Rightarrow R(x,y),
\]

\[
\operatorname{ImplementationCovers}(P,R)
  \equiv \forall f,\;\operatorname{Realizes}(P,f)
                 \Rightarrow\operatorname{Realizes}(R,f).
\]

With a total function realizing `P`, and decidable equality on the input type,
Lean proves their equivalence. Given an admitted pair that violates `R`, replace
the realizing function's value at that input. The resulting total function still
satisfies `P` and refutes implementation coverage. The finite checker records
that entire function as an input/output table for every refuted obligation.
All 39 exported countermodels pass replay across their complete input universes.

Realizability matters. A contract can reject every output at one input while
admitting a bad pair elsewhere. It has no total implementation, so its
implementation-level implication holds vacuously. Lean includes this example.
The operational evaluator assigns `INCONSISTENT` and withholds qualification.

These reductions concern arbitrary total functions and pointwise contracts.
Cross-input constraints, stateful implementations and computational restrictions
need their own model and reduction theorem. The executable checker and the Lean
definitions currently have separate verification evidence. A refinement proof
connecting the exact Python semantics to Lean remains open.

## Completion and progress

The workflow safety reference requires an ordered begin/review pair before every
finish, forbids finish after cancel, and permits at most one finish. A contract
that prohibits finish covers all these requirements. It fails the fixed positive
control `begin, review, finish`, producing the difference between 14 coverage
passes and 13 bounded qualifications.

Positive-control admission establishes a permitted successful execution. Lean
also constructs an infinite execution containing only begin events. Every finite
prefix satisfies the safety contract and the execution never finishes. The
theorem `completion_and_nonprogress_coexist` checks both facts together.

The current workflow reference admits 404 words within the length bound; 364
contain no finish. Contracts admitting only the canonical completed word, or
excluding cancellation entirely, pass the present positive control. A fuller
utility contract must state which behaviors matter. Eventual progress requires
an explicit transition system, a temporal requirement and any fairness premise.

## Concrete semantic omissions

For sorting, the pair `[0,0,1] -> [0,1,1]` preserves ordering, length and support.
It changes multiplicities. Lean checks this witness and proves that a general
permutation contract preserves all counts for lists of natural numbers.

Stable deduplication has a separate ordering trap. For `[0,1,0]`, output `[1,0]`
has the same support, contains no duplicates and is a subsequence. It changes
first-occurrence order. The expanded checker supplies a total countermodel for
the weakened deduplication contract.

Mutation labels describe how a candidate was authored. They do not determine the
outcome. The generic `partial_domain` mutation tests whether an input tuple is
nonempty. Every bounded-addition input is a two-element tuple, so that mutation
has full coverage in its declared domain. A dedicated test preserves this case.

## Baseline and repair evidence

A syntactic baseline predicts realizable full coverage when every reference
obligation name occurs among the candidate's clause names. It produces eight
true positives, five false positives, six false negatives and 33 true negatives.
All five false positives are unrealizable contracts. Their logical implication
is vacuous; the error lies in predicting useful coverage with realizability.
The six missed coverage cases include equivalent formulations and stronger
contracts. These are results on the published fixtures.

The repair loop receives an exact counterexample and searches a fixed clause
library for a predicate that rejects it. It checks total realizability and every
positive control after adding a clause. Selection uses the witness values.
The candidate clauses are authored in advance, so this experiment provides a
teacher baseline for later training.

Of 39 initially unqualified contracts, 26 become qualified. Nineteen repairs add
one clause, three add two clauses, and four add three clauses. Thirteen contracts
require relaxation: ten are inconsistent, two define incorrect outputs, and one
blocks completion. Adding constraints only removes behavior, which explains why
this repair operator cannot restore their missing required outputs.

## Verification

| Gate | Observed result |
|---|---|
| Original Node pilot | Receipt reproduced byte for byte; 70 assertions passed |
| Independent Python pilot | All 14 candidate rows matched; 253 assertions passed |
| Pilot witnesses | Seven witnesses validated; four total sorting countermodels contain 160 checked assignments |
| Generic checker | 12 semantic test methods passed, including rejection of an empty utility-control set |
| Exhaustive tiny oracle | 144 relation comparisons matched enumeration of every total function |
| Tampered evidence | Missing inputs, invalid outputs, predicate violations and false witnesses rejected after rehashing |
| Reference binding | A changed reference cannot reuse a cached accepted audit |
| Search budget | Five zero-budget probes remain UNKNOWN |
| Reference defects | Contradictory and incomplete-reference probes return INVALID_REFERENCE |
| Lean | 39/39 theorem audits passed under 4.19.0; zero warnings |
| Mathematical claim examples | Four cases replayed with nine Python assertions; two manifest mappings bind to compiled theorem schemas |

Twenty Lean declarations use no foundational axioms. Across the full file,
dependencies remain within `propext`, `Classical.choice`, and `Quot.sound`.
`lean/statements.json` records exact statements, and `receipts/lean_build.json`
binds the source to its compiler and dependency output. The remaining two MCC
manifest cases carry explicit Python witness evidence. One has a related Lean
quantifier theorem over a different domain, whose scope stays separate.

## Dataset and research scope

The export contains 57 labeled rows: 52 candidate contracts plus five deliberate
unknown probes. Whole families define the split: 24 training rows, 10 validation
rows, and 23 test rows. Every descendant mutation and repair retains its family.
The sources and labels are public. These files establish a reproducible format;
a generalization study needs freshly reserved families with recorded exposure.

References were written by a separate delegated author before candidate
evaluation. All authors shared the task context. The frozen reference hash is
checked before every generation. A semantic specification still needs review
against the intended behavior, including behavior omitted from the reference.

The run uses CPU enumeration and local proof compilation. It produces no model
training result. Test and proof-generation scores for models remain unmeasured,
so S3, S4, H3 and H4 remain prospective definitions in METRICS.md. The published
VeriBench numbers belong to their source evaluation; this bundle supplies its
own synthetic evidence.

The next useful work is a refinement bridge for the executable evaluator,
explicit utility and progress requirements, and newly reserved task families
for a model experiment. InVeil integration remains a separate adapter task.
MODEL_EXPERIMENT.md describes a bounded follow-up for DataGoblin and LoopScope.
