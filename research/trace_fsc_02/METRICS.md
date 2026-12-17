# TRACE-FSC-02 metric definitions

## Evaluation unit and scope

An evaluation case contains one candidate contract, a frozen reference, and a declared universe. Let `I` be the case list fixed before evaluation. The reference audit partitions it into cases with accepted references, `E`, and cases with invalid references. Report both counts. Invalid references remain visible in the audit and receive no qualification decision.

Every metric below states its universe. A complete enumeration can certify coverage for a finite domain. An unrestricted claim needs a proof whose binders and assumptions match that claim. `CERTIFIED_BOUNDED` therefore contributes to finite-domain coverage only. The receipt must preserve the input and output bounds with its result.

Reference obligations are grouped by meaning before candidates are scored. Each family contributes one fixed list of requirement groups. Replacing an equality with two inequalities must preserve its original group identifier, since otherwise a syntactic rewrite changes the denominator. Report counts within each family and a macro average that weights families equally. A pooled average may accompany them if its case count is explicit.

## Coverage and feasibility

For case `i`, let `m_i > 0` be the number of reference requirement groups. Candidate feasibility means that a total implementation satisfying the contract exists throughout the declared input domain. For the finite pointwise contracts used here, this is equivalent to every input having at least one admitted output.

Define `c_ij = 1` when requirement group `j` has a mechanically checked coverage certificate at the requested scope and candidate feasibility has been established. All other cases contribute zero to this **certified lower bound**:

\[
C_i = \frac{1}{m_i}\sum_{j=1}^{m_i} c_{ij}.
\]

Receipts also retain the raw entailment status for each requirement. The scoring convention does not change logical implication. An unrealizable contract has no implementing program, so the statement that every implementing program satisfies a requirement holds vacuously. It receives the operational status `INCONSISTENT`, zero coverage credit, and no qualification. A local admitted pair cannot refute implementation-level coverage until the rest of a total implementation can be supplied.

`REFUTED` needs a validated countermodel with the required scope. A timeout or exhausted search budget produces `UNKNOWN`. Unknown obligations stay in the denominator with zero certified credit. This lower bound measures established coverage; a separate count records refutations. Report the unknown fraction as `unknown groups / attempted groups`, with inconsistent cases and invalid-reference cases counted separately.

Full coverage is the fraction of cases in `E` with `C_i = 1`. Also report `consistent cases / |E|`. A future checker unable to decide feasibility should disclose its unresolved count and leave those cases unqualified.

## Utility admission

Let `A_i` be the approved positive control set, frozen with the reference, with `|A_i| > 0`. Define

\[
U_i = \frac{\#\{(x,y)\in A_i : P_i(x,y)\}}{|A_i|}.
\]

In the workflow family, the sole positive control is `begin, review, finish`. The score asks whether the contract admits this completed trace. It measures a property of the permitted language. An implementation still needs to choose a useful execution.

Liveness adds temporal quantifiers. For example, a progress requirement could state that every fair execution eventually finishes. Testing admission of one finite completion establishes no such statement. The infinite trace containing only `begin` has safe finite prefixes under the present reference and never finishes. Fairness would require a separately defined transition system and an explicit restriction on its executions.

For this pilot, **bounded qualification** requires accepted reference controls, established feasibility, full finite coverage, and `U_i = 1`. This label scopes the result to the declared model. Deployment requires separate evaluation of the actual system and its operating assumptions.

## Test and proof scores for a future implementation evaluation

`T_i` is the number of passed execution tests divided by the number of required tests fixed by the evaluator. A timeout, crash, or unavailable result cannot count as a pass. An empty test list has an undefined score and fails the corresponding qualification gate.

`P_i` is the number of accepted proof groups divided by the number of declared proof groups frozen before verification. Each accepted proof must target the recorded statement, compile under the permitted foundational axioms, and expose its mathematical hypotheses. Equivalent or duplicate theorem statements belong to one group. A candidate with no declared proof groups has an undefined score. Mandatory proof targets assigned by an evaluator should be reported separately from proofs of agent-chosen claims.

Successful proof compilation supports the precise theorem that was compiled. Coverage checks the relation between those theorem statements and the independent requirements.

The current experiment has **no model execution-test score and no model theorem-generation score**. Its Python assertions and Lean infrastructure checks are validation evidence for the evaluator. They do not supply `T_i` or `P_i` for an agent benchmark. Those fields remain unmeasured.

## Proposed combined scores

For a later experiment with all components measured on the same case, define

\[
S_{3,i} = (T_iP_iC_i)^{1/3},\qquad
S_{4,i} = (T_iP_iC_iU_i)^{1/4}.
\]

These are local scoring conventions for the planned experiment. Reproducing another benchmark requires its exact scorer and aggregation rules. An average of per-case geometric means differs from the geometric mean of component averages, so a report must specify which it uses.

Let `Q_i` indicate accepted reference controls and established feasibility. Then

\[
H_3 = \frac{1}{|E|}\sum_{i\in E}
\mathbf 1[Q_i \land T_i=P_i=C_i=1],
\]

\[
H_4 = \frac{1}{|E|}\sum_{i\in E}
\mathbf 1[Q_i \land T_i=P_i=C_i=U_i=1].
\]

Unknown, failed, or unmeasured components cannot satisfy an all-pass gate. Keep an unmeasured combined score as `null`; substituting an arbitrary zero or one would manufacture a benchmark result. TRACE-FSC-02 reports finite coverage and utility admissions without numerical `S_3`, `S_4`, `H_3`, or `H_4` claims.

## Heuristics and repair

When a heuristic predicts bounded qualification, record a confusion matrix against the complete finite checker. The false-qualification fraction is `false positive predictions / all positive predictions`. The false-positive rate uses `false positive predictions / all exact nonqualifying cases`. These denominators answer different questions. A zero denominator yields an undefined value.

For entailment alone, count a false certification only when a validated countermodel contradicts the claimed coverage. A utility-blocking contract can possess valid safety coverage while failing operational qualification. Preserve that distinction in the confusion matrix labels.

If exact adjudication is incomplete, report confirmed errors and unresolved predicted positives separately. Excluding unresolved cases changes the evaluated population and must be disclosed.

Repair success is the fraction of initially nonqualifying cases that become qualified after repair under the same frozen reference and utility controls. Report attempted repairs, residual unknowns, and predicate-evaluation cost. A repair that receives the missing reference clause is an oracle-assisted baseline. It supplies no evidence that a model discovered the omission unaided.

## Dataset boundaries

The source assigns whole families to splits: sorting and stable filtering to training, bounded addition to validation, and stable deduplication plus workflows to testing. Descendant mutations retain their family's split. Both the references and handcrafted candidate mechanisms are public in this bundle. These split labels prepare the data format; a later generalization study needs newly reserved families and a recorded exposure policy.
