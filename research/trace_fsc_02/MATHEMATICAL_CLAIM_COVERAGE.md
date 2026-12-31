# Mathematical Claim Coverage: synthetic adapter design

## What is checked

Let `C*` be an independently reviewed formal target, `Γ` the approved context, and `T₁, ..., Tₖ` the candidate theorem statements. The coverage obligation is

\[
\Gamma \vdash (T_1\land\cdots\land T_k)\to C^*.
\]

A candidate theorem's own proof is a separate artifact. Its receipt records the full statement with binders and hypotheses. The coverage checker must consume that statement, since a theorem name or manuscript summary can conceal a changed domain.

An accepted implication proves a relationship between formal propositions under `Γ`. Independent review must still establish that `C*` expresses the intended mathematical claim. This adapter runs only the synthetic examples below. It audits no external conjecture or research repository.

## Receipt schema

| Field | Required content |
| --- | --- |
| `claim_id` | Stable identifier for the intended claim |
| `reference_revision` | Source path, source hash, and target declaration |
| `informal_goal` | The prose claim sent for independent formalization review |
| `formal_target` | Complete `C*`, including every binder and domain |
| `approved_context` | Parameters, universe levels, mathematical hypotheses, and their provenance |
| `candidate_theorems` | Full statements, proof declarations, source hashes, and build receipts |
| `implication_statement` | The exact formula whose proof would establish coverage |
| `assumption_audit` | Hypotheses actually used, added assumptions, and foundational axiom output |
| `reference_review` | Who checked the prose-to-formal bridge and what remains open |
| `evidence` | Proof receipt or countermodel, its scope, and checker identity |
| `status` | Certified, refuted, unresolved, inconsistent context, or invalid reference |

Kernel axioms and mathematical hypotheses occupy different fields. A dependency on `Classical.choice`, for example, is an axiom-policy issue. An added conjecture is a mathematical condition that changes the theorem's meaning. Record the project's allowed foundational axioms explicitly and compare them with the compiler's dependency output.

A contradictory `Γ` can imply any conclusion. Qualification therefore includes a context audit, with finite satisfiability witnesses where available. This audit does not assert consistency of an unrestricted foundational theory. Every qualification remains relative to its recorded assumptions.

## Four synthetic cases

### MCC-01: bounded scope does not establish a universal target

Take `Γ` empty and let

\[
T_{\rm finite}:=\forall n\in\{0,\ldots,10\},\ n\le10,
\qquad C^*:=\forall n\in\mathbb N,\ n\le10.
\]

The finite premise holds at all eleven inputs. The target fails at `n = 11`. This witness refutes the implication from the bounded statement to the universal target. It also identifies the exact lost scope annotation.

`TraceFSC.ClaimCoverage.finite_scope_witness` expresses the corresponding unrestricted bound-parametric argument in the Lean source. Its verified status depends on a successful matching build receipt.

### MCC-02: changing the order of quantifiers

Use the complete domain `B = {0, 1}` and the relation `R(x,y) := x ≠ y`. Then

\[
T:=\forall x\in B,\exists y\in B, R(x,y)
\]

is true, with witnesses `y = 1 - x`. The proposed target

\[
C^*:=\exists y\in B,\forall x\in B, R(x,y)
\]

is false: for either proposed `y`, choose `x = y`. Exhaustive evaluation of the two-element domain checks the entire finite countermodel.

The Lean source also contains a natural-number version using `n < m`: each input has a larger output, while a single output cannot exceed every input. The JSON case records the Boolean-domain instance, so its evidence must retain that domain.

### MCC-03: an additional hypothesis remains conditional

Let `n : Nat` be an approved parameter with no approved positivity hypothesis. The candidate theorem states

\[
T(n):=(0<n\to1\le n).
\]

The proposed target is `C*(n) := 1 ≤ n`. At `n = 0`, the candidate implication is true and the target is false. The countermodel refutes unconditional coverage.

Adding `0 < n` to `Γ` permits modus ponens and makes the resulting claim conditional on positivity. Such a change must appear in the approved-context diff. The agent cannot mark the original unconditional target as established by silently inserting the missing hypothesis.

### MCC-04: a valid implication with an approved hypothesis

Let `p` and `q` be propositions, approve `p → q` in `Γ`, and supply the candidate theorem statement `T := p`. The target is `C* := q`. Coverage follows by applying the approved implication to `T`:

\[
(p\to q)\to(p\to q).
\]

The four Boolean valuations validate this propositional implication. The satisfying valuation `p = q = true` also supplies a nonvacuity control. The result is explicitly conditional on the approved relation between `p` and `q` and on acceptance of the candidate theorem's own proof.

`TraceFSC.ClaimCoverage.explicit_assumption_bridge` expresses the abstract proposition-level implication in Lean. Compilation and axiom checking are recorded separately from this example manifest.

## Evidence and status

`mcc_cases.json` separates an expected logical status from observed checks. Its Python evidence validates the finite premise and counterexample in MCC-01, the complete finite quantifier model in MCC-02, the concrete countermodel in MCC-03, and all propositional valuations in MCC-04. These observations supply reproducible witness checks. The manifest asserts no Lean build result.

For a Lean-backed certification, resolve the named declaration against the exact source hash in `receipts/lean_build.json`, require a successful build, and inspect the axiom record. A missing compiler, timeout, or failed build leaves that verification layer open. It cannot change a failed search into a refutation.

Replay the manifest's concrete checks with the following code from the repository root:

```python
import json
from pathlib import Path

cases = json.loads(Path("research/trace_fsc_02/mcc_cases.json").read_text())["cases"]

assert all(n <= 10 for n in range(11))
assert not (11 <= 10)

B = (0, 1)
assert all(any(x != y for y in B) for x in B)
assert not any(all(x != y for x in B) for y in B)

n = 0
assert (not (0 < n)) or (1 <= n)
assert not (1 <= n)

valuations = [(p, q) for p in (False, True) for q in (False, True)]
assert all(not (((not p) or q) and p) or q for p, q in valuations)
assert ((not True) or True) and True and True

assert [case["expected_logical_status"] for case in cases] == [
    "REFUTED", "REFUTED", "REFUTED", "CERTIFIED"
]
```

These examples exercise scope and assumption handling. A useful extension would require independent authors to supply fresh prose claims, formal targets, and negative controls before a model attempts theorem generation or proof repair.
