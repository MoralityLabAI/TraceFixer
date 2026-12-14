# Lean port obligations and proof-checker boundary

Status: **BLOCKED_NO_LEAN_RUNTIME**. The shell has Node 22.16.0 and Git, but neither `lean` nor `lake` nor an elan installation is available. Remote Git clone fails DNS. No Lean source or theorem is claimed to have elaborated. The prior [evidence algebra proof](../tf-math-04/EVIDENCE_ALGEBRA.md) remains a mathematical proof with executable regressions. This document gives precise obligations for an independent Lean 4 port on a pinned toolchain. Do not introduce axioms, sorry, opaque assumptions about the intended theorem, or new oracle semantics to manufacture a passing build.

## Reducer theorem interface

Use a finite defect-label type, natural-number raw indices, and an optional (index,label) first defect and optional last accepted receipt index. Define `Summary` with fields `length : Nat`, `first : Option (Nat × Defect)`, `last : Option Nat`. Shift adds an offset to an index and preserves the label. Define merge with additive length, left-biased optional first defect (shifted right defect when left absent), and right-biased optional last receipt (shifted right index when present). An event atom has length 1 and indices zero where present. No claim correction is modeled.

Required declarations (names are proposed, not existing Lean declarations):

| Obligation | Precise statement |
|---|---|
| shift_zero / shift_add | Mapping index shift by zero is identity; two shifts by a and b equal shift by a+b. |
| merge_assoc | For all summaries a,b,c, merge (merge a b) c = merge a (merge b c). |
| merge_left_id / merge_right_id | Empty summary (0,none,none) is a two-sided identity. |
| wellformed_merge | If every present index is strictly below its fragment length, the merged indices are strictly below combined length. |
| summarize_append | Summarizing atoms of X ++ Y equals merge (summarize X) (summarize Y). |
| finalize_agrees | Finalization of the summary of a typed stream agrees with left-to-right exact reduction for a fixed claim and fixed local labels. |
| first_defect_append | If the prefix first defect is present, every appended fragment leaves that indexed first defect unchanged. |
| noncert_append | If finalization of a prefix is a defect-defer or a counterexample reject, finalization after any append remains non-certifiable, with the fixed claim-mismatch bit unchanged. |
| missing_exception | A no-defect prefix with no accepted receipt and matching claim value becomes certifiable after one valid receipt. |
| counterexample_last | When no new defect occurs, a counterexample remains a counterexample and its pointer moves to the final accepted receipt. |

Proof plan: split on the optional fields for associativity and normalize Nat.add_assoc. Prove wellformedness by the left/right index cases and Nat inequalities. Prove summarize_append by induction using identity and associativity. Finalization agreement follows by induction on the list of event atoms, or a first/last index characterization. Non-certification preservation follows by cases on the first defect and last receipt; missing evidence is explicitly excluded.

## Typed contract

Separate a host-owned claim snapshot (family, field parameters, subject, revision, scope, dependency ledger, value) from untrusted notes. For the original fixture, the exact expected scope is bounded finite or conditional, and the dependency count is fixed by the fixture. Local predicates validate subject, revision, receipt type/scope and exact finite witness value. Matching revocations produce a defect. The typed theorem states that a certification under exact labels has the specified scope and no earlier defect, at least one matching accepted receipt, and claim value equal to the verified witness. Conversely those conditions imply certification of that scope. Unmatched revocation, supersession, restarts, and arbitrary tool outputs remain outside the theorem. Learned labels must never be substituted for exact premises of this theorem.

Negative controls: a missing receipt may be remedied by append; a new claim or revision changes the fixed snapshot; contextual recomputation may alter prior labels. These cases defeat overbroad monotonicity claims and are not counterexamples to the stated theorem.

## Real proof-verifier adapter (unqualified)

The mock contract in this directory tests exact binding of symbolic type encodings and opaque mock identities, not Lean acceptance. To qualify a real adapter, use a host-configured offline verifier with resource bounds and a pinned Lean/toolchain/import closure. Permit only a fixed, reviewed fixture corpus (check source licensing first), never model-generated shell commands or dynamic imports. The verifier must emit the exact elaborated declaration type in a versioned canonical representation, declaration name, source content identity, toolchain/import identities, assumption ledger, actual kernel outcome, and actual transitive axiom report. Decide acceptance against a separately registered intended statement. Exact source/type/assumption binding is required even when compilation succeeds; conditional scope is preserved. Trust in the verifier process and its authenticated transport is a separate prerequisite. Do not interpret a receipt claimed in an untrusted message as evidence.

The symbolic test suite uses only self-authored examples; it does not import TwinGoldFqt proof code. No upstream license assumption is needed. For actual proof snippets, check repository license and pin content before use. Reproduce via `node run_mock_proof.mjs --check`. All accepted results are marked mock; real proof acceptances remain zero. The real adapter stays blocked until a qualified Lean process is available and its actual kernel/axiom reports have been checked.
