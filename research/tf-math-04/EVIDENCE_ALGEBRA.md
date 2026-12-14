# Evidence-stream summary algebra

The current TraceFixer contract has a fixed initial claim and an ordered stream of trusted receipts, matching revocations and irrelevant context/notes. A receipt cannot repair an earlier defect. Each event has a local label relative to the same claim. This note proves a property of the deterministic reducer, conditional on those local labels being fixed under the stream operation. It says nothing about whether a learned label is correct.

For a fragment X, define S(X)=(n,f,l), where n is its raw event length, f is its first defective event's zero-based index and repair label (or absent), and l is the last locally valid trusted receipt's index (or absent). The last index can be recorded even after an earlier defect: the final decision will ignore it in that case.

For summaries a and b define a * b:
- n = a.n+b.n.
- f = a.f if present; otherwise b.f shifted by a.n if present.
- l = b.l shifted by a.n if present; otherwise a.l.

The identity is (0, absent, absent).

## Proof

The first defective event in a concatenation is the left fragment's first defect if it exists, and otherwise the right fragment's shifted first defect. The last valid receipt is the right fragment's last valid receipt if it exists, and otherwise the left fragment's last valid receipt. Event lengths add. Thus S(X ++ Y)=S(X)*S(Y). For arbitrary well-formed summaries, associativity follows directly: in either parenthesization of three fragments, f selects the first nonempty defect from left to right and l selects the last nonempty receipt from right to left. In each case its index is shifted by the sum of all preceding fragment lengths. The empty summary is a two-sided identity. This proves the reducer can be evaluated incrementally or by an ordered tree of chunk merges, yielding the same event pointer.

Finalization first defers at f if present. Otherwise it defers for missing evidence if l is absent; rejects a counterexample at l if the fixed claim-value mismatch bit is set; otherwise certifies within the claim's bounded/conditional scope. Hence an existing earliest defect survives appending any fragment with fixed old labels. A counterexample survives appended receipts or becomes a defer if the suffix introduces a defect. In either case it stays non-certifiable. An initial missing-receipt defer is the explicit exception: new valid evidence can enable certification. An appended valid receipt moves a counterexample pointer to the new last accepted receipt. A later restart, corrected claim, unmatched revocation or a policy allowing supersession requires a different state algebra.

The masked local model has no sequence position, count or global pooling features. It evaluates each host event with the same initial-claim features, so irrelevant context insertion and suffix extension preserve prior local outputs in the current code. The algebraic non-certification property therefore applies to its predicted labels, even if some are wrong. The independent exact gate decides simulated effects. This property is not neural correctness, complete interpretability or a universal safety result.

## Executable checks

`node run_algebra.mjs --check` uses the frozen development grid and a six-symbol abstract alphabet, enumerating all words through length five, their binary splits and all three-fragment cuts. The frozen grid covers every split of every full trace and the append-valid cases. The abstract tests include the missing-evidence exception. See receipts/evidence_algebra.json for exact counts. This is a paper proof and finite regression test; no Lean kernel proof is claimed.
