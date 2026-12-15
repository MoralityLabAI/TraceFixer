# VEIL-TRACE-01

Status: FINITE_BASELINE_PASS; LEAN_AND_INVEIL_PENDING.

This is an offline, synthetic resource-ticket lifecycle inspired by InVeil's abstraction and invariant framing, for TraceFixer's simulated interpreter. It contains no signing, cryptographic secrets, live integrations, or model inference. Upstream reference: https://verse-lab.org/InVeil/ (published December 13, 2026). The public allocator-chain and ticket-lock-chain examples are useful later replay targets. Their proofs have not been replayed in this study.

## Reproduction

Run `node research/veil_trace_01/check.js` from the repository root and compare JSON to receipt.json. The source was evaluated in a V8 tool environment before committing and re-evaluated from the remote commit 2093aa7a9c77d0d479a7a72e1e3e00aa1f2ef5a9, with an exact JSON equality check. Node CLI was not invoked for this remote replay. Lean and Lake were absent from the separate local runtime.

## Exact bounded results

Five worker/ticket configurations: 7276 reachable states and 42592 labeled transitions checked for forward simulation, rank monotonicity, terminal immutability and invariant preservation. All proposal transitions preserve the projection. Three smaller configurations: 14688 typed states and 57834 transitions enumerated with the audit bit fixed to zero; the checked clauses and relevant effects are independent of that bit. The count is saturated at 2 to retain a witness of any duplicate completion. The full conjunction passes induction. Of 16 candidate conjunctions containing the target, 8 pass for each configuration. The unique inclusion-minimal conjunction within this vocabulary is safe AND noncompleted_zero. Safety alone fails induction on the typed domain.

## General paper proof

Let each ticket have phase F, reserved(p), C, or X, and a nonnegative completion count c. The initial phase is F with c=0. Assume the exact interpreter permits reservation only from F, completion only from a reservation, retirement only from a reservation, and each completion increases c by one. C and X are terminal. Other actions leave the ticket's phase and count unchanged. This is an abstract model of atomic transitions, with no real side effects.

The pointwise invariant is c <= 1 and (phase != C implies c=0). It holds initially. Reservation and retirement leave c unchanged and preserve the zero requirement; completion starts in a non-C phase, so its count is zero and becomes one; every other action stutters on that ticket. Conjunction over all tickets gives arbitrary-size safety, including transitions affecting multiple tickets when each affected ticket follows the retirement rule. The full consistency clause (C implies c=1) also follows by the same cases. This proof is mathematical prose, not a Lean certificate.

The concrete-to-abstract projection retains phase, ownership and completion count but drops online status and an audit bit. The abstract transition relation relaxes the online guard while retaining the reservation guard. Each concrete reserve, complete or retire has an abstract step with the same label, recovery and proposals project to stuttering. Finite replay checks this on reachable states. The general simulation argument follows by the same transition cases; it remains to encode in Lean.

Define R = 2 * (#free) + (#reserved). All transitions weakly decrease R, while reservation and completion each decrease it by one, and retirement decreases it by the number retired. If there is a strict decrease within B steps whenever R > 0, terminalization occurs by 2*N*B steps. Terminalization includes retirement and does not imply successful completion of every ticket. Unconditional liveness fails because proposal stuttering is always possible. The bounded progress assumption requires an independently justified scheduler.

## Next gate

VEIL-TRACE-02: port this exact synthetic system and allocator invariants to Lean/Veil; pin upstream and toolchain; replay upstream allocator and ticket-lock examples; prove initiality, inductiveness, labeled forward simulation, and conditional rank progress without admitted lemmas. Test model-to-interpreter correspondence independently before any stronger TraceFixer claim. Keep proof search isolated; model output can propose proof premises and invariants but cannot change transition semantics or authority. No neural-state refinement, distributed durability guarantee, real signature allocation, or model training has been established. 
