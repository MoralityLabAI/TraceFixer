# VEIL-TRACE-02

Status: INTERPRETER_PARITY_PASS; SYNTHETIC_SCHEDULER_PASS; LEAN_DRAFT_COMPILED_0_ERRORS; UPSTREAM_SAFETY_REPLAY_PASS; UPSTREAM_LIVENESS_REPLAY_PASS (EXIT=0, no certificate info line by design).

## Independent executable semantics

parity.js enumerates enabled actions independently of VEIL-TRACE-01's transition generator. It uses the frozen predecessor source as an oracle and compares the complete labeled successor sets, including saturated counts and both values of the audit bit. Neither interpreter accepts model-generated authority. The experiment is an offline synthetic ticket state machine, without external actions or signatures.

| Check | Count |
| --- | ---: |
| Concrete typed states | 29,376 |
| Concrete labeled transitions | 115,668 |
| Abstract typed states | 3,744 |
| Abstract labeled transitions | 25,524 |
| Concrete-to-abstract typed transition checks | 115,668 |
| Typed rank monotonicity checks | 115,668 |
| Reachable starting states for policy test | 7,276 |
| Starts needing recovery | 226 |

All checks passed. In particular, the abstraction now has finite parity over the complete tested typed domains, extending the reachable-state-only simulation check in VEIL-TRACE-01. The two implementations share the same intended semantics; parity does not independently establish that the specification models any real distributed service.

## Stronger conditional progress

For W >= 1 workers, choose this synthetic policy whenever R > 0:
complete a reserved ticket if any; otherwise reserve a free ticket with an online worker if any; otherwise recover worker zero.

The invariant that a reserved ticket's owner is online holds initially and survives reservation (online guard), completion (removes the reservation), retirement (removes every reservation of the retiring owner), recovery and proposal (no reservation changes). If R > 0 and a reservation exists, completion is enabled. If there are no reservations, an online worker can reserve a free ticket. If all workers are offline, a recovery enables reservation on the next step. The policy never retires a worker, so it can recover at most once. Each reservation and completion strictly decreases R by exactly one; recovery preserves R. Thus for an invariant-satisfying starting state s, the policy reaches terminalization in exactly R(s) + e(s) steps, where e(s)=1 if all workers are offline and R(s)>0, and 0 otherwise. This gives 2*N+1 as a uniform upper bound, and exactly 2*N from the all-free, all-online initial state. All pre-existing retired tickets remain retired; every other ticket becomes completed. The result concerns the stipulated atomic interpreter and deterministic scheduler, with no asynchronous failure or external progress assumption.

Exhaustive policy runs from all 7,276 reachable states of the five configurations agree with the formula. The largest tested configuration has three workers and four tickets, with a maximum of nine moves. Arbitrary executions can still stutter forever; this theorem is specific to the chosen policy.

## Lean and upstream replay

TraceFixerDraft.lean is a Lean 4 port (Lean v4.35.0) of the exact saturated-count state semantics, local inductive invariant, labeled forward simulation, terminal immutability, reachability, pointwise and global rank monotonicity, and generic block progress lemma. It uses finite worker and ticket index types with arbitrary sizes. It compiled cleanly in this session with zero errors (only a `dif_pos` deprecation warning at line 216); `#print axioms` reports `reachable_inv`/`rank_mono`/`bounded_blocks` as `[propext, Quot.sound]`, `forward` as `[propext]`, and no `sorryAx`. The scheduler-specific result above is a paper argument plus finite executable evidence, not yet in Lean. There is no machine-checked correspondence between the Lean definitions and the JS implementations.

The InVeil repository is pinned at 42ff1c9eada0d815972577d3b9ce71c5009b5c23. The upstream toolchain is Lean v4.35.0. The fetched allocator source proves safety and no-throw for the upstream reachable states, with a chain audit for its registered verification conditions. The fetched ticket-lock source states per-thread weak fairness and uses a ticket-distance descent proof. Those source-level observations are not replay results. source_pins.json records the exact proof-file blob hashes and dependency pins from the upstream manifest.

Phase A closeout (2026-12-16): the pinned upstream replay at 42ff1c9eada0d815972577d3b9ce71c5009b5c23 succeeded in a separate detached-HEAD checkout (`veil_upstream`). Allocator Safety replay: `lake -R -Kreplay=true build results/TLAPS-Bench/proofs/allocator-chain/Safety.lean` exited 0 with `accepted:true` certificate info line and 23 verification conditions (theorem `AllocatorChainSafety`). Ticket-lock Liveness replay: `lake -R -Kreplay=true lean results/TLAPS-Bench/proofs/ticket-lock/Liveness.lean` exited 0; Liveness.lean has no `#chain_audit`/certificate info line by design (it uses `#gen_state`/`#gen_spec`/`prove_temporal_by [NonStarvation]`). Toolchain leanprover/lean4:v4.35.0, lake 5.0.0-src+eb6cafb, mathlib 56a00585..., smgmt b43dce93..., veil fc8cbdc4... No model/API call was made. No upstream assumption was weakened.

## Reproduce

From TraceFixer root, run:

    node research/veil_trace_02/parity.js > /tmp/veil02.json
    diff -u research/veil_trace_02/receipt.json /tmp/veil02.json

The original and remote replay here use V8 evaluation of the two source files with the legacy CLI entry point disabled, followed by exact JSON equality. Node CLI has not been exercised.

On a machine provisioned with Lean v4.35.0, run the draft:

    lean research/veil_trace_02/TraceFixerDraft.lean

Treat any error as a failed gate; do not replace a theorem by an admission. Inspect the axiom reports. For the upstream replay, prepare a separate checkout at the pinned InVeil commit using its pinned manifest. From that checkout:

    lake exe cache get
    lake build VeilHarness VeilHarness.PlainGrind VeilRefinement VeilChain
    lake -R -Kreplay=true build results/TLAPS-Bench/proofs/allocator-chain/Safety.lean
    lake -R -Kreplay=true lean results/TLAPS-Bench/proofs/ticket-lock/Liveness.lean

Record exact toolchain, command exit statuses and full proof-check logs. Do not run the inference harness or modify the upstream benchmark or proofs for this qualification.

## Next gate

VEIL-TRACE-03: compile the draft and audit axioms, replay the two pinned InVeil proofs, formalize the scheduler's owner-online invariant and progress theorem, then design a deterministic corpus of small invariant and premise-selection tasks with family-disjoint splits. Require evaluator checks against the frozen transition relation. Keep the experiments offline and synthetic; do not grant authority to model output. No neural abstraction, external effects, distributed durability, or training claim follows yet.
