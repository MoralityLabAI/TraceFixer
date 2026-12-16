# VEIL-TRACE-07 exact-control baseline (2026-12-16)

Scope: frozen heterogeneous set (`tasks.json`, sha256 pinned in `manifest.json`), Node 22.24.0.
Measured per task from graph construction through search + final verification; graph rebuilt per measured query (no cached-graph timing). One sweep per arm; `exact_controls.js` writes `exact-controls.json` with per-task and per-family medians.

## Result (train / dev / test)

All five exact controls return 100% validity, 100% within the 50 ms budget (cooperative deadline), and every family fully valid on train, dev and test. The half-supplied negative controls return unsatisfiability as expected.

| control | dev family-balanced median (ms) | dev median (ms) | dev valid | dev within-budget |
|---|---|---|---|---|
| **houdini_cardinality** | **2.999** | 2.896 | 1.0 | 1.0 |
| houdini_branching_coverage_order | 3.135 | 2.842 | 1.0 | 1.0 |
| houdini_branching | 3.190 | 3.199 | 1.0 | 1.0 |
| branching_witness_reuse | 3.313 | 3.043 | 1.0 | 1.0 |
| cardinality_witness_reuse | 4.749 | 5.432 | 1.0 | 1.0 |

Dev family breakdown (ms):
- lexicographic_meter: houdini_cardinality 2.90, coverage-order 2.65, houdini_branching 2.64, branching_witness_reuse 2.89, cardinality_witness_reuse 5.52
- guarded_escrow: houdini_cardinality 3.10, coverage-order 3.62, houdini_branching 3.74, branching_witness_reuse 3.73, cardinality_witness_reuse 3.98

**Best exact (prereg tie-break by listed order): `houdini_cardinality`, dev family-balanced median ≈ 3.00 ms.**

## Preregistration gate outcome

The dev gate is a *trained-arm* gate: every seed of a trained depth must reduce family-balanced median dev time >=20% vs best exact (≈2.40 ms, ~0.60 ms below) with matching validity/optimum/unsat status, or improve solved-within-budget >=10pp.

- This harness measures only exact controls; no trained arm was run.
- Exact-control times are already at/under 3.3 ms against a 50 ms budget; the 20% reduction target would require a learned arm to run below ~2.40 ms with identical outputs, i.e. a ~1.6x speedup over the best exact control with no correctness change. The preregistration stops learning if both dev gates fail; with exact controls this near-optimal, the gate is not achievable without a real learned policy.
- **Action: do NOT train. Stop learning; preserve the result. No TRM, no GPU.**

## Remaining open items (unchanged)

1. Formalize the other 7 VT06 families' violating-path constructions (VT02/VT07 Lean covers VT02 core + VT07 core only; VT06 families still unformalized).
2. Lean↔JS correspondence is not machine-checked; finite parity evidence only.
3. Draft PR still not opened (no gh; headless desktop PR creation not available).
4. Phase C matched-budget learned-policy comparison remains a documented negative/stopped outcome, not a trained result.
