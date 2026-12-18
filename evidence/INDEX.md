# TraceFixer v0.1 Evidence Index

This index maps every claim in [paper/tracefixer_v01.md](../paper/tracefixer_v01.md) to its exact committed fixture, receipt, or historical research artifact. All v0.1 evidence is offline, CPU-only, zero-dependency, and synthetic.

## 1. Frozen Fixtures (Committed Before Evaluation)

- **Manifest**: [`fixtures/manifest.json`](../fixtures/manifest.json) (frozen in commit `44099ddc6d3aab408588ff7c8c37599eccf37215`, prior to verifier evaluation).
- **Workflow specifications (6 specs)**:
  - [`fixtures/specs/approval_expiry_export.json`](../fixtures/specs/approval_expiry_export.json) (288 states; identical to [`demo/approval_expiry_export.spec.json`](../demo/approval_expiry_export.spec.json))
  - [`fixtures/specs/ticket_lifecycle.json`](../fixtures/specs/ticket_lifecycle.json) (24 states; consolidated from VT01/VT02)
  - [`fixtures/specs/release_gate_audit.json`](../fixtures/specs/release_gate_audit.json) (16 states; required closing audit event)
  - [`fixtures/specs/budget_escrow_transfer.json`](../fixtures/specs/budget_escrow_transfer.json) (125 states; workflow analogue of VT07 `guarded_escrow`)
  - [`fixtures/specs/dual_control_mutex.json`](../fixtures/specs/dual_control_mutex.json) (32 states; workflow analogue of VT07 `guarded_mutex`)
  - [`fixtures/specs/rate_limited_queue.json`](../fixtures/specs/rate_limited_queue.json) (64 states; workflow analogue of VT07 `queue_accounting`)
- **Trace roster (54 cases: 18 `VERIFIED`, 24 `REJECTED`, 12 `UNKNOWN`)**: [`fixtures/cases/roster.json`](../fixtures/cases/roster.json) (canonical SHA-256 `0c4b5ae2f6a4fa0722d1b86f450b6971d6246589fd9bc3a514855b13ea860c68`).

## 2. TraceFixer v0.1 Verification & Evaluation Receipts

| Artifact | Purpose | Key Verified Outcome |
|---|---|---|
| [`evidence/demo_receipts/valid.receipt.json`](demo_receipts/valid.receipt.json) | Demo Case 1 receipt (valid export before expiry) | `VERIFIED`, `houdini_cardinality` cert size 1, 1,109 B pretty / 928 B compact, `CHECK_PASS` (Node + Python) |
| [`evidence/demo_receipts/denied.receipt.json`](demo_receipts/denied.receipt.json) | Demo Case 2 receipt (approval expired at `clock=2`) | `REJECTED`, step 4 `OBL_APPROVAL_UNEXPIRED_AT_EXPORT`, 1 untrusted note ignored, 1,228 B pretty / 1,033 B compact, `CHECK_PASS` |
| [`evidence/demo_receipts/incomplete.receipt.json`](demo_receipts/incomplete.receipt.json) | Demo Case 3 receipt (unobserved log gap) | `UNKNOWN`, step 2 `INCOMPLETE_EVIDENCE`, 942 B pretty / 824 B compact, `CHECK_PASS` |
| [`evidence/eval_receipt.json`](eval_receipt.json) | Frozen 54-case evaluation & matched baselines | `tracefixer_v01`: 54/54 exact (100%), 42/42 decidable coverage, 0 FA, 0 FR, 12/12 true abstentions (0 spurious), 0.386 ms median, 6/6 spec certs verified |
| [`evidence/tamper_receipt.json`](tamper_receipt.json) | Spec-digest, dropped-event, forged-receipt, and Python cross-check suite | 19/19 passed (catches raw edits, rehashed verdict/violation/cert forgeries, spec changes, dropped events, and untrusted notes) |
| [`evidence/vt07_consolidation_receipt.json`](vt07_consolidation_receipt.json) | Live VT07 176-task solver parity + reused negative learned-ordering references | 176/176 exact parity with `research/veil_trace_07/heterogeneous/engine.js`; `houdini_cardinality` 100% valid, 100% $\le 50$ ms; TRM `time_gate: false` |
| [`evidence/repro_bundle.json`](repro_bundle.json) | Clean-checkout reproducibility manifest | Pins 27 source, fixture, demo, and deterministic receipt SHA-256 digests + runtime environment |

## 3. Reused Historical Evidence Under `research/` (Unchanged)

All numbered research studies remain preserved under `research/`:

| Study | Location | Status & Scope |
|---|---|---|
| **VEIL-TRACE-01 & 02** | [`research/veil_trace_01/REPORT.md`](../research/veil_trace_01/REPORT.md), [`research/veil_trace_02/REPORT.md`](../research/veil_trace_02/REPORT.md) | Synthetic ticket lifecycle finite parity (115,668 transitions), priority scheduler bound, upstream InVeil safety/liveness replay PASS. |
| **VEIL-TRACE-03 & 04** | [`research/veil_trace_03/REPORT.md`](../research/veil_trace_03/REPORT.md), [`research/veil_trace_04/REPORT.md`](../research/veil_trace_04/REPORT.md) | 330-task finite arithmetic gym; 553-param tied-recurrence negative depth signal (`36.51%` d4 vs `45.24%` d1, `0/18` repairs). |
| **VEIL-TRACE-05** | [`research/veil_trace_05/REPORT.md`](../research/veil_trace_05/REPORT.md) | Closed typed arithmetic DSL (`330/330` exact solver); mixed depth/witness ablation. |
| **VEIL-TRACE-06** | [`research/veil_trace_06/REPORT.md`](../research/veil_trace_06/REPORT.md) | Counterexample-guided branching + structural lower bound; learned ordering 23×–38× slower (`163–265 ms` vs `7 ms`) and negative held-family probe (`47.4–50.1%` vs `59.1%` raw). |
| **VEIL-TRACE-07 (Exact Controls & TRM)** | [`research/veil_trace_07/heterogeneous/exact-controls-report.md`](../research/veil_trace_07/heterogeneous/exact-controls-report.md), [`trm-results.json`](../research/veil_trace_07/heterogeneous/trm-results.json), [`trm-extended-results.json`](../research/veil_trace_07/heterogeneous/trm-extended-results.json) | 176-task heterogeneous suite: `houdini_cardinality` best exact (`2.999 ms` dev, 100% valid, 100% $\le 50$ ms); TRM failed `>=20%` dev speedup gate on both 176-task and 816-task sets (`time_gate: false`). |
| **VEIL-TRACE-07 (Formal Lean 4.35.0)** | [`research/veil_trace_07/formal/README.md`](../research/veil_trace_07/formal/README.md), [`qualification.json`](../research/veil_trace_07/formal/qualification.json) | 68 theorems audited (`propext`, `Classical.choice`, `Quot.sound` only); `LowerBounds.lean` excluded as unverified draft; no machine-checked JS-to-Lean correspondence. |
| **TF-MATH-01** | [`research/tf-math-01/README.md`](../research/tf-math-01/README.md) | Host-vs-note channel separation on 5,616 synthetic proof-audit rows. |
| **TRACE-FSC-01** | [`research/trace_fsc_01/README.md`](../research/trace_fsc_01/README.md) | Bounded finite specification coverage pilot separating trace validity from spec completeness and utility. |
| **PLASTIC-01** | [`research/plastic-01/README.md`](../research/plastic-01/README.md) | Exploratory synthetic bounded linear memory / quarantine pilot (separate from v0.1 CLI). |

## 4. Reproduce Everything

```bash
node scripts/run_repro.js
```
