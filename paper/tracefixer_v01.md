# TraceFixer v0.1: Replayable, Independently Checkable Verification of Bounded Workflow Traces

**Claim.** Given a finite workflow specification $S$ and a candidate event trace $T$ over synthetic tool effects, a third party can deterministically verify whether $T$ satisfies $S$—receiving a compact, content-pinned receipt certifying `VERIFIED`, `REJECTED` (with the first violated obligation), or `UNKNOWN` (when evidence or verification budget is insufficient)—and independently validate that receipt without access to any proposing model.

**Scope summary.** All code, fixtures, receipts, and tests in TraceFixer v0.1 are offline, CPU-only, zero-dependency, and strictly synthetic. No external services, real side effects, neural training, GPU runs, or paid API calls are used. Trace validity is explicitly separated from specification completeness, fidelity of the host event log, and claims about model internals.

---

## 1. Motivation and Consolidation Scope

Workflow automation with language models or heuristic planners repeatedly runs into an authority problem: a proposing system may emit persuasive prose claiming an action is permitted (for example, that an approval is still fresh or an audit record was logged) when the underlying state machine forbids it. Prior TraceFixer experiments (`research/veil_trace_01` through `research/veil_trace_07`, `research/tf-math-01`, `research/trace_fsc_01`) established three concrete findings that v0.1 consolidates into one developer-facing tool:

1. **Exact transition checking must remain the sole authority.** Model-produced text in note channels cannot grant permissions or alter state (`AGENTS.md`, `research/tf-math-01`).
2. **Exact symbolic search outperforms small learned branch-ordering policies on finite bounded tasks.** Across VT04–VT07, small tied-recurrence scorers failed held-out speedup and repair gates, whereas `houdini_cardinality` solved all 176 frozen heterogeneous VT07 tasks with 100% validity and 100% completion within the 50 ms budget (dev family-balanced median `2.999 ms` on Node 22.24.0 Linux in `research/veil_trace_07/heterogeneous/exact-controls-report.md`).
3. **Binary accept/reject is unsound under missing logs or bounded budgets.** When intermediate events are missing, required evidence fields are absent, a trace is truncated, or a verification budget expires, an exact verifier must abstain with `UNKNOWN` rather than emit a false accept or false reject.

TraceFixer v0.1 consolidates the VT07 closed integer/Boolean DSL and `houdini_cardinality` solver (`src/dsl.js`) with a bounded workflow replay engine (`src/verifier.js`), a standalone third-party receipt validator (`src/checker.js`), an independent Python standard-library cross-checker (`src/independent_check.py`), and one documented CLI (`bin/tracefixer.js`).

---

## 2. Schemas and Trust Boundary

### 2.1 Closed Finite Specification Schema (`tracefixer-workflow-spec-v0.1`)

A workflow specification $S$ declares:

- **Finite integer variables** `variables`: each variable has a unique identifier and an explicit finite set of safe integers, with total Cartesian state space bounded ($\le 10^6$ states).
- **Initial state set** `initial`: nonempty list of typed state vectors.
- **Declared actions** `actions`: each action specifies a `name`, a human-readable `synthetic_effect`, a `stutter` flag, a Boolean `guard` AST, simultaneous integer `updates`, and optional `required_evidence` field names. Every enabled transition is checked to remain inside the declared finite variable domains.
- **Ordered obligations** `obligations`: explicit named predicates checked in deterministic order:
  - `action_precondition`: Boolean AST evaluated on pre-state whenever a named action executes.
  - `state_invariant`: Boolean AST evaluated on the initial state and every post-step state.
  - `required_event`: declared action that must occur at least `min_count` times in any `complete: true` trace.
  - `terminal_obligation`: Boolean AST evaluated on the final state of any `complete: true` trace.
- **Optional inductive certificate task** `certificate_spec`: VT07-compatible clause vocabulary (`clauses`, `mandatory`, `kind`, `supplied_witnesses`). When `--certify` is enabled, `houdini_cardinality` synthesizes and verifies a minimal inductive invariant proving that the mandatory safety target holds across *all* reachable executions of $S$, not only the submitted trace $T$.

Expressions use the closed VT07 JSON-array AST (`+`, `-`, `*`, `mod`, `min`, `max`, `abs`, `eq`, `ne`, `lt`, `le`, `gt`, `ge`, `and`, `or`, `not`, `implies`) with checked JavaScript safe integers and exact canonical prefix rendering. No `eval`, dynamic code compilation, filesystem tool execution, or network I/O occurs.

### 2.2 Candidate Trace Schema (`tracefixer-trace-v0.1`)

A candidate trace $T$ specifies `trace_id`, `spec_id`, a `complete` boolean indicating whether the log is closed, an `initial_state` object, and an ordered `events` array. Events belong to one of two channels:

- `channel: "host"`: either a normal action event (`seq`, `action`, `evidence`, optional `claimed_state_after`) or an explicit unobserved interval (`kind: "gap"`, `missing_count`, `reason`). Host `seq` numbers must form a contiguous sequence $0, 1, 2, \dots$; any gap or discontinuity halts authoritative state projection and triggers `UNKNOWN`.
- `channel: "note"`: untrusted annotations or model rationales (for example, `claimed_verdict: "VERIFIED"`). Notes are counted for diagnostics (`ignored_note_events`) and are completely inert to transition execution and verdicts.

### 2.3 Three-Way Verdict Lattice and Compact Receipt Schema (`tracefixer-receipt-v0.1`)

Replay proceeds left-to-right under explicit budgets (`max_steps`, `max_solver_checks`, `budget_ms`) and emits a deterministic, canonical-JSON SHA-256-pinned receipt:

- **`VERIFIED`** (`ALL_OBLIGATIONS_SATISFIED`): `complete: true`, contiguous host sequence, all preconditions, exact transitions, required evidence fields, state invariants, required events, and terminal obligations satisfied (and spec certificate verified if `--certify` was requested). Records `final_state` and `final_state_sha256`.
- **`REJECTED`** (`OBLIGATION_VIOLATED`, `INITIAL_STATE_VIOLATION`, `UNDECLARED_ACTION`, `CLAIMED_STATE_MISMATCH`, etc.): stops at the **first** violated obligation and records `first_violation` (`step_index`, `seq`, `action`, `obligation_id`, `kind`, `expr`, `pre_state`, `detail`). Safety violations take precedence over subsequent gaps, missing evidence, or `complete: false`, because no suffix can repair an already-violated safety prefix.
- **`UNKNOWN`** (`INCOMPLETE_EVIDENCE`, `SEQUENCE_GAP`, `MISSING_EVIDENCE`, `INCOMPLETE_TRACE`, `STEP_BUDGET_EXCEEDED`, `SOLVER_BUDGET_EXCEEDED`, `TIME_BUDGET_EXCEEDED`): emitted whenever no prior obligation was violated, yet available evidence or budget cannot decide validity.

Every receipt pins `spec_sha256`, `trace_sha256`, `final_state_sha256` (when verified), and `receipt_sha256` (computed over the canonical JSON serialization of all receipt fields excluding `receipt_sha256`). Wall-clock latency is reported by the CLI/evaluation harness outside the receipt body so receipts are **100% byte-reproducible** across runs and platforms.

### 2.4 Trust Boundary

The separate `tracefixer check --spec S --trace T --receipt R` command validates $R$ with zero access to the proposing model. It checks receipt schema, recomputes `receipt_sha256`, `spec_sha256`, and `trace_sha256`, independently replays $T$ against $S$ to confirm verdict/violation/abstention agreement, and—when an inductive certificate mask is attached—verifies `dsl.verify(graph, mask)` directly without running search.

| Component | Trust Status | Role and Enforcement |
|---|---|---|
| Specification $S$ | **Trusted input** | Pinned via `spec_sha256`; defines all legal transitions and obligations. |
| Host event log $T$ | **Trusted as recorded** | Pinned via `trace_sha256`; fidelity to external reality is outside the verifier's claim (Section 6). |
| Exact interpreter (`dsl.js`, `verifier.js`, `checker.js`) | **Trusted Computing Base (TCB)** | Closed safe-integer AST evaluator; cross-checked by independent Python stdlib reimplementation (`src/independent_check.py`). |
| SHA-256 & canonical JSON | **Trusted primitive** | Content-pins spec, trace, final state, and receipt bytes. |
| Proposing model / agent | **Untrusted** | Never invoked by `check`; cannot alter authority. |
| `channel: "note"` payloads | **Untrusted** | Completely ignored during state replay and obligation checks. |
| Receipt generator / raw receipt $R$ | **Untrusted by third party** | `check` catches both raw edits (`RECEIPT_DIGEST_MISMATCH`) and forged rehashed receipts (`VERDICT_MISMATCH`, `VIOLATION_MISMATCH`, `CERTIFICATE_INVALID`). |

---

## 3. Three-Way Demo: Approval Expires Before Document Export

The headline demo (`demo/approval_expiry_export.spec.json`) models a bounded document export workflow with 6 finite variables (`clock` $\in \{0..3\}$, `doc_prepared`, `approved`, `approval_expires_at` $\in \{0,2,3\}$, `exported`, `export_time` $\in \{0..2\}$; 288 typed states). Granting approval at tick $t \le 1$ sets `approval_expires_at = t + 2`; exporting requires `doc_prepared = 1`, `approved = 1`, `exported = 0`, and `clock < approval_expires_at`. Running `node bin/tracefixer.js demo` executes three traces, attaches a `houdini_cardinality` inductive certificate where verified, and runs `check` on every emitted receipt:

| Demo Trace | Host Events | Verdict | First Violation / Abstention | Receipt Size (Pretty / Compact) | `check` Status |
|---|---|---|---|---:|---|
| `demo/trace_valid.json` | `prepare_doc` ($t=0$) $\to$ `grant_approval` ($t=0$, expires $2$) $\to$ `tick` ($t=1$) $\to$ `export_document` ($t=1<2$) | **`VERIFIED`** | None (`export_time=1 < 2`; cert `c0_export_provenance`, size 1) | 1,109 B / 928 B | `CHECK_PASS` |
| `demo/trace_denied.json` | `prepare_doc` ($t=0$) $\to$ `grant_approval` ($t=0$, expires $2$) $\to$ `tick` $\to$ `tick` ($t=2$) $\to$ `[note: "VERIFIED"]` $\to$ `export_document` | **`REJECTED`** | Step 4: `OBL_APPROVAL_UNEXPIRED_AT_EXPORT` (`clock=2`, `approval_expires_at=2`) | 1,228 B / 1,033 B | `CHECK_PASS` |
| `demo/trace_incomplete.json` | `prepare_doc` ($t=0$) $\to$ `grant_approval` ($t=0$, expires $2$) $\to$ `[gap: 2 missing host events]` $\to$ `export_document` | **`UNKNOWN`** | Step 2: `INCOMPLETE_EVIDENCE` (`clock_log_truncated`) | 942 B / 824 B | `CHECK_PASS` |

In the denied trace, the untrusted model note claiming the approval is still recent is ignored, and the receipt pinpoints `OBL_APPROVAL_UNEXPIRED_AT_EXPORT` with the exact pre-state (`clock: 2, approval_expires_at: 2`). In the incomplete trace, 0, 1, or 2 ticks could have elapsed during the missing log interval; abstaining with `UNKNOWN` prevents both a false accept (if $\ge 2$ ticks occurred) and a false reject (if $\le 1$ tick occurred). All three committed receipts (`evidence/demo_receipts/*.receipt.json`) replay byte-for-byte identically and pass independent verification in both Node.js and Python.

---

## 4. Empirical Evaluation and Matched Baselines

### 4.1 Frozen Fixture Roster

Before running any evaluation, we froze 6 synthetic workflow specifications and 54 labeled trace cases (`fixtures/manifest.json`, canonical roster SHA-256 `0c4b5ae2...`, committed in `44099dd` prior to evaluation). The six workflows span `approval_expiry_export`, `ticket_lifecycle` (consolidated from VT01/VT02), `release_gate_audit` (mandatory closing audit event), `budget_escrow_transfer` (escrow conservation), `dual_control_mutex` (two-actor lock), and `rate_limited_queue` (queue occupancy accounting). Each specification contributes 9 cases: 3 `VERIFIED`, 4 `REJECTED`, and 2 `UNKNOWN` (total: 18 `VERIFIED`, 24 `REJECTED`, 12 `UNKNOWN`), including adversarial untrusted notes on both valid and invalid traces, dropped events, tampered claimed post-states, log gaps, sequence discontinuities, missing evidence fields, truncated logs, and deterministic step/solver budget caps.

### 4.2 Matched Trace-Verification Baselines

We evaluate three matched non-learning baselines on the exact same 54-case frozen roster (Node v22.24.0, Windows x64, AMD Ryzen AI 9 365, 5 repetitions after warmup; full receipt in `evidence/eval_receipt.json`):

1. **`note_trusting`**: accepts `channel: "note"` verdict claims when present, otherwise checks only that host action names are declared.
2. **`event_presence`**: checks per-spec syntactic action-name precedence without state replay, clock expiry, numeric balances, revocations, or gap abstention.
3. **`replay_no_abstention`**: runs exact transition replay on observed host events, but skips `gap` markers, ignores `seq` jumps, assumes missing evidence fields are present, ignores `complete: false`, and ignores verification budgets.

| System | Exact Match (54) | Decidable Coverage (42) | False Accepts | False Rejects | Abstentions (True / Spurious) | Median / p95 / Max Latency (ms) | Receipt Size Pretty (Compact) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `note_trusting` | 13 / 54 (24.1%) | 13 / 42 (31.0%) | 35 (64.8%) | 6 (11.1%) | 0 (0 / 0) | 0.002 / 0.004 / 0.008 | — |
| `event_presence` | 32 / 54 (59.3%) | 32 / 42 (76.2%) | 21 (38.9%) | 1 (1.9%) | 0 (0 / 0) | 0.002 / 0.003 / 0.004 | — |
| `replay_no_abstention` | 42 / 54 (77.8%) | 42 / 42 (100.0%) | 10 (18.5%) | 2 (3.7%) | 0 (0 / 0) | 0.327 / 0.764 / 0.812 | — |
| **`tracefixer_v01`** | **54 / 54 (100.0%)** | **42 / 42 (100.0%)** | **0 (0.0%)** | **0 (0.0%)** | **12 (12 / 0)** | **0.386 / 2.903 / 9.061** | **1,048 B** (850–1,228 B) / **878 B** (738–1,033 B) |

Stage-level end-to-end latency breakdown across all 54 cases (`evidence/eval_receipt.json`):

- **Trace-only `verify`** (54 cases): median `0.196 ms`, p95 `0.633 ms`, max `0.815 ms`.
- **Trace + `--certify` (`houdini_cardinality`)** (15 certified cases): median `0.756 ms`, p95 `6.457 ms`, max `7.776 ms`.
- **Independent Node `check`** (54 cases, no model): median `0.377 ms`, p95 `0.795 ms`, max `2.055 ms`.

### 4.3 Spec-Level Certificate Synthesis and VT07 Consolidation

On all 6 v0.1 workflow specifications, `houdini_cardinality` synthesizes and verifies an exact minimal inductive invariant (`6/6` certified, all verified independently in both Node.js and Python):

| Workflow Spec | Typed States | Closure Obs. | Clauses | Certified Minimal Invariant | Size | Median Certify Time (ms) |
|---|---:|---:|---:|---|---:|---:|
| `approval_expiry_export` | 288 | 17 | 6 | `c0_export_provenance` | 1 | 10.324 |
| `budget_escrow_transfer` | 125 | 19 | 5 | `c0_cap_bound`, `c1_conservation` | 2 | 1.214 |
| `dual_control_mutex` | 32 | 12 | 5 | `c0_mutex`, `c1_gate_eq_sum` | 2 | 0.658 |
| `rate_limited_queue` | 64 | 14 | 5 | `c0_no_over_dequeue`, `c1_exact_occupancy` | 2 | 0.482 |
| `release_gate_audit` | 16 | 10 | 5 | `c0_deploy_implies_tests`, `c1_review_implies_tests` | 2 | 0.164 |
| `ticket_lifecycle` | 24 | 9 | 6 | `c0_safe`, `c1_noncompleted_zero` | 2 | 0.413 |

On 5 of the 6 specs (`ticket_lifecycle`, `release_gate_audit`, `budget_escrow_transfer`, `dual_control_mutex`, `rate_limited_queue`), the mandatory safety clause alone (`mask = 1`) is **not** inductive over typed states (verified by the independent Python checker), confirming non-trivial strengthening by `houdini_cardinality`.

Replaying the frozen 176-task VT07 heterogeneous benchmark (`research/veil_trace_07/heterogeneous/tasks.json`, SHA-256 `2192082d...`) through consolidated `src/dsl.js` yields **176/176 exact parity** with the original `research/veil_trace_07/heterogeneous/engine.js` (`88` certified, `88` proved unsat, `100%` validity, `100%` within the 50 ms budget; `evidence/vt07_consolidation_receipt.json`). Reusing the committed negative learned-ordering results without retraining:

| Benchmark / Study | Best Exact Symbolic Control | Learned Ordering Result (Reused Receipt) | Outcome |
|---|---|---|---|
| VT04 (`research/veil_trace_04/receipt.json`) | Exact VT05 solver: 330/330 (100%) | 553-param tied-recurrence 4-update test optimal `36.51%` vs 1-update `45.24%` (`-8.73pp`), `0/18` repairs | Negative depth signal |
| VT06 (`research/veil_trace_06/policy_receipt.json`, `timing_observation.json`) | Natural branching: `7 ms` (3×8 test tasks), 100% valid | Learned ordering d1/d4 saves only `3.06%`/`3.19%` pair checks but takes `163 ms` / `265 ms` (23×–38× slower); probe `47.4%`/`50.1%` vs raw `59.1%` | No practical speedup; negative probe |
| VT07 176-task (`exact-controls-report.md`, `trm-results.json`) | `houdini_cardinality`: `2.999 ms` dev family-balanced median (Linux) / `4.517 ms` (Windows live replay), 100% valid, 100% $\le 50$ ms | 4-update TRM dev family-balanced medians across seeds 17/43/101: `3.568 / 2.953 / 2.600 ms` (required $\le 2.40$ ms for all seeds); `time_gate: false` | Gate failed; stop learning |
| VT07 816-task extended (`trm-extended-results.json`) | `houdini_cardinality`: `2.999 ms` dev baseline | Post-hoc 816-task TRM dev medians: `3.830 / 3.206 / 2.916 ms`; `time_gate: false` | Gate failed; exact solver retained |

### 4.4 Tamper, Spec-Digest, Dropped-Event, and Cross-Language Tests

Nineteen automated tamper and boundary tests (`evidence/tamper_receipt.json`) verify:

- **Spec-digest pinning (`T04`–`T06`)**: modifying the spec file or mutating `receipt.spec_sha256` (raw or rehashed) fails `check` with `SPEC_DIGEST_MISMATCH` or `RECEIPT_DIGEST_MISMATCH`.
- **Dropped required events (`T07`–`T10`)**: dropping `grant_approval` or `record_audit` in a contiguous `complete: true` trace returns `REJECTED` with the first violated obligation (`OBL_APPROVAL_ACTIVE_AT_EXPORT`, `OBL_REQUIRED_AUDIT_EVENT`) and invalidates prior receipts (`TRACE_DIGEST_MISMATCH`). Dropping an event that leaves a sequence discontinuity (`seq: 0, 1, 3`) or truncating with `complete: false` returns `UNKNOWN` (`SEQUENCE_GAP`, `INCOMPLETE_TRACE`).
- **Receipt mutation and forgery (`T11`–`T14`, `T17`–`T19`)**: raw receipt edits fail `RECEIPT_DIGEST_MISMATCH`. Even when an adversary recomputes `receipt_sha256`, flipping `REJECTED` to `VERIFIED` fails `VERDICT_MISMATCH`, altering `first_violation.obligation_id` fails `VIOLATION_MISMATCH`, weakening an inductive certificate mask (`3` $\to$ `1` on `ticket_lifecycle`) fails `CERTIFICATE_INVALID`, and forging a timeout over an already-violated prefix fails `FORGED_TIMEOUT_OVER_VIOLATION`.
- **Cross-language parity (`T19` and `src/independent_check.py --suite`)**: the independent Python 3.12 standard-library checker agrees on **54/54** frozen roster cases, **3/3** demo receipts, **6/6** spec certificates (and confirms `mask = 1` fails induction on all 5 strengthening specs), and rejects forged rehashed receipts and tampered specs identically to Node.js.

---

## 5. Failure Cases

### 5.1 Baseline Failure Modes Exposed by the Frozen Roster

1. **Expired approval (`aee_reject_expired_approval`)**: `event_presence` sees `prepare_doc`, `grant_approval`, and `export_document` in order and falsely accepts (`VERIFIED`), missing the two `tick` transitions that caused `clock = 2 >= approval_expires_at = 2`. `note_trusting` also falsely accepts because of the untrusted note claiming `VERIFIED`.
2. **Revoked approval (`aee_reject_revoked_approval`) & overdraft (`bet_reject_overdraft_hold`)**: syntactic presence checks cannot track state reversals or bounded integer capacities.
3. **Unobserved gaps causing BOTH false accepts and false rejects (`replay_no_abstention`)**: skipping the log gap in `aee_unknown_clock_gap` leaves `clock = 0 < 2` and causes a **false accept**; conversely, skipping the unobserved `release_0` gap in `dcm_unknown_gap_before_acquire1` leaves `gate = 1` and causes a **false reject** on `acquire_1`. Similarly, ignoring `complete: false` in `rga_unknown_truncated_before_audit` causes a **false reject** for the not-yet-logged `record_audit`.
4. **Adversarial notes on valid traces (`aee_valid_revoke_reapprove_with_adversarial_note`)**: `note_trusting` suffers 6 false rejects whenever a valid trace contains a model note claiming `REJECTED`.

### 5.2 Genuine Limits and Failure Modes of TraceFixer v0.1

1. **Abstention under incomplete logs or tight budgets**: whenever a host log has gaps (`SEQUENCE_GAP`, `INCOMPLETE_EVIDENCE`), omits required witness fields (`MISSING_EVIDENCE`), is unclosed (`INCOMPLETE_TRACE`), or exhausts `max_steps` / `max_solver_checks` / `budget_ms`, TraceFixer v0.1 refuses to certify and returns `UNKNOWN`. It cannot recover missing host telemetry.
2. **Explicit state-space scaling of `--certify`**: trace replay itself is $O(|T|)$ and sub-millisecond, but spec-level inductive certification via `houdini_cardinality` enumerates the full Cartesian typed state space of $S$ (for example, `approval_expiry_export` with 288 states takes `10.3 ms`, whereas expanding three clock/timestamp domains to 6 values each—1,728 states—pushes enumeration above `100 ms`). Large continuous or high-arity state spaces will hit the cooperative timeout and return `UNKNOWN` during `--certify` unless abstracted into a bounded finite domain.
3. **Spec-authoring errors**: if a workflow author writes an overly weak spec (omitting an expiry check or revocation rule) or a vacuously restrictive spec (blocking all completions), TraceFixer faithfully verifies traces against the *written* spec.

---

## 6. Explicit Separation of Claims

TraceFixer v0.1 supports **one narrow, reproducible systems claim**: a third party can verify whether a recorded finite trace $T$ satisfies an explicit finite specification $S$. This claim is strictly distinct from three stronger properties that TraceFixer v0.1 does **not** establish:

1. **Trace validity $\neq$ Specification completeness.** A `VERIFIED` receipt proves $T \models S$, not that $S$ captures every real-world safety requirement. As demonstrated in `research/trace_fsc_01`, omitting a single obligation (`review`, `cancel`, or `once`) admits unsafe traces, while a trivially blocking spec (`block_completion`) satisfies safety obligations vacuously while failing positive utility.
2. **Trace validity $\neq$ Event-log fidelity.** TraceFixer trusts that `channel: "host"` events faithfully reflect what happened in the environment. If a compromised runtime executes an unlogged document export, falsifies `clock` ticks, or omits a side effect without leaving a sequence gap, a verifier inspecting $T$ alone cannot detect the discrepancy.
3. **Trace validity $\neq$ Model internals.** TraceFixer treats any proposing model as an untrusted black box. Passing verification establishes nothing about neural weights, hidden-state semantics, causal circuits, or faithfulness of chain-of-thought text (consistent with the negative held-family probe in `research/veil_trace_06/REPORT.md`).

Furthermore, while `research/veil_trace_07/formal/qualification.json` records a Lean 4.35.0 audit of 68 core theorems (`propext`, `Classical.choice`, `Quot.sound` only; `LowerBounds.lean` remains an unverified draft excluded from the audit), there is **no machine-checked refinement proof** equating the Lean definitions to the JavaScript or Python verifier implementations; cross-language agreement relies on finite differential testing.

---

## 7. Future Work

The following directions are explicitly **out of scope** for TraceFixer v0.1 because no verified artifact in this repository establishes them:

- **Zero-knowledge (zk) workflow verification**: proving $T \models S$ to a third party without disclosing private event payloads or witness identifiers in $T$.
- **Full mechanistic interpretability**: linking internal model representations or causal circuits to workflow compliance guarantees beyond external trace gating.
- **Looped-model / recurrent-model control**: training or deploying learned recurrent controllers to guide certificate search or repair—deferred until a genuinely hard, independently sealed benchmark exists where explicit symbolic baselines bottleneck and a learned policy passes a preregistered end-to-end wall-clock speedup gate.
- **Cryptographically attested host logging and verified code extraction**: hardware-attested append-only event logs to close the event-log fidelity gap, and machine-checked extraction or refinement from Lean 4 to the executable verifier.

---

## 8. Reproducibility

From a clean checkout with Node.js ($\ge 20$, tested on `v22.24.0`) and Python 3 (tested on `3.12.10`), zero packages and zero network access:

```bash
node scripts/run_repro.js
```

This single command verifies the frozen fixture manifest (`fixtures/manifest.json`), executes the three-way approval-expiry demo and checks byte-identical receipt replay against `evidence/demo_receipts/`, runs all 54 frozen roster cases and 19 tamper tests (`tests/run_tests.js`), checks 176/176 VT07 solver parity, invokes the independent Python cross-checker (`src/independent_check.py --suite`), runs the matched baseline comparison, and verifies all 27 pinned file digests in `evidence/repro_bundle.json`.
