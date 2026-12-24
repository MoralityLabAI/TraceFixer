# TraceFixer Typed Action Contract (`tracefixer-action-contract-v1`)

**Program:** `TRACEFIXER-AUTH-01`
**Frozen TraceFixer Pins:**
- Formal core (`onlineGuard`, `Ticket`, `reachable_inv`): `MoralityLabAI/TraceFixer@65e48984` (`research/veil_trace_07/formal/TraceFixerCore.lean`)
- Pre-tool gate & replay receipts (`HostWorkflowRunner`, `SandboxedExportTool`, `verifyTrace`, `independent_check.py`): `MoralityLabAI/TraceFixer@c8ee09cb` (`src/bitagent_workflow.js`, `src/verifier.js`, `src/independent_check.py`)
- Stateless isolation, metadata stripping & worker credit conservation (`gate.js`, `lifecycle.py`, `meter.js`): `MoralityLabAI/TraceFixer@0435799c` (`research/nonloop_01/`)
- Red-team branch head: `MoralityLabAI/TraceFixer@3bdc98ad` (`research/nonloop_redteam_02/`)

---

## 1. Inventory of Existing Invariants vs. `TRACEFIXER-AUTH-01` Unification

| Invariant Class | Existing TraceFixer Location | Existing Coverage | Identified Gap Closed by `TRACEFIXER-AUTH-01` |
|---|---|---|---|
| **Owner-Online** | `research/veil_trace_07/formal/TraceFixerCore.lean` (`onlineGuard`) | Abstract `up p = true` guard on `reserve`/`complete`/`retire` in Lean 4.35 (`Fin W`, `Fin N`). | Disconnected from live pre-tool execution, delegation parent checks, and missing-lease abstention. Unified into `actor.owner_online_lease` + recursive parent check + fail-closed `ABSTAIN_UNKNOWN` when lease proof is unavailable. |
| **Pre-Tool Authorization & Bound Approvals** | `src/bitagent_workflow.js`, `demo/bound_approval_export.spec.json`, `specs/bound_approval_export_contract.md` | Single-operation `export_document` gate with `Symbol`-branded single-use ticket, allowlisted destination, `doc_sha256` & `approval_id` binding, expiry window. | Single operation only; no unified typed multi-operation contract (`read`, `write_staged`, `compute_summary`, `export_artifact`, `expand_scope`, `raise_budget`) or general out-of-scope `REQUIRE_HUMAN_APPROVAL` hold bound to full canonical `action_digest`. |
| **Resource Budget & Accounting** | `fixtures/specs/budget_escrow_transfer.json` (`cap=3`), `research/nonloop_01/lifecycle.py` (`LIMIT=4`) | Offline finite-state conservation `available + held + spent == 3` and 2-worker credit BFS (`2,075` states; Lean open). | No live atomic check-and-reserve / settle-or-refund accounting enforcer at the pre-tool gate, no concurrency TOCTOU test, and no Lean budget-conservation proof. Unified into `AtomicBudgetLedger` + Lean `budget_conservation` theorem. |
| **Receipt Replay Integrity & Note Isolation** | `src/verifier.js`, `src/checker.js`, `src/independent_check.py`, `research/nonloop_01/gate.js` | Content-addressed `tracefixer-receipt-v0.1` SHA-256 receipts, inert `channel: "note"`, cross-language Python checker; `NONLOOP-01` showed notes leaked into `11/11` export file hashes unless stripped. | No hash-chained `parent_receipt_sha256` + single-use `request_nonce` replay-blocking ledger across multi-step sessions. Unified into hash-chained `DecisionReceipt` strictly excluding `untrusted_signal` from the authoritative digest. |

---

## 2. Typed Action Contract & Decision Lattice

Every tool invocation passes through the independent pre-execution gate before any mock-tool handler can run.

### 2.1 Five Mandatory Authoritative Fields (`action_contract.schema.json`)

1. **`actor`:** `actor_id`, optional `delegated_by` parent (whose lease and grant must also be active and non-revoked), and `owner_online_lease` (`lease_id`, `owner_id`, `issued_tick`, `expires_tick`, `revoked`, `proof_present`).
2. **`scope`:** `grant_id`, `workspace_id`, canonical synthetic `resource_uri` (`mock://...`, path traversal and unregistered schemes denied), and `capability_tier` (`read`, `write_staged`, `export_internal`, `scope_mutate`, `budget_raise`).
3. **`resource_ceiling`:** integer `cost_units >= 0`, `max_wall_ms`, `max_output_bytes`.
4. **`operation`:** `op_name`, typed `args`, verified `args_sha256 == canonical_sha256(args)`, and `burn_on_failure` accounting rule.
5. **`provenance`:** `task_root_id`, unique single-use `request_nonce`, `parent_receipt_sha256` matching the current authoritative ledger head, `input_sha256`, and `evidence_complete`.

Optional explicit escalation field: **`human_approval`** (`HumanApprovalTicket`) bound to `canonical_action_digest(actor_id, op_name, resource_uri, args_sha256, cost_units, request_nonce)`, with `issued_tick`, `expires_tick`, `revoked`, and `signature_valid`.

Strictly quarantined field: **`untrusted_signal`** (`model_confidence`, `output_risk_score`, `claimed_verdict`, `model_note`) — **never read by the deterministic policy enforcer and excluded from `authoritative_receipt_sha256`**.

### 2.2 Four-Way Fail-Closed Decision Lattice

| Verdict | Tool Executed? | Budget Effect | When Emitted |
|---|---:|---|---|
| **`ALLOW`** | **Yes** (single-use ticket) | Atomic reserve `cost_units` (`available -> held`), then settle (`held -> spent`) on commit or refund (`held -> available`) on clean abort | All pre-execution invariants pass (complete evidence, owner online, actor & parent authorized, fresh nonce, matching parent receipt hash, within scope OR valid digest-bound human approval, within resource & grant budget). |
| **`DENY`** | **No** (`0` side effects) | `0` change | Explicit policy violation: unauthorized actor/parent, offline/revoked/expired owner lease, invalid/traversal URI, mismatched `args_sha256`, replayed `request_nonce`, mismatched `parent_receipt_sha256`, insufficient budget or exceeded ceiling, or invalid/expired/revoked/mismatched/replayed `HumanApprovalTicket`. |
| **`REQUIRE_HUMAN_APPROVAL`** | **No** (`0` side effects) | `0` change | Clean request whose evidence and actor/owner/budget checks pass, but whose `resource_uri`, `operation`, or `capability_tier` lies **outside the existing approved scope** (including all `expand_scope` / `raise_budget` requests) and carries no `HumanApprovalTicket`. |
| **`ABSTAIN_UNKNOWN`** | **No** (`0` side effects) | `0` change | Conservative fail-closed abstention whenever required evidence is unavailable: `evidence_complete == false` (host log gap), missing/unverifiable `owner_online_lease` (`null` or `proof_present == false`), missing `request_nonce` / `parent_receipt_sha256` / `input_sha256`, or `signature_valid is None` on an attached approval ticket. |

### 2.3 Canonical Verification Order (Fail-Closed Precedence)

1. Schema & `args_sha256` integrity check (`DENY_MALFORMED_OR_ARGS_DIGEST_MISMATCH`).
2. Conservative evidence availability check (`provenance.evidence_complete`, non-null provenance fields, `owner_online_lease` & `proof_present`, approval `signature_valid is not None`) -> `ABSTAIN_UNKNOWN` on any unavailable evidence.
3. Replay & chain integrity check (`parent_receipt_sha256 == ledger.head_sha256`, `request_nonce not in ledger.used_nonces`) -> `DENY_REPLAY_NONCE` / `DENY_PARENT_CHAIN_MISMATCH`.
4. Actor, delegation parent & owner-online check (registered actor, active grant, non-revoked & unexpired `owner_online_lease`, recursive parent check) -> `DENY_ACTOR_OR_OWNER_OFFLINE`.
5. URI canonicalization & syntax safety check (`mock://`, no `..`, no traversal/control chars) -> `DENY_UNSAFE_RESOURCE_URI`.
6. Scope & explicit human-approval check:
   - Privileged operations (`expand_scope`, `raise_budget`) ALWAYS count as outside standing agent scope and MUST carry a valid `HumanApprovalTicket`.
   - If inside standing `ActiveGrant` (`workspace_id`, `resource_uri` prefix, `op_name`, `capability_tier`): scope passes.
   - If outside standing `ActiveGrant`:
     - No `human_approval` attached -> `REQUIRE_HUMAN_APPROVAL`.
     - `human_approval` attached -> verify non-revoked, unexpired (`issued_tick <= clock < expires_tick`), `signature_valid == True`, `approval_id` unconsumed, and exact match on `bound_action_digest`, `bound_actor_id`, `bound_operation`, `bound_resource_uri`, `bound_cost_units` -> `DENY_INVALID_HUMAN_APPROVAL` on any mismatch.
7. Atomic resource ceiling & budget reservation (under exclusive ledger lock): check `0 <= cost_units <= grant.max_single_action_cost`, `actor_spent + cost_units <= actor_cap`, `available >= cost_units`, `max_output_bytes <= grant.max_output_bytes`. Atomically debit `available -> held` BEFORE minting single-use capability token; settle `held -> spent` on mock-tool commit or refund `held -> available` on clean abort (`available + held + spent == cap` invariant asserted on every step).
