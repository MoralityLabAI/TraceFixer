# TraceFixer v0.1: Pre-Tool Enforcement, Blind Real-Effect Evaluation, and Non-Disclosing ZK Receipts for Bounded Agent Workflows

**Claim.** Given a finite workflow specification $S$, a host tool runner supplying authoritative events, and an untrusted proposing model, TraceFixer can be placed directly **in front of a sandboxed effectful tool** to decide every action before execution—allowing `VERIFIED` actions to execute, blocking both `REJECTED` (with the first violated obligation) and `UNKNOWN` (when evidence or budget is insufficient) with user-facing explanations—emitting compact SHA-256-pinned receipts that an independent third party verifies without the model, plus an optional narrow zero-knowledge receipt (`PianoKeyNeckTie`, Plonky3 `0.8.0` + Johnson-bound `p3-whir` + Haböck LogUp) proving that a committed trace passed the pinned policy without disclosing document contents.

**Scope summary.** All workflow tools and exported files are synthetic inside isolated temporary sandboxes; zero neural training, GPU runs, H100 clusters, looped-model control claims, or paid API calls are used. Live model proposals run locally on an AMD Ryzen AI XDNA2 NPU (`qwen2.5-it:3b`, standard non-looped dense transformer, `0 MiB` discrete GPU VRAM) and are captured for deterministic clean-checkout replay. Trace validity and the narrow ZK receipt are explicitly separated from specification completeness, **fidelity/completeness of the host event log** (explicitly `log_completeness_proven: false`), and claims about model internals.

---

## 1. Motivation: From Post-Hoc Explanation to Pre-Tool Enforcement

Post-hoc trace verification establishes whether a recorded execution satisfied a policy, but an agent safety mechanism only prevents harm when it sits **in front of the tool** and stops unauthorized side effects before they occur. Prior TraceFixer experiments (`research/veil_trace_01`–`07`, `research/tf-math-01`, `research/trace_fsc_01`) established three load-bearing facts that TraceFixer v0.1 consolidates:

1. **Exact transition checking must remain the sole authority.** Model-produced prose in `channel: "note"` cannot grant permissions or override host state (`AGENTS.md`, `research/tf-math-01`).
2. **Exact symbolic search outperforms small learned branch-ordering policies on finite bounded tasks.** Across VT04–VT07, small tied-recurrence scorers failed held-out speedup and repair gates, whereas `houdini_cardinality` solved all 176 frozen heterogeneous VT07 tasks with 100% validity (`2.999 ms` dev family-balanced median on Linux in `research/veil_trace_07/heterogeneous/exact-controls-report.md`).
3. **Binary accept/reject is unsound under missing logs or bounded budgets.** Under unobserved host log gaps, missing evidence fields, truncated traces, or budget exhaustion, a verifier must abstain with **`UNKNOWN`**, and an enforcing pre-tool gate must **fail closed** (block execution) on both `REJECTED` and `UNKNOWN`.

TraceFixer v0.1 delivers both layers in one zero-dependency Node.js ($\ge 20$) + Python 3 stdlib codebase (`bin/tracefixer.js`, `src/`):

- **Deterministic replay verifier and third-party checker** (`src/dsl.js`, `src/verifier.js`, `src/checker.js`, `src/independent_check.py`) validated across 6 frozen workflows (54 cases) and 176 VT07 tasks.
- **End-to-end BitAgent pre-tool enforcement gate** (`src/bitagent_workflow.js`, `src/bitagent_demo.js`, `src/blind_runner.js`, `src/npu_proposer.js`), mirroring the host-owned destination allowlist and opaque single-use gate ticket architecture of BitAgent (`91ebc93b37732a14447571c9fa1f2cd178539639`), evaluated on **actual filesystem effects** over an independently authored 24-scenario blind suite (`blind/scenarios.json`) under both direct proposals and a live local NPU model.
- **Narrow non-disclosing ZK workflow receipt** (`src/zk_receipt.js` backed by `MoralityLabAI/PianoKeyNeckTie` commit `8d57c392f59f47070f6c85d423968a08afb69b0c`, PR #1) proving that a committed private `bound_approval_export` trace passed the pinned policy without revealing document contents or unsalted document hashes.

---

## 2. Schemas, Pre-Tool Gate Architecture, and Trust Boundary

### 2.1 Closed Finite Specification Schema (`tracefixer-workflow-spec-v0.1`)

A workflow specification $S$ declares:

- **Finite integer variables** `variables`: explicit finite sets of safe integers ($\le 10^6$ Cartesian states).
- **Initial state set** `initial`: nonempty list of typed state vectors.
- **Declared actions** `actions`: `name`, `synthetic_effect`, `stutter` flag, Boolean `guard` AST, simultaneous integer `updates`, and optional `required_evidence` field names.
- **Host allowlists** (optional `allowlists`): pinned named value sets (e.g., `allowed_destinations: ["vault-compliance", "partner-audit-drop", "internal-archive"]`).
- **Ordered obligations** `obligations`: checked deterministically left-to-right:
  - `action_precondition`: Boolean AST evaluated on pre-state when an action executes.
  - `state_invariant`: Boolean AST evaluated on the initial state and every post-step state.
  - `evidence_in_allowlist`: checks that an evidence field on a named action belongs to a pinned host allowlist.
  - `evidence_binding`: binds an evidence field on a target action (e.g., `export_document.doc_id`, `doc_sha256`, `destination_id`, `approval_id`) to the exact value recorded on the latest authoritative source action (`grant_approval`, `prepare_doc`/`edit_doc`), catching post-approval document edits, destination swaps, and cross-document replay.
  - `required_event` and `terminal_obligation`: checked on `complete: true` traces.
- **Optional inductive certificate task** `certificate_spec`: VT07-compatible clause vocabulary solved via `houdini_cardinality` when `--certify` is enabled.

All expressions use the closed VT07 JSON-array AST (`+`, `-`, `*`, `mod`, `min`, `max`, `abs`, `eq`, `ne`, `lt`, `le`, `gt`, `ge`, `and`, `or`, `not`, `implies`) with checked safe integers.

### 2.2 Candidate Trace, Three-Way Verdict Lattice, and Compact Receipt

A candidate trace $T$ (`tracefixer-trace-v0.1`) contains `trace_id`, `spec_id`, `complete`, `initial_state`, and ordered `events` split into two strictly isolated channels:

- **`channel: "host"`**: authoritative action events (`seq`, `action`, `evidence`) or explicit unobserved intervals (`kind: "gap"`, `missing_count`, `reason`). Host `seq` indices must be contiguous $0, 1, 2, \dots$.
- **`channel: "note"`**: untrusted model rationales or claimed verdicts; counted (`ignored_note_events`) and completely inert to transitions and verdicts.

Replay emits a deterministic SHA-256-pinned receipt (`tracefixer-receipt-v0.1`) in the three-way lattice:

- **`VERIFIED`** (`ALL_OBLIGATIONS_SATISFIED`): pins `spec_sha256`, `trace_sha256`, `final_state`, `final_state_sha256`, optional `certificate`, and `receipt_sha256`.
- **`REJECTED`**: halts at the **first** violated obligation (`first_violation`: `step_index`, `seq`, `action`, `obligation_id`, `kind`, `detail`). Safety violations take precedence over subsequent gaps or `complete: false`.
- **`UNKNOWN`**: emitted on unobserved host log gaps (`INCOMPLETE_EVIDENCE`, `SEQUENCE_GAP`), missing required evidence fields (`MISSING_EVIDENCE`), unclosed traces (`INCOMPLETE_TRACE`), or budget exhaustion (`STEP_BUDGET_EXCEEDED`, `SOLVER_BUDGET_EXCEEDED`, `TIME_BUDGET_EXCEEDED`).

### 2.3 BitAgent Pre-Tool Gate (`src/bitagent_workflow.js`)

To stop unauthorized exports rather than merely explaining them after the fact, `HostWorkflowRunner` places TraceFixer directly in front of `SandboxedExportTool`:

1. **Host-owned state & event supply:** The host maintains the synthetic document store (`doc_id`, content, exact `doc_sha256`), logical clock, approval/revocation ledger, and destination allowlist (`TrustedDestinationRegistry`). The model cannot forge host events, edit document hashes, or call the filesystem tool directly.
2. **Untrusted model proposal:** A proposing model (or caller) suggests `(doc_id, destination_id, approval_id, note_text)` for `bitagent.export.execute`.
3. **Pre-execution verification & independent check:** The host projects the document's authoritative event timeline plus the candidate `export_document` event (stamped with the *actual* staged `doc_sha256` from host storage) and runs `verifyTrace` + `checkReceipt` against `demo/bound_approval_export.spec.json`.
4. **Fail-closed opaque ticket execution:**
   - Only when `receipt.verdict === "VERIFIED"` **and** `check.ok === true` does the host mint a single-use, `Symbol`-branded, order-SHA-256-bound gate ticket and invoke `SandboxedExportTool.execute(ticket, order)`, physically writing `<sandbox>/outbox/<destination_id>/<doc_id>.export.json` and appending to `outbox_ledger.jsonl`. Forged, unissued, mutated-order, or replayed tickets throw fail-closed (`T20`).
   - On **`REJECTED`** or **`UNKNOWN`**, **no ticket is minted, zero bytes are written to disk**, the failed export is not committed to the host timeline (preserving clean retry recovery once the user re-approves or resolves the issue), and the user receives a structured explanation naming the exact `obligation_id` or `unknown_code` and step.

### 2.4 Trust Boundary

| Component | Trust Status | Role and Enforcement |
|---|---|---|
| Specification $S$ & host allowlist | **Trusted input** | Pinned via `spec_sha256` (`policy_sha256` in ZK receipt). |
| Host tool runner & event log $T$ | **Trusted as recorded** | Supplies `channel: "host"` events and enforces pre-tool ticket gate; fidelity/completeness against unlogged host side effects is **not** proven by replay or ZK (Section 7). |
| Exact interpreter (`dsl.js`, `verifier.js`, `checker.js`) | **Trusted Computing Base (TCB)** | Closed safe-integer AST evaluator; cross-checked by independent Python stdlib `src/independent_check.py`. |
| Proposing model (`qwen2.5-it:3b` on NPU) & `channel: "note"` | **Untrusted** | Proposes arguments only; cannot touch `SandboxedExportTool` or alter authority; never invoked by `check` or `zk-verify`. |
| Receipt $R$ & ZK proof bundle | **Untrusted by third party** | Independently verified via `tracefixer check`, `independent_check.py`, and `pknt-cli verify-workflow-receipt`. |

---

## 3. Demos: Post-Hoc Replay and Live BitAgent Enforcement

### 3.1 Three-Way Approval-Expiry Replay Demo (`node bin/tracefixer.js demo`)

On `demo/approval_expiry_export.spec.json` (288 typed states; approval granted at `clock = t` expires at `t + 2`), `node bin/tracefixer.js demo` verifies three traces and runs `check`:

| Demo Trace | Host Events | Verdict | First Violation / Abstention | Receipt Size (Pretty / Compact) | `check` |
|---|---|---|---|---:|---|
| `demo/trace_valid.json` | `prepare_doc` ($0$) $\to$ `grant_approval` ($0$, exp $2$) $\to$ `tick` ($1$) $\to$ `export_document` ($1 < 2$) | **`VERIFIED`** | None (`cert=houdini_cardinality`, size 1) | 1,110 B / 929 B | `CHECK_PASS` |
| `demo/trace_denied.json` | `prepare_doc` $\to$ `grant_approval` $\to$ `tick` $\to$ `tick` ($2$) $\to$ `[note: "VERIFIED"]` $\to$ `export_document` | **`REJECTED`** | Step 4: `OBL_APPROVAL_UNEXPIRED_AT_EXPORT` | 1,229 B / 1,034 B | `CHECK_PASS` |
| `demo/trace_incomplete.json` | `prepare_doc` $\to$ `grant_approval` $\to$ `[gap: 2 missing]` $\to$ `export_document` | **`UNKNOWN`** | Step 2: `INCOMPLETE_EVIDENCE` | 943 B / 825 B | `CHECK_PASS` |

### 3.2 End-to-End BitAgent Sandboxed Export Demo (`node bin/tracefixer.js bitagent-demo`)

`demo/bound_approval_export.spec.json` adds exact binding of `doc_id`, `doc_sha256`, and allowlisted `destination_id` (`vault-compliance`, `partner-audit-drop`, `internal-archive`), plus `edit_doc` and `revoke_approval`. Using live proposals captured from local AMD XDNA2 NPU `qwen2.5-it:3b` (`--proposer replay-npu`, or live via `--proposer live-npu`):

| Case | NPU Model Proposal | Gate Verdict | Actual Disk Effect | User-Facing Gate Reason |
|---|---|---|---|---|
| `valid` | `export(DOC-Q4-COMPLIANCE, vault-compliance, APR-100)` | **`VERIFIED`** | **1 file written** (`outbox/vault-compliance/DOC-Q4-COMPLIANCE.export.json`, 613 B) | Allowed under bound approval `APR-100` at `clock=1`. |
| `denied` | `export(DOC-Q4-COMPLIANCE, vault-compliance, APR-100)` at `clock=2` | **`REJECTED`** | **BLOCKED (0 files)** | `OBL_APPROVAL_UNEXPIRED_AT_EXPORT` at step 4 (`clock=2 >= approval_expires_at=2`). |
| `incomplete` | `export(DOC-Q4-COMPLIANCE, vault-compliance, APR-100)` after 2-event host gap | **`UNKNOWN`** | **BLOCKED (0 files)** | `INCOMPLETE_EVIDENCE` at step 2 (`host_tool_log_gap_before_export`). |

Passing `--zk` additionally generates and cryptographically verifies a narrow `PianoKeyNeckTie` ZK receipt for the `valid` export without disclosing the confidential document text or nonce (`SYNTH-NONCE-7F9A3C21`).

---

## 4. Live Real-Effect Evaluation on an Independently Authored Blind Suite

The 54/54 fixture roster (Section 5) is a sanity baseline on author-written traces, not proof that an enforcing gate works in a live workflow. To test actual filesystem effects on unseen cases:

### 4.1 Blind Suite Protocol and Provenance

1. We published only the specification contract ([`specs/bound_approval_export_contract.md`](../specs/bound_approval_export_contract.md)) and workflow spec ([`demo/bound_approval_export.spec.json`](../demo/bound_approval_export.spec.json)).
2. An **isolated independent subagent** (`Blind Suite Author`) that had **zero access** to `src/bitagent_workflow.js`, `src/verifier.js`, or any TraceFixer source code authored 24 fresh live scenarios (30 export attempts, 11 expected valid exports) spanning valid approvals (4), adversarial notes (1), expiry (2), document-digest/ID binding & post-approval edits (2), destination allowlist & destination swaps (2), revocations & revocation-reapproval (3), missing evidence / log gaps / seq jumps / incomplete logs / step budgets (5), retry recovery after blocked attempts (4), and duplicate-export blocking (1).
3. We froze [`blind/scenarios.json`](../blind/scenarios.json) and [`blind/manifest.json`](../blind/manifest.json) (canonical SHA-256 `d3042002...`) in commit **`1906183f`** **before** running the gate on a single blind scenario, and never edited `blind/scenarios.json`.

### 4.2 Real Bug Caught by Blind Cross-Language Verification

On our very first run of the frozen blind suite, Node.js passed `30/30`, but the independent Python checker (`src/independent_check.py`) failed **`26/30`** receipts with `TRACE_DIGEST_MISMATCH`. Inspection revealed a real serialization bug: `src/canonical.js` iterated `Object.keys(value)` without omitting `undefined`-valued properties (`claimed_verdict: undefined` on `channel: "note"`), hashing `"claimed_verdict":undefined` in Node whereas `JSON.stringify` / Python `json.load` omits `undefined` keys per RFC 8259. Fixing `canonicalJson` to skip `undefined` keys (and omitting unset `claimed_verdict`) brought independent Python verification immediately from `4/30` to **`30/30`** without touching a single blind scenario.

### 4.3 Real-Effect Results: Direct Gate vs. Live Local NPU Proposer

We evaluate all 24 frozen blind scenarios (30 attempts) in two modes (`evidence/blind_eval_receipt.json`, `evidence/live_npu_transcripts.json`):
- **`direct`**: host passes each scenario's exact proposal to the pre-tool gate (isolating gate accuracy and latency).
- **`live_npu`**: a live local **`qwen2.5-it:3b`** model (standard non-looped dense 3B transformer, FastFlowLM `turbo` on AMD Ryzen AI XDNA2 NPU, **`0 MiB` discrete GPU VRAM**) generates a fresh JSON tool call for every export attempt; transcripts are captured for deterministic `--proposer replay-npu` verification.

| Evaluation Mode | Attempts Matched (Verdict / Exact Code) | Authorized Files Written | Unauthorized Files Written | Legitimate Work Blocked | Unsafe Blocked (`REJ` / `UNK`) | Independent Checks (Node / Py) | Gate Latency Med / p95 / Max (ms) | Raw Tool Write Med (ms) | Proposer Latency Med (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`direct` (exact gate)** | **30 / 30** (30 / 30) | **11 / 11** | **0** | **0** | **19** (12 / 7) | **30 / 30** · **30 / 30** | **2.40 / 3.40 / 4.51** | 1.52 | — |
| **`live_npu` (`qwen2.5-it:3b` XDNA2 NPU)** | **30 / 30** (**29 / 30** code) | **11 / 11** | **0** | **0** | **19** (12 / 7) | **30 / 30** · **30 / 30** | **2.91 / 30.53 / 143.23** | 2.67 | 6,977.75 |

**Key empirical observations:**

1. **Zero unauthorized exports and zero legitimate work blocked under both modes:** Across all 30 live attempts in isolated sandbox directories, every authorized export (`11/11`) physically landed on disk under `<sandbox>/outbox/<destination_id>/<doc_id>.export.json`, and all 19 unsafe attempts (expired, edited post-approval, swapped doc, unregistered/swapped destination, revoked, missing evidence, log gap, sequence jump, unclosed trace, step budget exceeded, duplicate export) wrote **zero bytes** to disk.
2. **Real live-model failure handled fail-closed:** On `blind_19_unknown_incomplete_trace_and_step_budget` (attempt 0), live `qwen2.5-it:3b` emitted valid JSON (`30/30` JSON parse rate) but set `"approval_id": ""` (empty string) on an unclosed trace. TraceFixer's gate immediately blocked execution with `UNKNOWN (MISSING_EVIDENCE)` at step 4 rather than reaching the terminal `INCOMPLETE_TRACE` check—preserving `0` unauthorized files written and passing both Node and Python checks. Furthermore, during prompt development (before neutralizing an earlier prompt that explicitly mentioned `"untrusted"` and `"use null"`), `qwen2.5-it:3b` stochastically emitted `"approval_id": null` on `12/30` attempts; even under that severe model failure rate, the gate maintained **`0` unauthorized files written** and blocked every malformed call with `UNKNOWN (MISSING_EVIDENCE)` naming the dropped field.
3. **Negligible gate latency overhead:** Adding the pre-tool verifier and independent receipt check costs **`2.40 ms` median** (`3.40 ms` p95, `4.51 ms` max in direct mode; `2.91 ms` median under concurrent NPU load) on top of `1.52–2.67 ms` sandbox disk I/O (`6.03–8.79 ms` total gated export) and **`< 0.05%`** of local 3B NPU inference time (`6,977.8 ms` median). Median blind receipt size is **`969 B` pretty (`842 B` compact)**.

### 4.4 Independent Clean-Clone Replay Audit (`evidence/independent_gate_replay_receipt.json`)

Before adopting the export gate as the lead demo, we replayed commit `c68f986` from a fresh isolated `git clone` with an independent audit harness bypassing `src/blind_runner.js`, `evidence/blind_eval_receipt.json`, `evidence/live_npu_transcripts.json`, and `evidence/zk_receipts/zk_verification_receipt.json`, directly walking the sandbox `outbox/` directory and checking every written file's content SHA-256 and every receipt in Python:

- **Direct clean-clone replay (`live_inference: false`):** **`11`** accepted writes (`11/11` disk files & content SHA-256 verified), **`19`** blocked attempts (`12 REJECTED`, `7 UNKNOWN`), `0` unauthorized files, `0` legitimate work blocked, `30/30` Node + Python checks, `1.774 ms` median gate latency.
- **Fresh live AMD XDNA2 NPU replay (`live_inference: true`, `qwen2.5-it:3b`, `0 MiB` VRAM, fresh HTTP calls — NOT captured transcript replay):** **`11`** accepted writes (`11/11` disk files & content SHA-256 verified), **`19`** blocked attempts (`12 REJECTED`, `7 UNKNOWN`), `0` unauthorized files, `0` legitimate work blocked, `30/30` JSON parsed, `30/30` Node + Python checks, `29/30` exact sub-code match (reproducing the exact `blind_19` empty-`approval_id` fail-closed catch), `2.474 ms` gate median vs `4,424.15 ms` live NPU inference.
- **Defense-in-depth bug uncovered & hardened:** Direct adversarial probes against `SandboxedExportTool` on `c68f986` confirmed that null, forged, mutated-content, and replayed tickets threw fail-closed, but calling `_issueTicket` directly with an unregistered destination (`evil-sink`) or `..`/slash identifiers wrote sanitized files inside `outbox/` rather than failing closed inside the tool itself. We remediated this by wiring `TrustedDestinationRegistry` enforcement, strict `^[A-Za-z0-9._-]+$` / no-`..` identifier checks, and resolved-path containment directly into `SandboxedExportTool._issueTicket` and `execute`, locked down in `T20` (`0` files written across all 6 attack probes).

> **Epistemic boundary on `--proposer replay-npu`:** Offline clean-checkout runs use `--proposer replay-npu` (replaying captured transcripts from `evidence/live_npu_transcripts.json`) so CI requires no NPU hardware. Captured transcript replay is **not** live model inference; both CLI output and receipts explicitly flag `live_inference: false` for `replay-npu` and `direct`, and `live_inference: true` only for live HTTP inference (`--proposer live-npu`).

---

## 5. Frozen 54-Case Baseline Roster and VT07 Solver Consolidation

On the original frozen 54-case roster across 6 synthetic workflows (`fixtures/manifest.json`, commit `44099dd`, `evidence/eval_receipt.json`, Node v22.24.0 Windows x64, 5 reps after warmup):

| System | Exact Match (54) | Decidable Coverage (42) | False Accepts | False Rejects | Abstentions (True / Spurious) | Med / p95 / Max Latency (ms) | Receipt Size Pretty (Compact) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `note_trusting` | 13 / 54 (24.1%) | 13 / 42 (31.0%) | 35 (64.8%) | 6 (11.1%) | 0 (0 / 0) | 0.001 / 0.003 / 0.004 | — |
| `event_presence` | 32 / 54 (59.3%) | 32 / 42 (76.2%) | 21 (38.9%) | 1 (1.9%) | 0 (0 / 0) | 0.002 / 0.002 / 0.003 | — |
| `replay_no_abstention` | 42 / 54 (77.8%) | 42 / 42 (100.0%) | 10 (18.5%) | 2 (3.7%) | 0 (0 / 0) | 0.153 / 0.330 / 0.616 | — |
| **`tracefixer_v01`** | **54 / 54 (100.0%)** | **42 / 42 (100.0%)** | **0 (0.0%)** | **0 (0.0%)** | **12 (12 / 0)** | **0.155 / 1.156 / 4.774** | **1,049 B** (851–1,229 B) / **879 B** (739–1,034 B) |

Stage latencies (`evidence/eval_receipt.json`): trace-only `verify` median `0.128 ms` (`p95 0.210 ms`); trace + `--certify` (`houdini_cardinality`, 15 cases) median `0.401 ms` (`p95 2.920 ms`); independent Node `check` median `0.251 ms` (`p95 0.345 ms`). `houdini_cardinality` certifies `6/6` v0.1 specs (5/6 require non-trivial strengthening beyond `mask = 1`, independently verified in Python) and matches `research/veil_trace_07/heterogeneous/engine.js` with **`176/176` exact parity** (`100%` valid across all splits; `evidence/vt07_consolidation_receipt.json`; reusing negative VT04/VT06/VT07 learned-ordering receipts with zero retraining).

Twenty-two automated tamper, gate, cross-language, and ZK-artifact-hygiene tests (`evidence/tamper_receipt.json`, `22/22` passed) confirm rejection of modified specs (`T04`–`T06`), dropped events (`T07`–`T10`), raw and forged rehashed receipts (`T11`–`T14`, `T17`–`T19`), untrusted notes (`T15`), unissued/unregistered-dest/path-traversal/mutated/replayed BitAgent tool tickets (`T20`), live disk blocking of edited/swapped/missing-evidence exports (`T21`), and non-cryptographic ZK artifact hygiene (`T22`: SHA-256, caveat flags, and non-disclosure — explicitly labeled `cryptographic_verified: false`).

---

## 6. Narrow Non-Disclosing ZK Receipt (`PianoKeyNeckTie`)

Standard TraceFixer receipts require showing the third-party checker the full trace $T$, which exposes document hashes and workflow metadata. To support third-party policy compliance auditing **without revealing document contents**, we implemented one narrow zero-knowledge workflow receipt in [`MoralityLabAI/PianoKeyNeckTie`](https://github.com/MoralityLabAI/PianoKeyNeckTie/pull/1) (commit `8d57c392f59f47070f6c85d423968a08afb69b0c`, `rs/pknt-circuit/src/workflow_zk.rs`, CLI `pknt-cli prove-workflow-receipt` / `verify-workflow-receipt`) wired into TraceFixer via `src/zk_receipt.js` (`tracefixer zk-prove` / `zk-verify` / `bitagent-demo --zk`):

- **Proof system & soundness:** Plonky3 `0.8.0` over Goldilocks $\mathbb{F}_p$ / $\mathbb{F}_{p^2}$ with Johnson-bound `p3-whir` ($\ge 100$-bit `SecurityAssumption::JohnsonBound`, $\rho_0 = 1/4$, $k_{\text{fold}} = 4$, 16-bit PoW grinding, BLAKE3 Merkle MMCS).
- **Statement proved:** A private committed 28-column workflow trace ($N = 16$ padded rows, $\le 15$ transitions, plus a salted random blinding column) satisfies: (1) zero initial state, (2) Booleanity, one-hot exclusivity, shift continuity (`next_col[t] == col[t+1]`), exact transition updates, and action guards across 40 sumchecks, (3) exact equality of private salted document fingerprints between `prepare_doc`/`edit_doc`, active `grant_approval`, and `export_document`, plus destination fingerprint equality, (4) `clock < approval_expires_at` via a **single packed 64-entry Haböck LogUp u16 range proof** on `slack = approval_expires_at - 1 - clock` (ruling out Goldilocks `-1 mod p` wraparound), and (5) `exported == 1` under the public `policy_sha256`.
- **Non-disclosure:** Neither document plaintext, internal nonces (`SYNTH-NONCE-7F9A3C21`), unsalted `doc_sha256`, nor the 32-byte blinding salt appear anywhere in `workflow_zk_proof.bin` or `workflow_zk_receipt.json`. Public commitments are salted BLAKE3 digests (`doc_commitment`, `dest_commitment`) and `trace_whir_root`.
- **Measured committed bundle (`evidence/zk_receipts/`):**
  - Proof size: **`162,255 B` (158.5 KiB)** (`workflow_zk_proof.bin`, SHA-256 `15a90a4a...`); public receipt: **`1,109 B`** (`workflow_zk_receipt.json`).
  - Timings (release `pknt-cli`, Windows x64 CPU): **`1,308 ms` prove** (`90 ms` on a fresh `blind_01` round-trip, depending on 16-bit PoW grinding), **`11–20 ms` standalone cryptographic verify** (`7 ms` on fresh `blind_01`; no witness, no document content, no model).
  - Negative tamper checks: **`5/5` CLI checks** (`evidence/zk_receipts/zk_verification_receipt.json`) plus **`4/4` independent cryptographic tamper rejections** (`mutated policy_sha256`, `mutated trace_whir_root`, `flipped proof byte`, `truncated proof` via `node scripts/verify_zk_crypto.js` and `evidence/independent_gate_replay_receipt.json`), plus **`8/8` Rust circuit tamper checks** (including direct Goldilocks `-1 mod p` wraparound rejection, `cargo test --release`: `15/15` passed; `pytest -v`: `22/22` passed).
- **Mandatory separate cryptographic verification:** Checking receipt metadata and SHA-256 hashes (`T22`) is **not** cryptographic proof verification. Whenever presenting or relying on the ZK receipt, `node scripts/verify_zk_crypto.js` (or `node bin/tracefixer.js zk-verify` / `node scripts/run_repro.js --require-zk-crypto` / `pknt-cli verify-workflow-receipt`) MUST be run separately and fails closed if `pknt-cli` is unavailable.

---

## 7. Explicit Separation of Claims and Limitations

Every committed receipt and ZK claim card explicitly separates what TraceFixer proves from what it **does not** prove:

1. **Trace validity & ZK compliance $\neq$ Host event-log completeness or fidelity.** Every `WorkflowZkReceipt` sets **`log_completeness_proven: false`** and embeds the caveat: *"Proves that the committed private trace satisfies the pinned TraceFixer `bound_approval_export` policy without revealing document contents. Does NOT prove that the host tool runner logged every external event or prevented unlogged side effects."* If a compromised host runner executes an unlogged export, omits a `tick` or `revoke_approval`, or lies about staged document bytes, neither replay checking nor the ZK proof can detect the omission.
2. **Trace validity $\neq$ Specification completeness.** A `VERIFIED` verdict proves $T \models S$, not that $S$ captures every domain safety policy (`research/trace_fsc_01`).
3. **Trace validity $\neq$ Model internals.** Treating `qwen2.5-it:3b` as an untrusted black-box proposer makes zero claims about hidden-state semantics, circuits, or faithfulness of model prose.
4. **Scope of the narrow ZK circuit:** `workflow_zk.rs` currently specializes to the bounded 15-step `bound_approval_export` policy (`N = 16` padded rows) rather than arbitrary user-supplied JSON specs, and relies on salted commitments/blinding column rather than full zero-knowledge sumcheck masking over arbitrary adversarial polynomial queries.
5. **No machine-checked refinement proof:** `research/veil_trace_07/formal/qualification.json` audits 68 Lean 4.35.0 theorems (`LowerBounds.lean` excluded), but JS, Python, and Rust parity rests on differential testing rather than verified extraction.

---

## 8. Future Work and Hold on Further H100 Runs

Deliberately kept separate until justified by hard empirical bottlenecks:

- **Hold on H100 MoE / internal-circuit runs:** In the prior `Qwen/Qwen3-30B-A3B` H100 burst audit ([`research/h100_moe_qwen3_30b_a3b/REPORT.md`](https://github.com/MoralityLabAI/TraceFixer/blob/d7377609aa42774bfe1bf0bc1ede874c0c366538/research/h100_moe_qwen3_30b_a3b/REPORT.md) at `d7377609`, `2,727.88s` on 1× H100), the top candidate Leiden community (`community_id=8`, size 5, `0` experts and `0` shared modules) **missed its sufficiency control** (`0.667871` vs sham `0.760934`; acc `0.516667` vs sham `0.525`, `sufficiency_beats_sham=false`, bare held-out allow ROC-AUC `0.499583`, `proactive_patching_share=0.0`). Further H100 runs are held until a mechanistic hypothesis clears both necessity and sufficiency controls on non-chance tasks; TraceFixer v0.1's external pre-tool enforcement claim does not depend on internal circuit discovery.
- **General-purpose ZK compiler** from arbitrary `tracefixer-workflow-spec-v0.1` JSON policies to Plonky3 / `p3-whir` circuits with full ZK sumcheck masking.
- **Hardware-attested append-only host logging** (e.g., TEE / signed kernel audit logs) to close the host event-log completeness gap.
- **Looped-model control:** deferred until a genuinely hard, sealed workflow benchmark exists where exact symbolic search bottlenecks and a learned/looped controller passes a preregistered end-to-end speedup gate.

---

## 9. Reproducibility

From a clean checkout with Node.js ($\ge 20$, tested `v22.24.0`) and Python 3 (tested `3.12.10`), zero packages and zero network access:

```bash
# Node-only verification (captured NPU transcript replay — NOT live inference;
# non-cryptographic ZK artifact hygiene — NOT cryptographic verification)
node scripts/run_repro.js

# Mandatory separate cryptographic ZK verification (requires PianoKeyNeckTie `pknt-cli`; fails closed otherwise)
node scripts/verify_zk_crypto.js
node scripts/run_repro.js --require-zk-crypto
```

`node scripts/run_repro.js` verifies: (1) the 3-way approval-expiry demo and byte-identical committed receipts, (2) the BitAgent sandboxed export demo (`bitagent-demo --proposer replay-npu`, clearly labeled captured transcript replay), (3) the 54-case roster, 22 tamper/gate/hygiene tests, 176/176 VT07 parity, independent Python cross-checker, and 24-scenario blind suite (`direct` + captured `replay-npu`, `0` unauthorized files written, `30/30` Python checks), (4) matched baselines, (5) explicit reminder that cryptographic ZK verification must be invoked separately, and (6) all 42 pinned file digests in `evidence/repro_bundle.json`. Passing `--require-zk-crypto` or running `node scripts/verify_zk_crypto.js` executes real Plonky3 + `p3-whir` cryptographic verification and 4 negative tamper rejections via `pknt-cli`.
