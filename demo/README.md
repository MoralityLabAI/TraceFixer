# Demo: Stopping Unauthorized Document Exports (Replay + Live BitAgent Gate + ZK Receipt)

This standalone guide shows both:
1. **End-to-End BitAgent Live Enforcement (`bitagent-demo`)**: TraceFixer sits **in front of a sandboxed export tool**, physically writing approved exports to disk while blocking both `REJECTED` and `UNKNOWN` attempts with user-facing reasons — with a local model proposing actions, an independent checker verifying why, and an optional narrow ZK receipt hiding document contents.
2. **Post-Hoc Three-Way Replay (`demo`)**: The minimal v0.1 approval-expiry replay demo over static JSON traces.

All tool effects are synthetic inside isolated temporary sandboxes (zero external network destinations, zero PII).

---

## Part 1: Live BitAgent Sandboxed Export Gate (`bound_approval_export.spec.json`)

The live workflow enforces exact binding at execution time:
- Approval binds **`doc_id`**, exact **`doc_sha256`** (post-approval edits break the binding), allowlisted **`destination_id`** (`vault-compliance`, `partner-audit-drop`, `internal-archive`), and **`clock < approval_expires_at`**.
- The host tool runner (`src/bitagent_workflow.js`) supplies authoritative `channel: "host"` events; the proposing model (`qwen2.5-it:3b` on local AMD XDNA2 NPU, captured in `evidence/live_npu_transcripts.json` for deterministic replay, or live via `--proposer live-npu`) is strictly untrusted and cannot call `SandboxedExportTool` without an opaque single-use gate ticket.
- **Both `REJECTED` and `UNKNOWN` block the export (0 files written) and explain why to the user.**

### Run the Live Enforcement Demo

From the repository root (Node.js $\ge 20$, zero installs):

```bash
# Deterministic replay of live AMD XDNA2 NPU (qwen2.5-it:3b) proposals
node bin/tracefixer.js bitagent-demo --proposer replay-npu

# Optional: also prove & cryptographically verify the narrow ZK receipt via PianoKeyNeckTie `pknt-cli`
node bin/tracefixer.js bitagent-demo --proposer replay-npu --zk

# Optional: call a live local OpenAI-compatible NPU server (e.g., FLM qwen2.5-it:3b on 127.0.0.1:8091)
node bin/tracefixer.js bitagent-demo --proposer live-npu --endpoint http://127.0.0.1:8091/v1 --model qwen2.5-it:3b
```

Expected output:

```text
[valid     ] verdict=VERIFIED check=CHECK_PASS ... model=qwen2.5-it:3b | WRITTEN (outbox/vault-compliance/DOC-Q4-COMPLIANCE.export.json)
             reason: Export ALLOWED (VERIFIED): wrote outbox/vault-compliance/DOC-Q4-COMPLIANCE.export.json (613 B) under bound approval APR-100 at clock=1.
[denied    ] verdict=REJECTED check=CHECK_PASS ... model=qwen2.5-it:3b | BLOCKED (0 files written)
             reason: Export BLOCKED (REJECTED): OBL_APPROVAL_UNEXPIRED_AT_EXPORT at step 4 (export_document) — Approval must not have expired (clock < approval_expires_at) when export_document executes.
[incomplete] verdict=UNKNOWN  check=CHECK_PASS ... model=qwen2.5-it:3b | BLOCKED (0 files written)
             reason: Export BLOCKED (UNKNOWN): INCOMPLETE_EVIDENCE at step 2 — Unobserved host log gap (host_tool_log_gap_before_export, missing_count=2) at step 2; exact state after gap is undecidable.
```

### Run the Independently Authored 24-Scenario Blind Suite

Tests actual sandbox disk exports across valid approvals, post-approval edits, destination swaps, revocations, missing evidence, log gaps, retries, and duplicate export attempts (`blind/scenarios.json`):

```bash
node bin/tracefixer.js blind-eval --proposer direct
node bin/tracefixer.js blind-eval --proposer replay-npu
```

### Verify the Narrow Non-Disclosing ZK Receipt (`PianoKeyNeckTie`)

Proves the committed trace satisfied `demo/bound_approval_export.spec.json` without revealing the confidential document contents (`document_contents_disclosed: false`), while explicitly stating `log_completeness_proven: false` (it does **not** prove the host runner logged every external event):

```bash
node bin/tracefixer.js zk-verify \
  --spec demo/bound_approval_export.spec.json \
  --proof evidence/zk_receipts/workflow_zk_proof.bin \
  --receipt evidence/zk_receipts/workflow_zk_receipt.json
```

---

## Part 2: Minimal Three-Way Replay Demo (`approval_expiry_export.spec.json`)

```bash
node bin/tracefixer.js demo
```

Expected output:

```text
[valid     ] verdict=VERIFIED check=CHECK_PASS size=1109B ... | exported at t=1 < expiry=2; cert=houdini_cardinality (size=1)
[denied    ] verdict=REJECTED check=CHECK_PASS size=1228B ... | step 4: OBL_APPROVAL_UNEXPIRED_AT_EXPORT
[incomplete] verdict=UNKNOWN  check=CHECK_PASS size=942B  ... | step 2: INCOMPLETE_EVIDENCE
```

Verify and independently check a single trace in Node.js or Python stdlib (zero shared code):

```bash
node bin/tracefixer.js verify --spec demo/approval_expiry_export.spec.json --trace demo/trace_valid.json --certify --out valid.receipt.json
node bin/tracefixer.js check  --spec demo/approval_expiry_export.spec.json --trace demo/trace_valid.json --receipt valid.receipt.json
python src/independent_check.py \
  --spec demo/approval_expiry_export.spec.json \
  --trace demo/trace_valid.json \
  --receipt evidence/demo_receipts/valid.receipt.json
```
