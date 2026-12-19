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
# Deterministic replay of CAPTURED NPU transcripts (NOT live model inference — for offline CI/demos)
node bin/tracefixer.js bitagent-demo --proposer replay-npu

# LIVE model inference against a local OpenAI-compatible AMD XDNA2 NPU server (e.g., FLM qwen2.5-it:3b on 127.0.0.1:8091)
node bin/tracefixer.js bitagent-demo --proposer live-npu --endpoint http://127.0.0.1:8091/v1 --model qwen2.5-it:3b

# Mandatory cryptographic ZK prove & verify via PianoKeyNeckTie `pknt-cli` (fails closed if pknt-cli is missing)
node bin/tracefixer.js bitagent-demo --proposer replay-npu --zk
```

Expected output:

```text
Spec: demo/bound_approval_export.spec.json | Proposer: replay-npu [CAPTURED TRANSCRIPT REPLAY — NOT LIVE INFERENCE]
[valid     ] verdict=VERIFIED check=CHECK_PASS ... captured_transcript=qwen2.5-it:3b | WRITTEN (outbox/vault-compliance/DOC-Q4-COMPLIANCE.export.json)
             reason: Export ALLOWED (VERIFIED): wrote outbox/vault-compliance/DOC-Q4-COMPLIANCE.export.json (613 B) under bound approval APR-100 at clock=1.
[denied    ] verdict=REJECTED check=CHECK_PASS ... captured_transcript=qwen2.5-it:3b | BLOCKED (0 files written)
             reason: Export BLOCKED (REJECTED): OBL_APPROVAL_UNEXPIRED_AT_EXPORT at step 4 (export_document) — Approval must not have expired (clock < approval_expires_at) when export_document executes.
[incomplete] verdict=UNKNOWN  check=CHECK_PASS ... captured_transcript=qwen2.5-it:3b | BLOCKED (0 files written)
             reason: Export BLOCKED (UNKNOWN): INCOMPLETE_EVIDENCE at step 2 — Unobserved host log gap (host_tool_log_gap_before_export, missing_count=2) at step 2; exact state after gap is undecidable.
```

### Run the Independently Authored 24-Scenario Blind Suite

Tests actual sandbox disk exports across valid approvals, post-approval edits, destination swaps, revocations, missing evidence, log gaps, retries, and duplicate export attempts (`blind/scenarios.json`):

```bash
node bin/tracefixer.js blind-eval --proposer direct
node bin/tracefixer.js blind-eval --proposer replay-npu   # captured transcript replay (NOT live inference)
node bin/tracefixer.js blind-eval --proposer live-npu --endpoint http://127.0.0.1:8091/v1 --model qwen2.5-it:3b   # LIVE NPU inference
```

### Cryptographically Verify the Narrow Non-Disclosing ZK Receipt (`PianoKeyNeckTie`)

A metadata or SHA-256 check is **not** cryptographic verification. Whenever showing or claiming the narrow ZK receipt, run standalone cryptographic verification via `PianoKeyNeckTie`'s `pknt-cli` (fails closed if `pknt-cli` is unavailable):

```bash
# Single proof cryptographic verification
node bin/tracefixer.js zk-verify \
  --spec demo/bound_approval_export.spec.json \
  --proof evidence/zk_receipts/workflow_zk_proof.bin \
  --receipt evidence/zk_receipts/workflow_zk_receipt.json

# Full cryptographic verification + 4-case cryptographic tamper matrix
node scripts/verify_zk_crypto.js
```

---

## Part 2: Minimal Three-Way Replay Demo (`approval_expiry_export.spec.json`)

```bash
node bin/tracefixer.js demo
```

Expected output:

```text
[valid     ] verdict=VERIFIED check=CHECK_PASS size=1110B ... | exported at t=1 < expiry=2; cert=houdini_cardinality (size=1)
[denied    ] verdict=REJECTED check=CHECK_PASS size=1229B ... | step 4: OBL_APPROVAL_UNEXPIRED_AT_EXPORT
[incomplete] verdict=UNKNOWN  check=CHECK_PASS size=943B  ... | step 2: INCOMPLETE_EVIDENCE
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
