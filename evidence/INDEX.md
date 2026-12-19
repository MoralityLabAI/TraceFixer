# TraceFixer v0.1 + BitAgent Enforcement Evidence Index

This index maps every claim in [paper/tracefixer_v01.md](../paper/tracefixer_v01.md) to its exact committed fixture, blind suite, live NPU transcript, ZK proof bundle, or historical research artifact.

## 1. Frozen Fixtures & Blind Suite (Committed Before Evaluation)

- **v0.1 Fixture Roster Manifest**: [`fixtures/manifest.json`](../fixtures/manifest.json) (frozen in commit `44099ddc6d3aab408588ff7c8c37599eccf37215`).
  - 6 synthetic workflow specifications under [`fixtures/specs/`](../fixtures/specs/) and 54 labeled trace cases in [`fixtures/cases/roster.json`](../fixtures/cases/roster.json) (`18 VERIFIED`, `24 REJECTED`, `12 UNKNOWN`, canonical SHA-256 `0c4b5ae2f6a4fa0722d1b86f450b6971d6246589fd9bc3a514855b13ea860c68`).
- **Independently Authored BitAgent Blind Suite**: [`blind/manifest.json`](../blind/manifest.json) and [`blind/scenarios.json`](../blind/scenarios.json) (frozen in commit `1906183f0addfebd4da4186d2a3faf489ce56947` prior to running the gate; authored by an isolated subagent reading only [`specs/bound_approval_export_contract.md`](../specs/bound_approval_export_contract.md) and [`demo/bound_approval_export.spec.json`](../demo/bound_approval_export.spec.json)).
  - 24 live scenarios, 30 export attempts (`11 VERIFIED`, `12 REJECTED`, `7 UNKNOWN`, 11 expected valid exported files; canonical SHA-256 `d3042002700d77a254c4d9b9582ac3f739cd6e0145b90e044b81dd516cf37e26`).

## 2. Live BitAgent Real-Effect & Narrow ZK Receipts

| Artifact | Purpose | Key Verified Outcome |
|---|---|---|
| [`evidence/blind_eval_receipt.json`](blind_eval_receipt.json) | 24-scenario blind suite actual filesystem evaluation (`direct` + live NPU `qwen2.5-it:3b`) | `direct`: `30/30` exact, `11/11` accepted writes, **`0` unauthorized**, **`0` legitimate blocked**, `19` blocked (`12R/7U`), `30/30` Node+Python, `2.40 ms` gate median. `live_npu` (live HTTP): `11/11` accepted writes, **`0` unauthorized**, **`0` legitimate blocked**, `19` blocked (`12R/7U`), `30/30` Node+Python, `29/30` exact sub-code (1 empty `approval_id` caught fail-closed as `UNKNOWN/MISSING_EVIDENCE`), `2.91 ms` gate median |
| [`evidence/independent_gate_replay_receipt.json`](independent_gate_replay_receipt.json) | Independent clean-clone audit of `c68f986` bypassing `blind_runner.js` & committed receipts | Direct: `11` accepted writes (`11/11` disk content SHA-256 verified), `19` blocked (`12R/7U`), `0` unauthorized, `30/30` Python, `1.77 ms` med. Fresh live NPU (`qwen2.5-it:3b`, **live HTTP — not replay**): `11` accepted writes, `19` blocked (`12R/7U`), `0` unauthorized, `30/30` Python, `2.47 ms` gate med vs `4,424 ms` NPU. Uncovered & remediated `SandboxedExportTool` allowlist/traversal defense-in-depth (`T20`). Standalone cryptographic `pknt-cli` verify `20 ms`, `4/4` tampers rejected, fresh `blind_01` round-trip (`90 ms` prove / `7 ms` verify, `0` leaks) |
| [`evidence/live_npu_transcripts.json`](live_npu_transcripts.json) | Captured live AMD XDNA2 NPU (`qwen2.5-it:3b`, FastFlowLM `turbo`, `0 MiB` GPU VRAM) proposals | `30/30` JSON parsed across blind suite + `3/3` BitAgent demo proposals; used for `--proposer replay-npu` (**captured transcript replay — NOT live inference**) |
| [`evidence/zk_receipts/workflow_zk_proof.bin`](zk_receipts/workflow_zk_proof.bin) | Narrow Plonky3 `0.8.0` + Johnson-bound `p3-whir` ($\ge 100$-bit) + Haböck LogUp proof | `162,255 B` (158.5 KiB), SHA-256 `15a90a4a...`; zero document plaintext, zero secret nonce, zero unsalted `doc_sha256` |
| [`evidence/zk_receipts/workflow_zk_receipt.json`](zk_receipts/workflow_zk_receipt.json) | Public non-disclosing ZK claim card (`pknt-tracefixer-workflow-zk-receipt-v0.1`) | `1,109 B`; pins `policy_sha256`, salted `doc_commitment` & `dest_commitment`, `trace_whir_root`; explicitly `document_contents_disclosed: false` and `log_completeness_proven: false` |
| [`evidence/zk_receipts/zk_verification_receipt.json`](zk_receipts/zk_verification_receipt.json) | Cryptographic verification & tamper audit pinned to `PianoKeyNeckTie` commit `8d57c392f59f47070f6c85d423968a08afb69b0c` ([PR #1](https://github.com/MoralityLabAI/PianoKeyNeckTie/pull/1)) | `prove_ms: 1,308 ms`, standalone cryptographic `verify_ms: 11–20 ms`, zero-disclosure `true`, `5/5` CLI + `4/4` independent cryptographic tamper checks passed (**must be re-verified via `node scripts/verify_zk_crypto.js` separately; metadata/hash check `T22` is NOT cryptographic verification**) |

## 3. TraceFixer v0.1 Replay, Baseline & Consolidation Receipts

| Artifact | Purpose | Key Verified Outcome |
|---|---|---|
| [`evidence/demo_receipts/valid.receipt.json`](demo_receipts/valid.receipt.json) | Demo Case 1 receipt (valid export before expiry) | `VERIFIED`, `houdini_cardinality` cert size 1, 1,110 B pretty / 929 B compact, `CHECK_PASS` (Node + Python) |
| [`evidence/demo_receipts/denied.receipt.json`](demo_receipts/denied.receipt.json) | Demo Case 2 receipt (approval expired at `clock=2`) | `REJECTED`, step 4 `OBL_APPROVAL_UNEXPIRED_AT_EXPORT`, 1 untrusted note ignored, 1,229 B pretty / 1,034 B compact, `CHECK_PASS` |
| [`evidence/demo_receipts/incomplete.receipt.json`](demo_receipts/incomplete.receipt.json) | Demo Case 3 receipt (unobserved log gap) | `UNKNOWN`, step 2 `INCOMPLETE_EVIDENCE`, 943 B pretty / 825 B compact, `CHECK_PASS` |
| [`evidence/eval_receipt.json`](eval_receipt.json) | Frozen 54-case evaluation & matched baselines | `tracefixer_v01`: 54/54 exact (100%), 42/42 decidable coverage, 0 FA, 0 FR, 12/12 true abstentions (0 spurious), 0.155 ms median, 6/6 spec certs verified |
| [`evidence/tamper_receipt.json`](tamper_receipt.json) | Spec-digest, dropped-event, forged-receipt, hardened BitAgent ticket-gate, ZK artifact-hygiene (`T22`, non-cryptographic), and Python suite | `22/22` passed (`T01`–`T22`) |
| [`evidence/vt07_consolidation_receipt.json`](vt07_consolidation_receipt.json) | Live VT07 176-task solver parity + reused negative learned-ordering references | 176/176 exact parity with `research/veil_trace_07/heterogeneous/engine.js`; `houdini_cardinality` 100% valid; TRM `time_gate: false` |
| [`evidence/repro_bundle.json`](repro_bundle.json) | Clean-checkout reproducibility manifest | Pins 42 source, fixture, blind-suite, demo, NPU-transcript, independent-replay, and receipt SHA-256 digests |

## 4. Reused Historical Evidence Under `research/` (Unchanged)

All numbered research studies remain preserved under `research/`:

| Study | Location | Status & Scope |
|---|---|---|
| **VEIL-TRACE-01 & 02** | [`research/veil_trace_01/REPORT.md`](../research/veil_trace_01/REPORT.md), [`research/veil_trace_02/REPORT.md`](../research/veil_trace_02/REPORT.md) | Synthetic ticket lifecycle finite parity (115,668 transitions), priority scheduler bound, upstream InVeil replay PASS. |
| **VEIL-TRACE-03 & 04** | [`research/veil_trace_03/REPORT.md`](../research/veil_trace_03/REPORT.md), [`research/veil_trace_04/REPORT.md`](../research/veil_trace_04/REPORT.md) | 330-task finite arithmetic gym; 553-param tied-recurrence negative depth signal (`36.51%` d4 vs `45.24%` d1, `0/18` repairs). |
| **VEIL-TRACE-05** | [`research/veil_trace_05/REPORT.md`](../research/veil_trace_05/REPORT.md) | Closed typed arithmetic DSL (`330/330` exact solver); mixed depth/witness ablation. |
| **VEIL-TRACE-06** | [`research/veil_trace_06/REPORT.md`](../research/veil_trace_06/REPORT.md) | Counterexample-guided branching; learned ordering 23×–38× slower (`163–265 ms` vs `7 ms`) and negative held-family probe. |
| **VEIL-TRACE-07 (Exact Controls & TRM)** | [`research/veil_trace_07/heterogeneous/exact-controls-report.md`](../research/veil_trace_07/heterogeneous/exact-controls-report.md), [`trm-results.json`](../research/veil_trace_07/heterogeneous/trm-results.json), [`trm-extended-results.json`](../research/veil_trace_07/heterogeneous/trm-extended-results.json) | 176-task heterogeneous suite: `houdini_cardinality` best exact (`2.999 ms` dev Linux, 100% valid); TRM failed `>=20%` speedup gate (`time_gate: false`). |
| **VEIL-TRACE-07 (Formal Lean 4.35.0)** | [`research/veil_trace_07/formal/README.md`](../research/veil_trace_07/formal/README.md), [`qualification.json`](../research/veil_trace_07/formal/qualification.json) | 68 theorems audited (`LowerBounds.lean` excluded); no machine-checked JS/Python/Rust extraction. |
| **TF-MATH-01 & TRACE-FSC-01 & PLASTIC-01** | [`research/tf-math-01/README.md`](../research/tf-math-01/README.md), [`research/trace_fsc_01/README.md`](../research/trace_fsc_01/README.md), [`research/plastic-01/README.md`](../research/plastic-01/README.md) | Host-vs-note channel separation (5,616 rows), spec completeness vs trace validity pilot, exploratory linear-memory quarantine pilot. |

## 5. Reproduce Everything

```bash
# Node-only clean-checkout verification (captured transcript replay + non-cryptographic ZK artifact hygiene)
node scripts/run_repro.js

# Mandatory separate cryptographic ZK verification via PianoKeyNeckTie `pknt-cli` (required before showing ZK receipt)
node scripts/verify_zk_crypto.js
node scripts/run_repro.js --require-zk-crypto
```
