# TraceFixer v0.1

**Stop unauthorized agent tool effects before they happen — and emit independently checkable (and optionally non-disclosing ZK) receipts explaining why.**

TraceFixer sits directly in front of a sandboxed BitAgent tool (or replays a recorded bounded workflow trace offline) against a pinned finite specification (`spec.json`). Host tool runners supply authoritative events, approvals bind to the exact document digest, allowlisted destination, and logical expiry, and **both `REJECTED` and `UNKNOWN` block execution while telling the user why**. A standalone `check` command (and independent Python stdlib cross-checker) validates every receipt without the proposing model, and a narrow Plonky3 `0.8.0` + Johnson-bound `p3-whir` + Haböck LogUp ZK receipt in [`PianoKeyNeckTie`](https://github.com/MoralityLabAI/PianoKeyNeckTie/pull/1) proves policy satisfaction without disclosing document contents.

- **Tool (CLI, pre-tool BitAgent gate, verifier, ZK bridge):** [`bin/tracefixer.js`](bin/tracefixer.js), [`src/`](src/) (zero npm/Python third-party dependencies; Node.js $\ge 20$ + Python 3 stdlib)
- **Live Enforcement & Three-Way Demo:** [`demo/README.md`](demo/README.md) — *stopping expired, edited, swapped-destination, revoked, or gapped document exports before they touch disk*
- **Independently Authored Blind Suite:** [`blind/scenarios.json`](blind/scenarios.json), [`blind/manifest.json`](blind/manifest.json) — 24 fresh live scenarios (30 export attempts) frozen before evaluation
- **Systems Paper:** [`paper/tracefixer_v01.md`](paper/tracefixer_v01.md) — architecture, trust boundary, blind real-effect results (direct + live AMD XDNA2 NPU `qwen2.5-it:3b`), narrow ZK receipt, matched baselines, and explicit non-claims
- **Evidence Index:** [`evidence/INDEX.md`](evidence/INDEX.md) — blind real-effect receipts, captured NPU transcripts, committed ZK proof bundle, 54-case eval, 22-test tamper suite, VT07 parity, and 40-file repro bundle
- **Historical Research Studies:** [`research/`](research/) — numbered experiments (`veil_trace_01`–`07`, `tf-math-01`, `trace_fsc_01`, `plastic-01`) preserved unchanged

---

## One-Command Clean-Checkout Verification

Run the 3-way approval-expiry demo, live BitAgent sandboxed export demo (`replay-npu`), frozen 54-case roster, 22 tamper/gate/ZK tests, 24-scenario blind real-effect suite (`direct` + `replay-npu`), 176-task VT07 parity check, independent Python stdlib cross-checker, matched baselines, and 40-file reproducibility bundle check with one command (no `npm install`, no GPU, no network):

```bash
node scripts/run_repro.js
```

Equivalent aliases: `npm test` or `node bin/tracefixer.js repro`.

---

## CLI Usage

```bash
# End-to-end BitAgent sandboxed export gate (writes valid exports, blocks REJECTED & UNKNOWN)
node bin/tracefixer.js bitagent-demo --proposer replay-npu
node bin/tracefixer.js bitagent-demo --proposer replay-npu --zk   # also prove/verify ZK receipt via pknt-cli

# Evaluate real sandbox filesystem effects on the frozen 24-scenario blind suite
node bin/tracefixer.js blind-eval --proposer direct
node bin/tracefixer.js blind-eval --proposer replay-npu

# Verify the committed narrow non-disclosing ZK receipt (requires PianoKeyNeckTie `pknt-cli`)
node bin/tracefixer.js zk-verify \
  --spec demo/bound_approval_export.spec.json \
  --proof evidence/zk_receipts/workflow_zk_proof.bin \
  --receipt evidence/zk_receipts/workflow_zk_receipt.json

# Classic v0.1 replay demo, single-trace verify, and independent third-party checks
node bin/tracefixer.js demo
node bin/tracefixer.js verify --spec demo/approval_expiry_export.spec.json --trace demo/trace_valid.json --certify --out receipt.json
node bin/tracefixer.js check  --spec demo/approval_expiry_export.spec.json --trace demo/trace_valid.json --receipt receipt.json
python src/independent_check.py --spec demo/approval_expiry_export.spec.json --trace demo/trace_valid.json --receipt receipt.json
node bin/tracefixer.js eval
```

**Exit codes:** `verify`: `0=VERIFIED`, `2=REJECTED`, `3=UNKNOWN`, `1=error` · `check` / `zk-verify`: `0=PASS`, `4=FAIL`, `1=error`.

---

## Summary of Reproducible Results

### 1. Live BitAgent Sandboxed Export Enforcement (24 Blind Scenarios / 30 Attempts)

Evaluated on actual sandbox disk writes ([`blind/manifest.json`](blind/manifest.json) frozen in `1906183f`; [`evidence/blind_eval_receipt.json`](evidence/blind_eval_receipt.json)):

| Mode | Authorized Files Written | Unauthorized Files Written | Legitimate Work Blocked | Unsafe Blocked (`REJ` / `UNK`) | Node & Python Checks | Gate Latency Median (p95) | Raw Write Median |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`direct` (exact gate)** | **11 / 11** | **0** | **0** | **19** (12 / 7) | **30/30** · **30/30** | **2.40 ms** (3.40 ms) | 1.52 ms |
| **`live_npu` (`qwen2.5-it:3b` XDNA2 NPU, 0 MiB VRAM)** | **11 / 11** | **0** | **0** | **19** (12 / 7) | **30/30** · **30/30** | **2.91 ms** (30.53 ms) | 2.67 ms |

### 2. Narrow Non-Disclosing ZK Receipt (`PianoKeyNeckTie` PR #1, commit `8d57c392`)

Committed under [`evidence/zk_receipts/`](evidence/zk_receipts/) (`workflow_zk_proof.bin`: **`162,255 B`**, `workflow_zk_receipt.json`: **`1,109 B`**, `prove: 1,308 ms`, **`verify: 19 ms`**): Plonky3 `0.8.0` + Johnson-bound `p3-whir` ($\ge 100$-bit) + Haböck LogUp u16 range proof proving committed trace compliance with `demo/bound_approval_export.spec.json` with **`document_contents_disclosed: false`** (zero plaintext/nonce/unsalted-SHA256 leakage) and **`5/5` CLI + `8/8` Rust negative tamper checks passing**.

### 3. Frozen 54-Case Baseline Roster & VT07 Solver Consolidation

On [`fixtures/manifest.json`](fixtures/manifest.json) ([`evidence/eval_receipt.json`](evidence/eval_receipt.json)): `tracefixer_v01` achieves **`54/54` exact (100%)**, `42/42` decidable coverage, **`0` false accepts**, **`0` false rejects**, `12/12` true abstentions (`0` spurious), `0.311 ms` median (`1,048 B` pretty / `878 B` compact), vs `note_trusting` (`13/54`, 35 FA), `event_presence` (`32/54`, 21 FA), and `replay_no_abstention` (`42/54`, 10 FA / 2 FR). `22/22` tamper/gate/ZK tests pass ([`evidence/tamper_receipt.json`](evidence/tamper_receipt.json)); `houdini_cardinality` reproduces **`176/176`** frozen VT07 tasks with exact parity ([`evidence/vt07_consolidation_receipt.json`](evidence/vt07_consolidation_receipt.json)).

---

## Scope and Trust Boundary

- **Offline, synthetic, and defensive:** synthetic files in isolated temp sandboxes only; model text never alters authority (see [`AGENTS.md`](AGENTS.md)).
- **Explicit non-claims:** Neither TraceFixer's replay receipt nor the narrow `PianoKeyNeckTie` ZK receipt (`log_completeness_proven: false`) proves that the host tool runner logged every external event or prevented unlogged side effects, nor do they prove specification completeness or properties of model internals. Full mechanistic interpretability, H100 runs, and looped-model control remain explicitly separate future work (see [`paper/tracefixer_v01.md`](paper/tracefixer_v01.md)).
