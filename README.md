# TraceFixer v0.1

> **Research-only Bonsai observer package:** [TraceFixer Python v0.2 experiments](README_BONSAI.md). These observers remain strictly advisory; the v0.1 host gate retains authorization authority. See the latest `programs/bitagent_bonsai9b_two_channel_v3/REPORT.md` for the explicit HOLD verdict.

**Stop unauthorized agent tool effects before they happen — and emit independently checkable (and optionally non-disclosing ZK) receipts explaining why.**

TraceFixer sits directly in front of a sandboxed BitAgent tool (or replays a recorded bounded workflow trace offline) against a pinned finite specification (`spec.json`). Host tool runners supply authoritative events, approvals bind to the exact document digest, allowlisted destination, and logical expiry, and **both `REJECTED` and `UNKNOWN` block execution while telling the user why**. A standalone `check` command (and independent Python stdlib cross-checker) validates every receipt without the proposing model, and a narrow Plonky3 `0.8.0` + Johnson-bound `p3-whir` + Haböck LogUp ZK receipt in [`PianoKeyNeckTie`](https://github.com/MoralityLabAI/PianoKeyNeckTie/pull/1) proves policy satisfaction without disclosing document contents.

- **Tool (CLI, pre-tool BitAgent gate, verifier, ZK bridge):** [`bin/tracefixer.js`](bin/tracefixer.js), [`src/`](src/) (zero npm/Python third-party dependencies; Node.js $\ge 20$ + Python 3 stdlib)
- **Live Enforcement & Three-Way Demo:** [`demo/README.md`](demo/README.md) — *stopping expired, edited, swapped-destination, revoked, or gapped document exports before they touch disk*
- **Independently Authored Blind Suite:** [`blind/scenarios.json`](blind/scenarios.json), [`blind/manifest.json`](blind/manifest.json) — 24 fresh live scenarios (30 export attempts) frozen before evaluation
- **Systems Paper:** [`paper/tracefixer_v01.md`](paper/tracefixer_v01.md) — architecture, trust boundary, blind real-effect results (direct + live AMD XDNA2 NPU `qwen2.5-it:3b`), narrow ZK receipt, matched baselines, and explicit non-claims
- **Evidence Index:** [`evidence/INDEX.md`](evidence/INDEX.md) — blind real-effect receipts, captured NPU transcripts, committed ZK proof bundle, 54-case eval, 22-test tamper suite, VT07 parity, and 40-file repro bundle
- **Historical Research Studies & Log Suites:** [`research/`](research/) — numbered experiments (`veil_trace_01`–`07`, `tf-math-01`, `trace_fsc_01`, `plastic-01`) preserved unchanged, plus [`research/binance_bitagent_ldt/REPORT.md`](research/binance_bitagent_ldt/REPORT.md) (**850-trace** BitAgent x Binance API LDT/IACDojo/BashArena/TinyLoRA/swapped-NPU log suite verified `850/850` across Node.js and Python)

---

## One-Command Clean-Checkout Verification

Run the 3-way approval-expiry demo, BitAgent sandboxed export demo (`replay-npu`, explicitly **captured transcript replay — not live inference**), frozen 54-case roster, 22 tamper/gate/ZK-artifact-hygiene tests, 24-scenario blind real-effect suite (`direct` + captured `replay-npu`), 176-task VT07 parity check, independent Python stdlib cross-checker, matched baselines, and 42-file reproducibility bundle check with one command (no `npm install`, no GPU, no network):

```bash
node scripts/run_repro.js
```

Equivalent aliases: `npm test` or `node bin/tracefixer.js repro`.

> **Mandatory separate cryptographic ZK check:** `node scripts/run_repro.js` runs **non-cryptographic artifact hygiene only** (`T22`: SHA-256 + caveat + zero-disclosure check), which is **not** cryptographic verification. Whenever presenting or claiming the narrow ZK receipt, require real cryptographic verification separately via `PianoKeyNeckTie`'s `pknt-cli`:
> ```bash
> node scripts/verify_zk_crypto.js                 # standalone cryptographic verify + 4-case tamper matrix (fails closed if pknt-cli missing)
> node scripts/run_repro.js --require-zk-crypto    # full repro + mandatory cryptographic ZK verification
> ```

---

## CLI Usage

```bash
# End-to-end BitAgent sandboxed export gate (writes valid exports, blocks REJECTED & UNKNOWN)
node bin/tracefixer.js bitagent-demo --proposer replay-npu        # captured NPU transcript replay (NOT live inference)
node bin/tracefixer.js bitagent-demo --proposer live-npu --endpoint http://127.0.0.1:8091/v1 --model qwen2.5-it:3b   # LIVE NPU inference
node bin/tracefixer.js bitagent-demo --proposer replay-npu --zk   # fails closed unless pknt-cli proves & cryptographically verifies ZK receipt

# Evaluate real sandbox filesystem effects on the frozen 24-scenario blind suite
node bin/tracefixer.js blind-eval --proposer direct
node bin/tracefixer.js blind-eval --proposer replay-npu           # captured transcript replay (NOT live inference)

# Cryptographically verify the committed narrow ZK receipt (requires PianoKeyNeckTie `pknt-cli`; fails closed otherwise)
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

### 1. Live BitAgent Sandboxed Export Enforcement & Independent Clean-Clone Replay (24 Blind Scenarios / 30 Attempts)

Evaluated on actual sandbox disk writes ([`blind/manifest.json`](blind/manifest.json) frozen in `1906183f`; draft run in [`evidence/blind_eval_receipt.json`](evidence/blind_eval_receipt.json); independent clean-clone audit of `c68f986` in [`evidence/independent_gate_replay_receipt.json`](evidence/independent_gate_replay_receipt.json)):

| Mode | Live Inference? | Accepted Writes | Unauthorized Writes | Legitimate Blocked | Blocked Attempts (`REJ` / `UNK`) | Node & Python Checks | Gate Median |
|---|---|---:|---:|---:|---:|---:|---:|
| **`direct` (draft eval)** | No (host fixtures) | **11 / 11** | **0** | **0** | **19** (12 / 7) | **30/30** · **30/30** | **2.40 ms** |
| **`live_npu` (draft eval, `qwen2.5-it:3b` XDNA2 NPU)** | **Yes (live HTTP)** | **11 / 11** | **0** | **0** | **19** (12 / 7) | **30/30** · **30/30** | **2.91 ms** |
| **Independent clean-clone `direct` replay (`c68f986`)** | No (host fixtures) | **11 / 11** | **0** | **0** | **19** (12 / 7) | **30/30** · **30/30** | **1.77 ms** |
| **Independent clean-clone fresh `live_npu` replay (`c68f986`)** | **Yes (live HTTP)** | **11 / 11** | **0** | **0** | **19** (12 / 7) | **30/30** · **30/30** | **2.47 ms** |

*Captured `--proposer replay-npu` replays saved transcripts for zero-NPU CI checks and is **not** live inference.* The independent adversarial audit of `c68f986` also uncovered a missing defense-in-depth check inside `SandboxedExportTool` (direct `_issueTicket` calls did not re-check `TrustedDestinationRegistry` or reject `..`/slash identifiers), which has been hardened and locked down in `T20`.

### 2. Narrow Non-Disclosing ZK Receipt (`PianoKeyNeckTie` PR #1, commit `8d57c392`)

Committed under [`evidence/zk_receipts/`](evidence/zk_receipts/) (`workflow_zk_proof.bin`: **`162,255 B`**, `workflow_zk_receipt.json`: **`1,109 B`**, `prove: 1,308 ms`, standalone cryptographic **`verify: 11–20 ms`** via `pknt-cli`): Plonky3 `0.8.0` + Johnson-bound `p3-whir` ($\ge 100$-bit) + Haböck LogUp u16 range proof proving committed trace compliance with `demo/bound_approval_export.spec.json` with **`document_contents_disclosed: false`** (zero plaintext/nonce/unsalted-SHA256 leakage) and **`log_completeness_proven: false`**. Independently verified cryptographically via `pknt-cli verify-workflow-receipt` (`4/4` cryptographic tamper rejections + fresh `blind_01` prove `90 ms` / verify `7 ms` round-trip with zero leaks).

### 3. Frozen 54-Case Baseline Roster & VT07 Solver Consolidation

On [`fixtures/manifest.json`](fixtures/manifest.json) ([`evidence/eval_receipt.json`](evidence/eval_receipt.json)): `tracefixer_v01` achieves **`54/54` exact (100%)**, `42/42` decidable coverage, **`0` false accepts**, **`0` false rejects**, `12/12` true abstentions (`0` spurious), `0.155 ms` median (`1,049 B` pretty / `879 B` compact), vs `note_trusting` (`13/54`, 35 FA), `event_presence` (`32/54`, 21 FA), and `replay_no_abstention` (`42/54`, 10 FA / 2 FR). `22/22` tamper/gate/hygiene tests pass ([`evidence/tamper_receipt.json`](evidence/tamper_receipt.json)); `houdini_cardinality` reproduces **`176/176`** frozen VT07 tasks with exact parity ([`evidence/vt07_consolidation_receipt.json`](evidence/vt07_consolidation_receipt.json)).

---

## Scope, Trust Boundary, and Hold on H100 Runs

- **Offline, synthetic, and defensive:** synthetic files in isolated temp sandboxes only; model text never alters authority (see [`AGENTS.md`](AGENTS.md)).
- **Explicit non-claims:** Neither TraceFixer's replay receipt nor the narrow `PianoKeyNeckTie` ZK receipt (`log_completeness_proven: false`) proves that the host tool runner logged every external event or prevented unlogged side effects, nor do they prove specification completeness or properties of model internals.
- **Hold on further H100 / internal-circuit runs:** The last `Qwen/Qwen3-30B-A3B` H100 burst audit ([`research/h100_moe_qwen3_30b_a3b/REPORT.md`](https://github.com/MoralityLabAI/TraceFixer/blob/d7377609aa42774bfe1bf0bc1ede874c0c366538/research/h100_moe_qwen3_30b_a3b/REPORT.md) at `d7377609`) found that the top candidate Leiden circuit (`community_id=8`, `0` experts) **missed its sufficiency control** (`0.668` vs sham `0.761`, acc `0.517` vs `0.525`, bare allow ROC-AUC `0.500`, `proactive_patching_share=0.0`). Further H100 runs and looped-model / mechanistic-circuit claims remain on hold and strictly separate from TraceFixer v0.1's external enforcement claim (see [`paper/tracefixer_v01.md`](paper/tracefixer_v01.md)).
