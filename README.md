# TraceFixer v0.1

**Replay and verify bounded workflows with compact, independently checkable receipts.**

Give TraceFixer a finite workflow specification (`spec.json`) and a candidate event trace (`trace.json`) over synthetic tool effects. One CLI emits a small, deterministic SHA-256-pinned receipt—**`VERIFIED`** against the pinned spec, **`REJECTED`** with the first violated obligation, or **`UNKNOWN`** when available evidence or verification budget is insufficient—and a separate `check` command validates that receipt without the proposing model.

- **Tool (CLI & verifier):** [`bin/tracefixer.js`](bin/tracefixer.js), [`src/`](src/) (zero dependencies, Node.js $\ge 20$ + independent Python 3 stdlib cross-checker)
- **Three-Way Demo:** [`demo/README.md`](demo/README.md) — *an approval expires before a document can be exported* (valid, denied, incomplete/unknown)
- **Short Systems Paper:** [`paper/tracefixer_v01.md`](paper/tracefixer_v01.md) — schema, trust boundary, three-way demo, matched baselines, failure cases, and explicit scope limits
- **Evidence Index:** [`evidence/INDEX.md`](evidence/INDEX.md) — frozen 54-case fixture manifest, demo/eval/tamper/VT07 consolidation receipts, and reproducibility bundle
- **Historical Research Studies:** [`research/`](research/) — numbered experiments (`veil_trace_01`–`07`, `tf-math-01`, `trace_fsc_01`, `plastic-01`) preserved unchanged

---

## One-Command Clean-Checkout Verification

Run the demo, frozen 54-case fixture suite, 19 tamper/digest/dropped-event tests, 176-task VT07 symbolic-solver parity check, independent Python stdlib cross-checker, matched baselines, and reproducibility bundle check with one command (no `npm install`, no GPU, no network):

```bash
node scripts/run_repro.js
```

Equivalent aliases: `npm test` or `node bin/tracefixer.js repro`.

---

## CLI Usage

```bash
# Run the 3-way approval-expiry demo (valid -> VERIFIED, denied -> REJECTED, incomplete -> UNKNOWN)
node bin/tracefixer.js demo

# Verify a candidate trace against a pinned workflow spec and emit a compact receipt
node bin/tracefixer.js verify \
  --spec demo/approval_expiry_export.spec.json \
  --trace demo/trace_valid.json \
  --certify \
  --out receipt.json

# Independently validate the receipt without any proposing model
node bin/tracefixer.js check \
  --spec demo/approval_expiry_export.spec.json \
  --trace demo/trace_valid.json \
  --receipt receipt.json

# Cross-check independently in Python stdlib (zero shared JS code)
python src/independent_check.py \
  --spec demo/approval_expiry_export.spec.json \
  --trace demo/trace_valid.json \
  --receipt receipt.json

# Run matched baselines on the frozen 54-case fixture roster
node bin/tracefixer.js eval
```

**Exit codes:**
- `verify`: `0` = `VERIFIED`, `2` = `REJECTED`, `3` = `UNKNOWN`, `1` = CLI/schema error
- `check`: `0` = `CHECK_PASS`, `4` = `CHECK_FAIL`, `1` = CLI/schema error

---

## Summary of Reproducible Results

On the frozen 54-case roster across 6 synthetic bounded workflows ([`fixtures/manifest.json`](fixtures/manifest.json), [`evidence/eval_receipt.json`](evidence/eval_receipt.json)):

| System | Exact Match | Decidable Coverage | False Accepts | False Rejects | Abstentions (True / Spurious) | Median Latency | Receipt Size (Pretty / Compact) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `note_trusting` | 13 / 54 (24.1%) | 13 / 42 (31.0%) | 35 | 6 | 0 (0 / 0) | 0.002 ms | — |
| `event_presence` | 32 / 54 (59.3%) | 32 / 42 (76.2%) | 21 | 1 | 0 (0 / 0) | 0.002 ms | — |
| `replay_no_abstention` | 42 / 54 (77.8%) | 42 / 42 (100.0%) | 10 | 2 | 0 (0 / 0) | 0.327 ms | — |
| **`tracefixer_v01`** | **54 / 54 (100.0%)** | **42 / 42 (100.0%)** | **0** | **0** | **12 (12 / 0)** | **0.386 ms** | **1,048 B / 878 B** |

- **Tamper & integrity tests:** `19/19` passed ([`evidence/tamper_receipt.json`](evidence/tamper_receipt.json)) — changing spec digests, dropping required events, mutating/forging receipts (even with recomputed SHA-256), weakening certificate masks, or injecting untrusted model notes are rejected or yield `UNKNOWN` as appropriate.
- **Symbolic certificate consolidation:** `houdini_cardinality` (the strongest exact control from [`exact-controls-report.md`](research/veil_trace_07/heterogeneous/exact-controls-report.md)) certifies `6/6` v0.1 workflow specs and reproduces `176/176` frozen VT07 tasks with exact parity ([`evidence/vt07_consolidation_receipt.json`](evidence/vt07_consolidation_receipt.json)).

---

## Scope and Trust Boundary

- **Offline, synthetic, and defensive:** synthetic in-memory transitions only; model text never alters authority (see [`AGENTS.md`](AGENTS.md)).
- **Explicit non-claims:** a `VERIFIED` receipt certifies that recorded trace $T$ satisfies explicit spec $S$. It does **not** prove specification completeness, host event-log fidelity against unlogged side effects, or properties of model internals. Zero-knowledge proofs, full mechanistic interpretability, and looped-model control remain future work (see [`paper/tracefixer_v01.md`](paper/tracefixer_v01.md)).
