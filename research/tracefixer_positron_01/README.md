# TRACEFIXER-POSITRON-01 — Advisory Causal Observer Qualification & Bounded Assurance

**Branch:** `research/tracefixer-positron-01` (stacked cleanly on `research/tracefixer-v01@c8ee09cb29787030cca4d2fa3748165dc8129635`)  
**Verdict:** **`HOLD_ADVISORY_ONLY`**  
(`observer_role = "ADVISORY_ONLY"`, `observer_only_safety_claims_allowed = false`, `confirmation_authorized = false`, `new_training_executed = false`, `paid_inference_executed = false`, `sealed_cohorts_opened = false`)

Integrates the published **`BAE-02`** results (`MoralityLabAI/BPD@13e2df2dcf7b33b08c1814d07de5fa915332f71e`) into TraceFixer as a **strictly advisory mechanistic diagnostic** with **zero edits** to TraceFixer's deterministic authorization or accounting core (`src/*`, `bin/*`, `demo/*`, `fixtures/*`, `research/veil_trace_07/*` untouched).

## Deliverables

| File | Purpose |
| :--- | :--- |
| [`TRACEFIXER_POSITRON_01_REPORT.md`](TRACEFIXER_POSITRON_01_REPORT.md) | Complete scientific & assurance report, exact commit pins, 4-axis replay, triage results, negative/HOLD verdict |
| [`observer_receipt.py`](observer_receipt.py) | Typed `tracefixer-positron-observer-receipt-v0.1` validator + fail-closed binding via inert `channel: "note"` |
| [`bae02_cpu_replay.py`](bae02_cpu_replay.py) | CPU replay of `BPD@13e2df2d` across 4 distinct axes + read-only dev shard SHA-256 verification |
| [`triage_benchmark.py`](triage_benchmark.py) | Track A (real frozen `Q0/Q1/Q2` dev triage) + Track B (`48` independently adjudicated TraceFixer scenarios) + `20`-case tamper suite |
| [`formal/AdvisoryObserverInvariant.lean`](formal/AdvisoryObserverInvariant.lean) | Lean 4 non-interference, fail-closed validation, and preserved `TraceFixerCore` accounting/rank theorems |
| [`formal/check.py`](formal/check.py) / [`formal/qualification.json`](formal/qualification.json) | Standalone Lean compiler & `#print axioms` audit receipt |
| [`receipts/`](receipts/) | `pins_and_custody.json`, `bae02_replay_receipt.json`, `triage_benchmark_receipt.json`, `tamper_and_invariance_receipt.json` |
| [`test_tracefixer_positron_01.py`](test_tracefixer_positron_01.py) | Unit & contract verification suite |
| [`generate_manifest.py`](generate_manifest.py) / [`SHA256SUMS.txt`](SHA256SUMS.txt) | Hygiene, LF, zero-path/secret scan, and SHA-256 manifest verifier |

## Reproduce (CPU-Only, Zero Training, Zero Network)

```powershell
python research/tracefixer_positron_01/run_tracefixer_positron_01.py --bpd-bae02-dir <BPD_CHECKOUT>/mechinterp/bpd/experiments/bae02 --fixtures-root <BAE02_DEV_FIXTURES>
python research/tracefixer_positron_01/formal/check.py --lean <PATH_TO_LEAN>
python -m unittest -v research/tracefixer_positron_01/test_tracefixer_positron_01.py
python src/independent_check.py --suite
python research/tracefixer_positron_01/generate_manifest.py
```
