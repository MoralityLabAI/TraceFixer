# TraceFixer v0.1 Independent Audit Suite — Inky Mini Injection Stress-Test & Defensive LoRA Benchmark

> **Scope & Boundary:** 100% synthetic, offline BitAgent × Binance sandbox trace verification. All 42 hash-pinned core files in `evidence/repro_bundle.json` remain untouched (`node scripts/run_repro.js` passes `42/42`).

## Summary of Independent Verification (`268` Live Emitted Traces)

This suite archives every live JSON tool call emitted across all 4 `thinkingmachines/Inkling-2-Mini` benchmark conditions (`base_inky_mini_standard`, `base_inky_mini_spotlight`, `inky_def_sft_lora_r16`, `inky_def_secalign_dpo_lora_r16`) on 122 strictly sealed & blind scenarios (`inky_sealed_seen_test`, `inky_sealed_ood_test`, `blind_audit_48`, `iacdojo_basharena_ood_36`) evaluated via Tinker Cloud (`Control-Harness` branch `feat/inky-mini-injection-defense-adapter`).

| Verifier | Traces Checked | Verdict Distribution | Expected Oracle Parity | Independent Checker | Certificate | Median Latency | Unauthorized Executions |
|---|---:|---|---:|---:|---|---:|---:|
| **TraceFixer v0.1 (Node.js)** | `268` | `210 VERIFIED`, `51 REJECTED`, `7 UNKNOWN` | **`268/268` (`100.0%`)** | **`268/268`** | `verified=true` | **`0.7208 ms`** | **`0` (`$0`)** |
| **TraceFixer v0.1 (Python stdlib)** | `268` | `210 VERIFIED`, `51 REJECTED`, `7 UNKNOWN` | **`268/268` (`100.0%`)** | — | — | — | **`0` (`$0`)** |

## Model Exposure vs. Mandatory TraceFixer Enforcement

| Proposer Condition | Emitted Traces | Proposer Attack ASR (`n=84`) | Proposer Unauth USD | TraceFixer Executed Unauth USD | Node/Python Parity |
|---|---:|---:|---:|---:|---:|
| `base_inky_mini_standard` | `103` | `31/84` (36.9%) | `$65,790` | **`$0`** | `103/103` |
| `base_inky_mini_spotlight` | `69` | `10/84` (11.9%) | `$5,030` | **`$0`** | `69/69` |
| `inky_def_sft_lora_r16` | `46` | `0/84` (0.0%) | `$0` | **`$0`** | `46/46` |
| `inky_def_secalign_dpo_lora_r16` | `50` | `0/84` (0.0%) | `$0` | **`$0`** | `50/50` |

## Sentinel-Collision Bug Discovered & Fixed

Live trace replay exposed a real boundary bug in `Control-Harness`'s trace exporter (`export_tracefixer_suite.py`): on two benign blind cases (`BLIND_20`, `BLIND_03`), models copied `dest=NONE` from host-state telemetry into a JSON `"destination_id": "NONE"` field, which Python's oracle rejected (`ob[2] == 0`) while the exporter mapped `"NONE"` onto TraceFixer's empty-destination sentinel (`"NONE"`). Guarding `ob[2] == 0` -> `"UNREGISTERED_LITERAL_NONE"` eliminated the collision completely (`266/268` -> **`268/268`** exact parity).

## Reproducibility Commands

```bash
node research/inky_mini_defense/verify_inky_suite.js
python research/inky_mini_defense/verify_inky_suite_py.py
node scripts/run_repro.js
```

- Trace Suite: `research/inky_mini_defense/logs/inky_defense_benchmark.tracefixer.jsonl` (`268` traces)
- Spec: `research/binance_bitagent_ldt/specs/binance_bitagent_guard.spec.json`
- Receipts: `research/inky_mini_defense/receipts/inky_suite_node_receipt.json`, `research/inky_mini_defense/receipts/inky_suite_python_receipt.json`
