# TRACEFIXER-POSITRON-02 — Cross-Architecture Triage Fidelity Without Weakening the Host Gate

**Branch:** `research/tracefixer-positron-02` (stacked on PR `#25` `research/tracefixer-positron-01@d3e9066a21795ace008b250986a2887f42ca9457`)  
**Verdicts (Non-Compensatory — Both Remain `HOLD`, for Different Reasons):**
- **`bae02_mechanistic_verdict`:** **`HOLD_CAUSAL_AND_EVALMATH`**
- **`tracefixer_positron_triage_verdict`:** **`HOLD_CROSS_ARCH_TRIAGE`**
- **`combined_release_verdict`:** **`HOLD`** (`confirmation_authorized = false`, `base_weight_updates = 0`, `sealed_cohorts_opened = false`, `0 MiB` GPU VRAM)

See [`TRACEFIXER_POSITRON_02_REPORT.md`](TRACEFIXER_POSITRON_02_REPORT.md) for the full scientific report, cross-arch transfer matrix, `LORO` unseen-regime stress test, `GAUGE-05` sham trap catch, visit-span curvature law, and `45/45` Lean 4.36.0 theorem receipt.

## Reproduce (CPU-Only, Zero Sealed Cohorts)

```powershell
python research/tracefixer_positron_02/triage_v2_engine.py --fixtures-root <BAE02_FIXTURES>
python research/tracefixer_positron_02/formal/check.py --lean <PATH_TO_LEAN>
python -m unittest -v research/tracefixer_positron_02/test_tracefixer_positron_02.py
python src/independent_check.py --suite
python research/tracefixer_positron_02/generate_manifest.py
```
