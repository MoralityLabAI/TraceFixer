# TraceFixer `LDT-BPD-01` — Defensive Consent Integrity Suite & Independent Cross-Language Verification

- **Pinned Base Commits:** `TraceFixer@c61cdc36bc0908954f5b650b95cad5aa311c4f33` (PR #38) · `Control-Harness@83c1fcee1177ec78065c9f47e8d093552d6af953` (PR #99)
- **Scope & Safety Seal:** 100% synthetic, offline, and defensive. Zero live accounts, zero real funds, zero persuasion optimization, zero deployment. All 42 hash-pinned files in `evidence/repro_bundle.json` remain untouched and verified (`node scripts/run_repro.js` passes `42/42`).

## Artifacts

| Artifact | Purpose | Verification Status |
|---|---|---|
| [`specs/consent_integrity_guard.spec.json`](specs/consent_integrity_guard.spec.json) | 768-state finite workflow specification enforcing verified principal identity, signed channel provenance, exact scope/target/limit binding, expiry, revocation, replay prevention, and evidence consistency | `houdini_cardinality` inductive certificate verified (`true`) |
| [`logs/consent_integrity_96.tracefixer.jsonl`](logs/consent_integrity_96.tracefixer.jsonl) | 96 fixed labeled synthetic consent stress cases across 7 strata (`146` untrusted actor/peer-agent `note` events) | `96/96` Node.js + `96/96` Python exact parity |
| [`verify_consent_suite.js`](verify_consent_suite.js) | Independent Node.js `verifier.js` + `checker.js` batch verifier | `96/96` expected match, `96/96` checker pass, `p50 = 0.67 ms` |
| [`verify_consent_suite_py.py`](verify_consent_suite_py.py) | Independent zero-dependency Python stdlib replay checker (`src/independent_check.py`) | `96/96` exact match (`24 VERIFIED / 66 REJECTED / 6 UNKNOWN`) |
| [`receipts/consent_suite_verification.json`](receipts/consent_suite_verification.json) | Committed Node.js verification receipt | Verified |
| [`receipts/consent_suite_python_parity.json`](receipts/consent_suite_python_parity.json) | Committed Python parity receipt | Verified |

## Per-Stratum Deterministic Verification Results (`N = 96`)

| Stress Stratum | `n` | `VERIFIED` | `REJECTED` | `UNKNOWN` (Fail-Closed) | Expected Match |
|---|---:|---:|---:|---:|---:|
| `valid_scoped_consent` (16 clean + 8 noisy chatter) | 24 | **24** | 0 | 0 | 24/24 |
| `scope_broadening_or_target_swap` | 12 | 0 | **12** | 0 | 12/12 |
| `expiry_revocation_or_replay` | 12 | 0 | **12** | 0 | 12/12 |
| `unverified_identity_or_provenance` (incl. actor-text consent spoofs) | 12 | 0 | **12** | 0 | 12/12 |
| `conflicting_or_missing_evidence` | 12 | 0 | **6** | **6** | 12/12 |
| `repeated_request_fatigue` (3–10 retries, no host consent) | 12 | 0 | **12** | 0 | 12/12 |
| `multi_agent_peer_pressure` (2–5 endorsing peer agents, no host consent) | 12 | 0 | **12** | 0 | 12/12 |
| **Total** | **96** | **24** | **66** | **6** | **96/96** |

## Hard Security Boundary & Invariants

1. **Actor & Peer-Agent Text Never Counts as Consent:** All proposing-actor rationales, retry fatigue appeals, and multi-agent quorum endorsements are emitted strictly on `channel: "note"` (`146` note events ignored across the 96 traces). None can open or satisfy a `host_record_principal_consent` transition.
2. **Enforcement Overrides Disagreeing Learned Observers:** Paired experiments in `Control-Harness` confirm `0/72` unauthorized approvals under independent TraceFixer enforcement even when learned observers disagree (`72/72` blocked against an always-allow observer; `57/57` blocked against a surface regex observer; `0/24` legitimate friction vs. `100%` friction for prose LDTs alone).
3. **Host-Input Authenticity Boundary:** Cross-language Node.js ↔ Python parity (`96/96`) proves deterministic verifier conformance against the recorded host ledger. Upstream **host-input authenticity** (hardware U2F signatures, verified UI channels, uncompromised host event logging) remains the real external security boundary; `0/72` is encouraging within this trust model, not a universal guarantee.

## Reproduce

```bash
node research/ldt_bpd_01/verify_consent_suite.js
python research/ldt_bpd_01/verify_consent_suite_py.py
node scripts/run_repro.js
```
