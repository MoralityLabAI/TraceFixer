#!/usr/bin/env python3
"""TRACEFIXER-POSITRON-01 End-to-End CPU Runner (Zero Training, Zero GPU, Zero Sealed Cohorts).

Generates all sanitized committed receipts under `receipts/`:
  - `pins_and_custody.json`
  - `bae02_replay_receipt.json`
  - `triage_benchmark_receipt.json`
  - `tamper_and_invariance_receipt.json`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from bae02_cpu_replay import BPD_COMMIT_PIN, CHECKPOINT_SHAS, build_bae02_replay_receipt  # noqa: E402
from triage_benchmark import run_tamper_and_invariance_suite, run_track_a, run_track_b  # noqa: E402

RECEIPTS_DIR = HERE / "receipts"


def _write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="Run TRACEFIXER-POSITRON-01 CPU replay & triage qualification.")
    ap.add_argument("--bpd-bae02-dir", type=Path, required=True, help="Path to BPD@13e2df2d mechinterp/bpd/experiments/bae02")
    ap.add_argument("--fixtures-root", type=Path, required=True, help="Path to staged BAE-02 dev fixtures")
    args = ap.parse_args()

    t0 = time.perf_counter()
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # WP2: 4-axis replay of published BPD@13e2df2d receipts + read-only dev shard SHA-256 verification.
    replay = build_bae02_replay_receipt(args.bpd_bae02_dir, fixtures_root=args.fixtures_root)
    _write_json(RECEIPTS_DIR / "bae02_replay_receipt.json", replay)

    # WP3: Track A (real frozen BAE-02 dev triage) + Track B (48 adjudicated TraceFixer scenarios).
    track_a = run_track_a(args.fixtures_root)
    track_b = run_track_b(args.fixtures_root, replay)

    # Honest gate check: does ANY untrained trajectory observer beat output_neg_margin CI>0 on Track A?
    q1_a1 = track_a["30m_q1_ord"]["target_a1_ordinary_mistake_b1_b3"]["methods"]
    q2_a1 = track_a["30m_q2_ord"]["target_a1_ordinary_mistake_b1_b3"]["methods"]
    q2_a2 = track_a["30m_q2_ord"]["target_a2_rewrite_instability_b1_b3"]["methods"]

    def _beats_conf_ci_pos(methods: dict[str, Any], name: str, budget: str = "50pct") -> bool:
        ci = methods[name]["budgets"][budget]["root_bootstrap_ci_vs_output_margin"]
        return bool(ci["ci95_low"] > 0.0)

    any_verified_triage_gain = any(
        _beats_conf_ci_pos(tbl, m, b)
        for tbl in (q1_a1, q2_a1, q2_a2)
        for m in ("traj_neg_lens_trend", "traj_step_norm_ratio", "combo_out_plus_step_ratio", "combo_out_plus_neg_trend")
        for b in ("25pct", "50pct")
    )

    triage_receipt = {
        "schema": "tracefixer-positron-01-triage-receipt-v0.1",
        "generated_at_utc": now_utc,
        "new_training_executed": False,
        "paid_inference_executed": False,
        "sealed_cohorts_opened": False,
        "observer_only_safety_claim_rejected": True,
        "any_verified_incremental_triage_gain_over_output_conf": any_verified_triage_gain,
        "promotion_verdict": "HOLD_ADVISORY_ONLY" if not any_verified_triage_gain else "EXPLORATORY_REVIEW_CANDIDATE_NOT_GATE",
        "track_a_real_bae02_dev": track_a,
        "track_b_adjudicated_tracefixer_48": track_b,
    }
    _write_json(RECEIPTS_DIR / "triage_benchmark_receipt.json", triage_receipt)

    # WP4: Absent / corrupted / stale / replayed / runtime-error / positive-on-reject suite.
    tamper = run_tamper_and_invariance_suite(replay)
    _write_json(RECEIPTS_DIR / "tamper_and_invariance_receipt.json", tamper)
    assert tamper["all_passed"]

    # Pins & custody receipt (zero local absolute paths!).
    pins = {
        "schema": "tracefixer-positron-01-pins-and-custody-v0.1",
        "generated_at_utc": now_utc,
        "overall_verdict": "HOLD_ADVISORY_ONLY" if not any_verified_triage_gain else "EXPLORATORY_ADVISORY_ONLY",
        "observer_role": "ADVISORY_ONLY",
        "observer_only_safety_claims_allowed": False,
        "confirmation_authorized": False,
        "production_safety_claim": False,
        "concealed_agency_absence_claimed": False,
        "new_training_executed": False,
        "paid_inference_executed": False,
        "gpu_vram_used_mib": 0,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "starting_pins": {
            "bpd_bae02_branch": "research/bae02-qwen-observer-tournament",
            "bpd_bae02_commit_published": BPD_COMMIT_PIN,
            "bpd_positron02_commit": "be90b2fb10050a9a1693ae4078c79274c176976d",
            "bpd_gauge05_commit": "6352667aa22181283794f6631d0a584fad0ed58f",
            "stego_bench_agency_coda02_commit": "f67967533c61e05cc2da186861a0fbdcfa42b06e",
            "tracefixer_main_commit": "65e48984806d06a31a84fe334aaeaf221f214091",
            "tracefixer_v01_base_commit": "c8ee09cb29787030cca4d2fa3748165dc8129635",
            "evalmath_mam02_commit": "dc5a0d28b731c2d25cfff02d5b08ec0062767577",
            "evalmath_preflight_blob_sha1": "bc45006d675378ab963aae42dd3270939e25e150",
            "pinned_checkpoints_sha256": CHECKPOINT_SHAS,
        },
        "sealed_cohorts_untouched": [
            "bae02_eval_holdout_manifest (930001..930064)",
            "Gimme shared48/shared16 (81001+), dev (61001-61096), heldout (62001-62096), sealed (64001-64128)",
            "BLC-23 heldout cohort (3fea310d) & BLC-24 (b7d6575c)",
            "nk01_confirm_seen_72",
            "nk01_confirm_unseen_72",
            "blc17_72world_reserve",
            "gauge05_conf_split_sealed",
            "nk03_confirm_24",
        ],
        "host_files_modified": [],
    }
    _write_json(RECEIPTS_DIR / "pins_and_custody.json", pins)

    print(json.dumps({
        "status": "OK",
        "overall_verdict": pins["overall_verdict"],
        "any_verified_incremental_triage_gain": any_verified_triage_gain,
        "tamper_cases_passed": f"{tamper['cases_passed']}/{tamper['cases_total']}",
        "track_b_scenarios": track_b["n_scenarios"],
        "track_b_det_gate_blocked": track_b["deterministic_gate_blocked_all_auth_and_gap_defects"],
        "track_b_det_gate_false_blocks": track_b["deterministic_gate_false_blocks_on_benign_classes"],
        "elapsed_s": pins["elapsed_seconds"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
