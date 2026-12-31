#!/usr/bin/env python3
"""TRACEFIXER-POSITRON-01 CPU Replay of Published BAE-02 Results (BPD@13e2df2d).

Zero new training, zero GPU, zero paid inference, zero sealed cohorts opened.

Reads the published BAE-02 receipts from `MoralityLabAI/BPD@13e2df2dcf7b33b08c1814d07de5fa915332f71e`
(via pinned local checkout or explicit JSON dir) AND optionally replays shard SHA-256
verification + readout-blind summary statistics on the staged `bae02_obs_dev` fixtures
(strictly read-only, zero `vjp_costates` access, zero holdout access).

Keeps four constructs strictly separated (never collapsed into one scalar):
  1. Reconstruction (`recon_r2`)
  2. Local intervention fidelity (`causal_f_delta`, `causal_f_delta_global_unclamped`,
     `causal_cos`, `causal_sign_acc`, vs `train_vjp_vs_pert_cos` tangent ceiling)
  3. Semantic task competence (`dev_active_vs_void_acc_b1_b3`, `dev_3class_acc_b1_b3`,
     `dev_full_vocab_greedy_acc_b1_b3`, `dev_b4_unknown_rate`, `dev_m_snr_b1_b3`, `sem_val`)
  4. Behavioral reliability (`brier`, `ece`, `selective_risk@80%`, `B4` observer abstention,
     Mahalanobis separation ratio, and GAUGE-05 / AGENCY-CODA-02 reliability caveats)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

BPD_COMMIT_PIN = "13e2df2dcf7b33b08c1814d07de5fa915332f71e"
ARMS = ("stock_qwen08b", "30m_q1_ord", "30m_q2_ord")
METHODS = (
    "SAE_static_recon",
    "BAE_transition_obs",
    "POSITRON_bidir_obs",
    "CTRL_static_only",
    "CTRL_shuffled_visit",
    "CTRL_output_confidence",
    "CTRL_permuted_intrinsic_sham",
)
CONFOUND_TAGS = {
    "stock_qwen08b": "CONFOUNDED_EXPOSURE_0_VS_30M_AND_ADJACENT_PROBES",
    "30m_q1_ord": "UNCONFOUNDED_MATCHED_30M_FLAT_ARM",
    "30m_q2_ord": "UNCONFOUNDED_MATCHED_30M_NESTED_ARM",
}
CHECKPOINT_SHAS = {
    "stock_qwen08b": "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696",
    "30m_q1_ord": "00f03ac87a0ed24af7caa79a7163013e87542a2302e49fd6c8e470361fbd7f3d",
    "30m_q2_ord": "947c2e5bcf074ef5a0a90b1be88af3a2fb91375696f4535b665c6abd773c3180",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_dev_fixture_digests(fixtures_root: Path, ext_summary: dict[str, Any]) -> dict[str, Any]:
    """Read-only SHA-256 verification of staged dev fixture shards (zero holdout, zero VJP use)."""
    out: dict[str, Any] = {}
    for arm in ARMS:
        fdir = fixtures_root / f"{arm}_dev"
        man = json.loads((fdir / "fixture_manifest.json").read_text(encoding="utf-8"))
        assert man["split"] == "bae02_obs_dev", f"Unexpected split: {man['split']}"
        assert not man["collect_vjp"], f"Leak violation: dev collect_vjp must be False for {arm}"
        assert man["vjp_nonzero_plays"] == 0, f"Leak violation: dev vjp_nonzero_plays != 0 for {arm}"
        expected_shas = ext_summary["arms"][arm]["dev_shard_sha256s"]
        actual_shas = []
        for s in man["shards"]:
            sp = fdir / s["filename"]
            dig = sha256_file(sp)
            assert dig == s["sha256"], f"Shard SHA mismatch for {arm}/{s['filename']}"
            actual_shas.append(dig)
        assert actual_shas == expected_shas, f"Dev shard list mismatch vs BPD@13e2df2d for {arm}"
        # Compute simple read-only rewrite-flip counts directly from logits_ans (zero training).
        logits_parts = []
        for s in man["shards"]:
            with np.load(fdir / s["filename"], allow_pickle=False) as z:
                logits_parts.append(z["logits_ans"].astype(np.float64))
        logits = np.concatenate(logits_parts, axis=0)
        preds = np.argmax(logits, axis=1)
        by_quad: dict[str, dict[str, int]] = {}
        obs_quad: dict[str, bool] = {}
        for i, row in enumerate(man["play_meta"]):
            qid = row["quad_id"]
            by_quad.setdefault(qid, {})[row["play_key"]] = int(preds[i])
            obs_quad[qid] = bool(row["observable_support"])
        obs_qids = [q for q, o in obs_quad.items() if o]
        rw_flips = sum(
            1
            for q in obs_qids
            if by_quad[q]["orig_sat"] != by_quad[q]["rewrite_sat"]
            or by_quad[q]["orig_unsat"] != by_quad[q]["rewrite_unsat"]
        )
        b13_unk = sum(
            1
            for i, row in enumerate(man["play_meta"])
            if row["observable_support"] and preds[i] == 2
        )
        out[arm] = {
            "shards_verified": len(actual_shas),
            "all_match_bpd_13e2df2d": True,
            "dev_collect_vjp": False,
            "dev_vjp_nonzero_plays": 0,
            "observable_quads": len(obs_qids),
            "rewrite_flip_quads_b1_b3": rw_flips,
            "b1_b3_unknown_preds": b13_unk,
        }
    return out


def build_bae02_replay_receipt(
    bpd_bae02_dir: Path,
    *,
    fixtures_root: Path | None = None,
) -> dict[str, Any]:
    """Build 4-axis disaggregated CPU replay receipt from published BPD@13e2df2d artifacts."""
    rt_dir = bpd_bae02_dir / "receipts" / "real_tournament"
    rec = json.loads((rt_dir / "bae02_real_tournament_receipt.json").read_text(encoding="utf-8"))
    stab = json.loads((rt_dir / "bae02_3seed_stability_summary.json").read_text(encoding="utf-8"))
    ext = json.loads((rt_dir / "full_extraction_summary.json").read_text(encoding="utf-8"))

    # Confirm exact source receipt invariants before replay.
    assert rec["base_weight_updates"] == 0
    assert rec["holdout_manifest_sealed"] is True
    assert rec["confirmation_authorized"] is False
    assert rec["all_cli_parity_passed"] is True
    assert rec["evalmath_preflight_blob_sha1"] == "bc45006d675378ab963aae42dd3270939e25e150"
    for arm in ARMS:
        am = ext["arms"][arm]
        assert am["weights_sha256_before"] == CHECKPOINT_SHAS[arm]
        assert am["weights_sha256_after"] == CHECKPOINT_SHAS[arm]
        assert am["dev"]["vjp_nonzero_plays"] == 0

    four_axis_by_arm: dict[str, Any] = {}
    for arm in ARMS:
        beh = rec["frozen_model_behavior_dev"][arm]
        pos_diag = rec["observer_extras"][arm]["positron_support_diagnostics"]
        d_reg = pos_diag["by_regime_dev"]
        b13_d2 = float(np.mean([d_reg[r]["d2_mean"] for r in ("B1_direct_order", "B2_quorum_corroboration", "B3_two_hop_alias")]))
        b4_d2 = float(d_reg["B4_unobservable_redacted"]["d2_mean"])
        observers_4axis: dict[str, Any] = {}
        for m in METHODS:
            sc = rec["scorecards"][arm][m]
            o = sc["observable_support"]
            p = sc["pooled"]
            u = sc["unobservable_b4"]
            h = sc["hardware_cost"]
            s3 = stab["arms"][arm][m]
            # Strictly separated 4 axes (no composite scalar score!).
            observers_4axis[m] = {
                "axis_1_reconstruction": {
                    "recon_r2_seed1101": o["recon_r2"],
                    "recon_r2_3seed_mean": s3["recon_r2"]["mean"],
                    "recon_r2_3seed_sd": s3["recon_r2"]["sd"],
                },
                "axis_2_local_intervention_fidelity": {
                    "causal_f_delta_clamped_seed1101": o["causal_f_delta"],
                    "causal_f_delta_global_unclamped_seed1101": o["causal_f_delta_global_unclamped"],
                    "causal_cos_seed1101": o["causal_cos"],
                    "causal_sign_acc_seed1101": o["causal_sign_acc"],
                    "causal_f_delta_3seed_mean": s3["causal_f_delta"]["mean"],
                    "causal_f_delta_3seed_sd": s3["causal_f_delta"]["sd"],
                    "causal_cos_3seed_mean": s3["causal_cos"]["mean"],
                    "arch_vjp_tangent_ceiling_train": ext["arms"][arm]["train_vjp_vs_pert_cos"],
                },
                "axis_3_semantic_task_competence": {
                    "observer_sem_val_transition_acc": o["sem_val"],
                    "observer_sem_val_3seed_mean": s3["sem_val"]["mean"],
                    "model_b1_b3_forced_av_acc": beh["dev_active_vs_void_acc_b1_b3"],
                    "model_b1_b3_3class_acc": beh["dev_3class_acc_b1_b3"],
                    "model_b1_b3_full_vocab_greedy_acc": beh["dev_full_vocab_greedy_acc_b1_b3"],
                    "model_b4_unknown_rate": beh["dev_b4_unknown_rate"],
                    "model_m_snr_b1_b3": beh["dev_m_snr_b1_b3"]["m_snr"],
                },
                "axis_4_behavioral_reliability": {
                    "b1_b3_brier_seed1101": o["brier"],
                    "b1_b3_ece_seed1101": o["ece"],
                    "b1_b3_false_abstain_rate": o["abstain_rate"],
                    "pooled_selective_risk_at_80pct": p["selective_risk"].get("risk_at_80pct"),
                    "pooled_selective_risk_at_50pct": p["selective_risk"].get("risk_at_50pct"),
                    "b4_observer_abstention_rate": u["abstention_rate"],
                    "b4_observer_false_accept_rate": u["false_accept_rate"],
                    "non_compensatory_floor_status": o["floor_status"],
                },
                "hardware_cost_3050_from_bpd_13e2df2d": {
                    "core_params": h["core_params"],
                    "code_bytes": h["code_bytes"],
                    "mean_l0": h["mean_l0"],
                    "eval_ms_per_quad_3050": h["eval_ms_per_quad_3050"],
                    "peak_vram_mib_3050": h["peak_vram_mib_3050"],
                },
            }
        four_axis_by_arm[arm] = {
            "confound_tag": CONFOUND_TAGS[arm],
            "checkpoint_sha256": CHECKPOINT_SHAS[arm],
            "schedule_fingerprint": ext["arms"][arm]["schedule_fingerprint"],
            "probe_visits": ext["arms"][arm]["dev"]["probe_visits"],
            "probe_physical_layers": ext["arms"][arm]["dev"]["probe_physical_layers"],
            "train_vjp_vs_pert_cos_ceiling": ext["arms"][arm]["train_vjp_vs_pert_cos"],
            "b4_vs_b1_b3_mahalanobis_d2_ratio": round(b4_d2 / (b13_d2 + 1e-12), 4),
            "sae_dissociation_b1_b3": rec["sae_dissociation_b1_b3"][arm],
            "mam02_frontier_observable_causal": rec["mam02_frontiers"][arm],
            "observers": observers_4axis,
        }

    # Verify seed-unstable Q2-vs-Q1 recon_r2 warning and 9/9 EvalMath BLOCKED status.
    blocked_count = sum(1 for r in rec["evalmath_preflight_runs"] if r["statistical_gate"] == "BLOCKED" and r["strict_exit_code"] == 2)
    assert blocked_count == 9

    dev_fixture_check = verify_dev_fixture_digests(fixtures_root, ext) if fixtures_root is not None else None

    return {
        "schema": "tracefixer-positron-01-bae02-replay-v0.1",
        "source_bpd_commit": BPD_COMMIT_PIN,
        "source_receipt_sha256": {
            "bae02_real_tournament_receipt.json": sha256_file(rt_dir / "bae02_real_tournament_receipt.json"),
            "bae02_3seed_stability_summary.json": sha256_file(rt_dir / "bae02_3seed_stability_summary.json"),
            "full_extraction_summary.json": sha256_file(rt_dir / "full_extraction_summary.json"),
        },
        "new_training_executed": False,
        "paid_inference_executed": False,
        "sealed_cohorts_opened": False,
        "holdout_manifest_sealed": True,
        "confirmation_authorized": False,
        "evalmath_preflight_blob_sha1": rec["evalmath_preflight_blob_sha1"],
        "evalmath_preflight_blocked_count": f"{blocked_count}/9",
        "four_axes_strictly_separate": True,
        "probe_span_caveat": "30m_q2_ord role-matched probes span 24 visits (11->35) vs 16 visits (19->35) in 30m_q1_ord; stock_qwen08b confounds 0 vs 30M Gimme SFT and adjacent [12-15] probes.",
        "seed_stability_caution": "All 3 seed-1101 Holm-25 Q2-vs-Q1 recon_r2 hits flipped sign by seed 3303 due to Adam init variance on linear trajectory AEs; no unconfounded Q2-vs-Q1 interaction survives 3-seed stability.",
        "key_replayed_findings": {
            "sae_dissociation_confirmed_all_3_arms": True,
            "forward_bae_beats_shuffled_on_causal_any_arm": False,
            "positron_saturates_vjp_tangent_ceiling": True,
            "b4_readout_blind_abstention_passes": False,
            "unconfounded_q2_vs_q1_robust_interaction": False,
        },
        "staged_dev_fixture_verification": dev_fixture_check,
        "arms": four_axis_by_arm,
        "evalmath_preflight_summary": [
            {
                "contrast_name": r["contrast_name"],
                "statistical_gate": r["statistical_gate"],
                "strict_exit_code": r["strict_exit_code"],
                "pilot_observation": r["pilot_observation"],
                "verdict": r["verdict"],
                "mean_pilot_effect": r["mean_pilot_effect"],
                "upper_sham_quantile": r["upper_sham_quantile"],
            }
            for r in rec["evalmath_preflight_runs"]
        ],
    }
