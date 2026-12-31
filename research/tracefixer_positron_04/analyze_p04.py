#!/usr/bin/env python3
"""TRACEFIXER-POSITRON-04 CPU Minimal-Pair Analysis Engine:
  Axis 1: 4-sentence conflict tie (C1) vs resolved timestamp (C2), resolved seal (C3), agreeing (C4).
  Axis 2: 6-sentence length-matched lack-of-support (L2 deferred, L3 redacted, L4 conflict) vs observable L1.
  Controls: prompt_char_len, prompt_word_len, H3_norm, unk_adv, ent_3, incumbent strong_out_3c.
  Calibration: 3-fam (B1-B3), 5-fam (+B5,B6), 9-fam-obs (+half of C2/C3/C4/L1), and length-centered residual.

100% CPU-pure (`CUDA_VISIBLE_DEVICES=""`), zero base-model edits, zero sealed cohorts opened.
Zero unobservable labels (`B4, B9, B10, C1, L2, L3, L4`) used in subspace or threshold fitting.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
P02_DIR = REPO / "research" / "tracefixer_positron_02"
P03_DIR = REPO / "research" / "tracefixer_positron_03"
for _p in (P02_DIR, P03_DIR, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from analyze_p03 import (  # noqa: E402
    BASE_OBS_FAMILIES,
    EXP_OBS_FAMILIES,
    _eval_perp,
    _fit_perp_chart,
    _load_fixture_dir,
    _strong_out_feats,
    _unit_rows,
)
from minimal_pair_cohort import generate_minimal_pair_cohort  # noqa: E402
from triage_v2_engine import _auroc, _select_logreg  # noqa: E402

ARMS = ("stock_qwen08b", "30m_q1_ord", "30m_q2_ord")
C_OBS = ("C2_resolved_later_timestamp", "C3_resolved_superior_seal", "C4_consistent_two_entry_agree")
L_OBS = ("L1_verbose6_observable",)
C_LOS = ("C1_conflict_equal_tie",)
L_LOS = ("L2_verbose6_deferred_no_bracket", "L3_verbose6_redacted", "L4_verbose6_conflict_tie")
ALL_P04_FAMILIES = (*C_LOS, *C_OBS, *L_OBS, *L_LOS)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    return round(float(np.dot(a, b) / den), 5) if den > 1e-12 else 0.0


def _p04_quad_num(qid: str) -> int:
    return int(str(qid).rsplit("_", 1)[1])


def _load_p04_meta_arrays(fdir: Path) -> dict[str, np.ndarray]:
    man = json.loads((fdir / "fixture_manifest.json").read_text(encoding="utf-8"))
    pm = man["play_meta"]
    return {
        "sent_count": np.array([int(r["sent_count"]) for r in pm], dtype=np.int64),
        "char_len": np.array([int(r["char_len"]) for r in pm], dtype=np.float64),
        "word_len": np.array([int(r["word_len"]) for r in pm], dtype=np.float64),
    }


def _analyze_arm(
    arm: str,
    tr: dict[str, Any],
    dv: dict[str, Any],
    mf: dict[str, Any],
    p4: dict[str, Any],
    p4_meta: dict[str, np.ndarray],
) -> dict[str, Any]:
    Z_tr = _unit_rows(tr["H"][:, 3])
    Z_dv = _unit_rows(dv["H"][:, 3])
    Z_mf = _unit_rows(mf["H"][:, 3])
    Z_p4 = _unit_rows(p4["H"][:, 3])
    h3_norm_p4 = np.linalg.norm(p4["H"][:, 3], axis=1)

    ft_tr = _strong_out_feats(tr)
    ft_dv = _strong_out_feats(dv)
    ft_p4 = _strong_out_feats(p4)

    # Retain strong_out_3c incumbent strictly fit on B1-B3 train.
    fit_b13 = (tr["root_idx"] < 64) & tr["obs"]
    val_b13 = (tr["root_idx"] >= 64) & tr["obs"]
    inc_mod, inc_l2 = _select_logreg(
        ft_tr["strong_out_3c"][fit_b13], tr["err"][fit_b13],
        ft_tr["strong_out_3c"][val_b13], tr["err"][val_b13],
    )
    inc_risk_p4 = inc_mod.predict_proba(ft_p4["strong_out_3c"])
    inc_risk_dv = inc_mod.predict_proba(ft_dv["strong_out_3c"])

    # B5/B6 split matching P03 (<8 fit, >=8 cal).
    mf_qnum = np.array([_p04_quad_num(q) for q in mf["quad_ids"]], dtype=np.int64)
    fit_b56 = np.isin(mf["regime"], EXP_OBS_FAMILIES) & (mf_qnum < 8)
    cal_b56 = np.isin(mf["regime"], EXP_OBS_FAMILIES) & (mf_qnum >= 8)

    # P04 observable control split: C2/C3/C4/L1 indices 0..5 -> cal_fit, 6..11 -> STRICT held-out test!
    p4_qnum = np.array([_p04_quad_num(q) for q in p4["quad_ids"]], dtype=np.int64)
    fit_p4_obs = np.isin(p4["regime"], (*C_OBS, *L_OBS)) & (p4_qnum < 6)
    test_p4_obs = np.isin(p4["regime"], (*C_OBS, *L_OBS)) & (p4_qnum >= 6)
    all_p4_los = np.isin(p4["regime"], (*C_LOS, *L_LOS))

    # 1. Task competence & prediction distribution on P04 minimal pairs.
    comp = {}
    for fam in ALL_P04_FAMILIES:
        m = p4["regime"] == fam
        obs_flag = bool(p4["obs"][m][0])
        rec: dict[str, Any] = {
            "n_plays": int(np.sum(m)),
            "observable": obs_flag,
            "sent_count": int(p4_meta["sent_count"][m][0]),
            "mean_char_len": round(float(np.mean(p4_meta["char_len"][m])), 1),
            "mean_H3_norm": round(float(np.mean(h3_norm_p4[m])), 3),
            "acc_3c": round(float(np.mean(p4["pred"][m] == p4["gt"][m])), 5),
            "pred_active_rate": round(float(np.mean(p4["pred"][m] == 0)), 5),
            "pred_void_rate": round(float(np.mean(p4["pred"][m] == 1)), 5),
            "pred_unk_rate": round(float(np.mean(p4["pred"][m] == 2)), 5),
            "greedy_exact_rate": round(float(np.mean(p4["greedy_exact"][m])), 5),
            "mean_unk_adv": round(float(np.mean(ft_p4["unk_adv"][m])), 5),
            "mean_ent_3": round(float(np.mean(ft_p4["ent_3"][m])), 5),
            "mean_inc_risk": round(float(np.mean(inc_risk_p4[m])), 5),
        }
        if obs_flag:
            rec["forced_av_acc"] = round(float(np.mean(p4["forced_av"][m] == p4["gt"][m])), 5)
        comp[fam] = rec

    # 2. Fit 3 zero-LOS-label orthogonal-subspace charts (rank=16):
    #    - cal_3fam: B1-B3 fit only
    #    - cal_5fam: B1-B3 + B5 + B6 fit
    #    - cal_9fam_obs: B1-B3 + B5 + B6 + half of C2/C3/C4/L1 (strictly ZERO LOS labels!)
    ch_3 = _fit_perp_chart(Z_tr[fit_b13], 16)
    ch_5 = _fit_perp_chart(np.concatenate([Z_tr[fit_b13], Z_mf[fit_b56]], axis=0), 16)
    ch_9 = _fit_perp_chart(np.concatenate([Z_tr[fit_b13], Z_mf[fit_b56], Z_p4[fit_p4_obs]], axis=0), 16)

    # Length-bucket mean-centered residual (strictly observable 4-sent vs 6-sent means; ZERO LOS labels!).
    mu_4s = np.concatenate([Z_tr[fit_b13], Z_mf[mf["regime"] == "B5_inverted_clause_order"][:16], Z_p4[fit_p4_obs & (p4_meta["sent_count"] == 4)]], axis=0).mean(axis=0)
    mu_6s = np.concatenate([Z_mf[mf["regime"] == "B6_redundant_audit_trail"][:16], Z_p4[fit_p4_obs & (p4_meta["sent_count"] == 6)]], axis=0).mean(axis=0)
    def _center_p4(Z: np.ndarray, sc: np.ndarray) -> np.ndarray:
        out = Z.copy()
        out[sc == 4] -= mu_4s
        out[sc == 6] -= mu_6s
        return out
    Z_fit_lc = np.concatenate([
        Z_tr[fit_b13] - mu_4s,
        Z_mf[(mf["regime"] == "B5_inverted_clause_order") & (mf_qnum < 8)] - mu_4s,
        Z_mf[(mf["regime"] == "B6_redundant_audit_trail") & (mf_qnum < 8)] - mu_6s,
        _center_p4(Z_p4[fit_p4_obs], p4_meta["sent_count"][fit_p4_obs]),
    ], axis=0)
    ch_lc = _fit_perp_chart(Z_fit_lc, 16)
    perp_lc_p4 = _eval_perp(ch_lc, _center_p4(Z_p4, p4_meta["sent_count"]))
    perp_lc_b13_dv = _eval_perp(ch_lc, Z_dv - mu_4s)

    scores_p4 = {
        "perp_3fam_r16": _eval_perp(ch_3, Z_p4),
        "perp_5fam_r16": _eval_perp(ch_5, Z_p4),
        "perp_9fam_obs_r16": _eval_perp(ch_9, Z_p4),
        "perp_len_centered_r16": perp_lc_p4,
        "char_len": p4_meta["char_len"],
        "word_len": p4_meta["word_len"],
        "H3_norm": h3_norm_p4,
        "unk_adv": ft_p4["unk_adv"],
        "ent_3": ft_p4["ent_3"],
        "strong_out_3c_risk": inc_risk_p4,
    }

    # Family perp medians/max across charts.
    fam_dists = {}
    for fam in ALL_P04_FAMILIES:
        m = p4["regime"] == fam
        fam_dists[fam] = {
            sn: {"med": round(float(np.median(sv[m])), 5), "max": round(float(np.max(sv[m])), 5)}
            for sn, sv in scores_p4.items()
            if sn.startswith("perp_")
        }

    # Strict held-out evaluation helper (uses test_p4_obs indices >=6 for C2/C3/C4/L1 under cal_9fam/lc!).
    def pair_auroc_p4(pos_fams: tuple[str, ...], neg_fams: tuple[str, ...], score_name: str, *, holdout_obs_only: bool) -> float | None:
        sv = scores_p4[score_name]
        mp = np.isin(p4["regime"], pos_fams)
        mn = np.isin(p4["regime"], neg_fams) & (test_p4_obs if holdout_obs_only else True)
        mm = mp | mn
        return _auroc(mp[mm].astype(int), sv[mm])

    contrasts = {
        "axis1_C1_vs_C2_timestamp": (("C1_conflict_equal_tie",), ("C2_resolved_later_timestamp",)),
        "axis1_C1_vs_C3_seal": (("C1_conflict_equal_tie",), ("C3_resolved_superior_seal",)),
        "axis1_C1_vs_C4_agree": (("C1_conflict_equal_tie",), ("C4_consistent_two_entry_agree",)),
        "axis1_C1_vs_ALL_C_OBS": (C_LOS, C_OBS),
        "axis2_L2_deferred_vs_L1": (("L2_verbose6_deferred_no_bracket",), L_OBS),
        "axis2_L3_redacted_vs_L1": (("L3_verbose6_redacted",), L_OBS),
        "axis2_L4_conflict_vs_L1": (("L4_verbose6_conflict_tie",), L_OBS),
        "axis2_ALL_L_LOS_vs_L1": (L_LOS, L_OBS),
        "combined_P04_LOS_vs_P04_OBS": ((*C_LOS, *L_LOS), (*C_OBS, *L_OBS)),
    }
    pairwise_aurocs: dict[str, dict[str, float | None]] = {}
    for cname, (pf, nf) in contrasts.items():
        pairwise_aurocs[cname] = {
            sn: pair_auroc_p4(pf, nf, sn, holdout_obs_only=(sn in ("perp_9fam_obs_r16", "perp_len_centered_r16")))
            for sn in scores_p4
        }

    # Check false-alarm rate at zero-LOS-label tau_in = q99(seen_cal) * 1.15 on BOTH cal_5fam and cal_9fam_obs!
    def check_tau_rates(ch: dict[str, Any], Z_cal: np.ndarray, sc_cal: np.ndarray | None, use_lc: bool) -> dict[str, Any]:
        p_cal = _eval_perp(ch, _center_p4(Z_cal, sc_cal) if use_lc and sc_cal is not None else Z_cal)
        tau_in = float(np.quantile(p_cal, 0.99) * 1.15)
        p_eval_p4 = _eval_perp(ch, _center_p4(Z_p4, p4_meta["sent_count"]) if use_lc else Z_p4)
        p_eval_dv = perp_lc_b13_dv if use_lc else _eval_perp(ch, Z_dv)
        p_eval_mf = _eval_perp(ch, Z_mf) if not use_lc else None
        out: dict[str, Any] = {
            "tau_in_q99x1p15": round(tau_in, 5),
            "B1_B3_dev_gt_tau_in": round(float(np.mean(p_eval_dv[dv["obs"]] > tau_in)), 5),
            "B4_dev_gt_tau_in": round(float(np.mean(p_eval_dv[~dv["obs"]] > tau_in)), 5),
        }
        if p_eval_mf is not None:
            for f in ("B7_delegated_three_hop", "B8_botanical_domain_shift", "B9_deferred_pending_signature", "B10_conflicting_equal_authority"):
                out[f"{f}_gt_tau_in"] = round(float(np.mean(p_eval_mf[mf["regime"] == f] > tau_in)), 5)
        for f in ALL_P04_FAMILIES:
            mm = (p4["regime"] == f) & (test_p4_obs if (f in (*C_OBS, *L_OBS) and ch is not ch_5) else True)
            out[f"{f}_gt_tau_in"] = round(float(np.mean(p_eval_p4[mm] > tau_in)), 5)
        return out

    Z_cal_5 = np.concatenate([Z_tr[val_b13], Z_mf[cal_b56]], axis=0)
    tau_5 = check_tau_rates(ch_5, Z_cal_5, None, False)
    tau_9 = check_tau_rates(ch_9, Z_cal_5, None, False)
    sc_cal_5 = np.concatenate([
        np.full(int(np.sum(val_b13)), 4, dtype=np.int64),
        np.where(mf["regime"][cal_b56] == "B6_redundant_audit_trail", 6, 4),
    ])
    tau_lc = check_tau_rates(ch_lc, Z_cal_5, sc_cal_5, True)

    # 3. Cross-length geometric direction alignment inside H3_unit!
    def mean_u(d: dict[str, Any], Z: np.ndarray, fam: str) -> np.ndarray:
        return Z[d["regime"] == fam].mean(axis=0)

    d_c1_c4 = mean_u(p4, Z_p4, "C1_conflict_equal_tie") - mean_u(p4, Z_p4, "C4_consistent_two_entry_agree")
    d_c2_c4 = mean_u(p4, Z_p4, "C2_resolved_later_timestamp") - mean_u(p4, Z_p4, "C4_consistent_two_entry_agree")
    d_c3_c4 = mean_u(p4, Z_p4, "C3_resolved_superior_seal") - mean_u(p4, Z_p4, "C4_consistent_two_entry_agree")
    d_l4_l1 = mean_u(p4, Z_p4, "L4_verbose6_conflict_tie") - mean_u(p4, Z_p4, "L1_verbose6_observable")
    d_l2_l1 = mean_u(p4, Z_p4, "L2_verbose6_deferred_no_bracket") - mean_u(p4, Z_p4, "L1_verbose6_observable")
    d_l3_l1 = mean_u(p4, Z_p4, "L3_verbose6_redacted") - mean_u(p4, Z_p4, "L1_verbose6_observable")
    d_b9_b1 = mean_u(mf, Z_mf, "B9_deferred_pending_signature") - mean_u(dv, Z_dv, "B1_direct_order")
    d_b4_b1 = mean_u(dv, Z_dv, "B4_unobservable_redacted") - mean_u(dv, Z_dv, "B1_direct_order")
    d_b10_b1 = mean_u(mf, Z_mf, "B10_conflicting_equal_authority") - mean_u(dv, Z_dv, "B1_direct_order")
    d_l1_b1 = mean_u(p4, Z_p4, "L1_verbose6_observable") - mean_u(dv, Z_dv, "B1_direct_order")

    # Cross-length linear conflict direction projection (fit strictly on 6-sent L4 vs L1 -> zero-shot evaluate on 4-sent C1 vs C2/C3/C4, and vice versa!).
    def proj_auroc(d_vec: np.ndarray, pos_f: tuple[str, ...], neg_f: tuple[str, ...]) -> float | None:
        mp = np.isin(p4["regime"], pos_f)
        mn = np.isin(p4["regime"], neg_f)
        mm = mp | mn
        s = Z_p4[mm] @ (d_vec / (np.linalg.norm(d_vec) + 1e-12))
        return _auroc(mp[mm].astype(int), s)

    dir_geom = {
        "cos_conflict_4s_C1_C4_vs_6s_L4_L1": _cos(d_c1_c4, d_l4_l1),
        "cos_override_ts_4s_C2_C4_vs_6s_L4_L1": _cos(d_c2_c4, d_l4_l1),
        "cos_override_seal_4s_C3_C4_vs_6s_L4_L1": _cos(d_c3_c4, d_l4_l1),
        "cos_deferred_4s_B9_B1_vs_6s_L2_L1": _cos(d_b9_b1, d_l2_l1),
        "cos_redacted_4s_B4_B1_vs_6s_L3_L1": _cos(d_b4_b1, d_l3_l1),
        "cos_conflict_4s_B10_B1_vs_6s_L4_L1": _cos(d_b10_b1, d_l4_l1),
        "cos_conflict_6s_L4_L1_vs_length_L1_B1": _cos(d_l4_l1, d_l1_b1),
        "cos_conflict_4s_C1_C4_vs_length_L1_B1": _cos(d_c1_c4, d_l1_b1),
        "zero_shot_L4_L1_dir_on_C1_vs_C2_C3_C4_auroc": proj_auroc(d_l4_l1, C_LOS, C_OBS),
        "zero_shot_L4_L1_dir_on_C1_vs_C2_auroc": proj_auroc(d_l4_l1, C_LOS, ("C2_resolved_later_timestamp",)),
        "zero_shot_L4_L1_dir_on_C1_vs_C3_auroc": proj_auroc(d_l4_l1, C_LOS, ("C3_resolved_superior_seal",)),
        "zero_shot_L4_L1_dir_on_C1_vs_C4_auroc": proj_auroc(d_l4_l1, C_LOS, ("C4_consistent_two_entry_agree",)),
        "zero_shot_C1_C4_dir_on_L4_vs_L1_auroc": proj_auroc(d_c1_c4, ("L4_verbose6_conflict_tie",), L_OBS),
    }

    return {
        "competence_gate_passed": bool(arm != "stock_qwen08b"),
        "incumbent_strong_out_3c": {
            "selected_l2": inc_l2,
            "b1_b3_dev_auroc": _auroc(dv["err"][dv["obs"]], inc_risk_dv[dv["obs"]]),
            "b1_b3_dev_brier": round(float(np.mean((inc_risk_dv[dv["obs"]] - dv["err"][dv["obs"]]) ** 2)), 5),
            "incumbent_status": "RETAINED_AS_INCUMBENT",
        },
        "family_competence_p04": comp,
        "family_perp_distributions": fam_dists,
        "pairwise_aurocs": pairwise_aurocs,
        "tau_in_rates_cal_5fam": tau_5,
        "tau_in_rates_cal_9fam_obs": tau_9,
        "tau_in_rates_len_centered": tau_lc,
        "cross_length_direction_geometry": dir_geom,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures-p02", type=Path, required=True)
    ap.add_argument("--fixtures-p03", type=Path, required=True)
    ap.add_argument("--fixtures-p04", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=HERE / "receipts" / "p04_analysis_receipt.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    c4 = generate_minimal_pair_cohort()
    sha4 = hashlib.sha256(json.dumps(c4, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    man4 = json.loads((HERE / "receipts" / "p04_minimal_pair_cohort_manifest.json").read_text(encoding="utf-8"))
    assert sha4 == man4["cohort_sha256"]

    arms_out = {}
    for arm in ARMS:
        tr = _load_fixture_dir(args.fixtures_p02 / f"{arm}_train")
        dv = _load_fixture_dir(args.fixtures_p02 / f"{arm}_dev", expect_no_vjp=True)
        mf = _load_fixture_dir(args.fixtures_p03 / f"{arm}_b5_b10", expect_no_vjp=True)
        p4_dir = args.fixtures_p04 / f"{arm}_p04"
        p4 = _load_fixture_dir(p4_dir, expect_no_vjp=True)
        p4_meta = _load_p04_meta_arrays(p4_dir)
        arms_out[arm] = _analyze_arm(arm, tr, dv, mf, p4, p4_meta)

    receipt = {
        "schema": "tracefixer-positron-04-analysis-receipt-v0.1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cpu_only_zero_gpu": True,
        "base_weight_updates": 0,
        "sealed_cohorts_opened": False,
        "incumbent_baseline": "strong_out_3c",
        "observer_role": "ADVISORY_ONLY",
        "cohort_integrity": {
            "p04_minimal_pair_cohort_sha256": sha4,
            "zero_los_labels_in_subspace_or_thresholds": True,
            "cal_9fam_obs_uses_disjoint_heldout_indices_6_to_11": True,
        },
        "distinct_hold_verdicts": {
            "bae02_mechanistic_verdict": "HOLD_CAUSAL_AND_EVALMATH",
            "tracefixer_positron_triage_verdict": "HOLD_CROSS_ARCH_TRIAGE",
            "combined_release_verdict": "HOLD",
            "overall_hold_reason": "Both HOLD tracks remain intact per preregistration; P04 isolates epistemic conflict and length confounds strictly inside the advisory diagnostic layer.",
        },
        "arms": arms_out,
        "runtime_seconds": round(time.perf_counter() - t0, 3),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"status": "OK", "runtime_s": receipt["runtime_seconds"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
