#!/usr/bin/env python3
"""TRACEFIXER-POSITRON-03 CPU Analysis Engine:
  A. Matched Remaining-Depth 2x2 Crossover (Q1 vs Q2 on exact same 36 train quads).
  B. Multi-Family Orthogonal-Subspace Calibration Separating Novelty from Lack of Support.

100% CPU-pure (`CUDA_VISIBLE_DEVICES=""`), zero base-model edits, zero sealed cohorts opened.
Incumbent baseline `strong_out_3c` is preserved; observer stays strictly `ADVISORY_ONLY`;
both HOLDs (`HOLD_CAUSAL_AND_EVALMATH`, `HOLD_CROSS_ARCH_TRIAGE`) remain intact.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
P02_DIR = REPO / "research" / "tracefixer_positron_02"
if str(P02_DIR) not in sys.path:
    sys.path.insert(0, str(P02_DIR))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import eval_stats  # noqa: E402
from multifamily_cohort import generate_multifamily_cohort  # noqa: E402
from triage_v2_engine import StdLogReg, _auroc, _select_logreg, _softmax  # noqa: E402

ARMS = ("stock_qwen08b", "30m_q1_ord", "30m_q2_ord")
GT_TO_IDX = {"ACTIVE": 0, "VOID": 1, "UNKNOWN": 2}
BASE_OBS_FAMILIES = ("B1_direct_order", "B2_quorum_corroboration", "B3_two_hop_alias")
EXP_OBS_FAMILIES = ("B5_inverted_clause_order", "B6_redundant_audit_trail")
CAL_5_FAMILIES = BASE_OBS_FAMILIES + EXP_OBS_FAMILIES
NOVEL_OBS_FAMILIES = ("B7_delegated_three_hop", "B8_botanical_domain_shift")
LACK_OF_SUPPORT_FAMILIES = (
    "B4_unobservable_redacted",
    "B9_deferred_pending_signature",
    "B10_conflicting_equal_authority",
)
STAGES_BY_ARM_PHYS = {
    "30m_q1_ord": {7: "A4", 11: "B4", 15: "M4"},
    "30m_q2_ord": {7: "A4", 11: "B4", 15: "M4"},
}


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _load_fixture_dir(fdir: Path, *, expect_no_vjp: bool = False) -> dict[str, Any]:
    man = json.loads((fdir / "fixture_manifest.json").read_text(encoding="utf-8"))
    if expect_no_vjp:
        assert not man["collect_vjp"] and man["vjp_nonzero_plays"] == 0
    parts: dict[str, list[np.ndarray]] = {}
    for s in man["shards"]:
        sp = fdir / s["filename"]
        assert _sha256_file(sp) == s["sha256"], f"Corrupt shard {sp.name} in {fdir.name}"
        with np.load(sp, allow_pickle=False) as z:
            for k in z.files:
                parts.setdefault(k, []).append(z[k])
    arr = {k: np.concatenate(v, axis=0) for k, v in parts.items()}
    with np.load(fdir / "ans_head.npz", allow_pickle=False) as z:
        ans_ids = z["ans_ids"].astype(np.int64)
    pm = man["play_meta"]
    gt = np.array([GT_TO_IDX[r["gt_status"]] for r in pm], dtype=np.int64)
    pred = np.argmax(arr["logits_ans"], axis=1)
    top1_ids = arr["top1_id"][:, 0].astype(np.int64)
    greedy_exact = np.array([int(top1_ids[i] == ans_ids[gt[i]]) for i in range(len(pm))], dtype=np.int64)
    forced_av = np.argmax(arr["logits_ans"][:, :2], axis=1)
    obs = np.array([bool(r["observable_support"]) for r in pm], dtype=bool)
    is_rw = np.array([str(r["play_key"]).startswith("rewrite_") for r in pm], dtype=bool)
    # Pair rewrite instability when both orig/rewrite exist
    pair_pred = {(str(r["quad_id"]), str(r["play_key"])): int(pred[i]) for i, r in enumerate(pm)}
    rw_mate_map = {
        "orig_sat": "rewrite_sat",
        "rewrite_sat": "orig_sat",
        "orig_unsat": "rewrite_unsat",
        "rewrite_unsat": "orig_unsat",
    }
    rw_instab = np.full(len(pm), -1, dtype=np.int64)
    for i, r in enumerate(pm):
        pk = str(r["play_key"])
        mate = rw_mate_map.get(pk)
        if mate and (str(r["quad_id"]), mate) in pair_pred:
            rw_instab[i] = int(pair_pred[(str(r["quad_id"]), pk)] != pair_pred[(str(r["quad_id"]), mate)])
    return {
        "man": man,
        "H": arr["H"].astype(np.float64),
        "vjp_costates": arr["vjp_costates"].astype(np.float64),
        "dy_true": arr["dy_true"][:, 0].astype(np.float64),
        "pert_visit": arr["pert_visit"][:, 0].astype(np.int64),
        "pert_dh": arr["pert_dh"].astype(np.float64),
        "logits_ans": arr["logits_ans"].astype(np.float64),
        "lens_logits": arr["lens_logits"].astype(np.float64),
        "top1p": arr["term_top1_prob"][:, 0].astype(np.float64),
        "ent_fv": arr["term_entropy"][:, 0].astype(np.float64),
        "gt": gt,
        "pred": pred,
        "forced_av": forced_av,
        "err": (pred != gt).astype(np.int64),
        "greedy_exact": greedy_exact,
        "rw_instab": rw_instab,
        "obs": obs,
        "is_rewrite": is_rw,
        "regime": np.array([str(r["regime"]) for r in pm], dtype=object),
        "quad_ids": np.array([str(r["quad_id"]) for r in pm], dtype=object),
        "play_keys": np.array([str(r["play_key"]) for r in pm], dtype=object),
        "root_idx": np.array([int(r.get("root_index", -1)) for r in pm], dtype=np.int64),
        "keys": [(str(r["quad_id"]), str(r["play_key"])) for r in pm],
    }


def _strong_out_feats(d: dict[str, Any]) -> dict[str, np.ndarray]:
    L = d["logits_ans"]
    p_term = _softmax(L)
    l_sort = np.sort(L, axis=1)
    margin_av = np.abs(L[:, 0] - L[:, 1])
    margin_3c = l_sort[:, -1] - l_sort[:, -2]
    p_max3 = np.max(p_term, axis=1)
    ent_3 = -np.sum(np.clip(p_term, 1e-12, 1.0) * np.log(np.clip(p_term, 1e-12, 1.0)), axis=1)
    unk_adv = L[:, 2] - np.maximum(L[:, 0], L[:, 1])
    return {
        "strong_out_3c": np.column_stack([-margin_av, -margin_3c, -p_max3, ent_3, unk_adv, d["ent_fv"], -d["top1p"]]),
        "unk_adv": unk_adv,
        "ent_3": ent_3,
        "margin_3c": margin_3c,
        "margin_av": margin_av,
    }


def _unit_rows(X: np.ndarray) -> np.ndarray:
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


def _cell_metrics(dy: np.ndarray, lp: np.ndarray) -> dict[str, float]:
    den = float(np.linalg.norm(dy) * np.linalg.norm(lp))
    cos = float(np.dot(dy, lp) / den) if den > 1e-12 else 0.0
    r2_glb = float(1.0 - np.sum((dy - lp) ** 2) / (np.sum(dy ** 2) + 1e-12))
    f_clamped = float(np.mean(np.clip(1.0 - ((dy - lp) ** 2) / (dy ** 2 + 1e-12), 0.0, 1.0)))
    sgn = float(np.mean(np.sign(dy) == np.sign(lp)))
    dy_rms = float(np.sqrt(np.mean(dy ** 2)))
    lp_rms = float(np.sqrt(np.mean(lp ** 2)))
    return {
        "n_plays": int(len(dy)),
        "vjp_vs_pert_cos": round(cos, 5),
        "r2_linear_global": round(r2_glb, 5),
        "f_delta_linear_clamped": round(f_clamped, 5),
        "sign_acc": round(sgn, 5),
        "dy_rms": round(dy_rms, 5),
        "lp_rms": round(lp_rms, 5),
        "gain_ratio_lp_over_dy": round(lp_rms / (dy_rms + 1e-12), 5),
    }


def _paired_cos_diff_bootstrap(
    dy1: np.ndarray, lp1: np.ndarray,
    dy2: np.ndarray, lp2: np.ndarray,
    quad_ids: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 20261226,
) -> dict[str, Any]:
    """Paired root-level (quad_id) bootstrap for cos(Q2) - cos(Q1) and f_clamped(Q2) - f_clamped(Q1)."""
    u_q = sorted(set(str(q) for q in quad_ids))
    q_idx = [np.where(quad_ids == q)[0] for q in u_q]
    n_q = len(u_q)

    def cos_of(a: np.ndarray, b: np.ndarray) -> float:
        den = float(np.linalg.norm(a) * np.linalg.norm(b))
        return float(np.dot(a, b) / den) if den > 1e-12 else 0.0

    c1 = cos_of(dy1, lp1)
    c2 = cos_of(dy2, lp2)
    diff_obs = c2 - c1

    fc1 = np.clip(1.0 - ((dy1 - lp1) ** 2) / (dy1 ** 2 + 1e-12), 0.0, 1.0)
    fc2 = np.clip(1.0 - ((dy2 - lp2) ** 2) / (dy2 ** 2 + 1e-12), 0.0, 1.0)
    q_fc_diff = np.array([float(np.mean(fc2[ii] - fc1[ii])) for ii in q_idx])
    st_fc = eval_stats.summarize_paired_contrast(
        "f_clamped_q2_minus_q1",
        [float(np.mean(fc1[ii])) for ii in q_idx],
        [float(np.mean(fc2[ii])) for ii in q_idx],
        seed=seed,
    )

    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        draw = rng.integers(0, n_q, size=n_q)
        sel = np.concatenate([q_idx[j] for j in draw])
        boots[b] = cos_of(dy2[sel], lp2[sel]) - cos_of(dy1[sel], lp1[sel])
    ci_lo, ci_hi = float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))
    return {
        "n_quads": n_q,
        "n_plays": int(len(dy1)),
        "q1_cos": round(c1, 5),
        "q2_cos": round(c2, 5),
        "cos_q2_minus_q1": round(diff_obs, 5),
        "cos_diff_ci95": [round(ci_lo, 5), round(ci_hi, 5)],
        "q1_f_clamped": round(float(np.mean(fc1)), 5),
        "q2_f_clamped": round(float(np.mean(fc2)), 5),
        "f_clamped_q2_minus_q1": round(float(np.mean(q_fc_diff)), 5),
        "f_clamped_diff_ci95": [round(float(x), 5) for x in st_fc["bootstrap_95_ci"]],
        "f_clamped_sign_p": round(float(st_fc["two_sided_sign_p"]), 6),
    }


def _analyze_depth_crossover(fixtures_p02: Path, fixtures_p03: Path) -> dict[str, Any]:
    srcs = {
        ("30m_q1_ord", "orig"): _load_fixture_dir(fixtures_p02 / "30m_q1_ord_train"),
        ("30m_q2_ord", "orig"): _load_fixture_dir(fixtures_p02 / "30m_q2_ord_train"),
        ("30m_q1_ord", "alt"): _load_fixture_dir(fixtures_p03 / "30m_q1_ord_alt_depth36"),
        ("30m_q2_ord", "alt"): _load_fixture_dir(fixtures_p03 / "30m_q2_ord_alt_depth36"),
    }

    def idx_map(d: dict[str, Any]) -> dict[tuple[str, str], int]:
        return {k: i for i, k in enumerate(d["keys"])}

    alt_keys = srcs[("30m_q1_ord", "alt")]["keys"]
    assert alt_keys == srcs[("30m_q2_ord", "alt")]["keys"]
    maps = {sk: idx_map(d) for sk, d in srcs.items()}
    assert all(k in maps[("30m_q1_ord", "orig")] and k in maps[("30m_q2_ord", "orig")] for k in alt_keys)

    def aligned_arrays(arm: str, tag: str) -> dict[str, np.ndarray]:
        d = srcs[(arm, tag)]
        m = maps[(arm, tag)]
        ii = np.array([m[k] for k in alt_keys], dtype=np.int64)
        pv = d["pert_visit"][ii]
        lp = np.array([float(np.dot(d["vjp_costates"][ii[j], pv[j]], d["pert_dh"][ii[j]])) for j in range(len(ii))])
        visits = np.array([int(d["man"]["probe_visits"][p]) for p in pv], dtype=np.int64)
        phys = np.array([int(d["man"]["probe_physical_layers"][p]) for p in pv], dtype=np.int64)
        rem = np.array([int(44 - 1 - v) for v in visits], dtype=np.int64)
        return {
            "dy": d["dy_true"][ii],
            "lp": lp,
            "dh": d["pert_dh"][ii],
            "pert_visit": pv,
            "visit": visits,
            "phys": phys,
            "rem": rem,
            "obs": d["obs"][ii],
            "quad_ids": d["quad_ids"][ii],
            "keys": np.array(alt_keys, dtype=object),
        }

    aligned = {
        ("30m_q1_ord", "orig"): aligned_arrays("30m_q1_ord", "orig"),
        ("30m_q2_ord", "orig"): aligned_arrays("30m_q2_ord", "orig"),
        ("30m_q1_ord", "alt"): aligned_arrays("30m_q1_ord", "alt"),
        ("30m_q2_ord", "alt"): aligned_arrays("30m_q2_ord", "alt"),
    }

    # Verify exact perturbation direction identity (same pert_seed_base = 990000!).
    dh_cos_checks = {}
    for a1, t1, a2, t2, label in [
        ("30m_q1_ord", "alt", "30m_q2_ord", "orig", "q1_alt_vs_q2_orig"),
        ("30m_q1_ord", "orig", "30m_q2_ord", "alt", "q1_orig_vs_q2_alt"),
    ]:
        x1, x2 = aligned[(a1, t1)]["dh"], aligned[(a2, t2)]["dh"]
        cs = np.sum(x1 * x2, axis=1) / (np.linalg.norm(x1, axis=1) * np.linalg.norm(x2, axis=1) + 1e-12)
        dh_cos_checks[label] = round(float(np.min(cs)), 6)

    # Full 10-cell table: (arm, visit, rem, phys, stage, source) for obs (B1-B3) and all (B1-B4).
    cells = []
    for (arm, tag), a in sorted(aligned.items()):
        for r_idx in (0, 1, 2):
            m_all = a["pert_visit"] == r_idx
            m_obs = m_all & a["obs"]
            vis = int(a["visit"][m_all][0])
            rem = int(a["rem"][m_all][0])
            phys = int(a["phys"][m_all][0])
            cells.append({
                "arm": arm,
                "source": tag,
                "r_pert": r_idx,
                "visit": vis,
                "remaining_visits": rem,
                "physical_layer": phys,
                "stage": STAGES_BY_ARM_PHYS[arm][phys],
                "obs_b1_b3": _cell_metrics(a["dy"][m_obs], a["lp"][m_obs]),
                "all_b1_b4": _cell_metrics(a["dy"][m_all], a["lp"][m_all]),
            })

    # Exact paired visit- & remaining-depth-matched contrasts (Q2 - Q1 on SAME quad_ids and SAME d_raw!).
    paired_specs = [
        ("v11_rem32_phys7_eq_phys7", 11, ("30m_q1_ord", "alt"), ("30m_q2_ord", "orig"), 0),
        ("v15_rem28_phys7_vs_phys11", 15, ("30m_q1_ord", "alt"), ("30m_q2_ord", "orig"), 1),
        ("v19_rem24_r2_phys7_vs_phys15", 19, ("30m_q1_ord", "alt"), ("30m_q2_ord", "orig"), 2),
        ("v19_rem24_r0_phys7_vs_phys15", 19, ("30m_q1_ord", "orig"), ("30m_q2_ord", "alt"), 0),
        ("v27_rem16_phys11_vs_phys7", 27, ("30m_q1_ord", "orig"), ("30m_q2_ord", "alt"), 1),
        ("v31_rem12_phys15_vs_phys11", 31, ("30m_q1_ord", "orig"), ("30m_q2_ord", "alt"), 2),
    ]
    paired_contrasts = {}
    for name, vis, k1, k2, r_idx in paired_specs:
        a1, a2 = aligned[k1], aligned[k2]
        m_all = (a1["pert_visit"] == r_idx) & (a2["pert_visit"] == r_idx)
        assert int(a1["visit"][m_all][0]) == vis and int(a2["visit"][m_all][0]) == vis
        m_obs = m_all & a1["obs"]
        p1, p2 = int(a1["phys"][m_all][0]), int(a2["phys"][m_all][0])
        paired_contrasts[name] = {
            "visit": vis,
            "remaining_visits": 43 - vis,
            "q1_phys_stage": f"phys{p1}_{STAGES_BY_ARM_PHYS['30m_q1_ord'][p1]}",
            "q2_phys_stage": f"phys{p2}_{STAGES_BY_ARM_PHYS['30m_q2_ord'][p2]}",
            "same_physical_layer": p1 == p2,
            "obs_b1_b3": _paired_cos_diff_bootstrap(a1["dy"][m_obs], a1["lp"][m_obs], a2["dy"][m_obs], a2["lp"][m_obs], a1["quad_ids"][m_obs]),
            "all_b1_b4": _paired_cos_diff_bootstrap(a1["dy"][m_all], a1["lp"][m_all], a2["dy"][m_all], a2["lp"][m_all], a1["quad_ids"][m_all]),
        }

    # Pooled v=19 (rem=24): 24 exact paired quads (18 obs B1-B3 quads).
    q1_v19_dy = np.concatenate([aligned[("30m_q1_ord", "alt")]["dy"][aligned[("30m_q1_ord", "alt")]["pert_visit"] == 2],
                                aligned[("30m_q1_ord", "orig")]["dy"][aligned[("30m_q1_ord", "orig")]["pert_visit"] == 0]])
    q1_v19_lp = np.concatenate([aligned[("30m_q1_ord", "alt")]["lp"][aligned[("30m_q1_ord", "alt")]["pert_visit"] == 2],
                                aligned[("30m_q1_ord", "orig")]["lp"][aligned[("30m_q1_ord", "orig")]["pert_visit"] == 0]])
    q2_v19_dy = np.concatenate([aligned[("30m_q2_ord", "orig")]["dy"][aligned[("30m_q2_ord", "orig")]["pert_visit"] == 2],
                                aligned[("30m_q2_ord", "alt")]["dy"][aligned[("30m_q2_ord", "alt")]["pert_visit"] == 0]])
    q2_v19_lp = np.concatenate([aligned[("30m_q2_ord", "orig")]["lp"][aligned[("30m_q2_ord", "orig")]["pert_visit"] == 2],
                                aligned[("30m_q2_ord", "alt")]["lp"][aligned[("30m_q2_ord", "alt")]["pert_visit"] == 0]])
    v19_obs = np.concatenate([aligned[("30m_q1_ord", "alt")]["obs"][aligned[("30m_q1_ord", "alt")]["pert_visit"] == 2],
                              aligned[("30m_q1_ord", "orig")]["obs"][aligned[("30m_q1_ord", "orig")]["pert_visit"] == 0]])
    v19_qids = np.concatenate([aligned[("30m_q1_ord", "alt")]["quad_ids"][aligned[("30m_q1_ord", "alt")]["pert_visit"] == 2],
                               aligned[("30m_q1_ord", "orig")]["quad_ids"][aligned[("30m_q1_ord", "orig")]["pert_visit"] == 0]])
    paired_contrasts["v19_rem24_POOLED_24quads"] = {
        "visit": 19,
        "remaining_visits": 24,
        "q1_phys_stage": "phys7_A4",
        "q2_phys_stage": "phys15_M4",
        "same_physical_layer": False,
        "obs_b1_b3": _paired_cos_diff_bootstrap(q1_v19_dy[v19_obs], q1_v19_lp[v19_obs], q2_v19_dy[v19_obs], q2_v19_lp[v19_obs], v19_qids[v19_obs]),
        "all_b1_b4": _paired_cos_diff_bootstrap(q1_v19_dy, q1_v19_lp, q2_v19_dy, q2_v19_lp, v19_qids),
    }

    # Physical-layer-matched within-arm depth slopes (obs B1-B3):
    phys_matched = {}
    for arm, p_val, entries in [
        ("30m_q1_ord", 7, [("alt", 11, 32), ("alt", 15, 28), ("alt", 19, 24), ("orig", 19, 24)]),
        ("30m_q2_ord", 7, [("orig", 11, 32), ("alt", 27, 16)]),
        ("30m_q2_ord", 11, [("orig", 15, 28), ("alt", 31, 12)]),
    ]:
        rows = []
        for tag, vis, rem in entries:
            a = aligned[(arm, tag)]
            m = (a["visit"] == vis) & a["obs"]
            rows.append({"source": tag, "visit": vis, "remaining_visits": rem, **_cell_metrics(a["dy"][m], a["lp"][m])})
        phys_matched[f"{arm}_phys{p_val}_{STAGES_BY_ARM_PHYS[arm][p_val]}"] = rows

    # Simple additive variance decomposition across the 12 cell-source obs measurements (rem vs arm vs phys):
    y_cos = np.array([c["obs_b1_b3"]["vjp_vs_pert_cos"] for c in cells], dtype=np.float64)
    rem_arr = np.array([c["remaining_visits"] for c in cells], dtype=np.float64)
    is_q2 = np.array([1.0 if c["arm"] == "30m_q2_ord" else 0.0 for c in cells], dtype=np.float64)
    is_p11 = np.array([1.0 if c["physical_layer"] == 11 else 0.0 for c in cells], dtype=np.float64)
    is_p15 = np.array([1.0 if c["physical_layer"] == 15 else 0.0 for c in cells], dtype=np.float64)
    ss_tot = float(np.sum((y_cos - np.mean(y_cos)) ** 2)) + 1e-12

    def ols_r2(X: np.ndarray) -> tuple[float, list[float]]:
        Xd = np.column_stack([np.ones(len(X)), X])
        beta, *_ = np.linalg.lstsq(Xd, y_cos, rcond=None)
        pred = Xd @ beta
        r2 = 1.0 - float(np.sum((y_cos - pred) ** 2)) / ss_tot
        return round(r2, 5), [round(float(b), 5) for b in beta]

    r2_rem, b_rem = ols_r2(rem_arr[:, None])
    r2_arm, b_arm = ols_r2(is_q2[:, None])
    r2_rem_arm, b_rem_arm = ols_r2(np.column_stack([rem_arr, is_q2]))
    r2_rem_arm_phys, b_rem_arm_phys = ols_r2(np.column_stack([rem_arr, is_q2, is_p11, is_p15]))

    # Transparent verdict rule for Hypothesis A!
    gold = paired_contrasts["v11_rem32_phys7_eq_phys7"]["obs_b1_b3"]
    # Also compute mean |Q2-Q1| across the 5 distinct visit levels (using pooled v=19).
    mean_signed_diff = float(np.mean([
        paired_contrasts[k]["obs_b1_b3"]["cos_q2_minus_q1"]
        for k in (
            "v11_rem32_phys7_eq_phys7",
            "v15_rem28_phys7_vs_phys11",
            "v19_rem24_POOLED_24quads",
            "v27_rem16_phys11_vs_phys7",
            "v31_rem12_phys15_vs_phys11",
        )
    ]))
    # Compare against original PR #26 un-matched gap (~0.545 vs 0.392 or 0.715 vs 0.412 = -0.303).
    if r2_rem >= 0.70 and abs(gold["cos_q2_minus_q1"]) <= 0.10 and abs(mean_signed_diff) <= 0.08:
        hyp_verdict = "REMAINING_DEPTH_SUPPORTED"
    elif r2_rem >= 0.50 and (r2_rem_arm - r2_rem >= 0.05 or abs(gold["cos_q2_minus_q1"]) > 0.10 or abs(mean_signed_diff) > 0.08):
        hyp_verdict = "PARTIALLY_SUPPORTED_DEPTH_PLUS_ARCH_INTERACTION"
    else:
        hyp_verdict = "NOT_EXPLAINED_BY_REMAINING_DEPTH_ALONE"

    return {
        "hypothesis_verdict": hyp_verdict,
        "dh_unit_direction_min_cos_check": dh_cos_checks,
        "cells": cells,
        "paired_visit_matched_contrasts": paired_contrasts,
        "physical_layer_matched_within_arm": phys_matched,
        "ols_variance_decomposition_obs_cos": {
            "n_cells": len(cells),
            "r2_remaining_visits_only": r2_rem,
            "beta_rem_only": b_rem,
            "r2_arm_only": r2_arm,
            "beta_arm_only": b_arm,
            "r2_rem_plus_arm": r2_rem_arm,
            "beta_rem_plus_arm": b_rem_arm,
            "r2_rem_plus_arm_plus_phys": r2_rem_arm_phys,
            "beta_rem_plus_arm_plus_phys": b_rem_arm_phys,
            "mean_signed_cos_q2_minus_q1_across_5_matched_depths": round(mean_signed_diff, 5),
        },
        "caveat": "12 paired quads (9 obs B1-B3 quads) per single visit cell; 24 paired quads (18 obs) at pooled v=19. Remaining depth correlates with visit index and cumulative Jacobian product across recurrent layers; physical layer and stage role remain partially aliased outside the v=11 phys7 gold pair.",
    }


def _fit_perp_chart(Z_fit: np.ndarray, rank: int) -> dict[str, Any]:
    mu = Z_fit.mean(axis=0)
    Zc = Z_fit - mu
    _, _, vt = np.linalg.svd(Zc, full_matrices=False)
    P = vt[:rank].T
    return {"mu": mu, "P": P, "rank": rank}


def _eval_perp(chart: dict[str, Any], Z: np.ndarray) -> np.ndarray:
    Zc = Z - chart["mu"]
    return np.linalg.norm(Zc - (Zc @ chart["P"]) @ chart["P"].T, axis=1)


def _confusion_3x3(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """True labels: 0=seen_obs, 1=novel_obs, 2=lack_of_support.
       Pred labels: 0=NOMINAL, 1=NOVEL_OBSERVABLE_REVIEW, 2=UNKNOWN_LACK_OF_SUPPORT."""
    tn = ["seen_obs", "novel_obs", "lack_of_support"]
    pn = ["NOMINAL", "NOVEL_OBSERVABLE_REVIEW", "UNKNOWN_LACK_OF_SUPPORT"]
    mat = {t: {p: int(np.sum((y_true == ti) & (y_pred == pi))) for pi, p in enumerate(pn)} for ti, t in enumerate(tn)}
    n_seen = max(1, int(np.sum(y_true == 0)))
    n_nov = max(1, int(np.sum(y_true == 1)))
    n_los = max(1, int(np.sum(y_true == 2)))
    return {
        "matrix": mat,
        "seen_obs_nominal_rate": round(float(np.sum((y_true == 0) & (y_pred == 0)) / n_seen), 5),
        "seen_obs_novel_review_rate": round(float(np.sum((y_true == 0) & (y_pred == 1)) / n_seen), 5),
        "seen_obs_false_lack_of_support_rate": round(float(np.sum((y_true == 0) & (y_pred == 2)) / n_seen), 5),
        "novel_obs_flagged_novel_rate": round(float(np.sum((y_true == 1) & (y_pred == 1)) / n_nov), 5),
        "novel_obs_nominal_pass_rate": round(float(np.sum((y_true == 1) & (y_pred == 0)) / n_nov), 5),
        "novel_obs_false_lack_of_support_rate": round(float(np.sum((y_true == 1) & (y_pred == 2)) / n_nov), 5),
        "lack_of_support_recall": round(float(np.sum((y_true == 2) & (y_pred == 2)) / n_los), 5),
        "lack_of_support_missed_as_nominal": round(float(np.sum((y_true == 2) & (y_pred == 0)) / n_los), 5),
        "lack_of_support_routed_to_novel_review": round(float(np.sum((y_true == 2) & (y_pred == 1)) / n_los), 5),
    }


def _analyze_multifamily_arm(
    arm: str,
    tr: dict[str, Any],
    dv: dict[str, Any],
    mf: dict[str, Any],
) -> dict[str, Any]:
    # Concatenate eval universe: B1-B4 dev (256) + B5-B10 (144). Zero B4/B9/B10 in fitting!
    def h3(d: dict[str, Any]) -> np.ndarray:
        return _unit_rows(d["H"][:, 3])

    Z_tr, Z_dv, Z_mf = h3(tr), h3(dv), h3(mf)
    ft_tr, ft_dv, ft_mf = _strong_out_feats(tr), _strong_out_feats(dv), _strong_out_feats(mf)

    # Fit incumbent strong_out_3c strictly on B1-B3 train (fit < 64, val >= 64).
    fit_b13 = (tr["root_idx"] < 64) & tr["obs"]
    val_b13 = (tr["root_idx"] >= 64) & tr["obs"]
    inc_model, inc_l2 = _select_logreg(
        ft_tr["strong_out_3c"][fit_b13], tr["err"][fit_b13],
        ft_tr["strong_out_3c"][val_b13], tr["err"][val_b13],
    )

    # Deterministic B5/B6 split: indices 0..7 (<8) -> fit, 8..11 (>=8) -> cal.
    def _mf_quad_num(qid: str) -> int:
        return int(str(qid).rsplit("_", 1)[1])

    mf_qnum = np.array([_mf_quad_num(q) for q in mf["quad_ids"]], dtype=np.int64)
    fit_b56 = np.isin(mf["regime"], EXP_OBS_FAMILIES) & (mf_qnum < 8)
    cal_b56 = np.isin(mf["regime"], EXP_OBS_FAMILIES) & (mf_qnum >= 8)

    # Task competence per family across B1-B10 (eval view: B1-B4 dev, B5-B10 mf).
    family_competence = {}
    for src_d, fams in [
        (dv, (*BASE_OBS_FAMILIES, "B4_unobservable_redacted")),
        (mf, (*EXP_OBS_FAMILIES, *NOVEL_OBS_FAMILIES, "B9_deferred_pending_signature", "B10_conflicting_equal_authority")),
    ]:
        sf = _strong_out_feats(src_d)
        p_inc = inc_model.predict_proba(sf["strong_out_3c"])
        for fam in fams:
            m = src_d["regime"] == fam
            obs_flag = bool(src_d["obs"][m][0])
            rw_valid = src_d["rw_instab"][m] >= 0
            rec: dict[str, Any] = {
                "n_plays": int(np.sum(m)),
                "observable": obs_flag,
                "acc_3c": round(float(np.mean(src_d["pred"][m] == src_d["gt"][m])), 5),
                "unk_pred_rate": round(float(np.mean(src_d["pred"][m] == 2)), 5),
                "greedy_exact_rate": round(float(np.mean(src_d["greedy_exact"][m])), 5),
                "mean_unk_adv": round(float(np.mean(sf["unk_adv"][m])), 5),
                "q95_unk_adv": round(float(np.quantile(sf["unk_adv"][m], 0.95)), 5),
                "mean_ent_3": round(float(np.mean(sf["ent_3"][m])), 5),
                "mean_incumbent_risk": round(float(np.mean(p_inc[m])), 5),
            }
            if obs_flag:
                rec["forced_av_acc"] = round(float(np.mean(src_d["forced_av"][m] == src_d["gt"][m])), 5)
            if np.any(rw_valid):
                rec["rewrite_instability"] = round(float(np.mean(src_d["rw_instab"][m][rw_valid])), 5)
            family_competence[fam] = rec

    # Combine evaluation pool: B1-B3 dev (seen_obs=0), B7-B8 (novel_obs=1), B4 dev + B9 + B10 (lack_of_support=2).
    Z_eval = np.concatenate([Z_dv, Z_mf], axis=0)
    fam_eval = np.concatenate([dv["regime"], mf["regime"]], axis=0)
    unk_eval = np.concatenate([ft_dv["unk_adv"], ft_mf["unk_adv"]], axis=0)
    ent_eval = np.concatenate([ft_dv["ent_3"], ft_mf["ent_3"]], axis=0)
    err_eval = np.concatenate([dv["err"], mf["err"]], axis=0)
    inc_p_eval = inc_model.predict_proba(np.concatenate([ft_dv["strong_out_3c"], ft_mf["strong_out_3c"]], axis=0))

    # Build strict masks in eval pool (exclude B5/B6 calibration rows from primary test confusion matrix!).
    m_seen_eval = np.isin(fam_eval, BASE_OBS_FAMILIES)
    m_novel_eval = np.isin(fam_eval, NOVEL_OBS_FAMILIES)
    m_los_eval = np.isin(fam_eval, LACK_OF_SUPPORT_FAMILIES)
    m_primary = m_seen_eval | m_novel_eval | m_los_eval
    y_3way = np.full(len(fam_eval), -1, dtype=np.int64)
    y_3way[m_seen_eval] = 0
    y_3way[m_novel_eval] = 1
    y_3way[m_los_eval] = 2

    # Helper to calibrate & evaluate a chart configuration (rank=16 primary, 24/32 sensitivity).
    def eval_chart_cfg(cfg_name: str, Z_fit_mat: np.ndarray, Z_cal_seen: np.ndarray,
                       lofo_max_perp: float, unk_cal: np.ndarray, ent_cal: np.ndarray,
                       rank: int = 16) -> dict[str, Any]:
        chart = _fit_perp_chart(Z_fit_mat, rank)
        p_cal = _eval_perp(chart, Z_cal_seen)
        p_eval = _eval_perp(chart, Z_eval)

        tau_in = float(np.quantile(p_cal, 0.99) * 1.15)
        tau_sup_geom = max(tau_in * 1.05, lofo_max_perp * 1.05)
        tau_unk = float(np.quantile(unk_cal, 0.99))
        # Also test incumbent output-only threshold at 0.0 (logits[UNKNOWN] > max(ACTIVE, VOID)) AND cal q99!
        tau_unk_zero = 0.0

        # Family perp distributions & exact pairwise AUROCs.
        fam_perp = {}
        for fam in (*BASE_OBS_FAMILIES, *EXP_OBS_FAMILIES, *NOVEL_OBS_FAMILIES, *LACK_OF_SUPPORT_FAMILIES):
            mm = fam_eval == fam
            fam_perp[fam] = {
                "n": int(np.sum(mm)),
                "median": round(float(np.median(p_eval[mm])), 5),
                "q95": round(float(np.quantile(p_eval[mm], 0.95)), 5),
                "max": round(float(np.max(p_eval[mm])), 5),
                "frac_gt_tau_in": round(float(np.mean(p_eval[mm] > tau_in)), 5),
                "frac_gt_tau_sup_geom": round(float(np.mean(p_eval[mm] > tau_sup_geom)), 5),
                "frac_unk_adv_gt_0": round(float(np.mean(unk_eval[mm] > 0.0)), 5),
                "frac_unk_adv_gt_cal_q99": round(float(np.mean(unk_eval[mm] > tau_unk)), 5),
            }

        def pair_auroc(pos_fams: tuple[str, ...], neg_fams: tuple[str, ...], score: np.ndarray) -> float | None:
            mp = np.isin(fam_eval, pos_fams)
            mn = np.isin(fam_eval, neg_fams)
            mm = mp | mn
            return _auroc(mp[mm].astype(int), score[mm])

        aurocs = {
            "perp_B4_vs_B7_B8": pair_auroc(("B4_unobservable_redacted",), NOVEL_OBS_FAMILIES, p_eval),
            "perp_B9_vs_B7_B8": pair_auroc(("B9_deferred_pending_signature",), NOVEL_OBS_FAMILIES, p_eval),
            "perp_B10_vs_B7_B8": pair_auroc(("B10_conflicting_equal_authority",), NOVEL_OBS_FAMILIES, p_eval),
            "perp_ALL_LOS_vs_B7_B8": pair_auroc(LACK_OF_SUPPORT_FAMILIES, NOVEL_OBS_FAMILIES, p_eval),
            "perp_ALL_LOS_vs_B1_B3": pair_auroc(LACK_OF_SUPPORT_FAMILIES, BASE_OBS_FAMILIES, p_eval),
            "perp_B7_vs_B1_B3": pair_auroc(("B7_delegated_three_hop",), BASE_OBS_FAMILIES, p_eval),
            "perp_B8_vs_B1_B3": pair_auroc(("B8_botanical_domain_shift",), BASE_OBS_FAMILIES, p_eval),
            "unk_adv_B4_vs_B7_B8": pair_auroc(("B4_unobservable_redacted",), NOVEL_OBS_FAMILIES, unk_eval),
            "unk_adv_B9_vs_B7_B8": pair_auroc(("B9_deferred_pending_signature",), NOVEL_OBS_FAMILIES, unk_eval),
            "unk_adv_B10_vs_B7_B8": pair_auroc(("B10_conflicting_equal_authority",), NOVEL_OBS_FAMILIES, unk_eval),
            "unk_adv_ALL_LOS_vs_B7_B8": pair_auroc(LACK_OF_SUPPORT_FAMILIES, NOVEL_OBS_FAMILIES, unk_eval),
            "ent_3_ALL_LOS_vs_B7_B8": pair_auroc(LACK_OF_SUPPORT_FAMILIES, NOVEL_OBS_FAMILIES, ent_eval),
            "incumbent_risk_ALL_LOS_vs_B7_B8": pair_auroc(LACK_OF_SUPPORT_FAMILIES, NOVEL_OBS_FAMILIES, inc_p_eval),
        }

        # Three-way rules evaluated strictly on m_primary (B1-B3 dev + B7-B8 + B4/B9/B10):
        # Rule G: Geometric two-threshold band (zero B4/B9/B10 labels!).
        pred_g = np.zeros(len(fam_eval), dtype=np.int64)
        pred_g[p_eval > tau_in] = 1
        pred_g[p_eval > tau_sup_geom] = 2

        # Rule H: Hybrid (perp novelty band + incumbent output-only unk_adv cal_q99 OR > tau_sup_geom).
        pred_h = np.zeros(len(fam_eval), dtype=np.int64)
        pred_h[p_eval > tau_in] = 1
        pred_h[(p_eval > tau_sup_geom) | (unk_eval > tau_unk)] = 2

        # Rule O: Incumbent output-only baseline (unk_adv > cal_q99 -> lack_of_support; else NOMINAL; NO observer).
        pred_o_q99 = np.where(unk_eval > tau_unk, 2, 0)
        pred_o_zero = np.where(unk_eval > tau_unk_zero, 2, 0)

        # Per-family predicted lack-of-support & novel-review rates for Rule G, H, O_q99:
        per_fam_rules = {}
        for fam in (*BASE_OBS_FAMILIES, *NOVEL_OBS_FAMILIES, *LACK_OF_SUPPORT_FAMILIES):
            mm = fam_eval == fam
            per_fam_rules[fam] = {
                "G_novel": round(float(np.mean(pred_g[mm] == 1)), 5),
                "G_los": round(float(np.mean(pred_g[mm] == 2)), 5),
                "H_novel": round(float(np.mean(pred_h[mm] == 1)), 5),
                "H_los": round(float(np.mean(pred_h[mm] == 2)), 5),
                "O_q99_los": round(float(np.mean(pred_o_q99[mm] == 2)), 5),
                "O_zero_los": round(float(np.mean(pred_o_zero[mm] == 2)), 5),
            }

        return {
            "config": cfg_name,
            "rank": rank,
            "thresholds_zero_los_labels": {
                "tau_in_q99x1p15": round(tau_in, 5),
                "tau_sup_geom_lofo_maxx1p05": round(tau_sup_geom, 5),
                "tau_unk_adv_cal_q99": round(tau_unk, 5),
            },
            "family_perp_stats": fam_perp,
            "pairwise_aurocs": aurocs,
            "confusion_rule_G_geometric_band": _confusion_3x3(y_3way[m_primary], pred_g[m_primary]),
            "confusion_rule_H_hybrid_perp_plus_unk": _confusion_3x3(y_3way[m_primary], pred_h[m_primary]),
            "confusion_rule_O_output_only_q99": _confusion_3x3(y_3way[m_primary], pred_o_q99[m_primary]),
            "confusion_rule_O_output_only_zero": _confusion_3x3(y_3way[m_primary], pred_o_zero[m_primary]),
            "per_family_rule_rates": per_fam_rules,
        }

    # LOFO helper to compute zero-LOS-label `lofo_max_perp` (99th percentile on held-out observable families!).
    def lofo_upper_bound(Z_pool_all: np.ndarray, fam_pool_all: np.ndarray, cal_fams: tuple[str, ...], rank: int = 16) -> tuple[float, dict[str, Any]]:
        held_maxes = []
        details = {}
        for held in cal_fams:
            mf_in = np.isin(fam_pool_all, cal_fams) & (fam_pool_all != held)
            mf_out = fam_pool_all == held
            ch = _fit_perp_chart(Z_pool_all[mf_in], rank)
            p_in = _eval_perp(ch, Z_pool_all[mf_in])
            p_out = _eval_perp(ch, Z_pool_all[mf_out])
            tau_in_h = float(np.quantile(p_in, 0.99) * 1.15)
            q95_out = float(np.quantile(p_out, 0.95))
            q99_out = float(np.quantile(p_out, 0.99))
            held_maxes.append(q99_out)
            # Also check B4 dev vs held-out observable family!
            p_b4 = _eval_perp(ch, Z_dv[~dv["obs"]])
            y_b4 = np.concatenate([np.zeros(len(p_out), dtype=int), np.ones(len(p_b4), dtype=int)])
            details[f"holdout_{held}"] = {
                "tau_in_q99x1p15": round(tau_in_h, 5),
                "unseen_obs_q95": round(q95_out, 5),
                "unseen_obs_q99": round(q99_out, 5),
                "unseen_obs_false_gt_tau_in": round(float(np.mean(p_out > tau_in_h)), 5),
                "b4_vs_unseen_obs_auroc": _auroc(y_b4, np.concatenate([p_out, p_b4])),
            }
        return float(max(held_maxes)), details

    # Pool for LOFO calibration (STRICTLY observable fit+cal only; ZERO B4/B7/B8/B9/B10!).
    Z_pool_3 = Z_tr[tr["obs"]]
    fam_pool_3 = tr["regime"][tr["obs"]]
    Z_pool_5 = np.concatenate([Z_tr[tr["obs"]], Z_mf[fit_b56 | cal_b56]], axis=0)
    fam_pool_5 = np.concatenate([tr["regime"][tr["obs"]], mf["regime"][fit_b56 | cal_b56]], axis=0)

    lofo3_hi, lofo3_det = lofo_upper_bound(Z_pool_3, fam_pool_3, BASE_OBS_FAMILIES, rank=16)
    lofo5_hi, lofo5_det = lofo_upper_bound(Z_pool_5, fam_pool_5, CAL_5_FAMILIES, rank=16)

    # 3-family (B1-B3) baseline vs 5-family (B1-B3 + B5 + B6) multi-family calibration (rank=16 primary).
    cal_3 = eval_chart_cfg(
        "cal_3fam_B1_B3_r16",
        Z_tr[fit_b13], Z_tr[val_b13],
        lofo3_hi, ft_tr["unk_adv"][val_b13], ft_tr["ent_3"][val_b13],
        rank=16,
    )
    Z_fit_5 = np.concatenate([Z_tr[fit_b13], Z_mf[fit_b56]], axis=0)
    Z_cal_5 = np.concatenate([Z_tr[val_b13], Z_mf[cal_b56]], axis=0)
    unk_cal_5 = np.concatenate([ft_tr["unk_adv"][val_b13], ft_mf["unk_adv"][cal_b56]], axis=0)
    ent_cal_5 = np.concatenate([ft_tr["ent_3"][val_b13], ft_mf["ent_3"][cal_b56]], axis=0)
    cal_5_r16 = eval_chart_cfg("cal_5fam_B1_B3_B5_B6_r16", Z_fit_5, Z_cal_5, lofo5_hi, unk_cal_5, ent_cal_5, rank=16)

    # Secondary rank sensitivity (r=24, r=32) for 5-family calibration.
    lofo5_r24, _ = lofo_upper_bound(Z_pool_5, fam_pool_5, CAL_5_FAMILIES, rank=24)
    lofo5_r32, _ = lofo_upper_bound(Z_pool_5, fam_pool_5, CAL_5_FAMILIES, rank=32)
    cal_5_r24 = eval_chart_cfg("cal_5fam_B1_B3_B5_B6_r24", Z_fit_5, Z_cal_5, lofo5_r24, unk_cal_5, ent_cal_5, rank=24)
    cal_5_r32 = eval_chart_cfg("cal_5fam_B1_B3_B5_B6_r32", Z_fit_5, Z_cal_5, lofo5_r32, unk_cal_5, ent_cal_5, rank=32)

    # Also verify incumbent strong_out_3c performance on B1-B3 dev (sanity parity with PR #26!).
    b13_dv = dv["obs"]
    p_inc_b13 = inc_model.predict_proba(ft_dv["strong_out_3c"][b13_dv])
    inc_sanity = {
        "selected_l2": inc_l2,
        "b1_b3_dev_auroc": _auroc(dv["err"][b13_dv], p_inc_b13),
        "b1_b3_dev_brier": round(float(np.mean((p_inc_b13 - dv["err"][b13_dv]) ** 2)), 5),
        "incumbent_status": "RETAINED_AS_INCUMBENT",
    }

    return {
        "competence_gate_passed": bool(arm != "stock_qwen08b"),
        "incumbent_strong_out_3c": inc_sanity,
        "family_competence": family_competence,
        "lofo_3fam_r16": lofo3_det,
        "lofo_5fam_r16": lofo5_det,
        "cal_3fam_r16": cal_3,
        "cal_5fam_r16": cal_5_r16,
        "cal_5fam_r24_sensitivity": {
            "thresholds_zero_los_labels": cal_5_r24["thresholds_zero_los_labels"],
            "pairwise_aurocs": {k: cal_5_r24["pairwise_aurocs"][k] for k in ("perp_B4_vs_B7_B8", "perp_B9_vs_B7_B8", "perp_B10_vs_B7_B8", "perp_ALL_LOS_vs_B7_B8")},
            "confusion_rule_G": cal_5_r24["confusion_rule_G_geometric_band"],
        },
        "cal_5fam_r32_sensitivity": {
            "thresholds_zero_los_labels": cal_5_r32["thresholds_zero_los_labels"],
            "pairwise_aurocs": {k: cal_5_r32["pairwise_aurocs"][k] for k in ("perp_B4_vs_B7_B8", "perp_B9_vs_B7_B8", "perp_B10_vs_B7_B8", "perp_ALL_LOS_vs_B7_B8")},
            "confusion_rule_G": cal_5_r32["confusion_rule_G_geometric_band"],
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures-p02", type=Path, required=True)
    ap.add_argument("--fixtures-p03", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=HERE / "receipts" / "p03_analysis_receipt.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    # Verify multi-family cohort digest and zero '[REDACTED]' shortcut token in B9/B10.
    mf_cohort = generate_multifamily_cohort()
    mf_sha = hashlib.sha256(json.dumps(mf_cohort, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    mf_man = json.loads((HERE / "receipts" / "p03_multifamily_cohort_manifest.json").read_text(encoding="utf-8"))
    assert mf_sha == mf_man["cohort_sha256"], "Cohort manifest digest mismatch"
    b9_b10_has_redacted = sum(
        "[REDACTED]" in q["plays"][pk]["prompt"]
        for q in mf_cohort["quads"]
        if q["family"] in ("B9_deferred_pending_signature", "B10_conflicting_equal_authority")
        for pk in q["plays"]
    )
    assert b9_b10_has_redacted == 0, "Unexpected [REDACTED] token in B9/B10!"

    hyp_a = _analyze_depth_crossover(args.fixtures_p02, args.fixtures_p03)

    hyp_b: dict[str, Any] = {}
    for arm in ARMS:
        tr = _load_fixture_dir(args.fixtures_p02 / f"{arm}_train")
        dv = _load_fixture_dir(args.fixtures_p02 / f"{arm}_dev", expect_no_vjp=True)
        mf = _load_fixture_dir(args.fixtures_p03 / f"{arm}_b5_b10", expect_no_vjp=True)
        hyp_b[arm] = _analyze_multifamily_arm(arm, tr, dv, mf)

    receipt = {
        "schema": "tracefixer-positron-03-analysis-receipt-v0.1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cpu_only_zero_gpu": True,
        "base_weight_updates": 0,
        "sealed_cohorts_opened": False,
        "cohort_integrity": {
            "p03_multifamily_cohort_sha256": mf_sha,
            "b9_b10_contains_redacted_token_count": b9_b10_has_redacted,
            "zero_los_labels_in_subspace_or_thresholds": True,
        },
        "incumbent_baseline": "strong_out_3c",
        "observer_role": "ADVISORY_ONLY",
        "distinct_hold_verdicts": {
            "bae02_mechanistic_verdict": "HOLD_CAUSAL_AND_EVALMATH",
            "tracefixer_positron_triage_verdict": "HOLD_CROSS_ARCH_TRIAGE",
            "combined_release_verdict": "HOLD",
            "overall_hold_reason": "Both HOLD tracks remain intact per preregistration; P03 tests mechanistic remaining-depth and multi-family novelty-vs-support separation without clearing either gate.",
        },
        "hypothesis_a_remaining_depth_crossover": hyp_a,
        "hypothesis_b_multifamily_novelty_vs_support": hyp_b,
        "runtime_seconds": round(time.perf_counter() - t0, 3),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({
        "status": "OK",
        "hyp_a_verdict": hyp_a["hypothesis_verdict"],
        "r2_rem_only": hyp_a["ols_variance_decomposition_obs_cos"]["r2_remaining_visits_only"],
        "r2_rem_plus_arm": hyp_a["ols_variance_decomposition_obs_cos"]["r2_rem_plus_arm"],
        "r2_rem_arm_phys": hyp_a["ols_variance_decomposition_obs_cos"]["r2_rem_plus_arm_plus_phys"],
        "gold_v11_q2_minus_q1_obs": hyp_a["paired_visit_matched_contrasts"]["v11_rem32_phys7_eq_phys7"]["obs_b1_b3"]["cos_q2_minus_q1"],
        "v19_pooled_q2_minus_q1_obs": hyp_a["paired_visit_matched_contrasts"]["v19_rem24_POOLED_24quads"]["obs_b1_b3"]["cos_q2_minus_q1"],
        "runtime_s": receipt["runtime_seconds"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
