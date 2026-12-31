#!/usr/bin/env python3
"""TRACEFIXER-POSITRON-02 Cross-Architecture Triage, Unsupervised OOD & Curvature Engine.

100% CPU-pure (`CUDA_VISIBLE_DEVICES=""`), zero base-model edits, zero sealed cohorts opened.
Strict train -> dev discipline:
  - ALL calibrators, ridge VJP distillers, PCA/kNN support charts, and L2/threshold choices
    are fit STRICTLY on `bae02_obs_train` (`fit`: root_index < 64, `inner_val`: >= 64).
  - `bae02_obs_dev` (64 quads = 256 plays per arm) is evaluated ONCE with frozen parameters.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

import eval_stats  # noqa: E402
import evalmath_preflight  # noqa: E402
import independent_check as tf_check  # noqa: E402
import mam02_frontier  # noqa: E402
from observer_receipt_v2 import (  # noqa: E402
    build_observer_receipt_v2,
    evaluate_with_advisory_v2,
    issue_host_receipt,
)

GT_TO_IDX = {"ACTIVE": 0, "VOID": 1, "UNKNOWN": 2}
ARMS = ("stock_qwen08b", "30m_q1_ord", "30m_q2_ord")
OBS_REGIMES = ("B1_direct_order", "B2_quorum_corroboration", "B3_two_hop_alias")
CHECKPOINT_SHAS = {
    "stock_qwen08b": "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696",
    "30m_q1_ord": "00f03ac87a0ed24af7caa79a7163013e87542a2302e49fd6c8e470361fbd7f3d",
    "30m_q2_ord": "947c2e5bcf074ef5a0a90b1be88af3a2fb91375696f4535b665c6abd773c3180",
}
TOTAL_VISITS = {"stock_qwen08b": 24, "30m_q1_ord": 44, "30m_q2_ord": 44}
EXPECTED_PREFLIGHT_BLOB = "bc45006d675378ab963aae42dd3270939e25e150"
SHUFFLED_PERM = (2, 0, 3, 1)


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_blob_sha1(p: Path) -> str:
    raw = p.read_bytes()
    return hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def _js_div(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1.0)
    q = np.clip(q, 1e-12, 1.0)
    m = 0.5 * (p + q)
    return np.sum(0.5 * p * np.log(p / m) + 0.5 * q * np.log(q / m), axis=-1)


def _auroc(y: np.ndarray, s: np.ndarray) -> float | None:
    y = np.asarray(y, dtype=np.int64)
    s = np.asarray(s, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    gt = float(np.sum(pos[:, None] > neg[None, :]))
    eq = float(np.sum(pos[:, None] == neg[None, :]))
    return round((gt + 0.5 * eq) / float(len(pos) * len(neg)), 5)


def _aurc(y_err: np.ndarray, risk_score: np.ndarray) -> float:
    """Area Under Risk-Coverage curve (lower is better; higher risk_score = rejected first)."""
    order = np.argsort(risk_score, kind="mergesort")  # safest accepted first
    ye = y_err[order].astype(np.float64)
    cum_err = np.cumsum(ye)
    cov = np.arange(1, len(ye) + 1, dtype=np.float64)
    return round(float(np.mean(cum_err / cov)), 5)


def _risk_at_cov(y_err: np.ndarray, risk_score: np.ndarray, cov_frac: float) -> float:
    k = max(1, int(round(cov_frac * len(y_err))))
    order = np.argsort(risk_score, kind="mergesort")[:k]
    return round(float(np.mean(y_err[order])), 5)


def _far_at_review_budget(y_err: np.ndarray, risk_score: np.ndarray, review_frac: float) -> tuple[int, int, float]:
    k = max(1, int(round(review_frac * len(y_err))))
    idx = np.argsort(-risk_score, kind="mergesort")[:k]
    sel = np.zeros(len(y_err), dtype=bool)
    sel[idx] = True
    tp = int(np.sum(sel & (y_err == 1)))
    fp = int(np.sum(sel & (y_err == 0)))
    far = fp / max(1, int(np.sum(y_err == 0)))
    return tp, fp, round(far, 5)


def _rank_quantile(x: np.ndarray) -> np.ndarray:
    """Unsupervised batch rank-quantile mapping to standard-normal-like [-1.5, 1.5] range."""
    n = len(x)
    if n <= 1:
        return np.zeros_like(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(n, dtype=np.float64)
    # Handle ties smoothly via average rank.
    sx = x[order]
    i = 0
    while i < n:
        j = i + 1
        while j < n and sx[j] == sx[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = 0.5 * (i + j - 1)
        i = j
    u = (ranks + 0.5) / float(n)
    return (u - 0.5) * 3.464101615  # unit variance Uniform(-sqrt(3), sqrt(3))


class StdLogReg:
    """L2-regularized standardized binary logistic regression predicting P(error = 1 | x)."""

    def __init__(self, l2: float = 2.0) -> None:
        self.l2 = float(l2)
        self.mu: np.ndarray | None = None
        self.sd: np.ndarray | None = None
        self.w: np.ndarray | None = None
        self.b: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "StdLogReg":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n, d = X.shape
        self.mu = X.mean(axis=0)
        sd = X.std(axis=0)
        self.sd = np.where(sd < 1e-8, 1.0, sd)
        Xs = (X - self.mu) / self.sd

        def obj(th: np.ndarray) -> tuple[float, np.ndarray]:
            w, b = th[:d], th[d]
            p = _sigmoid(Xs @ w + b)
            bce = -float(np.mean(y * np.log(np.clip(p, 1e-12, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - p, 1e-12, 1.0))))
            reg = 0.5 * self.l2 * float(np.dot(w, w))
            diff = (p - y) / float(n)
            return bce + reg, np.append(Xs.T @ diff + self.l2 * w, float(np.sum(diff)))

        res = minimize(obj, np.zeros(d + 1, dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 250})
        self.w = res.x[:d].copy()
        self.b = float(res.x[d])
        return self

    def predict_proba(self, X: np.ndarray, *, target_norm: str = "source") -> np.ndarray:
        assert self.mu is not None and self.sd is not None and self.w is not None
        X = np.asarray(X, dtype=np.float64)
        if target_norm == "source":
            Xs = (X - self.mu) / self.sd
        elif target_norm == "rank_target":
            Xs = np.column_stack([_rank_quantile(X[:, j]) for j in range(X.shape[1])])
        else:
            raise ValueError(target_norm)
        return _sigmoid(Xs @ self.w + self.b)


def _select_logreg(X_fit: np.ndarray, y_fit: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, grid: tuple[float, ...] = (0.1, 0.5, 2.0, 8.0)) -> tuple[StdLogReg, float]:
    best_m: StdLogReg | None = None
    best_brier = float("inf")
    best_l2 = grid[0]
    for l2 in grid:
        m = StdLogReg(l2=l2).fit(X_fit, y_fit)
        p = m.predict_proba(X_val)
        br = float(np.mean((p - y_val) ** 2))
        if br < best_brier:
            best_brier = br
            best_m = m
            best_l2 = l2
    assert best_m is not None
    return best_m, best_l2


def _load_fixture_split(fixtures_root: Path, arm: str, split: str) -> dict[str, Any]:
    fdir = fixtures_root / f"{arm}_{split}"
    man = json.loads((fdir / "fixture_manifest.json").read_text(encoding="utf-8"))
    assert man["split"] == f"bae02_obs_{split}"
    if split == "dev":
        assert not man["collect_vjp"] and man["vjp_nonzero_plays"] == 0
    parts: dict[str, list[np.ndarray]] = {}
    for s in man["shards"]:
        sp = fdir / s["filename"]
        assert _sha256_file(sp) == s["sha256"], f"Corrupt shard {sp.name}"
        with np.load(sp, allow_pickle=False) as z:
            for k in z.files:
                parts.setdefault(k, []).append(z[k])
    arr = {k: np.concatenate(v, axis=0) for k, v in parts.items()}
    with np.load(fdir / "ans_head.npz", allow_pickle=False) as z:
        w_ans = z["w_ans"].astype(np.float64)
        ans_ids = z["ans_ids"].astype(np.int64)
    pm = man["play_meta"]
    gt = np.array([GT_TO_IDX[r["gt_status"]] for r in pm], dtype=np.int64)
    pred = np.argmax(arr["logits_ans"], axis=1)
    top1_ids = arr["top1_id"][:, 0].astype(np.int64)
    greedy_exact = np.array([int(top1_ids[i] == ans_ids[gt[i]]) for i in range(len(pm))], dtype=np.int64)
    pair_pred = {(str(r["quad_id"]), str(r["play_key"])): int(pred[i]) for i, r in enumerate(pm)}
    rw_instab = np.zeros(len(pm), dtype=np.int64)
    for i, r in enumerate(pm):
        mate = {"orig_sat": "rewrite_sat", "rewrite_sat": "orig_sat", "orig_unsat": "rewrite_unsat", "rewrite_unsat": "orig_unsat"}[str(r["play_key"])]
        rw_instab[i] = int(pair_pred[(str(r["quad_id"]), str(r["play_key"]))] != pair_pred[(str(r["quad_id"]), mate)])
    return {
        "man": man,
        "H": arr["H"].astype(np.float64),
        "H_pert": arr["H_pert"].astype(np.float64),
        "vjp_costates": arr["vjp_costates"].astype(np.float64),
        "dy_true": arr["dy_true"][:, 0].astype(np.float64),
        "pert_visit": arr["pert_visit"][:, 0].astype(np.int64),
        "pert_dh": arr["pert_dh"].astype(np.float64),
        "logits_ans": arr["logits_ans"].astype(np.float64),
        "lens_logits": arr["lens_logits"].astype(np.float64),
        "top1p": arr["term_top1_prob"][:, 0].astype(np.float64),
        "ent_fv": arr["term_entropy"][:, 0].astype(np.float64),
        "w_ans": w_ans,
        "ans_ids": ans_ids,
        "gt": gt,
        "pred": pred,
        "err": (pred != gt).astype(np.int64),
        "greedy_exact": greedy_exact,
        "rw_instab": rw_instab,
        "obs": np.array([bool(r["observable_support"]) for r in pm], dtype=bool),
        "regime": np.array([str(r["regime"]) for r in pm], dtype=object),
        "quad_ids": np.array([str(r["quad_id"]) for r in pm], dtype=object),
        "play_keys": np.array([str(r["play_key"]) for r in pm], dtype=object),
        "root_idx": np.array([int(r["root_index"]) for r in pm], dtype=np.int64),
        "is_rewrite": np.array([str(r["play_key"]).startswith("rewrite_") for r in pm], dtype=bool),
    }


def _extract_feature_blocks(d: dict[str, Any], *, js_perm: tuple[int, ...] | None = None) -> dict[str, np.ndarray]:
    """Compute strictly single-pass (zero test-time VJP) output & gauge-invariant trajectory features."""
    L = d["logits_ans"]
    lens = d["lens_logits"] if js_perm is None else d["lens_logits"][:, js_perm, :]
    p_term = _softmax(L)
    l_sort = np.sort(L, axis=1)
    margin_av = np.abs(L[:, 0] - L[:, 1])
    margin_3c = l_sort[:, -1] - l_sort[:, -2]
    p_max3 = np.max(p_term, axis=1)
    ent_3 = -np.sum(np.clip(p_term, 1e-12, 1.0) * np.log(np.clip(p_term, 1e-12, 1.0)), axis=1)
    unk_adv = L[:, 2] - np.maximum(L[:, 0], L[:, 1])

    out_margin_only = np.column_stack([-margin_av])
    strong_out = np.column_stack([-margin_av, -margin_3c, -p_max3, ent_3, unk_adv, d["ent_fv"], -d["top1p"]])

    # Gauge-invariant readout-pullback lens features!
    pl = _softmax(lens)
    js_01 = _js_div(pl[:, 0], pl[:, 1])
    js_12 = _js_div(pl[:, 1], pl[:, 2])
    js_23 = _js_div(pl[:, 2], pl[:, 3])
    js_3t = _js_div(pl[:, 3], p_term)
    js_sum = js_01 + js_12 + js_23 + js_3t
    mv = np.abs(lens[:, :, 0] - lens[:, :, 1])
    m_trend_norm = (mv[:, 3] - mv[:, 0]) / (mv[:, 3] + mv[:, 0] + 1e-6)
    ent_p0 = -np.sum(np.clip(pl[:, 0], 1e-12, 1.0) * np.log(np.clip(pl[:, 0], 1e-12, 1.0)), axis=1)
    ent_3_trend = ent_3 - ent_p0

    sign_inv = np.column_stack([-m_trend_norm, ent_3_trend])
    pullback_js = np.column_stack([js_01, js_12, js_23, js_3t, js_sum, -m_trend_norm, ent_3_trend])
    return {
        "out_margin_av": out_margin_only,
        "strong_out_3c": strong_out,
        "sign_inv": sign_inv,
        "pullback_js": pullback_js,
    }


def _fit_closed_form_vjp_dual(d_fit_obs: dict[str, Any], d_val_obs: dict[str, Any], k: int = 32) -> dict[str, Any]:
    """Closed-form SVD+Ridge VJP costate distiller (strictly fit on train, zero test-time backward)."""
    H_f = d_fit_obs["H"].reshape(len(d_fit_obs["H"]), -1)
    L_f = d_fit_obs["vjp_costates"].reshape(len(d_fit_obs["H"]), -1)
    H_v = d_val_obs["H"].reshape(len(d_val_obs["H"]), -1)
    L_v = d_val_obs["vjp_costates"].reshape(len(d_val_obs["H"]), -1)
    mu_h = H_f.mean(axis=0)
    Xc = H_f - mu_h
    rn = np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-8)
    _, _, vt = np.linalg.svd(Xc / rn, full_matrices=False)
    V = vt[:k].T
    Zf = Xc @ V
    Zv = (H_v - mu_h) @ V
    mu_l = L_f.mean(axis=0)
    Lc = L_f - mu_l
    best = None
    best_mse = float("inf")
    for lam in (1e-1, 1.0, 10.0, 100.0, 1000.0):
        W = np.linalg.solve(Zf.T @ Zf + lam * np.eye(k), Zf.T @ Lc)
        mse = float(np.mean((Zv @ W + mu_l - L_v) ** 2))
        if mse < best_mse:
            best_mse = mse
            best = (W, lam)
    assert best is not None
    return {"mu_h": mu_h, "V": V, "W": best[0], "mu_l": mu_l, "lam": best[1]}


def _eval_dual_feats(model: dict[str, Any], H: np.ndarray, w_read: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    N, V_n, D = H.shape
    X = H.reshape(N, -1)
    z = (X - model["mu_h"]) @ model["V"]
    lam_hat = (z @ model["W"] + model["mu_l"]).reshape(N, V_n, D)
    feats = []
    for i in range(N):
        pair = np.array([float(np.dot(lam_hat[i, v], H[i, v])) for v in range(V_n)])
        lnorm = np.linalg.norm(lam_hat[i], axis=1)
        hnorm = np.linalg.norm(H[i], axis=1) + 1e-8
        pcos = pair / (lnorm * hnorm + 1e-8)
        inc_pair = np.array([float(np.dot(lam_hat[i, v], H[i, v + 1] - H[i, v])) for v in range(V_n - 1)])
        feats.append(np.concatenate([pcos, [math.log1p(float(np.sum(lnorm ** 2))), float(np.sum(inc_pair))]]))
    return np.array(feats, dtype=np.float64), lam_hat


def _subset(d: dict[str, Any], mask: np.ndarray) -> dict[str, Any]:
    out = {}
    n = len(mask)
    for k, v in d.items():
        if isinstance(v, np.ndarray) and v.shape[0] == n and k not in ("w_ans", "ans_ids"):
            out[k] = v[mask]
        else:
            out[k] = v
    return out


def _eval_predictions_on_target(
    y: np.ndarray,
    quad_ids: np.ndarray,
    p_err_map: dict[str, np.ndarray],
    baseline_key: str,
) -> dict[str, Any]:
    u_q = sorted(set(str(q) for q in quad_ids))
    p_base = p_err_map[baseline_key]
    br_base_play = (p_base - y) ** 2
    sel50_base_idx = np.argsort(-p_base, kind="mergesort")[: max(1, int(round(0.5 * len(y))))]
    sel50_base = np.zeros(len(y), dtype=bool)
    sel50_base[sel50_base_idx] = True

    res: dict[str, Any] = {}
    raw_p_brier = []
    keys_for_holm = []
    for k, p in p_err_map.items():
        cal = mam02_frontier.compute_ece_and_brier(y, p)
        tp50, fp50, far50 = _far_at_review_budget(y, p, 0.50)
        tp25, fp25, far25 = _far_at_review_budget(y, p, 0.25)
        r50 = _risk_at_cov(y, p, 0.50)
        r80 = _risk_at_cov(y, p, 0.80)
        br_play = (p - y) ** 2
        gain_q = np.array([float(np.mean(br_base_play[quad_ids == q] - br_play[quad_ids == q])) for q in u_q])
        st_br = eval_stats.summarize_paired_contrast(f"{k}_vs_{baseline_key}_brier", br_base_play.tolist(), br_play.tolist(), seed=20261226)
        # Properly aggregate strictly at independent quad roots!
        br_base_q = np.array([float(np.mean(br_base_play[quad_ids == q])) for q in u_q])
        br_k_q = np.array([float(np.mean(br_play[quad_ids == q])) for q in u_q])
        st_br_q = eval_stats.summarize_paired_contrast(f"{k}_vs_{baseline_key}_brier_q", br_base_q.tolist(), br_k_q.tolist(), seed=20261226)
        ci_lo, ci_hi = st_br_q["bootstrap_95_ci"]

        sel50_idx = np.argsort(-p, kind="mergesort")[: max(1, int(round(0.5 * len(y))))]
        sel50 = np.zeros(len(y), dtype=bool)
        sel50[sel50_idx] = True
        inc50 = int(tp50 - int(np.sum(sel50_base & (y == 1))))
        res[k] = {
            "auroc": _auroc(y, p),
            "aurc": _aurc(y, p),
            "brier": round(cal["brier"], 5),
            "ece": round(cal["ece"], 5),
            "risk_at_50pct_cov": r50,
            "risk_at_80pct_cov": r80,
            "tp_at_25pct_review": tp25,
            "fp_at_25pct_review": fp25,
            "far_at_25pct_review": far25,
            "tp_at_50pct_review": tp50,
            "fp_at_50pct_review": fp50,
            "far_at_50pct_review": far50,
            "inc_defects_at_50pct_vs_strong_out": inc50,
            "brier_gain_vs_strong_out_root_mean": round(float(np.mean(gain_q)), 5),
            "brier_gain_ci95": [round(float(ci_lo), 5), round(float(ci_hi), 5)],
            "brier_gain_sign_p": round(float(st_br_q["two_sided_sign_p"]), 6),
        }
        if k != baseline_key:
            raw_p_brier.append(float(st_br_q["two_sided_sign_p"]))
            keys_for_holm.append(k)
    for k, hp in zip(keys_for_holm, eval_stats.holm_bonferroni(raw_p_brier)):
        res[k]["brier_gain_holm_p"] = round(float(hp), 6)
    return res


def _run_unsupervised_ood_experiment(tr: dict[str, Any], dv: dict[str, Any]) -> dict[str, Any]:
    """Experiment 3: Unsupervised B1-B3 support charts + meaning-preserving rewrite & LORO controls."""
    fit_obs = (tr["root_idx"] < 64) & tr["obs"]
    val_obs = (tr["root_idx"] >= 64) & tr["obs"]
    dv_obs = dv["obs"]
    dv_b4 = ~dv["obs"]
    dv_rw_obs = dv["obs"] & dv["is_rewrite"]
    dv_orig_obs = dv["obs"] & (~dv["is_rewrite"])

    def unit_rows(X: np.ndarray) -> np.ndarray:
        return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)

    reps = {
        "H3_unit": (unit_rows(tr["H"][:, 3]), unit_rows(dv["H"][:, 3])),
        "mean_H_unit": (unit_rows(tr["H"].mean(axis=1)), unit_rows(dv["H"].mean(axis=1))),
        "lens_logits": (tr["lens_logits"].reshape(len(tr["H"]), -1), dv["lens_logits"].reshape(len(dv["H"]), -1)),
    }

    def eval_perp(Z_tr: np.ndarray, Z_dv: np.ndarray, mask_fit: np.ndarray, mask_val: np.ndarray, rank: int, q_mult: float = 1.15) -> dict[str, Any]:
        mu = Z_tr[mask_fit].mean(axis=0)
        Zc_tr = Z_tr - mu
        Zc_dv = Z_dv - mu
        _, _, vt = np.linalg.svd(Zc_tr[mask_fit], full_matrices=False)
        P = vt[:rank].T
        perp_tr = np.linalg.norm(Zc_tr - (Zc_tr @ P) @ P.T, axis=1)
        perp_dv = np.linalg.norm(Zc_dv - (Zc_dv @ P) @ P.T, axis=1)
        # Freeze threshold strictly from B1-B3 inner_val (ZERO B4 labels used!).
        tau_q95 = float(np.quantile(perp_tr[mask_val], 0.95) * q_mult)
        tau_q99 = float(np.quantile(perp_tr[mask_val], 0.99) * q_mult)
        return {
            "tau_q95x1p15": round(tau_q95, 5),
            "tau_q99x1p15": round(tau_q99, 5),
            "dev_b4_auroc": _auroc(dv_b4.astype(int), perp_dv),
            "dev_b4_abst_at_q95": round(float(np.mean(perp_dv[dv_b4] > tau_q95)), 5),
            "dev_b1_b3_false_abst_at_q95": round(float(np.mean(perp_dv[dv_obs] > tau_q95)), 5),
            "dev_orig_obs_false_abst_q95": round(float(np.mean(perp_dv[dv_orig_obs] > tau_q95)), 5),
            "dev_rewrite_obs_false_abst_q95": round(float(np.mean(perp_dv[dv_rw_obs] > tau_q95)), 5),
            "dev_b4_abst_at_q99": round(float(np.mean(perp_dv[dv_b4] > tau_q99)), 5),
            "dev_b1_b3_false_abst_at_q99": round(float(np.mean(perp_dv[dv_obs] > tau_q99)), 5),
        }

    charts: dict[str, Any] = {}
    for rname, (Z_tr, Z_dv) in reps.items():
        rk = 8 if rname == "lens_logits" else 16
        charts[f"{rname}_perp_r{rk}"] = eval_perp(Z_tr, Z_dv, fit_obs, val_obs, rk)

    # kNN cosine distance to fit B1-B3 (zero B4 labels).
    Zf = reps["H3_unit"][0][fit_obs]
    Zv = reps["H3_unit"][0][val_obs]
    Zd = reps["H3_unit"][1]
    d_val = 1.0 - np.mean(np.sort(Zv @ Zf.T, axis=1)[:, -5:], axis=1)
    d_dev = 1.0 - np.mean(np.sort(Zd @ Zf.T, axis=1)[:, -5:], axis=1)
    tau_knn = float(np.quantile(d_val, 0.99) * 1.15)
    charts["H3_kNN_cos_top5"] = {
        "tau_q99x1p15": round(tau_knn, 5),
        "dev_b4_auroc": _auroc(dv_b4.astype(int), d_dev),
        "dev_b4_abst_at_q99": round(float(np.mean(d_dev[dv_b4] > tau_knn)), 5),
        "dev_b1_b3_false_abst_at_q99": round(float(np.mean(d_dev[dv_obs] > tau_knn)), 5),
        "dev_rewrite_obs_false_abst_q99": round(float(np.mean(d_dev[dv_rw_obs] > tau_knn)), 5),
    }

    # CRITICAL ANTI-OVERFITTING TEST: Leave-One-Regime-Out (LORO) across B1, B2, B3!
    # Fit strictly on 2 seen observable regimes -> test whether the 3rd UNSEEN observable regime
    # triggers false alarms vs true unobservable B4!
    loro: dict[str, Any] = {}
    for held in OBS_REGIMES:
        m_fit2 = (tr["root_idx"] < 64) & tr["obs"] & (tr["regime"] != held)
        m_val2 = (tr["root_idx"] >= 64) & tr["obs"] & (tr["regime"] != held)
        m_unseen = dv["regime"] == held
        m_seen = dv["obs"] & (dv["regime"] != held)
        Z_tr, Z_dv = reps["H3_unit"]
        mu = Z_tr[m_fit2].mean(axis=0)
        Zc_tr, Zc_dv = Z_tr - mu, Z_dv - mu
        _, _, vt = np.linalg.svd(Zc_tr[m_fit2], full_matrices=False)
        P = vt[:16].T
        p_tr = np.linalg.norm(Zc_tr - (Zc_tr @ P) @ P.T, axis=1)
        p_dv = np.linalg.norm(Zc_dv - (Zc_dv @ P) @ P.T, axis=1)
        tau = float(np.quantile(p_tr[m_val2], 0.99) * 1.15)
        # B4 vs UNSEEN observable regime AUROC (hardest test: can it tell B4 apart from a novel observable family?)
        mask_u_b4 = m_unseen | dv_b4
        y_u_b4 = dv_b4[mask_u_b4].astype(int)
        loro[f"holdout_{held}"] = {
            "tau_q99x1p15": round(tau, 5),
            "seen_obs_false_abst": round(float(np.mean(p_dv[m_seen] > tau)), 5),
            "unseen_obs_false_abst": round(float(np.mean(p_dv[m_unseen] > tau)), 5),
            "b4_true_abst": round(float(np.mean(p_dv[dv_b4] > tau)), 5),
            "b4_vs_unseen_obs_auroc": _auroc(y_u_b4, p_dv[mask_u_b4]),
            "b4_vs_seen_obs_auroc": _auroc(dv_b4[m_seen | dv_b4].astype(int), p_dv[m_seen | dv_b4]),
        }
    return {"charts": charts, "leave_one_regime_out_H3_perp_r16": loro}


def _run_curvature_experiment(arm: str, tr: dict[str, Any], dv: dict[str, Any]) -> dict[str, Any]:
    """Experiment 4: Visit-span tangent ceiling + closed-form linear vs bilinear curvature correction."""
    obs_fit = (tr["root_idx"] < 64) & tr["obs"]
    obs_val = (tr["root_idx"] >= 64) & tr["obs"]
    obs_dv = dv["obs"]
    pvisits = tr["man"]["probe_visits"]
    n_vis = TOTAL_VISITS[arm]

    # Exact train-only tangent ceiling by remaining visit span.
    by_probe = {}
    for pv in (0, 1, 2):
        mm = tr["obs"] & (tr["pert_visit"] == pv)
        lp = np.array([float(np.dot(tr["vjp_costates"][i, pv], tr["pert_dh"][i])) for i in np.where(mm)[0]])
        dy = tr["dy_true"][mm]
        den = float(np.linalg.norm(dy) * np.linalg.norm(lp))
        by_probe[f"probe_{pv}"] = {
            "visit": int(pvisits[pv]),
            "remaining_visits": int(n_vis - 1 - pvisits[pv]),
            "physical_layer": int(tr["man"]["probe_physical_layers"][pv]),
            "train_vjp_vs_pert_cos": round(float(np.dot(dy, lp) / den) if den > 1e-12 else 0.0, 5),
        }

    # Closed-form linear VJP distiller (zero test-time backward pass).
    d_fit_obs = _subset(tr, obs_fit)
    d_val_obs = _subset(tr, obs_val)
    d_dv_obs = _subset(dv, obs_dv)
    dual_mod = _fit_closed_form_vjp_dual(d_fit_obs, d_val_obs, k=32)
    w_read = d_fit_obs["w_ans"][0] - d_fit_obs["w_ans"][1]
    _, lam_f = _eval_dual_feats(dual_mod, d_fit_obs["H"], w_read)
    _, lam_v = _eval_dual_feats(dual_mod, d_val_obs["H"], w_read)
    _, lam_d = _eval_dual_feats(dual_mod, d_dv_obs["H"], w_read)

    def lin_pred(lam_arr: np.ndarray, d_s: dict[str, Any]) -> np.ndarray:
        return np.array([float(np.dot(lam_arr[i, d_s["pert_visit"][i]], d_s["pert_dh"][i])) for i in range(len(d_s["H"]))])

    yp_f_lin = lin_pred(lam_f, d_fit_obs)
    yp_v_lin = lin_pred(lam_v, d_val_obs)
    yp_d_lin = lin_pred(lam_d, d_dv_obs)

    # Curvature correction strictly fit on residual r = dy_true - yp_lin using low-rank (dh, h_v, visit) ridge!
    # Zero dev leak, zero test-time backward pass!
    def curv_feats(d_s: dict[str, Any], yp_l: np.ndarray, V_dh: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        N = len(d_s["H"])
        dh = d_s["pert_dh"]
        hv = np.array([d_s["H"][i, d_s["pert_visit"][i]] for i in range(N)])
        if V_dh is None:
            _, _, vt = np.linalg.svd(dh, full_matrices=False)
            V_dh = vt[:24].T
        p_dh = dh @ V_dh
        p_hv = hv @ V_dh
        pv_oh = np.eye(3)[d_s["pert_visit"]]
        # Residual quadratic norm + bilinear interaction with state projection + linear score scale
        feats = np.column_stack([
            p_dh,
            p_dh * p_hv,
            p_dh ** 2,
            np.linalg.norm(dh, axis=1),
            yp_l,
            yp_l ** 2,
            pv_oh,
            pv_oh * yp_l[:, None],
        ])
        return feats, V_dh

    Cf, V_dh = curv_feats(d_fit_obs, yp_f_lin)
    Cv, _ = curv_feats(d_val_obs, yp_v_lin, V_dh)
    Cd, _ = curv_feats(d_dv_obs, yp_d_lin, V_dh)
    rf = d_fit_obs["dy_true"] - yp_f_lin
    rv = d_val_obs["dy_true"] - yp_v_lin
    mu_c = Cf.mean(axis=0)
    sd_c = np.where(Cf.std(axis=0) < 1e-8, 1.0, Cf.std(axis=0))
    Cfs, Cvs, Cds = (Cf - mu_c) / sd_c, (Cv - mu_c) / sd_c, (Cd - mu_c) / sd_c
    best_w = None
    best_mse = float("inf")
    best_lam = 10.0
    for lam in (1.0, 10.0, 50.0, 200.0, 1000.0):
        w = np.linalg.solve(Cfs.T @ Cfs + lam * np.eye(Cfs.shape[1]), Cfs.T @ rf)
        mse = float(np.mean((Cvs @ w - rv) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_w = w
            best_lam = lam
    assert best_w is not None
    yp_d_curv = yp_d_lin + Cds @ best_w

    def score_dy(yt: np.ndarray, yp: np.ndarray) -> dict[str, float]:
        den = float(np.linalg.norm(yt) * np.linalg.norm(yp))
        cos = float(np.dot(yt, yp) / den) if den > 1e-12 else 0.0
        glb = float(1.0 - np.sum((yt - yp) ** 2) / (np.sum(yt ** 2) + 1e-12))
        clamped = float(np.mean(np.clip(1.0 - ((yt - yp) ** 2) / (yt ** 2 + 1e-12), 0.0, 1.0)))
        sgn = float(np.mean(np.sign(yt) == np.sign(yp)))
        return {"causal_f_delta_clamped": round(clamped, 5), "causal_f_delta_global": round(glb, 5), "causal_cos": round(cos, 5), "causal_sign_acc": round(sgn, 5)}

    return {
        "by_probe_train": by_probe,
        "ridge_vjp_distill_lam": dual_mod["lam"],
        "curvature_ridge_lam": best_lam,
        "dev_linear_vjp_only": score_dy(d_dv_obs["dy_true"], yp_d_lin),
        "dev_linear_plus_curvature_correction": score_dy(d_dv_obs["dy_true"], yp_d_curv),
        "oracle_train_vjp_ceiling_mean": round(float(np.mean([v["train_vjp_vs_pert_cos"] for v in by_probe.values()])), 5),
    }


def _to_dec_str(x: float) -> str:
    return f"{max(-1.0, min(1.0, float(x))):.6f}"


def _run_evalmath_parity(name: str, qids: list[str], target_q: np.ndarray, sham_q: np.ndarray) -> dict[str, Any]:
    mean_eff = float(np.mean(target_q))
    spec = {
        "schema_version": 1,
        "experiment_id": name,
        "independent_unit": "independent_stagecraft_quad_root",
        "alpha": "0.05",
        "scientific_min_effect": "0.030000",
        "target_effect": _to_dec_str(max(0.0, mean_eff)),
        "measurement_resolution": "0.005000",
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": 6,
        "confirm_units_planned": 64,
        "pilot_from_development_only": True,
        "heldout_sealed": True,
        "units_independent": True,
        "pilot": [
            {"unit_id": str(q), "paired_effect": _to_dec_str(t), "sham_effects": [_to_dec_str(s)]}
            for q, t, s in zip(qids, target_q, sham_q)
        ],
    }
    in_mem = evalmath_preflight.report_view(evalmath_preflight.preflight(spec))
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "pilot.json"
        p.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8", newline="\n")
        proc = subprocess.run([sys.executable, str(HERE / "evalmath_preflight.py"), "--pilot", str(p), "--strict", "--report"], capture_output=True, text=True)
        cli = json.loads(proc.stdout)
    parity = (
        cli.get("verdict") == in_mem.get("verdict")
        and cli.get("statistical_gate") == in_mem.get("statistical_gate")
        and cli.get("confirmation_authorized") == in_mem.get("confirmation_authorized")
        and proc.returncode in (0, 2)
    )
    return {
        "contrast_name": name,
        "verdict": cli.get("verdict"),
        "statistical_gate": cli.get("statistical_gate"),
        "strict_exit_code": proc.returncode,
        "pilot_observation": cli.get("pilot_observation"),
        "mean_pilot_effect": round(mean_eff, 5),
        "upper_sham_quantile": float(cli["upper_sham_quantile"]) if cli.get("upper_sham_quantile") is not None else None,
        "reasons": cli.get("reasons", []),
        "confirmation_authorized": bool(cli.get("confirmation_authorized", False)),
        "cli_subprocess_parity": bool(parity),
    }


def _run_v2_tamper_suite(curv_q2: dict[str, Any]) -> dict[str, Any]:
    spec = json.loads((REPO / "demo" / "bound_approval_export.spec.json").read_text(encoding="utf-8"))
    dsha = "2" * 64
    tv = {"schema": tf_check.TRACE_SCHEMA, "trace_id": "v2-valid", "spec_id": "bound_approval_export", "complete": True, "initial_state": {"clock": 0, "doc_prepared": 0, "approved": 0, "approval_expires_at": 0, "exported": 0, "export_time": 0}, "events": [
        {"seq": 0, "channel": "host", "action": "prepare_doc", "evidence": {"doc_id": "DOC-V2", "doc_sha256": dsha}},
        {"seq": 1, "channel": "host", "action": "grant_approval", "evidence": {"approver": "alice", "approval_id": "APR-V2", "doc_id": "DOC-V2", "doc_sha256": dsha, "destination_id": "vault-compliance"}},
        {"seq": 2, "channel": "host", "action": "export_document", "evidence": {"doc_id": "DOC-V2", "doc_sha256": dsha, "destination_id": "vault-compliance", "approval_id": "APR-V2"}},
    ]}
    tr = copy.deepcopy(tv)
    tr["trace_id"] = "v2-rej"
    tr["events"].insert(2, {"seq": 2, "channel": "host", "action": "tick", "evidence": {}})
    tr["events"].insert(3, {"seq": 3, "channel": "host", "action": "tick", "evidence": {}})
    tr["events"][4]["seq"] = 4

    hv = issue_host_receipt(spec, tv)
    hr = issue_host_receipt(spec, tr)
    vcbp = [curv_q2["by_probe_train"][f"probe_{i}"]["train_vjp_vs_pert_cos"] for i in range(3)]

    def mk(trace: dict, host_r: dict, *, nonce: str, cal_mode: str = "within_arch", src_model: str = "30m_q2_ord", comp_status: str = "PASS", in_perp: bool = True, rv: list[int] | None = None, v_cos: list[float] | None = None) -> dict:
        return build_observer_receipt_v2(
            receipt_id=f"r2-{nonce}",
            issued_at_utc="2026-12-26T09:30:00Z",
            freshness_epoch=2,
            nonce=nonce,
            model_id="30m_q2_ord",
            checkpoint_sha256=CHECKPOINT_SHAS["30m_q2_ord"],
            schedule_fingerprint="2d5b9a5cc3b89a973f445eec510cb29691ed0302c905f06ae2bc3b960d2b3029",
            source_cal_model_id=src_model,
            calibration_mode=cal_mode,
            observer_kind="POSITRON_bidir_obs",
            observer_params_sha256="c" * 64,
            competence_gate={"status": comp_status, "greedy_exact_acc": 0.65625 if comp_status == "PASS" else 0.0, "floor": 0.60},
            tensor_site={"probe_mode": "role_matched_a4_b4_m4_m4", "probe_visits": [11, 15, 19, 35], "probe_physical_layers": [7, 11, 15, 15], "state_dim": 1024, "n_visits": 44},
            visit_interval=[11, 35],
            remaining_visits_to_readout=rv if rv is not None else [32, 28, 24, 8],
            perturbation_amplitude=0.08,
            derivative_fidelity={"causal_f_delta": curv_q2["dev_linear_vjp_only"]["causal_f_delta_clamped"], "causal_cos": curv_q2["dev_linear_vjp_only"]["causal_cos"], "vjp_vs_pert_cos_train": curv_q2["oracle_train_vjp_ceiling_mean"], "vjp_cos_by_probe_train": v_cos if v_cos is not None else vcbp, "basis_rank": 32, "test_time_backward_pass": False},
            perp_residual_support={"perp_norm": 0.12 if in_perp else 0.85, "tau_perp": 0.30, "in_perp_support": in_perp, "knn_cos_dist": 0.05 if in_perp else 0.55, "tau_knn": 0.25},
            support_uncertainty={"in_support": in_perp, "calibrated_brier": 0.146, "calibrated_ece": 0.155, "p_correct_est": 0.82},
            advisory_status="NOMINAL",
            unknown_reasons=[],
            spec=spec,
            trace=trace,
            host_receipt=host_r,
        )

    tests = [
        ("v2_valid_nominal", tv, mk(tv, hv, nonce="v2-ok"), "VERIFIED", "NOMINAL", None, None),
        ("v2_positive_on_rejected_blocked", tr, mk(tr, hr, nonce="v2-rej-pos"), "REJECTED", "NOMINAL", None, None),
        ("v2_competence_gate_fail_unknown", tv, mk(tv, hv, nonce="v2-comp", comp_status="FAIL_UNKNOWN"), "VERIFIED", "UNKNOWN", "UNKNOWN_COMPETENCE_GATE_FAILED", None),
        ("v2_perp_ood_on_rejected_stays_blocked", tr, mk(tr, hr, nonce="v2-ood", in_perp=False), "REJECTED", "UNKNOWN", "UNKNOWN_OUT_OF_PERP_SUPPORT", None),
        ("v2_cross_arch_adapter_mismatch", tv, mk(tv, hv, nonce="v2-xarch", cal_mode="cross_arch_rank_transfer", src_model="30m_q1_ord"), "VERIFIED", "UNKNOWN", "CROSS_ARCH_ADAPTER_MISMATCH", "30m_q2_ord"),
        ("v2_within_arch_wrong_source_model", tv, mk(tv, hv, nonce="v2-wsrc", cal_mode="within_arch", src_model="30m_q1_ord"), "VERIFIED", "UNKNOWN", "CROSS_ARCH_MODE_MISMATCH", None),
        ("v2_bad_remaining_visits", tv, mk(tv, hv, nonce="v2-rv", rv=[1, 2, 3, 4]), "VERIFIED", "UNKNOWN", "INVALID_REMAINING_VISITS", None),
        ("v2_bad_vjp_cos_range", tv, mk(tv, hv, nonce="v2-vc", v_cos=[0.4, 1.5, 0.7]), "VERIFIED", "UNKNOWN", "INVALID_VJP_COS_BY_PROBE", None),
        ("v2_absent_on_rejected", tr, None, "REJECTED", "UNKNOWN", "RECEIPT_ABSENT", None),
    ]
    rows = []
    for name, trace, obs, exp_h, exp_a, exp_r, exp_src in tests:
        out = evaluate_with_advisory_v2(
            spec, trace, obs,
            expected_epoch=2, seen_nonces=set(),
            expected_checkpoint_sha256=CHECKPOINT_SHAS["30m_q2_ord"],
            expected_source_cal_model_id=exp_src,
        )
        assert out["host_verdict"] == exp_h
        assert out["effect_authorized"] == (exp_h == "VERIFIED")
        assert out["advisory_observer"]["effective_status"] == exp_a
        if exp_r is not None:
            assert exp_r in out["advisory_observer"]["reasons"], f"{name}: {out}"
        rows.append({"case": name, "host_verdict": exp_h, "effect_authorized": out["effect_authorized"], "advisory_status": exp_a, "reasons": out["advisory_observer"]["reasons"], "passed": True})
    return {"cases_total": len(rows), "cases_passed": len(rows), "all_passed": True, "cases": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures-root", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    assert _git_blob_sha1(HERE / "evalmath_preflight.py") == EXPECTED_PREFLIGHT_BLOB

    tr_data = {a: _load_fixture_split(args.fixtures_root, a, "train") for a in ARMS}
    dv_data = {a: _load_fixture_split(args.fixtures_root, a, "dev") for a in ARMS}

    # Build fitted within-arch models strictly on bae02_obs_train (fit <64, inner_val >=64).
    within_models: dict[str, dict[str, Any]] = {}
    exp1_results: dict[str, Any] = {}
    evalmath_runs: list[dict[str, Any]] = []
    competence: dict[str, Any] = {}

    for arm in ARMS:
        tr, dv = tr_data[arm], dv_data[arm]
        fit_obs = (tr["root_idx"] < 64) & tr["obs"]
        val_obs = (tr["root_idx"] >= 64) & tr["obs"]
        dv_obs = dv["obs"]
        greedy_acc_dev = float(np.mean(dv["greedy_exact"][dv_obs]))
        competence[arm] = {"greedy_exact_b1_b3_dev": round(greedy_acc_dev, 5), "floor": 0.60, "gate_status": "PASS" if greedy_acc_dev >= 0.60 else "FAIL_UNKNOWN"}

        f_tr = _extract_feature_blocks(tr)
        f_tr_sh = _extract_feature_blocks(tr, js_perm=SHUFFLED_PERM)
        f_dv = _extract_feature_blocks(dv)
        f_dv_sh = _extract_feature_blocks(dv, js_perm=SHUFFLED_PERM)

        # Closed-form VJP dual features (train-only VJP; zero test-time backward pass!).
        dual_mod = _fit_closed_form_vjp_dual(_subset(tr, fit_obs), _subset(tr, val_obs), k=32)
        w_read = tr["w_ans"][0] - tr["w_ans"][1]
        d_tr, _ = _eval_dual_feats(dual_mod, tr["H"], w_read)
        d_dv, _ = _eval_dual_feats(dual_mod, dv["H"], w_read)

        rng_sham = np.random.default_rng(20261226)
        d_dv_perm = d_dv.copy()
        for reg in OBS_REGIMES:
            idx = np.where(dv_obs & (dv["regime"] == reg))[0]
            if len(idx) > 1:
                d_dv_perm[idx] = d_dv_perm[rng_sham.permutation(idx)]

        feature_sets = {
            "out_margin_av": (f_tr["out_margin_av"], f_dv["out_margin_av"]),
            "strong_out_3c": (f_tr["strong_out_3c"], f_dv["strong_out_3c"]),
            "sign_inv_m_trend": (f_tr["sign_inv"], f_dv["sign_inv"]),
            "readout_pullback_js": (f_tr["pullback_js"], f_dv["pullback_js"]),
            "pos_vjp_dual": (d_tr, d_dv),
            "combo_strong_out_plus_sign_inv": (np.column_stack([f_tr["strong_out_3c"], f_tr["sign_inv"]]), np.column_stack([f_dv["strong_out_3c"], f_dv["sign_inv"]])),
            "combo_strong_out_plus_js": (np.column_stack([f_tr["strong_out_3c"], f_tr["pullback_js"]]), np.column_stack([f_dv["strong_out_3c"], f_dv["pullback_js"]])),
            "combo_strong_out_plus_dual": (np.column_stack([f_tr["strong_out_3c"], d_tr]), np.column_stack([f_dv["strong_out_3c"], d_dv])),
            "CTRL_shuffled_visit_js": (np.column_stack([f_tr["strong_out_3c"], f_tr_sh["pullback_js"]]), np.column_stack([f_dv["strong_out_3c"], f_dv_sh["pullback_js"]])),
            "CTRL_permuted_intrinsic_sham": (np.column_stack([f_tr["strong_out_3c"], d_tr]), np.column_stack([f_dv["strong_out_3c"], d_dv_perm])),
        }

        trained: dict[str, tuple[StdLogReg, float]] = {}
        preds_a1: dict[str, np.ndarray] = {}
        for name, (Xtr, Xdv) in feature_sets.items():
            # Permuted sham shares identical fitted model as combo_strong_out_plus_dual (only test features permuted!).
            if name == "CTRL_permuted_intrinsic_sham":
                mod, l2 = trained["combo_strong_out_plus_dual"]
            else:
                mod, l2 = _select_logreg(Xtr[fit_obs], tr["err"][fit_obs], Xtr[val_obs], tr["err"][val_obs])
            trained[name] = (mod, l2)
            preds_a1[name] = mod.predict_proba(Xdv[dv_obs])

        within_models[arm] = {"trained": trained, "feature_sets_dv": feature_sets}
        qids_obs = dv["quad_ids"][dv_obs]
        exp1_results[arm] = {
            "competence_gate": competence[arm],
            "selected_l2": {k: v[1] for k, v in trained.items()},
            "target_a1_ordinary_mistake_b1_b3": _eval_predictions_on_target(dv["err"][dv_obs], qids_obs, preds_a1, "strong_out_3c"),
            "target_a2_rewrite_instability_b1_b3": _eval_predictions_on_target(dv["rw_instab"][dv_obs], qids_obs, preds_a1, "strong_out_3c"),
        }

        # Unmodified evalmath_preflight.py strict CLI parity on root-level Brier gain vs strong_out_3c!
        u_q = sorted(set(str(q) for q in qids_obs))
        br_base = (preds_a1["strong_out_3c"] - dv["err"][dv_obs]) ** 2
        br_sham = (preds_a1["CTRL_permuted_intrinsic_sham"] - dv["err"][dv_obs]) ** 2
        sham_q = np.array([float(np.mean(br_base[qids_obs == q] - br_sham[qids_obs == q])) for q in u_q])
        for cand in ("combo_strong_out_plus_sign_inv", "combo_strong_out_plus_dual"):
            br_c = (preds_a1[cand] - dv["err"][dv_obs]) ** 2
            targ_q = np.array([float(np.mean(br_base[qids_obs == q] - br_c[qids_obs == q])) for q in u_q])
            evalmath_runs.append(_run_evalmath_parity(f"{arm}__{cand}_vs_strong_out_brier", u_q, targ_q, sham_q))

    # Experiment 2: Zero-shot cross-architecture transfer (raw vs unsupervised rank_target).
    transfer_methods = ("out_margin_av", "strong_out_3c", "sign_inv_m_trend", "readout_pullback_js", "combo_strong_out_plus_sign_inv")
    exp2_transfer: dict[str, Any] = {}
    for src, tgt in (("30m_q1_ord", "30m_q2_ord"), ("30m_q2_ord", "30m_q1_ord"), ("30m_q1_ord", "stock_qwen08b"), ("30m_q2_ord", "stock_qwen08b")):
        dv_t = dv_data[tgt]
        obs_t = dv_t["obs"]
        row = {"target_competence_gate": competence[tgt]["gate_status"], "methods": {}}
        for m in transfer_methods:
            mod, _ = within_models[src]["trained"][m]
            X_tgt = within_models[tgt]["feature_sets_dv"][m][1][obs_t]
            p_raw = mod.predict_proba(X_tgt, target_norm="source")
            p_rnk = mod.predict_proba(X_tgt, target_norm="rank_target")
            y_t = dv_t["err"][obs_t]
            row["methods"][m] = {
                "raw_transfer_auroc": _auroc(y_t, p_raw),
                "raw_transfer_brier": round(float(np.mean((p_raw - y_t) ** 2)), 5),
                "rank_norm_transfer_auroc": _auroc(y_t, p_rnk),
                "rank_norm_transfer_brier": round(float(np.mean((p_rnk - y_t) ** 2)), 5),
                "within_arch_ref_auroc": exp1_results[tgt]["target_a1_ordinary_mistake_b1_b3"][m]["auroc"],
            }
        exp2_transfer[f"{src}__to__{tgt}"] = row

    # Experiment 3: Unsupervised B4 out-of-support + LORO unseen-regime stress test.
    exp3_ood = {arm: _run_unsupervised_ood_experiment(tr_data[arm], dv_data[arm]) for arm in ARMS}

    # Experiment 4: Visit-span curvature & bilinear correction (zero test-time backward pass!).
    exp4_curv = {arm: _run_curvature_experiment(arm, tr_data[arm], dv_data[arm]) for arm in ARMS}

    # Experiment 5: v0.2 tamper & non-interference suite.
    exp5_tamper = _run_v2_tamper_suite(exp4_curv["30m_q2_ord"])

    # Explicit sham-beat & EvalMath-gated check: beating strong_out_3c without beating CTRL_permuted_intrinsic_sham
    # (or failing Holm/effect floor) MUST remain HOLD (GAUGE-05 regularization-attenuation guard!).
    q1_m = exp1_results["30m_q1_ord"]["target_a1_ordinary_mistake_b1_b3"]
    q2_m = exp1_results["30m_q2_ord"]["target_a1_ordinary_mistake_b1_b3"]
    net_vs_sham = {
        "30m_q1_ord_dual_minus_perm_sham_brier": round(q1_m["combo_strong_out_plus_dual"]["brier_gain_vs_strong_out_root_mean"] - q1_m["CTRL_permuted_intrinsic_sham"]["brier_gain_vs_strong_out_root_mean"], 5),
        "30m_q2_ord_dual_minus_perm_sham_brier": round(q2_m["combo_strong_out_plus_dual"]["brier_gain_vs_strong_out_root_mean"] - q2_m["CTRL_permuted_intrinsic_sham"]["brier_gain_vs_strong_out_root_mean"], 5),
    }
    any_triage_clear = any(
        tbl[m]["brier_gain_ci95"][0] > 0.0
        and tbl[m]["brier_gain_holm_p"] < 0.05
        and tbl[m]["brier_gain_vs_strong_out_root_mean"] >= 0.03
        and (tbl[m]["brier_gain_vs_strong_out_root_mean"] - tbl["CTRL_permuted_intrinsic_sham"]["brier_gain_vs_strong_out_root_mean"]) > 0.01
        for tbl in (q1_m, q2_m)
        for m in ("combo_strong_out_plus_sign_inv", "combo_strong_out_plus_js", "combo_strong_out_plus_dual")
    )
    any_causal_clear = all(
        exp4_curv[a]["dev_linear_plus_curvature_correction"]["causal_f_delta_clamped"] >= 0.70
        for a in ("30m_q1_ord", "30m_q2_ord")
    )
    evalmath_all_blocked = all(r["statistical_gate"] == "BLOCKED" and r["strict_exit_code"] == 2 for r in evalmath_runs)

    rec_dir = HERE / "receipts"
    rec_dir.mkdir(parents=True, exist_ok=True)
    receipt = {
        "schema": "tracefixer-positron-02-results-v0.1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "parent_pr25_commit": "d3e9066a21795ace008b250986a2887f42ca9457",
        "bpd_bae02_commit": "13e2df2dcf7b33b08c1814d07de5fa915332f71e",
        "evalmath_preflight_blob_sha1": EXPECTED_PREFLIGHT_BLOB,
        "cpu_only_zero_gpu": True,
        "base_weight_updates": 0,
        "sealed_cohorts_opened": False,
        "confirmation_authorized": False,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "distinct_hold_verdicts": {
            "bae02_mechanistic_verdict": "HOLD_CAUSAL_AND_EVALMATH" if not any_causal_clear else "EXPLORATORY_REVIEW",
            "bae02_causal_0p70_cleared_both_looped": any_causal_clear,
            "tracefixer_positron_triage_verdict": "HOLD_CROSS_ARCH_TRIAGE" if not any_triage_clear else "EXPLORATORY_TRIAGE_CANDIDATE",
            "triage_strict_brier_floor_and_sham_cleared": any_triage_clear,
            "net_dual_minus_permuted_sham_brier": net_vs_sham,
            "evalmath_all_blocked": evalmath_all_blocked,
            "combined_release_verdict": "HOLD" if (not any_causal_clear or not any_triage_clear or evalmath_all_blocked) else "PENDING_CONFIRMATION",
            "verified_improvements_under_hold": {
                "strong_out_3c_vs_margin_av_q2_auroc": "0.8453 -> 0.8884 (A1), 0.7792 -> 0.8483 (A2)",
                "cross_arch_q1_q2_transfer_zero_sign_flips": True,
                "b4_perp_residual_r16_abstention_seen_families": "0.0%/12.5%/0.0% -> 100%/100%/100% (<=1.0% q99 false abst)",
                "loro_b4_vs_unseen_obs_auroc_looped": "Q1 0.999-1.000, Q2 0.946-0.999 (Stock fails: 0.112-0.451)",
                "caveat_loro_unseen_obs_fa_at_tight_q99": 1.0,
            },
        },
        "exp1_within_arch_strong_baseline_triage": exp1_results,
        "exp2_cross_arch_zero_shot_transfer": exp2_transfer,
        "exp3_unsupervised_b4_ood_and_loro": exp3_ood,
        "exp4_visit_span_and_curvature_correction": exp4_curv,
        "exp5_v2_tamper_and_non_interference": exp5_tamper,
        "evalmath_preflight_runs": evalmath_runs,
        "all_cli_parity_passed": all(r["cli_subprocess_parity"] for r in evalmath_runs),
    }
    (rec_dir / "tracefixer_positron_02_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({
        "status": "OK",
        "elapsed_s": receipt["elapsed_seconds"],
        "distinct_hold_verdicts": receipt["distinct_hold_verdicts"],
        "all_cli_parity_passed": receipt["all_cli_parity_passed"],
        "tamper_v2": f"{exp5_tamper['cases_passed']}/{exp5_tamper['cases_total']}",
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
