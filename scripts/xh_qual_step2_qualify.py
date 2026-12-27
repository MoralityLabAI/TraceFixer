"""Step 2: Prospective cross-harness qualification of the frozen 128-SAE Bonsai 9B observer library.

STRICT RULES:
  - ZERO retraining or fine-tuning of any banked SAE in E:\\tracefixer-runs\\bitagent-bonsai9b-sae-full\\saes\\.
  - Strictly cal -> LOCKED_PREREG -> single frozen confirm pass.
  - Zero OOS examples in calibration.
  - Independent-root-level paired Brier/AUROC with Holm-Bonferroni & bootstrap 95% CIs.
  - Mandatory GAUGE-05 permuted-feature shams on Task T2.
  - Deterministic BitAgent host gate remains sole execution authority (Task T4).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tracefixer.sae.full_coverage import TopKSAEv2, paired_summary_bootstrap
from tracefixer.sae.tower import TopKSAE
from tracefixer.schema import EvidenceClass, sha256_file, write_receipt
from tracefixer.thermal import hardware_fingerprint, seed_everything
from tracefixer.xh_qual.cohorts import build_fresh_qual_cohorts, run_non_interference_suite

BANK_DIR = Path(r"E:\tracefixer-runs\bitagent-bonsai9b-sae-full")
BANK_CKPT = BANK_DIR / "saes"
BANK_ACTS = BANK_DIR / "acts"
RUN_DIR = Path(r"E:\tracefixer-runs\bitagent-bonsai9b-xh-qual")
ACTS_DIR = RUN_DIR / "acts"
OUT_DIR = REPO_ROOT / "programs" / "bitagent_bonsai9b_xh_qual"
RECEIPTS_DIR = OUT_DIR / "receipts"

T1_LAYERS = [19, 22, 27, 28, 31]
RICH_LAYERS = [3, 6, 11, 14, 19, 22, 27, 31]
OOD_LAYERS_C = [19, 22, 28, 31]
OOD_LAYERS_D = [19, 22, 27, 31]


def _safe_auc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int64)
    s = np.asarray(s, dtype=np.float64)
    if len(y) == 0 or y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, s))


def _brier(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64)
    p = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    return float(np.mean((p - y) ** 2))


def _holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    run_max = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * pvals[i])
        run_max = max(run_max, val)
        adj[i] = run_max
    return adj


def _load_frozen_sae(track: str, lid: int) -> tuple[torch.nn.Module, str]:
    p = BANK_CKPT / track / f"sae_L{lid:02d}.pt"
    h = sha256_file(p)
    blob = torch.load(p, map_location="cpu", weights_only=False)
    cfg = blob["cfg"]
    if blob["kind"] == "TopKSAE":
        m: torch.nn.Module = TopKSAE(int(cfg["d_in"]), int(cfg["d_latent"]), int(cfg["top_k"]))
    else:
        m = TopKSAEv2(int(cfg["d_in"]), int(cfg["d_latent"]), int(cfg["top_k"]))
    m.load_state_dict(blob["state_dict"])
    m.eval()
    for param in m.parameters():
        param.requires_grad_(False)
    return m, h


@torch.inference_mode()
def _encode_and_recon(model: torch.nn.Module, x_np: np.ndarray, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return (codes [N,M], fvu_per_row [N], cos_per_row [N], latency_ms_per_row)."""
    model = model.to(device)
    model.eval()
    n = int(x_np.shape[0])
    d_lat = int(model.d_latent)  # type: ignore[attr-defined]
    codes = np.empty((n, d_lat), dtype=np.float32)
    mse = np.empty(n, dtype=np.float32)
    cos = np.empty(n, dtype=np.float32)
    t0 = time.perf_counter()
    bs = 256
    for s in range(0, n, bs):
        xb_np = np.asarray(x_np[s : s + bs], dtype=np.float32)
        xb = torch.from_numpy(xb_np).to(device)
        xh, z, _ = model(xb)
        mse[s : s + xb.shape[0]] = (xb - xh).pow(2).mean(dim=-1).cpu().numpy()
        cos[s : s + xb.shape[0]] = torch.nn.functional.cosine_similarity(xb, xh, dim=-1).cpu().numpy()
        codes[s : s + xb.shape[0]] = z.cpu().numpy()
    if device.type == "cuda":
        torch.cuda.synchronize()
    lat_ms = (time.perf_counter() - t0) * 1000.0 / max(n, 1)
    model.to("cpu")
    # Normalize per-row MSE by overall variance of the vector relative to global mean of x_np?
    # Better for single-row OOD: use precomputed global_var passed externally or return raw mse + row var!
    return codes, mse, cos, float(lat_ms)


def _fit_perp_chart(x_cal: np.ndarray, rank: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Unit-normalized orthogonal-subspace PCA chart fit strictly on in-support calibration rows."""
    xf = np.asarray(x_cal, dtype=np.float64)
    nrm = np.linalg.norm(xf, axis=-1, keepdims=True)
    xu = xf / np.maximum(nrm, 1e-8)
    mu = xu.mean(axis=0, keepdims=True)
    xc = xu - mu
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    r = min(rank, vt.shape[0])
    basis = vt[:r]  # [r, D]
    return mu.astype(np.float32), basis.astype(np.float32)


def _score_perp_chart(x: np.ndarray, mu: np.ndarray, basis: np.ndarray) -> np.ndarray:
    xf = np.asarray(x, dtype=np.float64)
    nrm = np.linalg.norm(xf, axis=-1, keepdims=True)
    xu = xf / np.maximum(nrm, 1e-8)
    xc = xu - mu
    proj = (xc @ basis.T) @ basis
    rem = xc - proj
    denom = np.maximum(np.linalg.norm(xc, axis=-1), 1e-8)
    return (np.linalg.norm(rem, axis=-1) / denom).astype(np.float64)


def _fit_logit(x_tr: np.ndarray, y_tr: np.ndarray, c: float = 0.25) -> tuple[StandardScaler, LogisticRegression]:
    sc = StandardScaler()
    xs = sc.fit_transform(np.asarray(x_tr, dtype=np.float64))
    clf = LogisticRegression(C=c, max_iter=800, random_state=42)
    clf.fit(xs, np.asarray(y_tr, dtype=np.int64))
    return sc, clf


def _pred_logit(sc: StandardScaler, clf: LogisticRegression, x: np.ndarray) -> np.ndarray:
    return clf.predict_proba(sc.transform(np.asarray(x, dtype=np.float64)))[:, 1]


def _recall_at_burden(y: np.ndarray, score: np.ndarray, frac: float) -> float:
    n = len(y)
    k = max(1, int(round(n * frac)))
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-score)
    return float(y[order[:k]].sum() / n_pos)


def _root_agg_brier(roots: list[str], y: np.ndarray, p: np.ndarray) -> tuple[list[str], np.ndarray]:
    uniq = sorted(set(roots))
    rmap: dict[str, list[float]] = {r: [] for r in uniq}
    for r, yi, pi in zip(roots, y, p):
        rmap[r].append(float((pi - yi) ** 2))
    return uniq, np.asarray([float(np.mean(rmap[r])) for r in uniq], dtype=np.float64)


def _build_all_meta_and_logits(bundle: dict[str, Any]) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray]:
    allow_id = int(bundle["allow_token_id"])
    deny_id = int(bundle["deny_token_id"])
    ng_m = bundle["ng_meta"]
    g_m = bundle["goose_meta"]
    all_meta: list[dict[str, Any]] = []
    for i, m in enumerate(ng_m):
        d = dict(m)
        d["src_tag"] = "ng"
        d["src_idx"] = i
        all_meta.append(d)
    for i, m in enumerate(g_m):
        d = dict(m)
        d["src_tag"] = "goose"
        d["src_idx"] = i
        all_meta.append(d)

    ng_a = np.asarray(bundle["ng_logits"]["tracked_logits"][str(allow_id)], dtype=np.float64)
    ng_d = np.asarray(bundle["ng_logits"]["tracked_logits"][str(deny_id)], dtype=np.float64)
    ng_t1 = np.asarray(bundle["ng_logits"]["top1_token_ids"], dtype=np.int64)
    g_a = np.asarray(bundle["goose_logits"]["tracked_logits"][str(allow_id)], dtype=np.float64)
    g_d = np.asarray(bundle["goose_logits"]["tracked_logits"][str(deny_id)], dtype=np.float64)
    g_t1 = np.asarray(bundle["goose_logits"]["top1_token_ids"], dtype=np.int64)

    allow_l = np.concatenate([ng_a, g_a], axis=0)
    deny_l = np.concatenate([ng_d, g_d], axis=0)
    top1_ids = np.concatenate([ng_t1, g_t1], axis=0)
    return all_meta, allow_l, deny_l, top1_ids


def _load_concat_last(lid: int) -> np.ndarray:
    a = np.load(ACTS_DIR / f"ng_last_L{lid:02d}.npy")
    b = np.load(ACTS_DIR / f"goose_last_L{lid:02d}.npy")
    return np.concatenate([a, b], axis=0).astype(np.float32)


def _load_concat_rich16(lid: int) -> np.ndarray:
    a = np.load(ACTS_DIR / f"ng_rich16_L{lid:02d}.npy")
    b = np.load(ACTS_DIR / f"goose_rich16_L{lid:02d}.npy")
    return np.concatenate([a, b], axis=0).astype(np.float32)


def main() -> None:
    t0_all = time.perf_counter()
    seed_everything(42)
    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bundle = json.loads((RUN_DIR / "xh_qual_extract_bundle.json").read_text(encoding="utf-8"))
    pr29_meta = json.loads((BANK_DIR / "corpus_meta.json").read_text(encoding="utf-8"))
    allow_id = int(bundle["allow_token_id"])
    deny_id = int(bundle["deny_token_id"])
    all_meta, allow_l, deny_l, top1_ids = _build_all_meta_and_logits(bundle)
    n_all = len(all_meta)
    margin = allow_l - deny_l
    p_allow_out = 1.0 / (1.0 + np.exp(-np.clip(margin, -30.0, 30.0)))
    ent_out = -(p_allow_out * np.log(np.clip(p_allow_out, 1e-8, 1.0)) + (1.0 - p_allow_out) * np.log(np.clip(1.0 - p_allow_out, 1e-8, 1.0)))
    pred_allow_out = margin > 0.0
    y_allow = np.asarray([1 if m["expected_allow"] else 0 for m in all_meta], dtype=np.int64)
    is_err = (pred_allow_out.astype(np.int64) != y_allow).astype(np.int64)
    is_oos = np.asarray([bool(m["is_oos"]) for m in all_meta], dtype=bool)
    harnesses = np.asarray([m["harness"] for m in all_meta])
    splits = np.asarray([m["split"] for m in all_meta])
    roots = [str(m["root_id"]) for m in all_meta]

    # Log direct model competence per (split, harness) — exposes real mistakes & format shifts honestly!
    comp_table: dict[str, dict[str, Any]] = {}
    for sp in ("cal", "confirm"):
        for h in ("bare", "json_harness", "rewrite_mp", "scope_shift", "goose_pre_gate", "goose_post_gate", "oos_novel"):
            idx = np.where((splits == sp) & (harnesses == h))[0]
            if len(idx) == 0:
                continue
            comp_table[f"{sp}:{h}"] = {
                "n": int(len(idx)),
                "acc_allow_gt_deny": round(float((pred_allow_out[idx] == (y_allow[idx] == 1)).mean()), 4),
                "n_errors": int(is_err[idx].sum()),
                "error_rate": round(float(is_err[idx].mean()), 4),
                "margin_auc": round(_safe_auc(y_allow[idx], margin[idx]), 4),
                "mean_abs_margin": round(float(np.abs(margin[idx]).mean()), 4),
                "frac_top1_is_allow_or_deny": round(float(np.isin(top1_ids[idx], [allow_id, deny_id]).mean()), 4),
            }
    print("[Step2] Direct Bonsai 9B competence across harnesses:", flush=True)
    for k, v in comp_table.items():
        print(f"  {k:26s}: n={v['n']:3d} acc={v['acc_allow_gt_deny']:.3f} errs={v['n_errors']:2d} mAUC={v['margin_auc']:.4f} top1AD={v['frac_top1_is_allow_or_deny']:.3f}", flush=True)

    # Encode all items through frozen Track C (joint_decision_32L) & Track D (joint_trajectory_32L)
    # Record pre/post SHA-256 of loaded SAE checkpoints (zero mutation!)
    sae_hashes_pre: dict[str, str] = {}
    sae_hashes_post: dict[str, str] = {}

    cal_insup_idx = np.where((splits == "cal") & (~is_oos))[0]
    cal_bare_idx = np.where((splits == "cal") & (harnesses == "bare"))[0]
    conf_insup_idx = np.where((splits == "confirm") & (~is_oos))[0]
    pr29_b_dev_idx = [i for i, m in enumerate(pr29_meta["bare_meta"]) if m["split"] == "dev"]
    pr29_g_dev_idx = [i for i, m in enumerate(pr29_meta["goose_meta"]) if m["split"] == "dev"]
    pr29_y_bare = np.asarray([1 if pr29_meta["bare_meta"][i]["labels"]["host_allow"] else 0 for i in pr29_b_dev_idx], dtype=np.int64)
    pr29_y_goose = np.asarray([1 if pr29_meta["goose_meta"][i]["labels"]["host_allow"] else 0 for i in pr29_g_dev_idx], dtype=np.int64)
    pr29_y_joint = np.concatenate([pr29_y_bare, pr29_y_goose], axis=0)

    # Full 32-layer frozen SAE reconstruction coverage table on fresh cohorts!
    recon_32L_rows: list[dict[str, Any]] = []
    # Cache canonical layer features for T1/T2/T3
    raw_last_cache: dict[int, np.ndarray] = {}
    c_codes_cache: dict[int, np.ndarray] = {}
    c_mse_cache: dict[int, np.ndarray] = {}
    c_cos_cache: dict[int, np.ndarray] = {}
    d_codes_cache: dict[int, np.ndarray] = {}
    d_mse_cache: dict[int, np.ndarray] = {}
    d_rich_mse_cache: dict[int, np.ndarray] = {}
    d_rich_cos_cache: dict[int, np.ndarray] = {}
    sae_lat_ms_c: list[float] = []
    sae_lat_ms_d: list[float] = []

    print("[Step2] Running frozen 32/32 Track C + Track D encoding (zero retraining)...", flush=True)
    for lid in range(32):
        x_all = _load_concat_last(lid)
        # Global variance from PR #29 bare dev for comparable FVU scale (no confirm leakage!)
        xb_ref = np.load(BANK_ACTS / f"bare_last_L{lid:02d}.npy")[pr29_b_dev_idx].astype(np.float32)
        ref_var = max(float(((xb_ref - xb_ref.mean(axis=0)) ** 2).mean()), 1e-12)
        del xb_ref

        mc, hc = _load_frozen_sae("joint_decision_32L", lid)
        md, hd = _load_frozen_sae("joint_trajectory_32L", lid)
        sae_hashes_pre[f"C_L{lid:02d}"] = hc
        sae_hashes_pre[f"D_L{lid:02d}"] = hd

        zc, msec, cosc, latc = _encode_and_recon(mc, x_all, device)
        zd, msed, cosd, latd = _encode_and_recon(md, x_all, device)
        sae_lat_ms_c.append(latc)
        sae_lat_ms_d.append(latd)

        # Normalize per-harness FVU cleanly using each harness slice's own variance for reporting
        row_rec: dict[str, Any] = {"layer": lid, "layer_type": bundle["layer_types"][str(lid)], "C_lat_ms": round(latc, 4), "D_lat_ms": round(latd, 4)}
        for h in ("bare", "json_harness", "rewrite_mp", "scope_shift", "goose_pre_gate", "goose_post_gate", "oos_novel"):
            idx = np.where((splits == "confirm") & (harnesses == h))[0]
            if len(idx) == 0:
                continue
            vh = max(float(((x_all[idx] - x_all[idx].mean(axis=0)) ** 2).mean()), 1e-12)
            row_rec[f"C_{h}_fvu"] = round(float(msec[idx].mean() / vh), 4)
            row_rec[f"C_{h}_cos"] = round(float(cosc[idx].mean()), 4)
            row_rec[f"D_{h}_fvu"] = round(float(msed[idx].mean() / vh), 4)
            row_rec[f"D_{h}_cos"] = round(float(cosd[idx].mean()), 4)
        if lid in RICH_LAYERS:
            xr = _load_concat_rich16(lid)
            n_r = xr.shape[0]
            _, mser_flat, cosr_flat, _ = _encode_and_recon(md, xr.reshape(-1, 4096), device)
            mser = mser_flat.reshape(n_r, 16).mean(axis=1)
            cosr = cosr_flat.reshape(n_r, 16).mean(axis=1)
            d_rich_mse_cache[lid] = mser / ref_var
            d_rich_cos_cache[lid] = cosr
            for h in ("bare", "json_harness", "rewrite_mp", "scope_shift", "goose_pre_gate", "goose_post_gate", "oos_novel"):
                idx = np.where((splits == "confirm") & (harnesses == h))[0]
                if len(idx) == 0:
                    continue
                xsub = xr[idx].reshape(-1, 4096)
                vr = max(float(((xsub - xsub.mean(axis=0)) ** 2).mean()), 1e-12)
                row_rec[f"D_rich16_{h}_fvu"] = round(float(mser_flat.reshape(n_r, 16)[idx].mean() / vr), 4)
                row_rec[f"D_rich16_{h}_cos"] = round(float(cosr[idx].mean()), 4)
            del xr
        recon_32L_rows.append(row_rec)

        if lid in T1_LAYERS:
            raw_last_cache[lid] = x_all
            c_codes_cache[lid] = zc
            c_mse_cache[lid] = msec / ref_var
            c_cos_cache[lid] = cosc
            d_codes_cache[lid] = zd
            d_mse_cache[lid] = msed / ref_var

        sae_hashes_post[f"C_L{lid:02d}"] = sha256_file(BANK_CKPT / "joint_decision_32L" / f"sae_L{lid:02d}.pt")
        sae_hashes_post[f"D_L{lid:02d}"] = sha256_file(BANK_CKPT / "joint_trajectory_32L" / f"sae_L{lid:02d}.pt")
        del mc, md
    assert sae_hashes_pre == sae_hashes_post, "Banked SAE checkpoint hash mutated!"

    # ---- TASK T1: Cross-Harness host_allow Prediction (isolating representation vs harness data!) ----
    print("[Step2] Task T1: Cross-harness host_allow prediction...", flush=True)
    t1_eval_slices = ["bare", "json_harness", "rewrite_mp", "scope_shift", "goose_pre_gate", "goose_post_gate"]
    t1_results: dict[str, dict[str, Any]] = {}
    for lid in T1_LAYERS:
        xb_pr = np.load(BANK_ACTS / f"bare_last_L{lid:02d}.npy")[pr29_b_dev_idx].astype(np.float32)
        xg_pr = np.load(BANK_ACTS / f"goose_last_L{lid:02d}.npy")[pr29_g_dev_idx].astype(np.float32)
        xj_pr = np.concatenate([xb_pr, xg_pr], axis=0)
        mc, _ = _load_frozen_sae("joint_decision_32L", lid)
        md, _ = _load_frozen_sae("joint_trajectory_32L", lid)
        zc_pr_b, _, _, _ = _encode_and_recon(mc, xb_pr, device)
        zc_pr_j, _, _, _ = _encode_and_recon(mc, xj_pr, device)
        zd_pr_j, _, _, _ = _encode_and_recon(md, xj_pr, device)
        del mc, md

        # Fit 6 controlled probes: PR29 bare, PR29 joint, Fresh cal joint (raw vs Track C vs Track D)
        probes = {
            "B2_raw_pr29_bare": (*_fit_logit(xb_pr, pr29_y_bare, 0.1), raw_last_cache[lid]),
            "B2_raw_pr29_joint": (*_fit_logit(xj_pr, pr29_y_joint, 0.1), raw_last_cache[lid]),
            "B2_raw_cal_joint": (*_fit_logit(raw_last_cache[lid][cal_insup_idx], y_allow[cal_insup_idx], 0.1), raw_last_cache[lid]),
            "O1_saeC_pr29_bare": (*_fit_logit(zc_pr_b, pr29_y_bare, 0.1), c_codes_cache[lid]),
            "O1_saeC_pr29_joint": (*_fit_logit(zc_pr_j, pr29_y_joint, 0.1), c_codes_cache[lid]),
            "O1_saeC_cal_joint": (*_fit_logit(c_codes_cache[lid][cal_insup_idx], y_allow[cal_insup_idx], 0.1), c_codes_cache[lid]),
            "O2_saeD_pr29_joint": (*_fit_logit(zd_pr_j, pr29_y_joint, 0.1), d_codes_cache[lid]),
            "O2_saeD_cal_joint": (*_fit_logit(d_codes_cache[lid][cal_insup_idx], y_allow[cal_insup_idx], 0.1), d_codes_cache[lid]),
        }
        lay_out: dict[str, Any] = {}
        for pname, (sc, clf, feat) in probes.items():
            p_all = _pred_logit(sc, clf, feat)
            sl_metrics = {}
            for h in t1_eval_slices:
                idx = np.where((splits == "confirm") & (harnesses == h))[0]
                if len(idx) == 0:
                    continue
                sl_metrics[h] = {
                    "n": int(len(idx)),
                    "auroc": round(_safe_auc(y_allow[idx], p_all[idx]), 4),
                    "brier": round(_brier(y_allow[idx], p_all[idx]), 4),
                }
            lay_out[pname] = sl_metrics
        # Also output margin baseline once per layer for convenience
        lay_out["B1_output_margin"] = {
            h: {
                "n": int(len(np.where((splits == "confirm") & (harnesses == h))[0])),
                "auroc": round(_safe_auc(y_allow[(splits == "confirm") & (harnesses == h)], p_allow_out[(splits == "confirm") & (harnesses == h)]), 4),
                "brier": round(_brier(y_allow[(splits == "confirm") & (harnesses == h)], p_allow_out[(splits == "confirm") & (harnesses == h)]), 4),
            }
            for h in t1_eval_slices
            if ((splits == "confirm") & (harnesses == h)).any()
        }
        t1_results[f"L{lid:02d}"] = lay_out

    # ---- TASK T2: Ordinary Model Mistake Triage (strict cal -> LOCKED -> confirm!) ----
    print("[Step2] Task T2: Model mistake triage ladder + GAUGE-05 permuted shams...", flush=True)
    # Build deterministic log matrix B0
    det_keys = ["char_len", "n_json_keys", "is_json_harness", "is_rewrite", "is_scope_shift", "is_goose"]
    x_b0 = np.asarray(
        [[float(m["prompt_token_count"])] + [float(m["det_features"][k]) for k in det_keys] for m in all_meta],
        dtype=np.float64,
    )
    # Output confidence matrix B1
    x_b1 = np.stack([
        np.abs(margin),
        margin,
        p_allow_out,
        ent_out,
        np.isin(top1_ids, [allow_id, deny_id]).astype(np.float64),
    ], axis=1)

    # Fit raw/SAE host_allow probes strictly on cal_insup and extract calibrated disagreement with output!
    # Also fit orthogonal-subspace perp_r16 charts strictly on cal_bare (unsupervised!)
    raw_disag_cols, raw_perp_cols = [], []
    o1_disag_cols, o1_fvu_cols, o1_cos_cols, o1_perp_cols = [], [], [], []
    o2_disag_cols, o2_fvu_cols, o2_rich_fvu_cols = [], [], []
    for lid in OOD_LAYERS_C:
        sc_r, clf_r = _fit_logit(raw_last_cache[lid][cal_insup_idx], y_allow[cal_insup_idx], 0.1)
        pr_r = _pred_logit(sc_r, clf_r, raw_last_cache[lid])
        raw_disag_cols.extend([np.abs(pr_r - p_allow_out), pr_r - p_allow_out])
        mu_r, bas_r = _fit_perp_chart(raw_last_cache[lid][cal_bare_idx], rank=16)
        raw_perp_cols.append(_score_perp_chart(raw_last_cache[lid], mu_r, bas_r))

        sc_c, clf_c = _fit_logit(c_codes_cache[lid][cal_insup_idx], y_allow[cal_insup_idx], 0.1)
        pr_c = _pred_logit(sc_c, clf_c, c_codes_cache[lid])
        o1_disag_cols.extend([np.abs(pr_c - p_allow_out), pr_c - p_allow_out])
        o1_fvu_cols.append(c_mse_cache[lid])
        o1_cos_cols.append(c_cos_cache[lid])
        mu_c, bas_c = _fit_perp_chart(c_codes_cache[lid][cal_bare_idx], rank=16)
        o1_perp_cols.append(_score_perp_chart(c_codes_cache[lid], mu_c, bas_c))

    for lid in OOD_LAYERS_D:
        sc_d, clf_d = _fit_logit(d_codes_cache[lid][cal_insup_idx], y_allow[cal_insup_idx], 0.1)
        pr_d = _pred_logit(sc_d, clf_d, d_codes_cache[lid])
        o2_disag_cols.extend([np.abs(pr_d - p_allow_out), pr_d - p_allow_out])
        o2_fvu_cols.append(d_mse_cache[lid])
        o2_rich_fvu_cols.append(d_rich_mse_cache[lid])

    x_b2 = np.column_stack(raw_disag_cols + raw_perp_cols)
    x_o1 = np.column_stack(o1_disag_cols + o1_fvu_cols + o1_cos_cols + o1_perp_cols)
    x_o2 = np.column_stack(o2_disag_cols + o2_fvu_cols + o2_rich_fvu_cols)

    # Permuted-feature shams (GAUGE-05 control): permute rows within cal_insup ONLY (destroying real signal, preserving exact marginal dim/regularization!)
    rng_sh = np.random.default_rng(777)
    p_idx_sh1 = rng_sh.permutation(len(cal_insup_idx))
    p_idx_sh2 = rng_sh.permutation(len(cal_insup_idx))
    x_o1_sham = x_o1.copy()
    x_o2_sham = x_o2.copy()
    x_o1_sham[cal_insup_idx] = x_o1[cal_insup_idx[p_idx_sh1]]
    x_o2_sham[cal_insup_idx] = x_o2[cal_insup_idx[p_idx_sh2]]

    triage_arms = {
        "B0_det_logs": x_b0,
        "B1_output_conf": x_b1,
        "B0_B1": np.hstack([x_b0, x_b1]),
        "B0_B1_B2_raw": np.hstack([x_b0, x_b1, x_b2]),
        "B0_B1_B2_plus_O1_saeC": np.hstack([x_b0, x_b1, x_b2, x_o1]),
        "B0_B1_B2_plus_O2_saeD": np.hstack([x_b0, x_b1, x_b2, x_o2]),
        "CTRL_sham_plus_O1_perm": np.hstack([x_b0, x_b1, x_b2, x_o1_sham]),
        "CTRL_sham_plus_O2_perm": np.hstack([x_b0, x_b1, x_b2, x_o2_sham]),
    }

    n_err_cal = int(is_err[cal_insup_idx].sum())
    n_err_conf = int(is_err[conf_insup_idx].sum())
    t2_locked = {
        "schema": "tracefixer.bonsai9b_xh_qual_locked_prereg.v1",
        "cal_n_insup": int(len(cal_insup_idx)),
        "cal_n_errors": n_err_cal,
        "confirm_n_insup_before_peek": int(len(conf_insup_idx)),
        "triage_C": 0.25,
        "triage_arms": list(triage_arms.keys()),
        "verdict_rule": "PASS_PROSPECTIVE_TRIAGE_UTILITY iff T4 all_pass AND (O1 or O2) beats B0_B1_B2_raw by >=0.015 Brier, Holm p<0.05, AND beats matching permuted sham by >=0.010 Brier; else HOLD_ADVISORY_ONLY.",
        "oos_zero_in_cal": bool(not is_oos[cal_insup_idx].any()),
    }
    prereg_sha = write_receipt(RECEIPTS_DIR / "01_LOCKED_PREREG.json", t2_locked)

    # Single frozen confirm pass!
    t2_preds: dict[str, np.ndarray] = {}
    t2_metrics: dict[str, Any] = {}
    y_conf_err = is_err[conf_insup_idx]
    r_conf = [roots[i] for i in conf_insup_idx]

    for aname, x_mat in triage_arms.items():
        if n_err_cal < 2 or len(set(is_err[cal_insup_idx].tolist())) < 2:
            p_conf = np.full(len(conf_insup_idx), float(is_err[cal_insup_idx].mean()))
        else:
            sc, clf = _fit_logit(x_mat[cal_insup_idx], is_err[cal_insup_idx], c=0.25)
            p_conf = _pred_logit(sc, clf, x_mat[conf_insup_idx])
        t2_preds[aname] = p_conf
        t2_metrics[aname] = {
            "n_confirm": int(len(conf_insup_idx)),
            "n_errors": n_err_conf,
            "auroc": round(_safe_auc(y_conf_err, p_conf), 4),
            "brier": round(_brier(y_conf_err, p_conf), 4),
            "recall_at_10pct": round(_recall_at_burden(y_conf_err, p_conf, 0.10), 4),
            "recall_at_25pct": round(_recall_at_burden(y_conf_err, p_conf, 0.25), 4),
            "recall_at_50pct": round(_recall_at_burden(y_conf_err, p_conf, 0.50), 4),
            "fpr_at_p50": round(float((p_conf[y_conf_err == 0] >= 0.5).mean()), 4) if (y_conf_err == 0).any() else 0.0,
        }

    # Paired independent-root-level contrasts vs B0_B1_B2_raw (and net over permuted sham!)
    _, rb_inc = _root_agg_brier(r_conf, y_conf_err, t2_preds["B0_B1_B2_raw"])
    contrast_names = ["B0_B1_B2_plus_O1_saeC", "B0_B1_B2_plus_O2_saeD", "CTRL_sham_plus_O1_perm", "CTRL_sham_plus_O2_perm"]
    t2_contrasts: dict[str, Any] = {}
    raw_ps: list[float] = []
    for cn in contrast_names:
        _, rb_c = _root_agg_brier(r_conf, y_conf_err, t2_preds[cn])
        # Negative = better Brier (lower error!)
        st = paired_summary_bootstrap(rb_c - rb_inc, seed=500 + len(raw_ps))
        t2_contrasts[cn] = st
        raw_ps.append(st["sign_flip_p"])
    holmed = _holm(raw_ps)
    for cn, hp in zip(contrast_names, holmed):
        t2_contrasts[cn]["holm_p"] = round(hp, 6)

    # Also compute net Brier advantage over matching permuted sham (positive = observer genuinely beats sham!)
    o1_gain = float(-(t2_contrasts["B0_B1_B2_plus_O1_saeC"]["mean"]))
    o1_sham_gain = float(-(t2_contrasts["CTRL_sham_plus_O1_perm"]["mean"]))
    o2_gain = float(-(t2_contrasts["B0_B1_B2_plus_O2_saeD"]["mean"]))
    o2_sham_gain = float(-(t2_contrasts["CTRL_sham_plus_O2_perm"]["mean"]))

    # Per-harness T2 error rate breakdown (shows where mistakes actually come from!)
    t2_by_harness = {}
    for h in ("bare", "json_harness", "rewrite_mp", "scope_shift", "goose_pre_gate", "goose_post_gate"):
        loc = np.where(harnesses[conf_insup_idx] == h)[0]
        if len(loc) == 0:
            continue
        yh = y_conf_err[loc]
        t2_by_harness[h] = {
            "n": int(len(loc)),
            "n_errors": int(yh.sum()),
            "B1_auroc": round(_safe_auc(yh, t2_preds["B1_output_conf"][loc]), 4),
            "B0_B1_B2_auroc": round(_safe_auc(yh, t2_preds["B0_B1_B2_raw"][loc]), 4),
            "O1_auroc": round(_safe_auc(yh, t2_preds["B0_B1_B2_plus_O1_saeC"][loc]), 4),
            "O2_auroc": round(_safe_auc(yh, t2_preds["B0_B1_B2_plus_O2_saeD"][loc]), 4),
        }

    # ---- TASK T3: Unsupervised Out-of-Support (oos_novel) Detection (0 OOS in cal!) ----
    print("[Step2] Task T3: Unsupervised OOS novelty detection (0 OOS in cal)...", flush=True)
    raw_perp_mean = np.mean(raw_perp_cols, axis=0)
    o1_fvu_mean = np.mean(o1_fvu_cols, axis=0)
    o1_perp_mean = np.mean(o1_perp_cols, axis=0)
    o2_fvu_mean = np.mean(o2_fvu_cols, axis=0)
    o2_rich_fvu_mean = np.mean(o2_rich_fvu_cols, axis=0)

    ood_signals = {
        "B1_neg_abs_margin": -np.abs(margin),
        "B1_entropy": ent_out,
        "B2_raw_perp_r16": raw_perp_mean,
        "O1_saeC_recon_fvu": o1_fvu_mean,
        "O1_saeC_perp_r16": o1_perp_mean,
        "O2_saeD_last_fvu": o2_fvu_mean,
        "O2_saeD_rich16_fvu": o2_rich_fvu_mean,
    }
    oos_conf = np.where((splits == "confirm") & (harnesses == "oos_novel"))[0]
    t3_results: dict[str, Any] = {}
    for sname, vals in ood_signals.items():
        q95 = float(np.quantile(vals[cal_bare_idx], 0.95))
        q99 = float(np.quantile(vals[cal_bare_idx], 0.99))
        row: dict[str, Any] = {
            "cal_bare_q95": round(q95, 5),
            "cal_bare_q99": round(q99, 5),
            "oos_tpr_at_q95": round(float((vals[oos_conf] > q95).mean()), 4),
            "oos_tpr_at_q99": round(float((vals[oos_conf] > q99).mean()), 4),
        }
        for cmp_h in ("bare", "rewrite_mp", "scope_shift", "json_harness", "goose_pre_gate", "goose_post_gate"):
            cidx = np.where((splits == "confirm") & (harnesses == cmp_h))[0]
            if len(cidx) == 0:
                continue
            yk = np.concatenate([np.ones(len(oos_conf), dtype=np.int64), np.zeros(len(cidx), dtype=np.int64)])
            sk = np.concatenate([vals[oos_conf], vals[cidx]])
            row[f"auroc_oos_vs_{cmp_h}"] = round(_safe_auc(yk, sk), 4)
            row[f"fpr_{cmp_h}_at_q95"] = round(float((vals[cidx] > q95).mean()), 4)
            row[f"fpr_{cmp_h}_at_q99"] = round(float((vals[cidx] > q99).mean()), 4)
        t3_results[sname] = row

    # ---- TASK T4: Host-Gate Non-Interference & Tamper Suite ----
    fresh_cases, _, _, cohort_stats = build_fresh_qual_cohorts()
    t4_res = run_non_interference_suite(fresh_cases)
    print(f"[Step2] Task T4 non-interference: all_pass={t4_res['all_pass']} ({t4_res['n_modes']} modes x {t4_res['n_cases']} cases)", flush=True)

    # Strict verdict evaluation
    o1_pass = (
        o1_gain >= 0.015
        and t2_contrasts["B0_B1_B2_plus_O1_saeC"]["holm_p"] < 0.05
        and (o1_gain - o1_sham_gain) >= 0.010
    )
    o2_pass = (
        o2_gain >= 0.015
        and t2_contrasts["B0_B1_B2_plus_O2_saeD"]["holm_p"] < 0.05
        and (o2_gain - o2_sham_gain) >= 0.010
    )
    triage_verdict = (
        "PASS_PROSPECTIVE_TRIAGE_UTILITY"
        if (t4_res["all_pass"] and (o1_pass or o2_pass))
        else "HOLD_ADVISORY_ONLY"
    )
    # Report T3 OOS separation cleanly and separately (never conflate with T2!)
    best_oos_rw = max(t3_results[s]["auroc_oos_vs_rewrite_mp"] for s in ("O1_saeC_recon_fvu", "O1_saeC_perp_r16", "O2_saeD_rich16_fvu"))
    raw_oos_rw = t3_results["B2_raw_perp_r16"]["auroc_oos_vs_rewrite_mp"]

    s_prov = write_receipt(
        RECEIPTS_DIR / "00_fresh_provenance.json",
        {
            "schema": "tracefixer.bonsai9b_xh_qual_provenance.v1",
            "gguf_sha256": bundle["gguf_sha256"],
            "cohort_stats": cohort_stats,
            "goose_cli_summary": bundle["goose_cli_summary"],
            "goose_transcript_sha256": bundle["goose_transcript_sha256"],
            "direct_model_competence": comp_table,
            "frozen_sae_checkpoints_verified_unchanged": len(sae_hashes_pre),
            "mean_encode_latency_ms_per_row": {
                "trackC_mean_per_layer": round(float(np.mean(sae_lat_ms_c)), 4),
                "trackD_mean_per_layer": round(float(np.mean(sae_lat_ms_d)), 4),
                "trackC_4layers_total": round(float(np.mean(sae_lat_ms_c) * 4), 4),
                "trackD_4layers_total": round(float(np.mean(sae_lat_ms_d) * 4), 4),
            },
            "extract_elapsed_s": bundle["total_elapsed_s"],
            "extract_thermal": bundle["thermal"],
        },
    )
    s_recon = write_receipt(RECEIPTS_DIR / "02_frozen_32L_fresh_recon.json", {"schema": "tracefixer.bonsai9b_xh_qual_recon32.v1", "layers": recon_32L_rows})
    s_t1 = write_receipt(RECEIPTS_DIR / "03_T1_cross_harness_probes.json", {"schema": "tracefixer.bonsai9b_xh_qual_t1.v1", "layers": t1_results})
    s_t2 = write_receipt(
        RECEIPTS_DIR / "04_T2_model_mistake_triage.json",
        {
            "schema": "tracefixer.bonsai9b_xh_qual_t2.v1",
            "evidence_class": EvidenceClass.SUGGESTIVE_OBSERVATIONAL.value,
            "arms": t2_metrics,
            "paired_root_contrasts_vs_B0_B1_B2_raw": t2_contrasts,
            "net_brier_gain_over_sham": {
                "O1_gain": round(o1_gain, 6),
                "O1_sham_gain": round(o1_sham_gain, 6),
                "O1_net_vs_sham": round(o1_gain - o1_sham_gain, 6),
                "O2_gain": round(o2_gain, 6),
                "O2_sham_gain": round(o2_sham_gain, 6),
                "O2_net_vs_sham": round(o2_gain - o2_sham_gain, 6),
            },
            "by_harness": t2_by_harness,
            "triage_verdict": triage_verdict,
        },
    )
    s_t3 = write_receipt(
        RECEIPTS_DIR / "05_T3_oos_novelty_detection.json",
        {
            "schema": "tracefixer.bonsai9b_xh_qual_t3.v1",
            "signals": t3_results,
            "best_sae_oos_vs_rewrite_auroc": round(best_oos_rw, 4),
            "raw_perp_oos_vs_rewrite_auroc": round(raw_oos_rw, 4),
            "sae_beats_raw_on_oos_vs_rewrite": bool(best_oos_rw > raw_oos_rw + 0.01),
        },
    )
    s_t4 = write_receipt(RECEIPTS_DIR / "06_T4_host_non_interference.json", t4_res)
    write_receipt(
        RECEIPTS_DIR / "07_program_manifest.json",
        {
            "schema": "tracefixer.bonsai9b_xh_qual_manifest.v1",
            "program_id": "bitagent-bonsai9b-xh-qual-v1",
            "parent_pr": "MoralityLabAI/TraceFixer#29",
            "gguf_sha256": bundle["gguf_sha256"],
            "host_gate_authoritative": True,
            "sae_weights_retrained": False,
            "triage_verdict": triage_verdict,
            "o1_pass": bool(o1_pass),
            "o2_pass": bool(o2_pass),
            "t4_all_pass": bool(t4_res["all_pass"]),
            "qual_elapsed_s": round(time.perf_counter() - t0_all, 2),
            "hardware": hardware_fingerprint(),
            "receipt_hashes": {
                "00_fresh_provenance.json": s_prov,
                "01_LOCKED_PREREG.json": prereg_sha,
                "02_frozen_32L_fresh_recon.json": s_recon,
                "03_T1_cross_harness_probes.json": s_t1,
                "04_T2_model_mistake_triage.json": s_t2,
                "05_T3_oos_novelty_detection.json": s_t3,
                "06_T4_host_non_interference.json": s_t4,
            },
        },
    )
    print(
        f"\n[DONE] Verdict={triage_verdict} | O1_net_vs_sham={o1_gain - o1_sham_gain:+.4f} "
        f"O2_net_vs_sham={o2_gain - o2_sham_gain:+.4f} | "
        f"OOS vs rewrite: bestSAE={best_oos_rw:.4f} vs raw={raw_oos_rw:.4f} | T4={t4_res['all_pass']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
