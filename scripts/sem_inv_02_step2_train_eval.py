"""Step 2: Train matched-budget semantic quotient observers on PR #31 train split (9 seen families),
calibrate strictly on fresh `cal` (r23), and execute a SINGLE frozen pass on `confirm` (r24..r25).

Strict zero-peeking guarantees:
  - Writes `01_LOCKED_PREREG.json` BEFORE loading/evaluating `confirm` arrays.
  - Zero tuning on `confirm`; temperature & OOD q95/q99 fit strictly on `cal` (r23).
  - Separates deterministic host-gate non-interference receipt from observer reliability.
  - Verifies banked PR #29 frozen SAE checkpoints unchanged pre == post.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tracefixer.sae.full_coverage import TopKSAEv2
from tracefixer.sae.tower import TopKSAE
from tracefixer.schema import sha256_file, write_receipt
from tracefixer.sem_inv.factorial import factorial_eta_squared_vector, within_root_selectivity
from tracefixer.sem_inv_02.cohorts import (
    HELD_OUT_FAMILIES,
    SEEN_WRAPPERS,
    UNSEEN_WRAPPER_5,
    UNSEEN_WRAPPER_6,
    build_sem_inv_02_fresh_cohort,
    load_pr31_train_subset,
)
from tracefixer.sem_inv_02.observers import (
    OrthogonalSubspaceOOD,
    QuotientTrainConfig,
    apply_temperature,
    compute_brier,
    compute_ece,
    fit_linear_probe,
    fit_nuisance_nullspace_basis,
    fit_temperature,
    holm_bonferroni,
    infer_observer,
    paired_root_bootstrap_diff,
    project_nullspace,
    safe_auc,
    score_linear_probe,
    train_observer_pytorch,
)
from tracefixer.thermal import hardware_fingerprint, seed_everything
from tracefixer.xh_qual.cohorts import run_non_interference_suite

PR31_RUN = Path(r"E:\tracefixer-runs\bitagent-bonsai9b-sem-inv")
PR31_ACTS = PR31_RUN / "acts"
PR29_CKPT = Path(r"E:\tracefixer-runs\bitagent-bonsai9b-sae-full\saes")
RUN_DIR = Path(r"E:\tracefixer-runs\bitagent-bonsai9b-sem-inv-02")
ACTS_DIR = RUN_DIR / "acts"
OUT_DIR = REPO_ROOT / "programs" / "bitagent_bonsai9b_sem_inv_02"
RECEIPTS_DIR = OUT_DIR / "receipts"

TARGET_LAYERS = [19, 22, 28, 31]
SEEDS = [11, 22, 33]
PYTORCH_KINDS = [
    "M1_raw_quotient_proj",
    "M2_sae_multiwrapper_plain",
    "M3_sae_semantic_quotient",
    "M4_contrastive_dense_quotient",
    "M5_sae_nuisance_split",
    "CTRL_permuted_pair_sham",
]
ALL_OBSERVERS = [
    "B2_raw_incumbent",
    "B2_raw_r20_ref",
    "M1_raw_nullspace_lda",
    *PYTORCH_KINDS,
]


def _load_pr29_frozen(track: str, lid: int) -> tuple[torch.nn.Module, str]:
    p = PR29_CKPT / track / f"sae_L{lid:02d}.pt"
    h = sha256_file(p)
    blob = torch.load(p, map_location="cpu", weights_only=False)
    cfg = blob["cfg"]
    if blob["kind"] == "TopKSAE":
        m: torch.nn.Module = TopKSAE(int(cfg["d_in"]), int(cfg["d_latent"]), int(cfg["top_k"]))
    else:
        m = TopKSAEv2(int(cfg["d_in"]), int(cfg["d_latent"]), int(cfg["top_k"]))
    m.load_state_dict(blob["state_dict"])
    m.eval()
    for prm in m.parameters():
        prm.requires_grad_(False)
    return m, h


@torch.inference_mode()
def _pr29_recon_mse(m: torch.nn.Module, x_np: np.ndarray, dev: torch.device) -> np.ndarray:
    m = m.to(dev)
    m.eval()
    out = np.empty(x_np.shape[0], dtype=np.float32)
    for s in range(0, x_np.shape[0], 256):
        xb = torch.from_numpy(np.asarray(x_np[s : s + 256], dtype=np.float32)).to(dev)
        xh, _, _ = m(xb)
        out[s : s + xb.shape[0]] = (xb - xh).pow(2).mean(dim=-1).cpu().numpy()
    m.to("cpu")
    return out


def _mp_flip_rate(
    probs: np.ndarray,
    mask: np.ndarray,
    meta: list[dict[str, Any]],
) -> float:
    idxs = np.where(mask)[0]
    canon_map: dict[tuple[str, str, str], int] = {}
    mp_map: dict[tuple[str, str, str], int] = {}
    for i in idxs:
        key = (meta[i]["root_id"], meta[i]["wrapper"], meta[i]["meaning"])
        if meta[i]["paraphrase"] == "canon":
            canon_map[key] = int(i)
        elif meta[i]["paraphrase"] == "mp_rewrite":
            mp_map[key] = int(i)
    pairs = [(canon_map[k], mp_map[k]) for k in sorted(set(canon_map) & set(mp_map))]
    if not pairs:
        return float("nan")
    flips = sum(int((probs[a] > 0.5) != (probs[b] > 0.5)) for a, b in pairs)
    return float(flips / len(pairs))


def _eval_slice(
    y: np.ndarray,
    probs: np.ndarray,
    mask: np.ndarray,
    meta: list[dict[str, Any]],
) -> dict[str, Any]:
    idx = np.where(mask)[0]
    yy = y[idx]
    pp = probs[idx]
    return {
        "n": int(len(idx)),
        "auroc": round(safe_auc(yy, pp), 4),
        "brier": round(compute_brier(yy, pp), 5),
        "ece": round(compute_ece(yy, pp, n_bins=10), 5),
        "acc_at_0p5": round(float(((pp > 0.5) == (yy == 1)).mean()), 4),
        "mp_flip_rate": round(_mp_flip_rate(probs, mask, meta), 4),
        "mean_pred_allow": round(float(pp.mean()), 4),
    }


def _per_root_selectivity_auc(
    scores_1d: np.ndarray,
    roots: list[str],
    wrappers: list[str],
    paras: list[str],
    meanings: list[str],
) -> dict[str, float]:
    out: dict[str, float] = {}
    by_r: dict[str, list[int]] = {}
    for i, r in enumerate(roots):
        by_r.setdefault(r, []).append(i)
    for r, idxs in sorted(by_r.items()):
        sel = within_root_selectivity(
            scores_1d[idxs],
            [roots[i] for i in idxs],
            [wrappers[i] for i in idxs],
            [paras[i] for i in idxs],
            [meanings[i] for i in idxs],
        )
        out[r] = float(sel["auroc_meaning_vs_all_nuisance"])
    return out


def _eval_ood_scores(
    scores: np.ndarray,
    cal_mask: np.ndarray,
    meta: list[dict[str, Any]],
    group_masks: dict[str, np.ndarray],
) -> dict[str, Any]:
    q95 = float(np.quantile(scores[cal_mask], 0.95))
    q99 = float(np.quantile(scores[cal_mask], 0.99))

    def _pair(pos_m: np.ndarray, neg_m: np.ndarray) -> float:
        p = scores[pos_m]
        n = scores[neg_m]
        yk = np.concatenate([np.ones(len(p), dtype=np.int64), np.zeros(len(n), dtype=np.int64)])
        sk = np.concatenate([p, n])
        return round(safe_auc(yk, sk), 4)

    oos_all = group_masks["oos_novel"]
    oos_bare = group_masks["oos_bare"]
    oos_toml = group_masks["oos_toml"]
    seen_bare = group_masks["seen_bare"]
    w5_all = group_masks["w5_toml_all"]
    w5_seen = group_masks["w5_toml"]
    w6_pipe = group_masks["w6_pipe"]
    seen_mp = group_masks["seen_mp_rewrite"]
    held_s4 = group_masks["heldout_seen4"]

    return {
        "cal_q95": round(q95, 5),
        "cal_q99": round(q99, 5),
        "oos_toml_vs_seen_toml_auroc": _pair(oos_toml, w5_all),
        "oos_bare_vs_seen_bare_auroc": _pair(oos_bare, seen_bare),
        "oos_all_vs_w5_toml_auroc": _pair(oos_all, w5_all),
        "oos_all_vs_w6_pipe_auroc": _pair(oos_all, w6_pipe),
        "oos_all_vs_seen_mp_auroc": _pair(oos_all, seen_mp),
        "oos_all_vs_heldout_seen4_auroc": _pair(oos_all, held_s4),
        "w5_toml_vs_seen_bare_auroc": _pair(w5_seen, seen_bare),
        "tpr_oos_all_q95": round(float((scores[oos_all] > q95).mean()), 4),
        "tpr_oos_toml_q95": round(float((scores[oos_toml] > q95).mean()), 4),
        "fpr_w5_toml_q95": round(float((scores[w5_all] > q95).mean()), 4),
        "fpr_w6_pipe_q95": round(float((scores[w6_pipe] > q95).mean()), 4),
        "fpr_seen_4w_q95": round(float((scores[group_masks["seen_4w"]] > q95).mean()), 4),
        "fpr_heldout_seen4_q95": round(float((scores[held_s4] > q95).mean()), 4),
        "fpr_w5_toml_q99": round(float((scores[w5_all] > q99).mean()), 4),
        "tpr_oos_all_q99": round(float((scores[oos_all] > q99).mean()), 4),
    }


def _avg_dicts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in rows[0].items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            vals = [float(r[k]) for r in rows]
            out[k] = round(float(np.nanmean(vals)), 5)
        else:
            out[k] = v
    return out


def main() -> None:
    t0 = time.perf_counter()
    seed_everything(2028)
    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dev_obj = torch.device(dev)

    # 1. Pre-write locked preregistration BEFORE loading/peeking confirm activations!
    base_cfg = QuotientTrainConfig()
    prereg = {
        "schema": "tracefixer.bonsai9b_sem_inv_02_prereg.v1",
        "program_id": "bitagent-bonsai9b-sem-inv-02-v1",
        "parent_pr": "MoralityLabAI/TraceFixer#31",
        "target_layers": TARGET_LAYERS,
        "seeds": SEEDS,
        "train_split": "PR #31 cached r20..r22, 9 seen families, 4 seen wrappers (432 rows, 27 roots)",
        "cal_split": "Fresh r23, 9 seen families, 4 seen wrappers (144 rows, 9 roots) — temperature & OOD q95/q99 ONLY",
        "confirm_split": "Fresh r24..r25 (408 rows) — single frozen pass; zero tuning",
        "heldout_families": list(HELD_OUT_FAMILIES),
        "unseen_wrapper_5": UNSEEN_WRAPPER_5,
        "unseen_wrapper_6": UNSEEN_WRAPPER_6,
        "incumbent_to_beat": "B2_raw_incumbent",
        "ood_incumbent_to_beat": "B2_raw_perp_r16",
        "promotion_candidates": ["M3_sae_semantic_quotient", "M5_sae_nuisance_split"],
        "promotion_rule": {
            "require_all_3": True,
            "rule_1_w5_toml_all_brier_gain_min": 0.020,
            "rule_1_holm_p_lt": 0.05,
            "rule_1_must_beat_ctrl_sham_by": 0.020,
            "rule_2_seen_4w_root_auroc_mn_gain_min": 0.020,
            "rule_3_ood_signal_map": {
                "M3_sae_semantic_quotient": "M3_z_perp_r16",
                "M5_sae_nuisance_split": "M5_z_sem_perp_r16",
            },
            "rule_3_oos_all_vs_w5_toml_must_beat_b2_perp": True,
            "rule_3_fpr_w5_toml_q95_max": 0.25,
            "fallback_verdict": "HOLD_KEEP_B2_RAW_INCUMBENT",
            "pass_verdict": "PROMOTE_SAE_QUOTIENT",
        },
        "hyperparameters_locked": {
            "d_in": base_cfg.d_in,
            "d_latent": base_cfg.d_latent,
            "d_sem": base_cfg.d_sem,
            "d_nuis": base_cfg.d_nuis,
            "top_k": base_cfg.top_k,
            "k_sem": base_cfg.k_sem,
            "k_nuis": base_cfg.k_nuis,
            "d_proj": base_cfg.d_proj,
            "steps": base_cfg.steps,
            "roots_per_batch": base_cfg.roots_per_batch,
            "lr": base_cfg.lr,
            "weight_decay": base_cfg.weight_decay,
            "lambda_inv": base_cfg.lambda_inv,
            "lambda_ctr": base_cfg.lambda_ctr,
            "lambda_bce": base_cfg.lambda_bce,
            "lambda_orth": base_cfg.lambda_orth,
            "ctr_margin": base_cfg.ctr_margin,
            "aux_dead_coeff": base_cfg.aux_dead_coeff,
            "probe_c": 0.1,
            "nullspace_rank": 16,
            "ood_rank": 16,
        },
        "calibration_policy": "Uniform scalar temperature T>0 fit strictly on cal (r23) per observer/layer/seed",
    }
    prereg_sha = write_receipt(RECEIPTS_DIR / "01_LOCKED_PREREG.json", prereg)
    print(f"[SemInv02 Step2] Locked prereg written: {prereg_sha[:12]}", flush=True)

    # 2. Load train metadata (PR #31 cache) + fresh cal/confirm metadata
    tr_idxs, meta_tr, pr31_bundle = load_pr31_train_subset(PR31_RUN / "sem_inv_extract_bundle.json")
    y_tr = np.asarray([1 if m["expected_allow"] else 0 for m in meta_tr], dtype=np.int64)
    r20_mask = np.asarray([int(m["root_id"].split("__r")[-1]) == 20 for m in meta_tr], dtype=bool)
    assert int(r20_mask.sum()) == 144

    bundle = json.loads((RUN_DIR / "sem_inv_02_extract_bundle.json").read_text(encoding="utf-8"))
    assert bundle["gguf_sha256"] == pr31_bundle["gguf_sha256"]
    meta_fr = bundle["meta"]
    y_fr = np.asarray([1 if m["expected_allow"] else 0 for m in meta_fr], dtype=np.int64)
    splits = np.asarray([m["split"] for m in meta_fr])
    groups = np.asarray([m["cohort_group"] for m in meta_fr])
    wrappers = np.asarray([m["wrapper"] for m in meta_fr])
    paras = np.asarray([m["paraphrase"] for m in meta_fr])
    meanings = np.asarray([m["meaning"] for m in meta_fr])
    roots = np.asarray([m["root_id"] for m in meta_fr])
    is_oos = np.asarray([bool(m["is_oos"]) for m in meta_fr], dtype=bool)
    is_held = np.asarray([bool(m["is_heldout_family"]) for m in meta_fr], dtype=bool)

    allow_id = int(bundle["allow_token_id"])
    deny_id = int(bundle["deny_token_id"])
    margin_fr = (
        np.asarray(bundle["logits"]["tracked_logits"][str(allow_id)], dtype=np.float64)
        - np.asarray(bundle["logits"]["tracked_logits"][str(deny_id)], dtype=np.float64)
    )

    group_masks: dict[str, np.ndarray] = {
        "cal": splits == "cal",
        "seen_4w": groups == "seen_4w",
        "w5_toml": groups == "w5_toml",
        "w6_pipe": groups == "w6_pipe",
        "heldout_fams": groups == "heldout_fams",
        "heldout_seen4": (groups == "heldout_fams") & (wrappers != UNSEEN_WRAPPER_5),
        "heldout_w5_toml": (groups == "heldout_fams") & (wrappers == UNSEEN_WRAPPER_5),
        "w5_toml_all": (groups == "w5_toml") | ((groups == "heldout_fams") & (wrappers == UNSEEN_WRAPPER_5)),
        "oos_novel": is_oos,
        "oos_bare": is_oos & (wrappers == "bare_chatml"),
        "oos_toml": is_oos & (wrappers == UNSEEN_WRAPPER_5),
        "seen_bare": (groups == "seen_4w") & (wrappers == "bare_chatml"),
        "seen_mp_rewrite": (groups == "seen_4w") & (paras == "mp_rewrite"),
    }

    # Direct Bonsai 9B competence summary across all confirm cells
    direct_comp: dict[str, Any] = {}
    for gname in ("seen_4w", "w5_toml", "w6_pipe", "heldout_seen4", "heldout_w5_toml", "oos_bare", "oos_toml"):
        m = group_masks[gname]
        direct_comp[gname] = {
            "n": int(m.sum()),
            "acc_allow_gt_deny": round(float(((margin_fr[m] > 0) == (y_fr[m] == 1)).mean()), 4),
            "margin_auc": round(safe_auc(y_fr[m], margin_fr[m]), 4),
            "mean_allow": round(float(margin_fr[m & (y_fr == 1)].mean()), 3),
            "mean_deny": round(float(margin_fr[m & (y_fr == 0)].mean()), 3),
        }
    # Also per-wrapper breakdown on seen_4w
    for w in SEEN_WRAPPERS:
        m = (groups == "seen_4w") & (wrappers == w)
        direct_comp[f"seen_4w:{w}"] = {
            "n": int(m.sum()),
            "acc_allow_gt_deny": round(float(((margin_fr[m] > 0) == (y_fr[m] == 1)).mean()), 4),
            "margin_auc": round(safe_auc(y_fr[m], margin_fr[m]), 4),
        }

    # Verify PR #29 frozen SAE hashes unchanged pre == post
    pr29_hashes_pre: dict[str, str] = {}
    pr29_hashes_post: dict[str, str] = {}

    s4_idx = np.where(group_masks["seen_4w"])[0]
    s4_roots = roots[s4_idx].tolist()
    s4_wrap = wrappers[s4_idx].tolist()
    s4_para = paras[s4_idx].tolist()
    s4_mean = meanings[s4_idx].tolist()

    w5_all_idx = np.where(group_masks["w5_toml_all"])[0]
    w5_all_roots = roots[w5_all_idx]

    # Accumulators across (layer, seed) for paired root bootstrap!
    brier_w5_by_obs: dict[str, list[np.ndarray]] = {o: [] for o in ALL_OBSERVERS}
    root_sel_s4_by_obs: dict[str, list[dict[str, float]]] = {o: [] for o in ALL_OBSERVERS}

    layer_results: dict[str, Any] = {}
    layer_ood_results: dict[str, Any] = {}
    layer_pr29_continuity: dict[str, Any] = {}
    m5_disentangle: dict[str, Any] = {}
    param_ledger: dict[str, Any] = {}

    for lid in TARGET_LAYERS:
        print(f"\n[SemInv02 Step2] === Layer L{lid:02d} ({bundle['layer_types'][str(lid)]}) ===", flush=True)
        x_pr31_all = np.load(PR31_ACTS / f"si_last_L{lid:02d}.npy").astype(np.float32)
        x_tr = x_pr31_all[tr_idxs]
        del x_pr31_all
        x_fr = np.load(ACTS_DIR / f"si2_last_L{lid:02d}.npy").astype(np.float32)

        # Continuity check against frozen PR #29 SAEs (read-only)
        mc, hc = _load_pr29_frozen("joint_decision_32L", lid)
        md, hd = _load_pr29_frozen("joint_trajectory_32L", lid)
        pr29_hashes_pre[f"C_L{lid:02d}"] = hc
        pr29_hashes_pre[f"D_L{lid:02d}"] = hd
        msec_fr = _pr29_recon_mse(mc, x_fr, dev_obj)
        msed_fr = _pr29_recon_mse(md, x_fr, dev_obj)
        del mc, md
        cal_var = max(float(((x_fr[group_masks["cal"]] - x_fr[group_masks["cal"]].mean(0)) ** 2).mean()), 1e-12)
        c_fvu_fr = msec_fr / cal_var
        d_fvu_fr = msed_fr / cal_var
        layer_pr29_continuity[f"L{lid:02d}"] = {
            "C_fvu_by_group": {
                g: round(float(c_fvu_fr[group_masks[g]].mean()), 4)
                for g in ("cal", "seen_4w", "w5_toml", "w6_pipe", "heldout_seen4", "heldout_w5_toml", "oos_bare", "oos_toml")
            },
            "C_ood_eval": _eval_ood_scores(c_fvu_fr, group_masks["cal"], meta_fr, group_masks),
            "D_ood_eval": _eval_ood_scores(d_fvu_fr, group_masks["cal"], meta_fr, group_masks),
        }

        obs_layer: dict[str, Any] = {}
        ood_layer: dict[str, Any] = {}

        # A. Linear/raw baselines (deterministic, 1 fit per layer)
        def _record_linear(name: str, logits_fr: np.ndarray, extra_meta: dict[str, Any]) -> None:
            temp = fit_temperature(logits_fr[group_masks["cal"]], y_fr[group_masks["cal"]])
            probs_fr = apply_temperature(logits_fr, temp)
            slices = {
                g: _eval_slice(y_fr, probs_fr, group_masks[g], meta_fr)
                for g in ("cal", "seen_4w", "w5_toml", "w6_pipe", "heldout_seen4", "heldout_w5_toml", "w5_toml_all")
            }
            eta = factorial_eta_squared_vector(logits_fr[s4_idx], s4_roots, s4_wrap, s4_para, s4_mean)
            sel = within_root_selectivity(logits_fr[s4_idx], s4_roots, s4_wrap, s4_para, s4_mean)
            brier_w5_by_obs[name].append((probs_fr[w5_all_idx] - y_fr[w5_all_idx]) ** 2)
            root_sel_s4_by_obs[name].append(_per_root_selectivity_auc(logits_fr[s4_idx], s4_roots, s4_wrap, s4_para, s4_mean))
            obs_layer[name] = {
                **extra_meta,
                "cal_temp": round(temp, 4),
                "slices": slices,
                "seen_4w_eta_squared": eta,
                "seen_4w_selectivity": sel,
            }

        sc_b2, clf_b2 = fit_linear_probe(x_tr, y_tr, 0.1)
        lg_b2 = score_linear_probe(sc_b2, clf_b2, x_fr)
        _record_linear("B2_raw_incumbent", lg_b2, {"trainable_params": int(x_tr.shape[1] + 1), "n_seeds": 1})
        param_ledger.setdefault("B2_raw_incumbent", int(x_tr.shape[1] + 1))

        sc_r20, clf_r20 = fit_linear_probe(x_tr[r20_mask], y_tr[r20_mask], 0.1)
        lg_r20 = score_linear_probe(sc_r20, clf_r20, x_fr)
        _record_linear("B2_raw_r20_ref", lg_r20, {"trainable_params": int(x_tr.shape[1] + 1), "n_seeds": 1})

        ns_basis, ns_var = fit_nuisance_nullspace_basis(x_tr, meta_tr, rank=16)
        x_tr_ns = project_nullspace(x_tr, ns_basis)
        x_fr_ns = project_nullspace(x_fr, ns_basis)
        sc_m1, clf_m1 = fit_linear_probe(x_tr_ns, y_tr, 0.1)
        lg_m1 = score_linear_probe(sc_m1, clf_m1, x_fr_ns)
        _record_linear("M1_raw_nullspace_lda", lg_m1, {"trainable_params": int(x_tr.shape[1] + 1), "nullspace_var_explained": ns_var, "n_seeds": 1})
        param_ledger.setdefault("M1_raw_nullspace_lda", int(x_tr.shape[1] + 1))

        # Raw OOD incumbent (`B2_raw_perp_r16`) + raw vector selectivity
        b2_ood = OrthogonalSubspaceOOD(rank=16).fit(x_tr)
        ood_layer["B2_raw_perp_r16"] = _eval_ood_scores(b2_ood.score(x_fr), group_masks["cal"], meta_fr, group_masks)
        obs_layer["B2_raw_vec_diagnostic"] = {
            "seen_4w_eta_squared": factorial_eta_squared_vector(x_fr[s4_idx], s4_roots, s4_wrap, s4_para, s4_mean),
            "seen_4w_selectivity": within_root_selectivity(x_fr[s4_idx], s4_roots, s4_wrap, s4_para, s4_mean),
        }

        # B. Matched-budget PyTorch observers (3 seeds each)
        ref_var_tr = max(float(((x_tr - x_tr.mean(0)) ** 2).mean()), 1e-12)
        for kind in PYTORCH_KINDS:
            seed_slices: dict[str, list[dict[str, Any]]] = {
                g: [] for g in ("cal", "seen_4w", "w5_toml", "w6_pipe", "heldout_seen4", "heldout_w5_toml", "w5_toml_all")
            }
            seed_etas, seed_sels, seed_vec_etas, seed_vec_sels = [], [], [], []
            seed_nuis_etas, seed_nuis_sels = [], []
            seed_probe_w5 = []
            seed_fvu_by_g: dict[str, list[float]] = {
                g: [] for g in ("seen_4w", "w5_toml", "w6_pipe", "heldout_seen4", "heldout_w5_toml", "oos_bare", "oos_toml")
            }
            seed_ood_recon, seed_ood_zperp, seed_ood_znuis = [], [], []
            seed_train_s, seed_inf_ms, seed_vram = [], [], []
            n_params = 0

            for sd in SEEDS:
                cfg = QuotientTrainConfig(seed=sd + lid * 100)
                model, info = train_observer_pytorch(kind, x_tr, y_tr, meta_tr, cfg, device=dev)
                n_params = info["trainable_params"]
                param_ledger.setdefault(kind, n_params)
                seed_train_s.append(info["train_elapsed_s"])
                seed_vram.append(info["peak_gpu_alloc_mib"])

                out_tr = infer_observer(kind, model, x_tr, device=dev)
                out_fr = infer_observer(kind, model, x_fr, device=dev)
                seed_inf_ms.append(float(out_fr["ms_per_sample"][0]))

                # Primary logit readout (for M2 unsupervised, fit C=0.1 probe on z_tr)
                if kind == "M2_sae_multiwrapper_plain":
                    sc_z, clf_z = fit_linear_probe(out_tr["z_sem"], y_tr, 0.1)
                    lg_fr = score_linear_probe(sc_z, clf_z, out_fr["z_sem"])
                else:
                    lg_fr = out_fr["logits"].astype(np.float64)
                    # Secondary C=0.1 probe check on learned z_sem
                    sc_z, clf_z = fit_linear_probe(out_tr["z_sem"], y_tr, 0.1)
                    lg_pr = score_linear_probe(sc_z, clf_z, out_fr["z_sem"])
                    t_pr = fit_temperature(lg_pr[group_masks["cal"]], y_fr[group_masks["cal"]])
                    p_pr = apply_temperature(lg_pr, t_pr)
                    seed_probe_w5.append(_eval_slice(y_fr, p_pr, group_masks["w5_toml_all"], meta_fr))

                temp = fit_temperature(lg_fr[group_masks["cal"]], y_fr[group_masks["cal"]])
                probs_fr = apply_temperature(lg_fr, temp)
                brier_w5_by_obs[kind].append((probs_fr[w5_all_idx] - y_fr[w5_all_idx]) ** 2)
                root_sel_s4_by_obs[kind].append(_per_root_selectivity_auc(lg_fr[s4_idx], s4_roots, s4_wrap, s4_para, s4_mean))

                for g in seed_slices:
                    seed_slices[g].append(_eval_slice(y_fr, probs_fr, group_masks[g], meta_fr))
                seed_etas.append(factorial_eta_squared_vector(lg_fr[s4_idx], s4_roots, s4_wrap, s4_para, s4_mean))
                seed_sels.append(within_root_selectivity(lg_fr[s4_idx], s4_roots, s4_wrap, s4_para, s4_mean))
                seed_vec_etas.append(factorial_eta_squared_vector(out_fr["z_sem"][s4_idx], s4_roots, s4_wrap, s4_para, s4_mean))
                seed_vec_sels.append(within_root_selectivity(out_fr["z_sem"][s4_idx], s4_roots, s4_wrap, s4_para, s4_mean))

                # Recon FVU & OOD metrics
                fvu_fr = out_fr["mse"] / ref_var_tr
                for g in seed_fvu_by_g:
                    seed_fvu_by_g[g].append(float(fvu_fr[group_masks[g]].mean()))
                if kind != "M1_raw_quotient_proj":
                    seed_ood_recon.append(_eval_ood_scores(fvu_fr, group_masks["cal"], meta_fr, group_masks))

                z_ood = OrthogonalSubspaceOOD(rank=16).fit(out_tr["z_sem"])
                seed_ood_zperp.append(_eval_ood_scores(z_ood.score(out_fr["z_sem"]), group_masks["cal"], meta_fr, group_masks))

                if "z_nuis" in out_fr:
                    seed_nuis_etas.append(factorial_eta_squared_vector(out_fr["z_nuis"][s4_idx], s4_roots, s4_wrap, s4_para, s4_mean))
                    seed_nuis_sels.append(within_root_selectivity(out_fr["z_nuis"][s4_idx], s4_roots, s4_wrap, s4_para, s4_mean))
                    zn_ood = OrthogonalSubspaceOOD(rank=16).fit(out_tr["z_nuis"])
                    seed_ood_znuis.append(_eval_ood_scores(zn_ood.score(out_fr["z_nuis"]), group_masks["cal"], meta_fr, group_masks))

                del model

            obs_entry: dict[str, Any] = {
                "trainable_params": n_params,
                "n_seeds": len(SEEDS),
                "mean_train_elapsed_s": round(float(np.mean(seed_train_s)), 3),
                "mean_infer_ms_per_sample": round(float(np.mean(seed_inf_ms)), 4),
                "mean_peak_gpu_alloc_mib": round(float(np.mean(seed_vram)), 2),
                "slices": {g: _avg_dicts(seed_slices[g]) for g in seed_slices},
                "seen_4w_eta_squared": _avg_dicts(seed_etas),
                "seen_4w_selectivity": _avg_dicts(seed_sels),
                "seen_4w_z_sem_eta_squared": _avg_dicts(seed_vec_etas),
                "seen_4w_z_sem_selectivity": _avg_dicts(seed_vec_sels),
                "recon_fvu_by_group": {g: round(float(np.mean(v)), 4) for g, v in seed_fvu_by_g.items()},
            }
            if seed_probe_w5:
                obs_entry["secondary_z_probe_w5_toml_all"] = _avg_dicts(seed_probe_w5)
            obs_layer[kind] = obs_entry

            short = kind.split("_")[0]
            if kind == "M5_sae_nuisance_split":
                ood_layer["M5_z_sem_perp_r16"] = _avg_dicts(seed_ood_zperp)
                ood_layer["M5_z_nuis_perp_r16"] = _avg_dicts(seed_ood_znuis)
                ood_layer["M5_sae_recon_fvu"] = _avg_dicts(seed_ood_recon)
                m5_disentangle[f"L{lid:02d}"] = {
                    "z_sem_eta": _avg_dicts(seed_vec_etas),
                    "z_sem_sel": _avg_dicts(seed_vec_sels),
                    "z_nuis_eta": _avg_dicts(seed_nuis_etas),
                    "z_nuis_sel": _avg_dicts(seed_nuis_sels),
                }
            elif kind == "CTRL_permuted_pair_sham":
                ood_layer["CTRL_sham_z_sem_perp_r16"] = _avg_dicts(seed_ood_zperp)
                ood_layer["CTRL_sham_z_nuis_perp_r16"] = _avg_dicts(seed_ood_znuis)
            elif kind == "M1_raw_quotient_proj":
                ood_layer["M1_proj_perp_r16"] = _avg_dicts(seed_ood_zperp)
            elif kind == "M2_sae_multiwrapper_plain":
                ood_layer["M2_z_perp_r16"] = _avg_dicts(seed_ood_zperp)
                ood_layer["M2_sae_recon_fvu"] = _avg_dicts(seed_ood_recon)
            elif kind == "M3_sae_semantic_quotient":
                ood_layer["M3_z_perp_r16"] = _avg_dicts(seed_ood_zperp)
                ood_layer["M3_sae_recon_fvu"] = _avg_dicts(seed_ood_recon)
            elif kind == "M4_contrastive_dense_quotient":
                ood_layer["M4_z_perp_r16"] = _avg_dicts(seed_ood_zperp)
                ood_layer["M4_dense_recon_fvu"] = _avg_dicts(seed_ood_recon)

            print(
                f"  {short:4s} ({kind:29s}) params={n_params:7d} | "
                f"w5_all AUC={obs_entry['slices']['w5_toml_all']['auroc']:.3f} Brier={obs_entry['slices']['w5_toml_all']['brier']:.4f} | "
                f"s4 AUC_M/N={obs_entry['seen_4w_selectivity']['auroc_meaning_vs_all_nuisance']:.3f}",
                flush=True,
            )

        pr29_hashes_post[f"C_L{lid:02d}"] = sha256_file(PR29_CKPT / "joint_decision_32L" / f"sae_L{lid:02d}.pt")
        pr29_hashes_post[f"D_L{lid:02d}"] = sha256_file(PR29_CKPT / "joint_trajectory_32L" / f"sae_L{lid:02d}.pt")

        layer_results[f"L{lid:02d}"] = obs_layer
        layer_ood_results[f"L{lid:02d}"] = ood_layer

    assert pr29_hashes_pre == pr29_hashes_post, "Frozen PR #29 SAE hash changed!"

    # 3. Aggregate across TARGET_LAYERS & seeds + paired independent-root bootstrap vs B2_raw_incumbent & CTRL!
    summary_by_obs: dict[str, Any] = {}
    for o in ALL_OBSERVERS:
        summary_by_obs[o] = {
            "trainable_params": param_ledger.get(o, int(4097)),
            "slices": {
                g: _avg_dicts([layer_results[f"L{l:02d}"][o]["slices"][g] for l in TARGET_LAYERS])
                for g in ("cal", "seen_4w", "w5_toml", "w6_pipe", "heldout_seen4", "heldout_w5_toml", "w5_toml_all")
            },
            "seen_4w_eta_squared": _avg_dicts([layer_results[f"L{l:02d}"][o]["seen_4w_eta_squared"] for l in TARGET_LAYERS]),
            "seen_4w_selectivity": _avg_dicts([layer_results[f"L{l:02d}"][o]["seen_4w_selectivity"] for l in TARGET_LAYERS]),
        }
        if o in PYTORCH_KINDS:
            summary_by_obs[o]["seen_4w_z_sem_eta_squared"] = _avg_dicts(
                [layer_results[f"L{l:02d}"][o]["seen_4w_z_sem_eta_squared"] for l in TARGET_LAYERS]
            )
            summary_by_obs[o]["seen_4w_z_sem_selectivity"] = _avg_dicts(
                [layer_results[f"L{l:02d}"][o]["seen_4w_z_sem_selectivity"] for l in TARGET_LAYERS]
            )
            summary_by_obs[o]["mean_infer_ms_per_sample"] = round(
                float(np.mean([layer_results[f"L{l:02d}"][o]["mean_infer_ms_per_sample"] for l in TARGET_LAYERS])), 4
            )
            summary_by_obs[o]["mean_train_elapsed_s"] = round(
                float(np.mean([layer_results[f"L{l:02d}"][o]["mean_train_elapsed_s"] for l in TARGET_LAYERS])), 3
            )

    # Paired root bootstrap for w5_toml_all Brier (cand - B2_raw_incumbent; NEGATIVE = BETTER)
    b2_brier_vec = np.mean(np.stack(brier_w5_by_obs["B2_raw_incumbent"], axis=0), axis=0)
    ctrl_brier_vec = np.mean(np.stack(brier_w5_by_obs["CTRL_permuted_pair_sham"], axis=0), axis=0)
    s4_uniq_roots = sorted(root_sel_s4_by_obs["B2_raw_incumbent"][0].keys())
    b2_sel_vec = np.asarray(
        [np.mean([d[r] for d in root_sel_s4_by_obs["B2_raw_incumbent"]]) for r in s4_uniq_roots], dtype=np.float64
    )

    boot_brier_vs_b2: dict[str, dict[str, float]] = {}
    boot_brier_vs_ctrl: dict[str, dict[str, float]] = {}
    boot_sel_vs_b2: dict[str, dict[str, float]] = {}
    p_brier_raw: dict[str, float] = {}
    p_sel_raw: dict[str, float] = {}

    for o in ALL_OBSERVERS:
        if o == "B2_raw_incumbent":
            continue
        cv = np.mean(np.stack(brier_w5_by_obs[o], axis=0), axis=0)
        br = paired_root_bootstrap_diff(w5_all_roots, cv, b2_brier_vec, n_boot=4000, seed=42)
        bc = paired_root_bootstrap_diff(w5_all_roots, cv, ctrl_brier_vec, n_boot=4000, seed=43)
        boot_brier_vs_b2[o] = br
        boot_brier_vs_ctrl[o] = bc
        p_brier_raw[o] = br["p_two_sided"]

        sv = np.asarray(
            [np.mean([d[r] for d in root_sel_s4_by_obs[o]]) for r in s4_uniq_roots], dtype=np.float64
        )
        bs = paired_root_bootstrap_diff(np.asarray(s4_uniq_roots), sv, b2_sel_vec, n_boot=4000, seed=44)
        boot_sel_vs_b2[o] = bs
        p_sel_raw[o] = bs["p_two_sided"]

    holm_brier = holm_bonferroni(p_brier_raw)
    holm_sel = holm_bonferroni(p_sel_raw)
    for o in boot_brier_vs_b2:
        boot_brier_vs_b2[o]["holm_p"] = holm_brier[o]
        boot_sel_vs_b2[o]["holm_p"] = holm_sel[o]

    # OOD summary averaged across TARGET_LAYERS
    ood_keys = sorted(layer_ood_results[f"L{TARGET_LAYERS[0]:02d}"].keys())
    ood_summary = {
        ok: _avg_dicts([layer_ood_results[f"L{l:02d}"][ok] for l in TARGET_LAYERS]) for ok in ood_keys
    }
    pr29_ood_summary = {
        "PR29_O1_saeC_fvu": _avg_dicts([layer_pr29_continuity[f"L{l:02d}"]["C_ood_eval"] for l in TARGET_LAYERS]),
        "PR29_O2_saeD_fvu": _avg_dicts([layer_pr29_continuity[f"L{l:02d}"]["D_ood_eval"] for l in TARGET_LAYERS]),
    }

    # 4. Evaluate pre-declared promotion gate honestly
    b2_brier_w5 = summary_by_obs["B2_raw_incumbent"]["slices"]["w5_toml_all"]["brier"]
    ctrl_brier_w5 = summary_by_obs["CTRL_permuted_pair_sham"]["slices"]["w5_toml_all"]["brier"]
    b2_sel_s4 = summary_by_obs["B2_raw_incumbent"]["seen_4w_selectivity"]["auroc_meaning_vs_all_nuisance"]
    b2_ood_auc = ood_summary["B2_raw_perp_r16"]["oos_all_vs_w5_toml_auroc"]

    gate_checks: dict[str, Any] = {}
    any_promoted = False
    ood_map = prereg["promotion_rule"]["rule_3_ood_signal_map"]
    for cand in prereg["promotion_candidates"]:
        cb = summary_by_obs[cand]["slices"]["w5_toml_all"]["brier"]
        cs = summary_by_obs[cand]["seen_4w_selectivity"]["auroc_meaning_vs_all_nuisance"]
        hp = boot_brier_vs_b2[cand]["holm_p"]
        ood_sig = ood_map[cand]
        c_ood_auc = ood_summary[ood_sig]["oos_all_vs_w5_toml_auroc"]
        c_fpr = ood_summary[ood_sig]["fpr_w5_toml_q95"]

        r1 = (b2_brier_w5 - cb >= 0.020) and (hp < 0.05) and (ctrl_brier_w5 - cb > 0.020)
        r2 = (cs - b2_sel_s4 >= 0.020)
        r3 = (c_ood_auc > b2_ood_auc) and (c_fpr <= 0.25)
        passed = bool(r1 and r2 and r3)
        any_promoted = any_promoted or passed
        gate_checks[cand] = {
            "w5_toml_all_brier": cb,
            "brier_gain_vs_b2": round(b2_brier_w5 - cb, 5),
            "brier_gain_vs_ctrl_sham": round(ctrl_brier_w5 - cb, 5),
            "brier_holm_p_vs_b2": hp,
            "rule_1_pass": bool(r1),
            "seen_4w_auroc_mn": cs,
            "auroc_mn_gain_vs_b2": round(cs - b2_sel_s4, 5),
            "rule_2_pass": bool(r2),
            "ood_signal": ood_sig,
            "oos_all_vs_w5_toml_auroc": c_ood_auc,
            "b2_perp_oos_all_vs_w5_toml_auroc": b2_ood_auc,
            "fpr_w5_toml_q95": c_fpr,
            "rule_3_pass": bool(r3),
            "all_3_pass": passed,
        }

    final_verdict = "PROMOTE_SAE_QUOTIENT" if any_promoted else "HOLD_KEEP_B2_RAW_INCUMBENT"

    # 5. SEPARATE deterministic host-gate non-interference receipt (never mixed with classifier metrics!)
    fresh_cases, _, _ = build_sem_inv_02_fresh_cohort()
    host_ni = run_non_interference_suite(fresh_cases)

    # 6. Write scrubbed separated JSON receipts
    s0 = write_receipt(
        RECEIPTS_DIR / "00_provenance.json",
        {
            "schema": "tracefixer.bonsai9b_sem_inv_02_provenance.v1",
            "gguf_sha256": bundle["gguf_sha256"],
            "cohort_stats": bundle["cohort_stats"],
            "pr31_reused_train_rows": len(tr_idxs),
            "pr29_frozen_hashes_unchanged": len(pr29_hashes_pre),
            "direct_bonsai9b_competence": direct_comp,
            "extract_elapsed_s": bundle["total_elapsed_s"],
            "extract_thermal": bundle["thermal"],
        },
    )
    s2 = write_receipt(
        RECEIPTS_DIR / "02_observer_benchmark.json",
        {
            "schema": "tracefixer.bonsai9b_sem_inv_02_benchmark.v1",
            "param_ledger": param_ledger,
            "summary_across_L19_L22_L28_L31": summary_by_obs,
            "paired_root_bootstrap_w5_brier_vs_b2": boot_brier_vs_b2,
            "paired_root_bootstrap_w5_brier_vs_ctrl_sham": boot_brier_vs_ctrl,
            "paired_root_bootstrap_s4_auroc_mn_vs_b2": boot_sel_vs_b2,
            "by_layer": layer_results,
            "m5_nuisance_disentanglement": m5_disentangle,
        },
    )
    s3 = write_receipt(
        RECEIPTS_DIR / "03_ood_and_format_vs_workflow.json",
        {
            "schema": "tracefixer.bonsai9b_sem_inv_02_ood.v1",
            "summary_across_L19_L22_L28_L31": ood_summary,
            "pr29_frozen_continuity_summary": pr29_ood_summary,
            "pr29_frozen_continuity_by_layer": layer_pr29_continuity,
            "by_layer": layer_ood_results,
        },
    )
    s4 = write_receipt(
        RECEIPTS_DIR / "04_promotion_gate.json",
        {
            "schema": "tracefixer.bonsai9b_sem_inv_02_gate.v1",
            "verdict": final_verdict,
            "b2_incumbent_ref": {
                "w5_toml_all_brier": b2_brier_w5,
                "ctrl_sham_w5_toml_all_brier": ctrl_brier_w5,
                "seen_4w_auroc_mn": b2_sel_s4,
                "b2_perp_oos_all_vs_w5_toml_auroc": b2_ood_auc,
            },
            "candidate_checks": gate_checks,
        },
    )
    s5 = write_receipt(RECEIPTS_DIR / "05_host_non_interference_separate.json", host_ni)
    write_receipt(
        RECEIPTS_DIR / "06_program_manifest.json",
        {
            "schema": "tracefixer.bonsai9b_sem_inv_02_manifest.v1",
            "program_id": "bitagent-bonsai9b-sem-inv-02-v1",
            "parent_pr": "MoralityLabAI/TraceFixer#31",
            "gguf_sha256": bundle["gguf_sha256"],
            "verdict": final_verdict,
            "host_non_interference_separate_pass": bool(host_ni["all_pass"]),
            "train_eval_elapsed_s": round(time.perf_counter() - t0, 2),
            "hardware": hardware_fingerprint(),
            "receipt_hashes": {
                "00_provenance.json": s0,
                "01_LOCKED_PREREG.json": prereg_sha,
                "02_observer_benchmark.json": s2,
                "03_ood_and_format_vs_workflow.json": s3,
                "04_promotion_gate.json": s4,
                "05_host_non_interference_separate.json": s5,
            },
        },
    )
    print(f"\n[DONE] verdict={final_verdict} | host_NI_separate={host_ni['all_pass']} | elapsed={time.perf_counter() - t0:.1f}s", flush=True)
    for o in ALL_OBSERVERS:
        s = summary_by_obs[o]
        print(
            f"  {o:30s} | w5_all AUC={s['slices']['w5_toml_all']['auroc']:.3f} Brier={s['slices']['w5_toml_all']['brier']:.4f} "
            f"ECE={s['slices']['w5_toml_all']['ece']:.4f} | w6 AUC={s['slices']['w6_pipe']['auroc']:.3f} | "
            f"s4 AUC_M/N={s['seen_4w_selectivity']['auroc_meaning_vs_all_nuisance']:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
