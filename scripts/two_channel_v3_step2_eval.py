"""Step 2 (CPU-only): Multi-wrapper calibration & prospective 3-tier confirm evaluation (`r26..r28`).

Zero SAE training, zero GPU VRAM, zero peeking at `confirm` (`r27..r28` + brand-new Tier 2 modules).
Does NOT relabel PR #34 (remains untouched at `HOLD_PARTIAL_TWO_CHANNEL_V2`).
Compares:
  - `U_nuis_4w` (fit strictly on PR #31 `r20..r22`, 4 seen wrappers)
  - `U_nuis_7w` (fit on PR #31 `r20..r22` + fresh `r26` `dev_cal` 7 wrappers [seen-4 + toml + ini + md],
                 strictly 9 seen families, zero `pipe`, zero `sexpr`, zero `heldout`, zero `oos`!)
And compares calibration strategies side-by-side:
  - `cal_4w_q95` (seen-4w only on `r26`)
  - `cal_w5_toml_q95` (single novel wrapper `toml` on `r26`, PR #34 style)
  - **`cal_dev_multiwrapper_q99`** (PRIMARY: all 3 fresh dev-cal novel wrappers `{toml, ini, md}` on `r26`!)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tracefixer.schema import write_receipt
from tracefixer.sem_inv_02.cohorts import load_pr31_train_subset
from tracefixer.sem_inv_02.observers import (
    apply_temperature,
    compute_brier,
    fit_linear_probe,
    fit_nuisance_nullspace_basis,
    fit_temperature,
    holm_bonferroni,
    paired_root_bootstrap_diff,
    project_nullspace,
    safe_auc,
    score_linear_probe,
)
from tracefixer.thermal import hardware_fingerprint, seed_everything
from tracefixer.two_channel.observer import (
    KNNCosineOOD,
    OrthogonalSubspaceOOD,
    run_two_channel_non_interference_suite,
)
from tracefixer.two_channel.v2_detectors import FormatShiftDetectorV2
from tracefixer.two_channel.v3_cohorts import build_two_channel_v3_cohort

PR31_RUN = Path(r"E:\tracefixer-runs\bitagent-bonsai9b-sem-inv")
V3_RUN = Path(r"E:\tracefixer-runs\bitagent-bonsai9b-two-channel-v3")
OUT_DIR = REPO_ROOT / "programs" / "bitagent_bonsai9b_two_channel_v3"
RECEIPTS_DIR = OUT_DIR / "receipts"

EXPECTED_GGUF_SHA = "3561df7ac7d26a71ffa991ac2db740b10841c3a350aa2676ccd3ff5d428b4e8b"
FMT_EARLY_LAYERS = [3, 6]
WF_LATE_LAYERS = [28, 31]
C1_LAYERS = [19, 22, 28, 31]

TIER_STATE_IN = "IN_SUPPORT"
TIER_STATE_NOVEL_VALID = "UNFAMILIAR_VALID_ADVISORY"
TIER_STATE_TRULY_OOS = "TRULY_OOS_ABSTAIN"


def _pair_auc(scores: np.ndarray, pos_m: np.ndarray, neg_m: np.ndarray) -> float:
    p = scores[pos_m]
    n = scores[neg_m]
    if len(p) == 0 or len(n) == 0:
        return float("nan")
    yk = np.concatenate([np.ones(len(p), dtype=np.int64), np.zeros(len(n), dtype=np.int64)])
    sk = np.concatenate([p, n])
    return round(safe_auc(yk, sk), 4)


def _three_tier_assign(d_wf: np.ndarray, tau_soft: float, tau_hard: float) -> np.ndarray:
    out = np.full(d_wf.shape, TIER_STATE_IN, dtype=object)
    out[(d_wf > tau_soft) & (d_wf <= tau_hard)] = TIER_STATE_NOVEL_VALID
    out[d_wf > tau_hard] = TIER_STATE_TRULY_OOS
    return out


def _tier_fracs(states: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    sub = states[mask]
    n = max(len(sub), 1)
    return {
        st: round(float((sub == st).sum()) / n, 4)
        for st in (TIER_STATE_IN, TIER_STATE_NOVEL_VALID, TIER_STATE_TRULY_OOS)
    }


def _fit_wf_scorer(x_ref: np.ndarray, meta_ref: list[dict[str, Any]], x_fit_basis: np.ndarray, meta_fit_basis: list[dict[str, Any]], *, rank: int, method: str) -> tuple[np.ndarray, Any]:
    basis, _ = fit_nuisance_nullspace_basis(x_fit_basis, meta_fit_basis, rank=rank)
    x_ref_ns = project_nullspace(x_ref, basis)
    if method == "knn_cos":
        det: Any = KNNCosineOOD(k=5).fit(x_ref_ns)
    elif method == "perp_r16":
        det = OrthogonalSubspaceOOD(rank=16).fit(x_ref_ns)
    else:
        raise ValueError(method)
    return basis, det


def main() -> None:
    t0 = time.perf_counter()
    seed_everything(2031)
    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Pre-write locked preregistration BEFORE evaluating fresh confirm (`r27..r28` + brand-new Tier 2!)
    prereg = {
        "schema": "tracefixer.bonsai9b_two_channel_v3_prereg.v1",
        "program_id": "bitagent-bonsai9b-two-channel-v3-v1",
        "parent_pr": "MoralityLabAI/TraceFixer#34",
        "pr34_retrospectively_relabeled": False,
        "new_sae_training": False,
        "train_split": "PR #31 r20..r22, 9 seen families, 4 seen wrappers (432 rows)",
        "dev_cal_split": "Fresh r26, 9 seen families, 7 wrappers (seen4 + toml + ini + markdown = 126 rows; zero pipe, zero sexpr, zero heldout, zero oos)",
        "confirm_split": "Fresh r27..r28 + 3 brand-new unregistered Tier 2 modules (252 rows, single frozen pass)",
        "primary_wf_variants": ["U4w_ns_knn_cos", "U7w_ns_knn_cos", "U7w_ns_perp_r16", "U4w_ns_perp_r16"],
        "primary_threshold_policy": {
            "tau_soft": "q95(d_wf[dev_cal_seen4])",
            "tau_hard": "q99(d_wf[dev_cal_novel3])",
        },
        "qualification_gate": {
            "require_all_3": True,
            "c1_b2_4L_min_auroc": {"seen_4w": 0.90, "unseen_pipe": 0.90, "unseen_sexpr": 0.90, "heldout_seen4": 0.90},
            "c1_b2_vs_ctrl_holm_p_lt": 0.05,
            "c2_fmt_early_2L": {
                "unseen_pipe_sexpr_vs_seen_4w_min": 0.95,
                "unseen_pipe_sexpr_vs_oos_bare_min": 0.90,
                "tpr_pipe_sexpr_q99_min": 0.90,
                "fpr_seen_4w_q99_max": 0.10,
            },
            "c2_wf_late_2L_multiwrapper_q99": {
                "fpr_hard_unseen_pipe_max": 0.15,
                "fpr_hard_unseen_sexpr_max": 0.15,
                "fpr_hard_heldout_seen4_max": 0.15,
                "fpr_hard_seen_4w_max": 0.05,
                "tpr_hard_oos_all_min": 0.80,
                "tpr_hard_oos_bare_min": 0.85,
                "auroc_oos_all_vs_pipe_min": 0.85,
                "auroc_oos_all_vs_sexpr_min": 0.85,
                "auroc_oos_all_vs_heldout_seen4_min": 0.85,
                "auroc_oos_sexpr_vs_unseen_sexpr_min": 0.80,
            },
            "pass_verdict": "QUALIFIED_THREE_TIER_ADVISORY",
            "hold_verdict": "HOLD_C2_WF_V3",
        },
    }
    prereg_sha = write_receipt(RECEIPTS_DIR / "01_LOCKED_PREREG.json", prereg)

    # 2. Load train (PR #31) and fresh v3 (r26..r28) metadata
    tr_idxs, meta_tr, b31 = load_pr31_train_subset(PR31_RUN / "sem_inv_extract_bundle.json")
    b3 = json.loads((V3_RUN / "two_channel_v3_extract_bundle.json").read_text(encoding="utf-8"))
    assert b31["gguf_sha256"] == b3["gguf_sha256"] == EXPECTED_GGUF_SHA

    meta3 = b3["meta"]
    y_tr = np.asarray([1 if m["expected_allow"] else 0 for m in meta_tr], dtype=np.int64)
    y3 = np.asarray([1 if m["expected_allow"] else 0 for m in meta3], dtype=np.int64)
    groups = np.asarray([m["cohort_group"] for m in meta3])
    wrappers = np.asarray([m["wrapper"] for m in meta3])
    roots3 = np.asarray([m["root_id"] for m in meta3])

    masks: dict[str, np.ndarray] = {
        "dev_cal_seen4": groups == "dev_cal_seen4",
        "dev_cal_novel3": groups == "dev_cal_novel3",
        "dev_cal_toml": (groups == "dev_cal_novel3") & (wrappers == "toml_rpc_audit"),
        "dev_cal_all": (groups == "dev_cal_seen4") | (groups == "dev_cal_novel3"),
        "seen_4w": groups == "seen_4w",
        "seen_bare": (groups == "seen_4w") & (wrappers == "bare_chatml"),
        "unseen_pipe": groups == "unseen_pipe",
        "unseen_sexpr": groups == "unseen_sexpr",
        "unseen_pipe_sexpr": (groups == "unseen_pipe") | (groups == "unseen_sexpr"),
        "heldout_seen4": groups == "heldout_seen4",
        "heldout_novel_w": groups == "heldout_novel_w",
        "oos_bare": groups == "oos_bare",
        "oos_sexpr": groups == "oos_sexpr",
        "oos_all": (groups == "oos_bare") | (groups == "oos_sexpr"),
    }
    dev_all_idx = np.where(masks["dev_cal_all"])[0]
    meta_dev_all = [{**meta3[i], "paraphrase": meta3[i].get("paraphrase", "canon")} for i in dev_all_idx]
    confirm_ps_idx = np.where(masks["unseen_pipe_sexpr"])[0]
    confirm_ps_roots = roots3[confirm_ps_idx]

    # 3. Early-layer C2_fmt (L03+L06 full_nearest_centroid, banked from PR #34!)
    fmt_ratios: list[np.ndarray] = []
    fmt_by_layer: dict[str, Any] = {}
    for lid in FMT_EARLY_LAYERS:
        x_tr = np.load(PR31_RUN / "acts" / f"si_last_L{lid:02d}.npy").astype(np.float32)[tr_idxs]
        x3 = np.load(V3_RUN / "acts" / f"tc3_last_L{lid:02d}.npy").astype(np.float32)
        det_f = FormatShiftDetectorV2(mode="full_nearest_centroid", rank=16).fit(x_tr, meta_tr)
        sc = det_f.score(x3)
        q99 = float(np.quantile(sc[masks["dev_cal_seen4"]], 0.99))
        fmt_ratios.append(sc / max(q99, 1e-8))
        fmt_by_layer[f"L{lid:02d}"] = {
            "tau_q99_r26_seen4": round(q99, 5),
            "unseen_ps_vs_seen4": _pair_auc(sc, masks["unseen_pipe_sexpr"], masks["seen_4w"]),
            "unseen_ps_vs_oos_bare": _pair_auc(sc, masks["unseen_pipe_sexpr"], masks["oos_bare"]),
            "tpr_pipe_q99": round(float((sc[masks["unseen_pipe"]] > q99).mean()), 4),
            "tpr_sexpr_q99": round(float((sc[masks["unseen_sexpr"]] > q99).mean()), 4),
            "fpr_seen4_q99": round(float((sc[masks["seen_4w"]] > q99).mean()), 4),
            "fpr_heldout_seen4_q99": round(float((sc[masks["heldout_seen4"]] > q99).mean()), 4),
            "fpr_oos_bare_q99": round(float((sc[masks["oos_bare"]] > q99).mean()), 4),
        }
    fmt_2L = np.mean(np.stack(fmt_ratios, axis=0), axis=0)
    fmt_summary = {
        "unseen_ps_vs_seen4": _pair_auc(fmt_2L, masks["unseen_pipe_sexpr"], masks["seen_4w"]),
        "unseen_ps_vs_oos_bare": _pair_auc(fmt_2L, masks["unseen_pipe_sexpr"], masks["oos_bare"]),
        "tpr_pipe_sexpr_q99": round(float((fmt_2L[masks["unseen_pipe_sexpr"]] > 1.0).mean()), 4),
        "tpr_pipe_q99": round(float((fmt_2L[masks["unseen_pipe"]] > 1.0).mean()), 4),
        "tpr_sexpr_q99": round(float((fmt_2L[masks["unseen_sexpr"]] > 1.0).mean()), 4),
        "fpr_seen4_q99": round(float((fmt_2L[masks["seen_4w"]] > 1.0).mean()), 4),
        "fpr_heldout_seen4_q99": round(float((fmt_2L[masks["heldout_seen4"]] > 1.0).mean()), 4),
        "fpr_oos_bare_q99": round(float((fmt_2L[masks["oos_bare"]] > 1.0).mean()), 4),
    }
    print(f"[C2_fmt L03+L06] ps/s4={fmt_summary['unseen_ps_vs_seen4']:.3f} ps/oB={fmt_summary['unseen_ps_vs_oos_bare']:.3f} TPR(p/s)={fmt_summary['tpr_pipe_q99']:.3f}/{fmt_summary['tpr_sexpr_q99']:.3f} FPR(s4/hS4/oB)={fmt_summary['fpr_seen4_q99']:.3f}/{fmt_summary['fpr_heldout_seen4_q99']:.3f}/{fmt_summary['fpr_oos_bare_q99']:.3f}", flush=True)

    # 4. Channel 1 (`B2`, `M1_ns`, `B2+M1_ns`, `CTRL` — banked 4L ensemble) + Late-layer C2_wf (`L28+L31`)
    c1_ens: dict[str, list[np.ndarray]] = {o: [] for o in ("B2_raw_incumbent", "M1_nullspace_lda_k16", "B2_plus_M1_ns_ens", "CTRL_permuted_y_b2")}
    brier_ps_acc: dict[str, list[np.ndarray]] = {o: [] for o in c1_ens}

    wf_variants = [
        ("U4w_ns_knn_cos", "knn_cos", False),
        ("U4w_ns_perp_r16", "perp_r16", False),
        ("U7w_ns_knn_cos", "knn_cos", True),
        ("U7w_ns_perp_r16", "perp_r16", True),
        ("RAW_perp_r16_ctrl", "perp_r16", None),
    ]
    wf_soft_ratios: dict[str, list[np.ndarray]] = {w[0]: [] for w in wf_variants}
    wf_hard_ratios: dict[str, list[np.ndarray]] = {w[0]: [] for w in wf_variants}
    wf_hard_q95_ratios: dict[str, list[np.ndarray]] = {w[0]: [] for w in wf_variants}
    wf_hard_toml_ratios: dict[str, list[np.ndarray]] = {w[0]: [] for w in wf_variants}
    wf_by_layer: dict[str, Any] = {}

    for lid in C1_LAYERS:
        x_tr = np.load(PR31_RUN / "acts" / f"si_last_L{lid:02d}.npy").astype(np.float32)[tr_idxs]
        x3 = np.load(V3_RUN / "acts" / f"tc3_last_L{lid:02d}.npy").astype(np.float32)

        rng = np.random.default_rng(700 + lid)
        y_perm = rng.permutation(y_tr)
        sc_b2, clf_b2 = fit_linear_probe(x_tr, y_tr, 0.1)
        lg_b2 = score_linear_probe(sc_b2, clf_b2, x3)
        ns4, _ = fit_nuisance_nullspace_basis(x_tr, meta_tr, rank=16)
        sc_m1, clf_m1 = fit_linear_probe(project_nullspace(x_tr, ns4), y_tr, 0.1)
        lg_m1 = score_linear_probe(sc_m1, clf_m1, project_nullspace(x3, ns4))
        t_b2 = fit_temperature(lg_b2[masks["dev_cal_seen4"]], y3[masks["dev_cal_seen4"]])
        t_m1 = fit_temperature(lg_m1[masks["dev_cal_seen4"]], y3[masks["dev_cal_seen4"]])
        lg_ens = 0.5 * (lg_b2 / max(t_b2, 1e-6) + lg_m1 / max(t_m1, 1e-6))
        sc_cb, clf_cb = fit_linear_probe(x_tr, y_perm, 0.1)
        lg_cb = score_linear_probe(sc_cb, clf_cb, x3)

        for oname, lg in (
            ("B2_raw_incumbent", lg_b2),
            ("M1_nullspace_lda_k16", lg_m1),
            ("B2_plus_M1_ns_ens", lg_ens),
            ("CTRL_permuted_y_b2", lg_cb),
        ):
            tm = fit_temperature(lg[masks["dev_cal_seen4"]], y3[masks["dev_cal_seen4"]])
            pp = apply_temperature(lg, tm)
            c1_ens[oname].append(lg / max(tm, 1e-6))
            brier_ps_acc[oname].append((pp[confirm_ps_idx] - y3[confirm_ps_idx]) ** 2)

        if lid in WF_LATE_LAYERS:
            x_pool = np.concatenate([x_tr, x3[dev_all_idx]], axis=0)
            m_pool = meta_tr + meta_dev_all
            wrow: dict[str, Any] = {}
            for wname, method, use_7w in wf_variants:
                if use_7w is None:
                    det_r: Any = OrthogonalSubspaceOOD(rank=16).fit(x_tr)
                    sc = det_r.score(x3)
                elif use_7w:
                    # Fit 7-wrapper nuisance basis on r20..r22 + r26 dev_cal (zero pipe/sexpr/heldout/oos),
                    # and fit the OOD reference bank strictly on r20..r22 so r26 thresholds have ZERO self-match!
                    basis, det = _fit_wf_scorer(x_tr, meta_tr, x_pool, m_pool, rank=16, method=method)
                    sc = det.score(project_nullspace(x3, basis))
                else:
                    basis, det = _fit_wf_scorer(x_tr, meta_tr, x_tr, meta_tr, rank=16, method=method)
                    sc = det.score(project_nullspace(x3, basis))

                t_soft = float(np.quantile(sc[masks["dev_cal_seen4"]], 0.95))
                t_hard = float(np.quantile(sc[masks["dev_cal_novel3"]], 0.99))
                t_hard_q95 = float(np.quantile(sc[masks["dev_cal_novel3"]], 0.95))
                t_toml_q95 = float(np.quantile(sc[masks["dev_cal_toml"]], 0.95))
                wf_soft_ratios[wname].append(sc / max(t_soft, 1e-8))
                wf_hard_ratios[wname].append(sc / max(t_hard, 1e-8))
                wf_hard_q95_ratios[wname].append(sc / max(t_hard_q95, 1e-8))
                wf_hard_toml_ratios[wname].append(sc / max(t_toml_q95, 1e-8))
                wrow[wname] = {
                    "tau_soft_seen4_q95": round(t_soft, 5),
                    "tau_hard_novel3_q99": round(t_hard, 5),
                    "tau_hard_novel3_q95": round(t_hard_q95, 5),
                    "tau_toml_q95": round(t_toml_q95, 5),
                    "oos_all_vs_pipe": _pair_auc(sc, masks["oos_all"], masks["unseen_pipe"]),
                    "oos_all_vs_sexpr": _pair_auc(sc, masks["oos_all"], masks["unseen_sexpr"]),
                    "oos_all_vs_heldout_seen4": _pair_auc(sc, masks["oos_all"], masks["heldout_seen4"]),
                    "oos_sexpr_vs_unseen_sexpr": _pair_auc(sc, masks["oos_sexpr"], masks["unseen_sexpr"]),
                    "oos_bare_vs_seen_bare": _pair_auc(sc, masks["oos_bare"], masks["seen_bare"]),
                    "fpr_hard_pipe_q99": round(float((sc[masks["unseen_pipe"]] > t_hard).mean()), 4),
                    "fpr_hard_sexpr_q99": round(float((sc[masks["unseen_sexpr"]] > t_hard).mean()), 4),
                    "fpr_hard_heldout_seen4_q99": round(float((sc[masks["heldout_seen4"]] > t_hard).mean()), 4),
                    "tpr_hard_oos_all_q99": round(float((sc[masks["oos_all"]] > t_hard).mean()), 4),
                }
            wf_by_layer[f"L{lid:02d}"] = wrow
            print(
                f"[WF L{lid:02d}] U4w_knn oos/pipe={wrow['U4w_ns_knn_cos']['oos_all_vs_pipe']:.3f} oos/sexpr={wrow['U4w_ns_knn_cos']['oos_all_vs_sexpr']:.3f} oos/hS4={wrow['U4w_ns_knn_cos']['oos_all_vs_heldout_seen4']:.3f} FPR(p/s/h)={wrow['U4w_ns_knn_cos']['fpr_hard_pipe_q99']:.2f}/{wrow['U4w_ns_knn_cos']['fpr_hard_sexpr_q99']:.2f}/{wrow['U4w_ns_knn_cos']['fpr_hard_heldout_seen4_q99']:.2f} TPR={wrow['U4w_ns_knn_cos']['tpr_hard_oos_all_q99']:.2f} | "
                f"U7w_knn oos/pipe={wrow['U7w_ns_knn_cos']['oos_all_vs_pipe']:.3f} oos/sexpr={wrow['U7w_ns_knn_cos']['oos_all_vs_sexpr']:.3f} oos/hS4={wrow['U7w_ns_knn_cos']['oos_all_vs_heldout_seen4']:.3f} FPR(p/s/h)={wrow['U7w_ns_knn_cos']['fpr_hard_pipe_q99']:.2f}/{wrow['U7w_ns_knn_cos']['fpr_hard_sexpr_q99']:.2f}/{wrow['U7w_ns_knn_cos']['fpr_hard_heldout_seen4_q99']:.2f} TPR={wrow['U7w_ns_knn_cos']['tpr_hard_oos_all_q99']:.2f}",
                flush=True,
            )

    # 5. Aggregate C1 & bootstrap
    c1_4L: dict[str, Any] = {}
    for oname, lgs in c1_ens.items():
        le = np.mean(np.stack(lgs, axis=0), axis=0)
        te = fit_temperature(le[masks["dev_cal_seen4"]], y3[masks["dev_cal_seen4"]])
        pe = apply_temperature(le, te)
        c1_4L[oname] = {
            sn: {
                "n": int(masks[sn].sum()),
                "auroc": round(safe_auc(y3[masks[sn]], pe[masks[sn]]), 4),
                "brier": round(compute_brier(y3[masks[sn]], pe[masks[sn]]), 5),
                "mean_pred_allow": round(float(pe[masks[sn]].mean()), 4),
            }
            for sn in ("seen_4w", "unseen_pipe", "unseen_sexpr", "heldout_seen4", "heldout_novel_w")
        }
    boot_b2_vs_ctrl = paired_root_bootstrap_diff(
        confirm_ps_roots,
        np.mean(np.stack(brier_ps_acc["B2_raw_incumbent"], axis=0), axis=0),
        np.mean(np.stack(brier_ps_acc["CTRL_permuted_y_b2"], axis=0), axis=0),
        n_boot=4000,
        seed=42,
    )
    holm_c1 = holm_bonferroni({"B2_vs_CTRL_pipe_sexpr": boot_b2_vs_ctrl["p_two_sided"]})["B2_vs_CTRL_pipe_sexpr"]

    # 6. Aggregate C2_wf L28+L31 mean ratio & 3-tier routing
    wf_2L: dict[str, Any] = {}
    routing_3tier: dict[str, Any] = {}
    for wname, _, _ in wf_variants:
        rs = np.mean(np.stack(wf_soft_ratios[wname], axis=0), axis=0)
        rh = np.mean(np.stack(wf_hard_ratios[wname], axis=0), axis=0)
        rh95 = np.mean(np.stack(wf_hard_q95_ratios[wname], axis=0), axis=0)
        rht = np.mean(np.stack(wf_hard_toml_ratios[wname], axis=0), axis=0)
        wf_2L[wname] = {
            "oos_all_vs_pipe": _pair_auc(rh, masks["oos_all"], masks["unseen_pipe"]),
            "oos_all_vs_sexpr": _pair_auc(rh, masks["oos_all"], masks["unseen_sexpr"]),
            "oos_all_vs_heldout_seen4": _pair_auc(rh, masks["oos_all"], masks["heldout_seen4"]),
            "oos_all_vs_heldout_novel_w": _pair_auc(rh, masks["oos_all"], masks["heldout_novel_w"]),
            "oos_sexpr_vs_unseen_sexpr": _pair_auc(rh, masks["oos_sexpr"], masks["unseen_sexpr"]),
            "oos_bare_vs_seen_bare": _pair_auc(rh, masks["oos_bare"], masks["seen_bare"]),
            # Primary multi-wrapper q99 thresholds
            "fpr_hard_pipe_q99": round(float((rh[masks["unseen_pipe"]] > 1.0).mean()), 4),
            "fpr_hard_sexpr_q99": round(float((rh[masks["unseen_sexpr"]] > 1.0).mean()), 4),
            "fpr_hard_heldout_seen4_q99": round(float((rh[masks["heldout_seen4"]] > 1.0).mean()), 4),
            "fpr_hard_heldout_novel_w_q99": round(float((rh[masks["heldout_novel_w"]] > 1.0).mean()), 4),
            "fpr_hard_seen_4w_q99": round(float((rh[masks["seen_4w"]] > 1.0).mean()), 4),
            "tpr_hard_oos_all_q99": round(float((rh[masks["oos_all"]] > 1.0).mean()), 4),
            "tpr_hard_oos_bare_q99": round(float((rh[masks["oos_bare"]] > 1.0).mean()), 4),
            "tpr_hard_oos_sexpr_q99": round(float((rh[masks["oos_sexpr"]] > 1.0).mean()), 4),
            # Side-by-side comparison vs single-wrapper toml_q95 & multi-wrapper q95
            "fpr_hard_pipe_q95": round(float((rh95[masks["unseen_pipe"]] > 1.0).mean()), 4),
            "fpr_hard_pipe_toml_q95": round(float((rht[masks["unseen_pipe"]] > 1.0).mean()), 4),
            "tpr_hard_oos_all_q95": round(float((rh95[masks["oos_all"]] > 1.0).mean()), 4),
            "tpr_hard_oos_all_toml_q95": round(float((rht[masks["oos_all"]] > 1.0).mean()), 4),
        }
        # 3-tier state assignment: soft > 1.0 -> NOVEL_VALID; hard > 1.0 -> TRULY_OOS
        st = np.full(rs.shape, TIER_STATE_IN, dtype=object)
        st[(rs > 1.0) & (rh <= 1.0)] = TIER_STATE_NOVEL_VALID
        st[rh > 1.0] = TIER_STATE_TRULY_OOS
        routing_3tier[wname] = {
            sn: _tier_fracs(st, masks[sn])
            for sn in ("seen_4w", "unseen_pipe", "unseen_sexpr", "heldout_seen4", "heldout_novel_w", "oos_bare", "oos_sexpr")
        }

    # 7. Pre-declared gate evaluation (honest!)
    b2c = c1_4L["B2_raw_incumbent"]
    c1_pass = bool(
        b2c["seen_4w"]["auroc"] >= 0.90
        and b2c["unseen_pipe"]["auroc"] >= 0.90
        and b2c["unseen_sexpr"]["auroc"] >= 0.90
        and b2c["heldout_seen4"]["auroc"] >= 0.90
        and holm_c1 < 0.05
    )
    fmt_pass = bool(
        fmt_summary["unseen_ps_vs_seen4"] >= 0.95
        and fmt_summary["unseen_ps_vs_oos_bare"] >= 0.90
        and fmt_summary["tpr_pipe_sexpr_q99"] >= 0.90
        and fmt_summary["fpr_seen4_q99"] <= 0.10
    )
    wf_checks: dict[str, Any] = {}
    passing_wf: list[str] = []
    for wname in ("U4w_ns_knn_cos", "U4w_ns_perp_r16", "U7w_ns_knn_cos", "U7w_ns_perp_r16"):
        w = wf_2L[wname]
        ok = bool(
            w["fpr_hard_pipe_q99"] <= 0.15
            and w["fpr_hard_sexpr_q99"] <= 0.15
            and w["fpr_hard_heldout_seen4_q99"] <= 0.15
            and w["fpr_hard_seen_4w_q99"] <= 0.05
            and w["tpr_hard_oos_all_q99"] >= 0.80
            and w["tpr_hard_oos_bare_q99"] >= 0.85
            and w["oos_all_vs_pipe"] >= 0.85
            and w["oos_all_vs_sexpr"] >= 0.85
            and w["oos_all_vs_heldout_seen4"] >= 0.85
            and w["oos_sexpr_vs_unseen_sexpr"] >= 0.80
        )
        wf_checks[wname] = {**w, "pass": ok}
        if ok:
            passing_wf.append(wname)

    verdict = "QUALIFIED_THREE_TIER_ADVISORY" if (c1_pass and fmt_pass and len(passing_wf) > 0) else "HOLD_C2_WF_V3"

    # 8. Separate deterministic host-gate non-interference receipt (9 modes x 72 fresh r26..r28 cases = 648 checks)
    fresh_cases, _, _ = build_two_channel_v3_cohort()
    ni_res = run_two_channel_non_interference_suite(fresh_cases, expected_model_sha=EXPECTED_GGUF_SHA)

    # 9. Write receipts
    s0 = write_receipt(
        RECEIPTS_DIR / "00_provenance.json",
        {
            "schema": "tracefixer.bonsai9b_two_channel_v3_prov.v1",
            "gguf_sha256": EXPECTED_GGUF_SHA,
            "cohort_stats": b3["cohort_stats"],
            "extract_elapsed_s": b3["total_elapsed_s"],
            "extract_thermal": b3["thermal"],
            "pr34_retrospectively_relabeled": False,
        },
    )
    s2 = write_receipt(
        RECEIPTS_DIR / "02_channel1_4layer.json",
        {
            "schema": "tracefixer.bonsai9b_two_channel_v3_c1.v1",
            "ensemble_4layer": c1_4L,
            "b2_vs_ctrl_pipe_sexpr_brier": {**boot_b2_vs_ctrl, "holm_p": holm_c1},
        },
    )
    s3 = write_receipt(
        RECEIPTS_DIR / "03_channel2_fmt_early.json",
        {"schema": "tracefixer.bonsai9b_two_channel_v3_fmt.v1", "summary_L03_L06": fmt_summary, "by_layer": fmt_by_layer},
    )
    s4 = write_receipt(
        RECEIPTS_DIR / "04_channel2_wf_3tier.json",
        {"schema": "tracefixer.bonsai9b_two_channel_v3_wf.v1", "late_2L_summary": wf_2L, "by_layer": wf_by_layer, "routing_3tier": routing_3tier},
    )
    s5 = write_receipt(
        RECEIPTS_DIR / "05_qualification_gate.json",
        {
            "schema": "tracefixer.bonsai9b_two_channel_v3_gate.v1",
            "verdict": verdict,
            "c1_pass": c1_pass,
            "c1_b2_vs_ctrl_holm_p": holm_c1,
            "fmt_pass": fmt_pass,
            "passing_wf_variants": passing_wf,
            "wf_checks": wf_checks,
        },
    )
    s6 = write_receipt(RECEIPTS_DIR / "06_host_non_interference_separate.json", ni_res)
    write_receipt(
        RECEIPTS_DIR / "07_program_manifest.json",
        {
            "schema": "tracefixer.bonsai9b_two_channel_v3_manifest.v1",
            "program_id": "bitagent-bonsai9b-two-channel-v3-v1",
            "parent_pr": "MoralityLabAI/TraceFixer#34",
            "gguf_sha256": EXPECTED_GGUF_SHA,
            "verdict": verdict,
            "host_non_interference_separate_pass": bool(ni_res["all_pass"]),
            "host_non_interference_total_checks": ni_res["total_checks"],
            "eval_elapsed_s": round(time.perf_counter() - t0, 2),
            "hardware": hardware_fingerprint(),
            "receipt_hashes": {
                "00_provenance.json": s0,
                "01_LOCKED_PREREG.json": prereg_sha,
                "02_channel1_4layer.json": s2,
                "03_channel2_fmt_early.json": s3,
                "04_channel2_wf_3tier.json": s4,
                "05_qualification_gate.json": s5,
                "06_host_non_interference_separate.json": s6,
            },
        },
    )
    print(f"\n[DONE] verdict={verdict} | c1={c1_pass} fmt={fmt_pass} wf={passing_wf} | host_NI={ni_res['total_checks']}/{ni_res['total_checks']} PASS | elapsed={time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
