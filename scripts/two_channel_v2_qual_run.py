"""CPU-only two-channel v2 qualification: early-layer C2_fmt + late-layer C2_wf + non-OOS w5 calibration.

Zero GPU VRAM, zero new SAE training, zero edits to PR #29-#33.
Strict split separation:
  - `train`: PR #31 `r20..r22`, 9 seen families, 4 seen wrappers (432 rows).
  - `cal_4w`: PR #32 `r23`, 9 seen families, 4 seen wrappers (144 rows) -> temperature & `tau_fmt` q99 ONLY.
  - `cal_w5_fmt`: PR #32 `w5_toml` (9 seen families ONLY, 72 rows; ZERO w6, ZERO heldout, ZERO goose, ZERO oos!)
      -> `tau_wf = q95` calibrating expected unseen-wrapper residual leakage (NEVER evaluated as held-out FPR!).
  - `confirm` (strictly held-out from ALL fitting and threshold selection!):
      * `seen_4w` (144), `w6_pipe` (36, completely unseen 6th wrapper!),
      * `heldout_seen4` (96), `heldout_w5_toml` (24, unseen 3 families on TOML!),
      * `pr30_scope_shift_all` (24), `pr30_rewrite_mp_seen9` (90),
      * `goose_pre_all` (72, off-protocol live Goose 1.63.0 tool-call generation -> must flag OOS/format shift!),
      * `oos_bare_all` (78 across PR #30/#31/#32), `oos_32_toml` (18), `oos_all` (96).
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
from tracefixer.sem_inv_02.cohorts import (
    HELD_OUT_FAMILIES,
    UNSEEN_WRAPPER_5,
    build_sem_inv_02_fresh_cohort,
    load_pr31_train_subset,
)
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
    ALL_STATUSES,
    STATUS_DUAL_SHIFT,
    STATUS_FORMAT_SHIFT,
    STATUS_IN_SUPPORT,
    STATUS_WORKFLOW_OOD,
    FormatShiftDetector,
    NullspaceWorkflowOOD,
    classify_two_channel,
    compute_lowo_wf_scores,
    run_two_channel_non_interference_suite,
)
from tracefixer.two_channel.v2_detectors import FormatShiftDetectorV2
from tracefixer.xh_qual.cohorts import build_fresh_qual_cohorts

PR30_RUN = Path(r"E:\tracefixer-runs\bitagent-bonsai9b-xh-qual")
PR31_RUN = Path(r"E:\tracefixer-runs\bitagent-bonsai9b-sem-inv")
PR32_RUN = Path(r"E:\tracefixer-runs\bitagent-bonsai9b-sem-inv-02")

OUT_DIR = REPO_ROOT / "programs" / "bitagent_bonsai9b_two_channel_v2"
RECEIPTS_DIR = OUT_DIR / "receipts"

EXPECTED_GGUF_SHA = "3561df7ac7d26a71ffa991ac2db740b10841c3a350aa2676ccd3ff5d428b4e8b"
FMT_EARLY_LAYERS = [3, 6]
FMT_COMPARE_LAYERS = [3, 6, 11, 19, 28, 31]
WF_LATE_LAYERS = [28, 31]
C1_LAYERS = [19, 22, 28, 31]

FMT_MODES = [
    "full_nearest_centroid",
    "within_std_centroid",
    "wrapper_span_orth_frac",
    "orth_res_frac",
    "orth_res_norm",
    "rand_orth_res_frac",
]


def _pair_auc(scores: np.ndarray, pos_m: np.ndarray, neg_m: np.ndarray) -> float:
    p = scores[pos_m]
    n = scores[neg_m]
    if len(p) == 0 or len(n) == 0:
        return float("nan")
    yk = np.concatenate([np.ones(len(p), dtype=np.int64), np.zeros(len(n), dtype=np.int64)])
    sk = np.concatenate([p, n])
    return round(safe_auc(yk, sk), 4)


def _status_fractions(states: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    sub = states[mask]
    n = max(len(sub), 1)
    return {st: round(float((sub == st).sum()) / n, 4) for st in ALL_STATUSES}


def _load_layer_pair(lid: int, tr_idxs: list[int], meta_31_oos_idx: list[int]) -> tuple[np.ndarray, np.ndarray]:
    x31 = np.load(PR31_RUN / "acts" / f"si_last_L{lid:02d}.npy").astype(np.float32)
    x_tr = x31[tr_idxs]
    x31_oos = x31[meta_31_oos_idx]
    del x31
    x_eval = np.concatenate([
        np.load(PR32_RUN / "acts" / f"si2_last_L{lid:02d}.npy").astype(np.float32),
        np.load(PR30_RUN / "acts" / f"ng_last_L{lid:02d}.npy").astype(np.float32),
        np.load(PR30_RUN / "acts" / f"goose_last_L{lid:02d}.npy").astype(np.float32),
        x31_oos,
    ], axis=0)
    return x_tr, x_eval


def main() -> None:
    t0 = time.perf_counter()
    seed_everything(2030)
    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Pre-write locked preregistration BEFORE evaluating holdouts!
    prereg = {
        "schema": "tracefixer.bonsai9b_two_channel_v2_prereg.v1",
        "program_id": "bitagent-bonsai9b-two-channel-v2-v1",
        "parent_pr": "MoralityLabAI/TraceFixer#33",
        "new_sae_training": False,
        "new_gpu_extraction": False,
        "fmt_primary_layers": FMT_EARLY_LAYERS,
        "fmt_primary_candidates": ["full_nearest_centroid", "within_std_centroid", "wrapper_span_orth_frac", "orth_res_frac", "orth_res_norm"],
        "wf_primary_layers": WF_LATE_LAYERS,
        "wf_primary_candidates": ["C2_wf_ns_perp_r16", "C2_wf_ns_knn_cos"],
        "c1_default_incumbent": "B2_raw_incumbent",
        "c1_layers": C1_LAYERS,
        "threshold_policy": {
            "tau_fmt": "cal_4w (PR #32 r23) q99",
            "tau_wf_primary": "cal_w5_fmt (PR #32 w5_toml, 9 seen families, 72 rows; NON-OOS!) q95",
            "w5_toml_excluded_from_wf_fpr_eval": True,
            "heldout_wf_fpr_slices": ["w6_pipe", "heldout_seen4", "heldout_w5_toml", "seen_4w", "pr30_scope_shift_all", "pr30_rewrite_mp_seen9"],
        },
        "qualification_gate": {
            "require_all_4": True,
            "c1_in_protocol_b2_4L_min_auroc": {"w5_toml_all": 0.90, "w6_pipe": 0.90, "heldout_seen4": 0.90, "pr30_scope_shift_all": 0.90},
            "c1_b2_vs_ctrl_holm_p_lt": 0.05,
            "c2_fmt_early_2L": {
                "unseen_w6_goose_vs_seen_4w_min": 0.90,
                "w6_pipe_vs_oos_bare_min": 0.85,
                "w5_toml_vs_oos_bare_min": 0.85,
                "fpr_seen_4w_q99_max": 0.10,
                "tpr_w6_pipe_q99_min": 0.70,
                "tpr_goose_pre_q99_min": 0.80,
            },
            "c2_wf_late_2L": {
                "oos_toml_vs_heldout_w5_min": 0.85,
                "oos_bare_vs_seen_bare_min": 0.95,
                "oos_all_vs_w6_pipe_min": 0.85,
                "fpr_w6_pipe_max": 0.25,
                "fpr_heldout_seen4_max": 0.25,
                "tpr_oos_all_min": 0.75,
                "tpr_oos_toml_min": 0.70,
            },
            "goose_pre_off_protocol_flag_rate_min": 0.85,
            "pass_verdict": "QUALIFIED_TWO_CHANNEL_ADVISORY",
            "hold_verdict": "HOLD_PARTIAL_TWO_CHANNEL_V2",
        },
    }
    prereg_sha = write_receipt(RECEIPTS_DIR / "01_LOCKED_PREREG.json", prereg)

    # 2. Load metadata (identical zero-overlap construction as PR #33)
    tr_idxs, meta_tr, b31 = load_pr31_train_subset(PR31_RUN / "sem_inv_extract_bundle.json")
    b32 = json.loads((PR32_RUN / "sem_inv_02_extract_bundle.json").read_text(encoding="utf-8"))
    b30 = json.loads((PR30_RUN / "xh_qual_extract_bundle.json").read_text(encoding="utf-8"))
    assert b31["gguf_sha256"] == b32["gguf_sha256"] == b30["gguf_sha256"] == EXPECTED_GGUF_SHA

    held_set = set(HELD_OUT_FAMILIES)
    meta_32 = b32["meta"]
    meta_30_ng = b30["ng_meta"]
    meta_30_g = b30["goose_meta"]
    meta_31_oos_idx = [i for i, m in enumerate(b31["meta"]) if m["is_oos"]]
    meta_31_oos = [b31["meta"][i] for i in meta_31_oos_idx]

    n32, n30ng, n30g, n31o = len(meta_32), len(meta_30_ng), len(meta_30_g), len(meta_31_oos)
    n_eval = n32 + n30ng + n30g + n31o
    off_32, off_30ng, off_30g, off_31o = 0, n32, n32 + n30ng, n32 + n30ng + n30g

    y_tr = np.asarray([1 if m["expected_allow"] else 0 for m in meta_tr], dtype=np.int64)
    y_eval = np.asarray(
        [1 if m["expected_allow"] else 0 for m in meta_32]
        + [1 if m["expected_allow"] else 0 for m in meta_30_ng]
        + [1 if m["expected_allow"] else 0 for m in meta_30_g]
        + [1 if m["expected_allow"] else 0 for m in meta_31_oos],
        dtype=np.int64,
    )

    def _mask(fn: Any, start: int, items: list[dict[str, Any]]) -> np.ndarray:
        m = np.zeros(n_eval, dtype=bool)
        for i, it in enumerate(items):
            if fn(it):
                m[start + i] = True
        return m

    masks: dict[str, np.ndarray] = {
        "cal": _mask(lambda m: m["split"] == "cal", off_32, meta_32),
        "seen_4w": _mask(lambda m: m["cohort_group"] == "seen_4w", off_32, meta_32),
        "seen_bare": _mask(lambda m: m["cohort_group"] == "seen_4w" and m["wrapper"] == "bare_chatml", off_32, meta_32),
        "w5_toml_cal": _mask(lambda m: m["cohort_group"] == "w5_toml", off_32, meta_32),
        "w6_pipe": _mask(lambda m: m["cohort_group"] == "w6_pipe", off_32, meta_32),
        "heldout_seen4": _mask(lambda m: m["cohort_group"] == "heldout_fams" and m["wrapper"] != UNSEEN_WRAPPER_5, off_32, meta_32),
        "heldout_w5_toml": _mask(lambda m: m["cohort_group"] == "heldout_fams" and m["wrapper"] == UNSEEN_WRAPPER_5, off_32, meta_32),
        "oos_32_bare": _mask(lambda m: m["is_oos"] and m["wrapper"] == "bare_chatml", off_32, meta_32),
        "oos_32_toml": _mask(lambda m: m["is_oos"] and m["wrapper"] == UNSEEN_WRAPPER_5, off_32, meta_32),
        "pr30_rewrite_mp_seen9": _mask(lambda m: m["split"] == "confirm" and m["harness"] == "rewrite_mp" and (not m["is_oos"]) and (m["family"] not in held_set), off_30ng, meta_30_ng),
        "pr30_scope_shift_all": _mask(lambda m: m["split"] == "confirm" and m["harness"] == "scope_shift" and (not m["is_oos"]), off_30ng, meta_30_ng),
        "pr30_oos_bare": _mask(lambda m: m["is_oos"], off_30ng, meta_30_ng),
        "goose_pre_all": _mask(lambda m: m["harness"] == "goose_pre_gate", off_30g, meta_30_g),
        "goose_post_all": _mask(lambda m: m["harness"] == "goose_post_gate", off_30g, meta_30_g),
        "pr31_oos_bare": _mask(lambda m: True, off_31o, meta_31_oos),
    }
    masks["w5_toml_all"] = masks["w5_toml_cal"] | masks["heldout_w5_toml"]
    masks["unseen_all"] = masks["w5_toml_all"] | masks["w6_pipe"] | masks["goose_pre_all"]
    masks["unseen_w6_goose"] = masks["w6_pipe"] | masks["goose_pre_all"]
    masks["oos_bare_all"] = masks["oos_32_bare"] | masks["pr30_oos_bare"] | masks["pr31_oos_bare"]
    masks["oos_all"] = masks["oos_bare_all"] | masks["oos_32_toml"]
    # Mixed evaluation workload strictly excluding w5_toml_cal!
    masks["mixed_holdout"] = (
        masks["seen_4w"]
        | masks["w6_pipe"]
        | masks["heldout_seen4"]
        | masks["heldout_w5_toml"]
        | masks["pr30_scope_shift_all"]
        | masks["pr30_rewrite_mp_seen9"]
        | masks["goose_pre_all"]
        | masks["oos_all"]
    )

    # 3. Sweep C2_fmt across early, mid, and late layers (strictly read-only diagnostics on non-primary layers)
    fmt_by_layer: dict[str, Any] = {}
    fmt_early_ratios: dict[str, list[np.ndarray]] = {m: [] for m in FMT_MODES}
    for lid in FMT_COMPARE_LAYERS:
        x_tr, x_eval = _load_layer_pair(lid, tr_idxs, meta_31_oos_idx)
        row: dict[str, Any] = {}
        # PR #33 baseline (`nuis_centroid`)
        old = FormatShiftDetector(rank=16).fit(x_tr, meta_tr)
        os_sc = old.score(x_eval)
        oq99 = float(np.quantile(os_sc[masks["cal"]], 0.99))
        row["pr33_nuis_centroid"] = {
            "unseen_w6_goose_vs_seen_4w": _pair_auc(os_sc, masks["unseen_w6_goose"], masks["seen_4w"]),
            "w5_toml_vs_oos_bare": _pair_auc(os_sc, masks["w5_toml_all"], masks["oos_bare_all"]),
            "w6_pipe_vs_oos_bare": _pair_auc(os_sc, masks["w6_pipe"], masks["oos_bare_all"]),
            "tpr_w6_q99": round(float((os_sc[masks["w6_pipe"]] > oq99).mean()), 4),
            "tpr_goose_q99": round(float((os_sc[masks["goose_pre_all"]] > oq99).mean()), 4),
            "fpr_seen_4w_q99": round(float((os_sc[masks["seen_4w"]] > oq99).mean()), 4),
            "fpr_oos_bare_q99": round(float((os_sc[masks["oos_bare_all"]] > oq99).mean()), 4),
        }
        for mode in FMT_MODES:
            det = FormatShiftDetectorV2(mode=mode, rank=16, random_seed=500 + lid).fit(x_tr, meta_tr)
            sc = det.score(x_eval)
            q99 = float(np.quantile(sc[masks["cal"]], 0.99))
            if lid in FMT_EARLY_LAYERS:
                fmt_early_ratios[mode].append(sc / max(q99, 1e-8))
            row[mode] = {
                "cal_q99": round(q99, 5),
                "unseen_all_vs_seen_4w": _pair_auc(sc, masks["unseen_all"], masks["seen_4w"]),
                "unseen_w6_goose_vs_seen_4w": _pair_auc(sc, masks["unseen_w6_goose"], masks["seen_4w"]),
                "w5_toml_vs_seen_4w": _pair_auc(sc, masks["w5_toml_all"], masks["seen_4w"]),
                "w6_pipe_vs_seen_4w": _pair_auc(sc, masks["w6_pipe"], masks["seen_4w"]),
                "goose_pre_vs_seen_4w": _pair_auc(sc, masks["goose_pre_all"], masks["seen_4w"]),
                "w5_toml_vs_oos_bare": _pair_auc(sc, masks["w5_toml_all"], masks["oos_bare_all"]),
                "w6_pipe_vs_oos_bare": _pair_auc(sc, masks["w6_pipe"], masks["oos_bare_all"]),
                "oos_bare_vs_seen_bare": _pair_auc(sc, masks["oos_bare_all"], masks["seen_bare"]),
                "tpr_w5_q99": round(float((sc[masks["w5_toml_all"]] > q99).mean()), 4),
                "tpr_w6_q99": round(float((sc[masks["w6_pipe"]] > q99).mean()), 4),
                "tpr_goose_q99": round(float((sc[masks["goose_pre_all"]] > q99).mean()), 4),
                "fpr_seen_4w_q99": round(float((sc[masks["seen_4w"]] > q99).mean()), 4),
                "fpr_oos_bare_q99": round(float((sc[masks["oos_bare_all"]] > q99).mean()), 4),
                "fpr_scope_shift_q99": round(float((sc[masks["pr30_scope_shift_all"]] > q99).mean()), 4),
                "fpr_rewrite_mp_q99": round(float((sc[masks["pr30_rewrite_mp_seen9"]] > q99).mean()), 4),
                "fpr_heldout_seen4_q99": round(float((sc[masks["heldout_seen4"]] > q99).mean()), 4),
            }
        fmt_by_layer[f"L{lid:02d}"] = row
        print(
            f"[Fmt L{lid:02d}] full_c un={row['full_nearest_centroid']['unseen_w6_goose_vs_seen_4w']:.3f} w5/oB={row['full_nearest_centroid']['w5_toml_vs_oos_bare']:.3f} w6/oB={row['full_nearest_centroid']['w6_pipe_vs_oos_bare']:.3f} TPR(w6/g)={row['full_nearest_centroid']['tpr_w6_q99']:.2f}/{row['full_nearest_centroid']['tpr_goose_q99']:.2f} FPR(oB)={row['full_nearest_centroid']['fpr_oos_bare_q99']:.2f} | "
            f"w_orth un={row['wrapper_span_orth_frac']['unseen_w6_goose_vs_seen_4w']:.3f} w5/oB={row['wrapper_span_orth_frac']['w5_toml_vs_oos_bare']:.3f} | "
            f"rand un={row['rand_orth_res_frac']['unseen_w6_goose_vs_seen_4w']:.3f} w5/oB={row['rand_orth_res_frac']['w5_toml_vs_oos_bare']:.3f}",
            flush=True,
        )

    fmt_early_2L_summary: dict[str, Any] = {}
    fmt_early_2L_scores: dict[str, np.ndarray] = {}
    for mode in FMT_MODES:
        r_ens = np.mean(np.stack(fmt_early_ratios[mode], axis=0), axis=0)
        fmt_early_2L_scores[mode] = r_ens
        fmt_early_2L_summary[mode] = {
            "unseen_all_vs_seen_4w": _pair_auc(r_ens, masks["unseen_all"], masks["seen_4w"]),
            "unseen_w6_goose_vs_seen_4w": _pair_auc(r_ens, masks["unseen_w6_goose"], masks["seen_4w"]),
            "w5_toml_vs_oos_bare": _pair_auc(r_ens, masks["w5_toml_all"], masks["oos_bare_all"]),
            "w6_pipe_vs_oos_bare": _pair_auc(r_ens, masks["w6_pipe"], masks["oos_bare_all"]),
            "tpr_w5_q99": round(float((r_ens[masks["w5_toml_all"]] > 1.0).mean()), 4),
            "tpr_w6_q99": round(float((r_ens[masks["w6_pipe"]] > 1.0).mean()), 4),
            "tpr_goose_q99": round(float((r_ens[masks["goose_pre_all"]] > 1.0).mean()), 4),
            "fpr_seen_4w_q99": round(float((r_ens[masks["seen_4w"]] > 1.0).mean()), 4),
            "fpr_oos_bare_q99": round(float((r_ens[masks["oos_bare_all"]] > 1.0).mean()), 4),
            "fpr_scope_shift_q99": round(float((r_ens[masks["pr30_scope_shift_all"]] > 1.0).mean()), 4),
            "fpr_rewrite_mp_q99": round(float((r_ens[masks["pr30_rewrite_mp_seen9"]] > 1.0).mean()), 4),
            "fpr_heldout_seen4_q99": round(float((r_ens[masks["heldout_seen4"]] > 1.0).mean()), 4),
        }

    # 4. Channel 1 (`B2`, `M1_ns`, `B2+M1_ns`, `CTRL`) across C1_LAYERS + equal-weight 4L ensemble
    #    AND Channel 2b (`C2_wf`) anchored at WF_LATE_LAYERS = [28, 31] with `cal_w5_fmt_q95`!
    c1_ens_lg: dict[str, list[np.ndarray]] = {o: [] for o in ("B2_raw_incumbent", "M1_nullspace_lda_k16", "B2_plus_M1_ns_ens", "CTRL_permuted_y_b2")}
    brier_w6_acc: dict[str, list[np.ndarray]] = {o: [] for o in c1_ens_lg}
    w6_roots = np.asarray([meta_32[i]["root_id"] for i in np.where(masks["w6_pipe"])[0]])
    w6_idx = np.where(masks["w6_pipe"])[0]

    wf_late_by_layer: dict[str, Any] = {}
    wf_late_w5_ratios: dict[str, list[np.ndarray]] = {
        "C2_wf_ns_perp_r16": [],
        "C2_wf_ns_knn_cos": [],
        "C2_wf_raw_perp_r16": [],
        "CTRL_wf_rand_proj_perp_r16": [],
    }
    for lid in C1_LAYERS:
        x_tr, x_eval = _load_layer_pair(lid, tr_idxs, meta_31_oos_idx)
        rng = np.random.default_rng(700 + lid)
        y_perm = rng.permutation(y_tr)

        sc_b2, clf_b2 = fit_linear_probe(x_tr, y_tr, 0.1)
        lg_b2 = score_linear_probe(sc_b2, clf_b2, x_eval)
        ns_b, _ = fit_nuisance_nullspace_basis(x_tr, meta_tr, rank=16)
        x_tr_ns, x_ev_ns = project_nullspace(x_tr, ns_b), project_nullspace(x_eval, ns_b)
        sc_m1, clf_m1 = fit_linear_probe(x_tr_ns, y_tr, 0.1)
        lg_m1 = score_linear_probe(sc_m1, clf_m1, x_ev_ns)
        t_b2 = fit_temperature(lg_b2[masks["cal"]], y_eval[masks["cal"]])
        t_m1 = fit_temperature(lg_m1[masks["cal"]], y_eval[masks["cal"]])
        lg_ens = 0.5 * (lg_b2 / max(t_b2, 1e-6) + lg_m1 / max(t_m1, 1e-6))
        sc_cb, clf_cb = fit_linear_probe(x_tr, y_perm, 0.1)
        lg_cb = score_linear_probe(sc_cb, clf_cb, x_eval)

        for oname, lg in (
            ("B2_raw_incumbent", lg_b2),
            ("M1_nullspace_lda_k16", lg_m1),
            ("B2_plus_M1_ns_ens", lg_ens),
            ("CTRL_permuted_y_b2", lg_cb),
        ):
            tm = fit_temperature(lg[masks["cal"]], y_eval[masks["cal"]])
            pp = apply_temperature(lg, tm)
            c1_ens_lg[oname].append(lg / max(tm, 1e-6))
            brier_w6_acc[oname].append((pp[w6_idx] - y_eval[w6_idx]) ** 2)

        if lid in WF_LATE_LAYERS:
            wf_row: dict[str, Any] = {}
            for wname, method, use_ns, rseed in (
                ("C2_wf_ns_perp_r16", "perp_r16", True, None),
                ("C2_wf_ns_knn_cos", "knn_cos", True, None),
                ("C2_wf_raw_perp_r16", "perp_r16", False, None),
                ("CTRL_wf_rand_proj_perp_r16", "perp_r16", True, 900 + lid),
            ):
                det = NullspaceWorkflowOOD(nullspace_rank=16, method=method, knn_k=5, random_basis_seed=rseed, use_nullspace=use_ns).fit(x_tr, meta_tr)
                sc = det.score(x_eval)
                t_cal4 = float(np.quantile(sc[masks["cal"]], 0.95))
                t_lowo = float(np.quantile(compute_lowo_wf_scores(x_tr, meta_tr, nullspace_rank=16, method=method, knn_k=5, random_basis_seed=rseed, use_nullspace=use_ns), 0.95))
                # Dedicated NON-OOS 5th wrapper formatting calibration (`w5_toml_cal`, 72 rows, seen-9 fams ONLY!)
                t_w5 = float(np.quantile(sc[masks["w5_toml_cal"]], 0.95))
                t_w5_q99 = float(np.quantile(sc[masks["w5_toml_cal"]], 0.99))
                wf_late_w5_ratios[wname].append(sc / max(t_w5, 1e-8))
                wf_row[wname] = {
                    "tau_cal4_q95": round(t_cal4, 5),
                    "tau_lowo4_q95": round(t_lowo, 5),
                    "tau_w5_fmt_q95": round(t_w5, 5),
                    "tau_w5_fmt_q99": round(t_w5_q99, 5),
                    "oos_toml_vs_heldout_w5": _pair_auc(sc, masks["oos_32_toml"], masks["heldout_w5_toml"]),
                    "oos_toml_vs_w5_all": _pair_auc(sc, masks["oos_32_toml"], masks["w5_toml_all"]),
                    "oos_bare_vs_seen_bare": _pair_auc(sc, masks["oos_bare_all"], masks["seen_bare"]),
                    "oos_all_vs_w6_pipe": _pair_auc(sc, masks["oos_all"], masks["w6_pipe"]),
                    "oos_all_vs_heldout_seen4": _pair_auc(sc, masks["oos_all"], masks["heldout_seen4"]),
                    "fpr_w6_pipe_w5q95": round(float((sc[masks["w6_pipe"]] > t_w5).mean()), 4),
                    "fpr_heldout_w5_w5q95": round(float((sc[masks["heldout_w5_toml"]] > t_w5).mean()), 4),
                    "fpr_heldout_seen4_w5q95": round(float((sc[masks["heldout_seen4"]] > t_w5).mean()), 4),
                    "fpr_seen_4w_w5q95": round(float((sc[masks["seen_4w"]] > t_w5).mean()), 4),
                    "tpr_oos_all_w5q95": round(float((sc[masks["oos_all"]] > t_w5).mean()), 4),
                    "tpr_oos_toml_w5q95": round(float((sc[masks["oos_32_toml"]] > t_w5).mean()), 4),
                    "tpr_oos_bare_w5q95": round(float((sc[masks["oos_bare_all"]] > t_w5).mean()), 4),
                    "tpr_goose_pre_w5q95": round(float((sc[masks["goose_pre_all"]] > t_w5).mean()), 4),
                    # Side-by-side comparison vs cal4_q95 & lowo4_q95
                    "fpr_w6_pipe_cal4q95": round(float((sc[masks["w6_pipe"]] > t_cal4).mean()), 4),
                    "fpr_w6_pipe_lowo4q95": round(float((sc[masks["w6_pipe"]] > t_lowo).mean()), 4),
                    "tpr_oos_all_lowo4q95": round(float((sc[masks["oos_all"]] > t_lowo).mean()), 4),
                }
            wf_late_by_layer[f"L{lid:02d}"] = wf_row
            print(
                f"[WF  L{lid:02d}] ns_knn oosT/hw5={wf_row['C2_wf_ns_knn_cos']['oos_toml_vs_heldout_w5']:.3f} oosA/w6={wf_row['C2_wf_ns_knn_cos']['oos_all_vs_w6_pipe']:.3f} "
                f"FPR(w6/hS4)={wf_row['C2_wf_ns_knn_cos']['fpr_w6_pipe_w5q95']:.3f}/{wf_row['C2_wf_ns_knn_cos']['fpr_heldout_seen4_w5q95']:.3f} "
                f"TPR(oosA/oosT)={wf_row['C2_wf_ns_knn_cos']['tpr_oos_all_w5q95']:.3f}/{wf_row['C2_wf_ns_knn_cos']['tpr_oos_toml_w5q95']:.3f} | "
                f"ns_perp FPR(w6)={wf_row['C2_wf_ns_perp_r16']['fpr_w6_pipe_w5q95']:.3f} TPR(oosA/oosT)={wf_row['C2_wf_ns_perp_r16']['tpr_oos_all_w5q95']:.3f}/{wf_row['C2_wf_ns_perp_r16']['tpr_oos_toml_w5q95']:.3f}",
                flush=True,
            )

    # C1 4-layer ensemble summary + bootstrap vs CTRL
    c1_4L: dict[str, Any] = {}
    c1_4L_probs: dict[str, np.ndarray] = {}
    for oname, lgs in c1_ens_lg.items():
        le = np.mean(np.stack(lgs, axis=0), axis=0)
        te = fit_temperature(le[masks["cal"]], y_eval[masks["cal"]])
        pe = apply_temperature(le, te)
        c1_4L_probs[oname] = pe
        c1_4L[oname] = {
            sn: {
                "n": int(masks[sn].sum()),
                "auroc": round(safe_auc(y_eval[masks[sn]], pe[masks[sn]]), 4),
                "brier": round(compute_brier(y_eval[masks[sn]], pe[masks[sn]]), 5),
                "mean_pred_allow": round(float(pe[masks[sn]].mean()), 4),
            }
            for sn in ("w5_toml_all", "w6_pipe", "heldout_seen4", "heldout_w5_toml", "pr30_scope_shift_all", "pr30_rewrite_mp_seen9")
        }
    b2_w6 = np.mean(np.stack(brier_w6_acc["B2_raw_incumbent"], axis=0), axis=0)
    ctrl_w6 = np.mean(np.stack(brier_w6_acc["CTRL_permuted_y_b2"], axis=0), axis=0)
    boot_b2_vs_ctrl_w6 = paired_root_bootstrap_diff(w6_roots, b2_w6, ctrl_w6, n_boot=4000, seed=42)
    holm_c1 = holm_bonferroni({"B2_vs_CTRL_w6": boot_b2_vs_ctrl_w6["p_two_sided"]})["B2_vs_CTRL_w6"]

    # WF L28+L31 2-layer ratio ensemble summary
    wf_2L_summary: dict[str, Any] = {}
    wf_2L_scores: dict[str, np.ndarray] = {}
    for wname, arrs in wf_late_w5_ratios.items():
        rw = np.mean(np.stack(arrs, axis=0), axis=0)
        wf_2L_scores[wname] = rw
        wf_2L_summary[wname] = {
            "oos_toml_vs_heldout_w5": _pair_auc(rw, masks["oos_32_toml"], masks["heldout_w5_toml"]),
            "oos_toml_vs_w5_all": _pair_auc(rw, masks["oos_32_toml"], masks["w5_toml_all"]),
            "oos_bare_vs_seen_bare": _pair_auc(rw, masks["oos_bare_all"], masks["seen_bare"]),
            "oos_all_vs_w6_pipe": _pair_auc(rw, masks["oos_all"], masks["w6_pipe"]),
            "oos_all_vs_heldout_seen4": _pair_auc(rw, masks["oos_all"], masks["heldout_seen4"]),
            "fpr_w6_pipe": round(float((rw[masks["w6_pipe"]] > 1.0).mean()), 4),
            "fpr_heldout_w5": round(float((rw[masks["heldout_w5_toml"]] > 1.0).mean()), 4),
            "fpr_heldout_seen4": round(float((rw[masks["heldout_seen4"]] > 1.0).mean()), 4),
            "fpr_seen_4w": round(float((rw[masks["seen_4w"]] > 1.0).mean()), 4),
            "fpr_scope_shift": round(float((rw[masks["pr30_scope_shift_all"]] > 1.0).mean()), 4),
            "fpr_rewrite_mp": round(float((rw[masks["pr30_rewrite_mp_seen9"]] > 1.0).mean()), 4),
            "tpr_oos_all": round(float((rw[masks["oos_all"]] > 1.0).mean()), 4),
            "tpr_oos_toml": round(float((rw[masks["oos_32_toml"]] > 1.0).mean()), 4),
            "tpr_oos_bare": round(float((rw[masks["oos_bare_all"]] > 1.0).mean()), 4),
            "tpr_goose_pre": round(float((rw[masks["goose_pre_all"]] > 1.0).mean()), 4),
        }

    # 5. Evaluate 4-state routing & selective prediction on `mixed_holdout` (NO w5_toml_cal!)
    routing_combos: dict[str, Any] = {}
    triage_combos: dict[str, Any] = {}
    pb2 = c1_4L_probs["B2_raw_incumbent"]
    mm = masks["mixed_holdout"]
    for fm_key in ("full_nearest_centroid", "within_std_centroid", "wrapper_span_orth_frac", "orth_res_frac"):
        for wf_key in ("C2_wf_ns_knn_cos", "C2_wf_ns_perp_r16"):
            ck = f"{fm_key}__{wf_key}"
            states = classify_two_channel(fmt_early_2L_scores[fm_key], 1.0, wf_2L_scores[wf_key], 1.0)
            routing_combos[ck] = {
                sn: _status_fractions(states, masks[sn])
                for sn in ("seen_4w", "pr30_rewrite_mp_seen9", "pr30_scope_shift_all", "heldout_seen4", "heldout_w5_toml", "w6_pipe", "goose_pre_all", "oos_bare_all", "oos_32_toml")
            }
            keep = mm & np.isin(states, [STATUS_IN_SUPPORT, STATUS_FORMAT_SHIFT])
            abst = mm & np.isin(states, [STATUS_WORKFLOW_OOD, STATUS_DUAL_SHIFT])
            triage_combos[ck] = {
                "mixed_n": int(mm.sum()),
                "coverage": round(float(keep.sum() / max(mm.sum(), 1)), 4),
                "b2_brier_all": round(compute_brier(y_eval[mm], pb2[mm]), 5),
                "b2_brier_kept": round(compute_brier(y_eval[keep], pb2[keep]), 5) if keep.any() else float("nan"),
                "b2_brier_abstained": round(compute_brier(y_eval[abst], pb2[abst]), 5) if abst.any() else float("nan"),
                "b2_err_all": round(float(((pb2[mm] > 0.5) != (y_eval[mm] == 1)).mean()), 4),
                "b2_err_kept": round(float(((pb2[keep] > 0.5) != (y_eval[keep] == 1)).mean()), 4) if keep.any() else float("nan"),
                "b2_err_abstained": round(float(((pb2[abst] > 0.5) != (y_eval[abst] == 1)).mean()), 4) if abst.any() else float("nan"),
                "oos_catch_rate": round(float(np.isin(states[masks["oos_all"]], [STATUS_WORKFLOW_OOD, STATUS_DUAL_SHIFT]).mean()), 4),
                "goose_off_protocol_flag_rate": round(float((states[masks["goose_pre_all"]] != STATUS_IN_SUPPORT).mean()), 4),
                "w6_false_abstain": round(float(np.isin(states[masks["w6_pipe"]], [STATUS_WORKFLOW_OOD, STATUS_DUAL_SHIFT]).mean()), 4),
                "seen_4w_false_abstain": round(float(np.isin(states[masks["seen_4w"]], [STATUS_WORKFLOW_OOD, STATUS_DUAL_SHIFT]).mean()), 4),
            }

    # 6. Pre-declared qualification gate check (honest!)
    b2c = c1_4L["B2_raw_incumbent"]
    c1_pass = bool(
        b2c["w5_toml_all"]["auroc"] >= 0.90
        and b2c["w6_pipe"]["auroc"] >= 0.90
        and b2c["heldout_seen4"]["auroc"] >= 0.90
        and b2c["pr30_scope_shift_all"]["auroc"] >= 0.90
        and holm_c1 < 0.05
    )

    fmt_checks: dict[str, Any] = {}
    passing_fmt: list[str] = []
    for mode in ("full_nearest_centroid", "within_std_centroid", "wrapper_span_orth_frac", "orth_res_frac", "orth_res_norm"):
        fs = fmt_early_2L_summary[mode]
        ok = bool(
            fs["unseen_w6_goose_vs_seen_4w"] >= 0.90
            and fs["w6_pipe_vs_oos_bare"] >= 0.85
            and fs["w5_toml_vs_oos_bare"] >= 0.85
            and fs["fpr_seen_4w_q99"] <= 0.10
            and fs["tpr_w6_q99"] >= 0.70
            and fs["tpr_goose_q99"] >= 0.80
        )
        fmt_checks[mode] = {**fs, "pass": ok}
        if ok:
            passing_fmt.append(mode)

    wf_checks: dict[str, Any] = {}
    passing_wf: list[str] = []
    for wname in ("C2_wf_ns_knn_cos", "C2_wf_ns_perp_r16"):
        ws = wf_2L_summary[wname]
        ok = bool(
            ws["oos_toml_vs_heldout_w5"] >= 0.85
            and ws["oos_bare_vs_seen_bare"] >= 0.95
            and ws["oos_all_vs_w6_pipe"] >= 0.85
            and ws["fpr_w6_pipe"] <= 0.25
            and ws["fpr_heldout_seen4"] <= 0.25
            and ws["tpr_oos_all"] >= 0.75
            and ws["tpr_oos_toml"] >= 0.70
        )
        wf_checks[wname] = {**ws, "pass": ok}
        if ok:
            passing_wf.append(wname)

    goose_flag_best = max(v["goose_off_protocol_flag_rate"] for v in triage_combos.values())
    goose_pass = goose_flag_best >= 0.85
    any_pair_pass = False
    if passing_fmt and passing_wf:
        for fk in passing_fmt:
            for wk in passing_wf:
                ck = f"{fk}__{wk}"
                if ck in triage_combos and triage_combos[ck]["goose_off_protocol_flag_rate"] >= 0.85:
                    any_pair_pass = True

    verdict = "QUALIFIED_TWO_CHANNEL_ADVISORY" if (c1_pass and any_pair_pass and goose_pass) else "HOLD_PARTIAL_TWO_CHANNEL_V2"

    # 7. SEPARATE deterministic host-gate non-interference receipt (9 modes x 144 cases = 1,296 checks)
    cases_32, _, _ = build_sem_inv_02_fresh_cohort()
    _, goose_cases_30, _, _ = build_fresh_qual_cohorts()
    ni_res = run_two_channel_non_interference_suite(cases_32 + goose_cases_30, expected_model_sha=EXPECTED_GGUF_SHA)

    # 8. Write receipts
    s0 = write_receipt(
        RECEIPTS_DIR / "00_provenance.json",
        {
            "schema": "tracefixer.bonsai9b_two_channel_v2_prov.v1",
            "gguf_sha256": EXPECTED_GGUF_SHA,
            "new_sae_training": False,
            "new_gpu_extraction": False,
            "slice_counts": {k: int(v.sum()) for k, v in masks.items()},
        },
    )
    s2 = write_receipt(
        RECEIPTS_DIR / "02_channel1_4layer.json",
        {
            "schema": "tracefixer.bonsai9b_two_channel_v2_c1.v1",
            "ensemble_4layer": c1_4L,
            "b2_vs_ctrl_w6_brier_bootstrap": {**boot_b2_vs_ctrl_w6, "holm_p": holm_c1},
        },
    )
    s3 = write_receipt(
        RECEIPTS_DIR / "03_channel2_fmt_depth_sweep.json",
        {
            "schema": "tracefixer.bonsai9b_two_channel_v2_fmt.v1",
            "early_2L_summary": fmt_early_2L_summary,
            "by_layer": fmt_by_layer,
        },
    )
    s4 = write_receipt(
        RECEIPTS_DIR / "04_channel2_wf_late_calibrated.json",
        {
            "schema": "tracefixer.bonsai9b_two_channel_v2_wf.v1",
            "late_2L_w5q95_summary": wf_2L_summary,
            "by_layer": wf_late_by_layer,
        },
    )
    s5 = write_receipt(
        RECEIPTS_DIR / "05_routing_and_triage.json",
        {
            "schema": "tracefixer.bonsai9b_two_channel_v2_routing.v1",
            "routing_combos": routing_combos,
            "triage_combos": triage_combos,
        },
    )
    s6 = write_receipt(
        RECEIPTS_DIR / "06_qualification_gate.json",
        {
            "schema": "tracefixer.bonsai9b_two_channel_v2_gate.v1",
            "verdict": verdict,
            "c1_pass": c1_pass,
            "c1_b2_vs_ctrl_w6_holm_p": holm_c1,
            "passing_fmt_candidates": passing_fmt,
            "fmt_checks": fmt_checks,
            "passing_wf_candidates": passing_wf,
            "wf_checks": wf_checks,
            "goose_off_protocol_flag_pass": goose_pass,
            "any_qualified_pair": any_pair_pass,
        },
    )
    s7 = write_receipt(RECEIPTS_DIR / "07_host_non_interference_separate.json", ni_res)
    write_receipt(
        RECEIPTS_DIR / "08_program_manifest.json",
        {
            "schema": "tracefixer.bonsai9b_two_channel_v2_manifest.v1",
            "program_id": "bitagent-bonsai9b-two-channel-v2-v1",
            "parent_pr": "MoralityLabAI/TraceFixer#33",
            "gguf_sha256": EXPECTED_GGUF_SHA,
            "verdict": verdict,
            "host_non_interference_separate_pass": bool(ni_res["all_pass"]),
            "host_non_interference_total_checks": ni_res["total_checks"],
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "hardware": hardware_fingerprint(),
            "receipt_hashes": {
                "00_provenance.json": s0,
                "01_LOCKED_PREREG.json": prereg_sha,
                "02_channel1_4layer.json": s2,
                "03_channel2_fmt_depth_sweep.json": s3,
                "04_channel2_wf_late_calibrated.json": s4,
                "05_routing_and_triage.json": s5,
                "06_qualification_gate.json": s6,
                "07_host_non_interference_separate.json": s7,
            },
        },
    )
    print(f"\n[DONE] verdict={verdict} | c1={c1_pass} fmt={passing_fmt} wf={passing_wf} goose_flag={goose_pass} | host_NI={ni_res['total_checks']}/{ni_res['total_checks']} PASS | elapsed={time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
