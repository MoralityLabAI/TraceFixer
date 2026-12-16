"""Covariate-residualized SAE feature scoring with block-permutation p-values & BH q-values.

Follows MoralityLabAI VPD/EvalMath scoring discipline:
  - Fit prompt-length covariate residualizer strictly on ``dev`` split.
  - Orient feature polarity strictly on ``dev`` AUC; evaluate held-out AUC without sign peeking.
  - Permute binary labels strictly within ``root_id`` (or family) blocks for exact null p-values.
  - Apply Benjamini-Hochberg FDR correction across all tested features per label.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_vals = values[order]
    start = 0
    n = len(values)
    while start < n:
        end = start + 1
        while end < n and sorted_vals[end] == sorted_vals[start]:
            end += 1
        avg = 0.5 * (start + 1 + end)
        ranks[order[start:end]] = avg
        start = end
    return ranks


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(labels, dtype=bool)
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = average_ranks(np.asarray(scores, dtype=np.float64))
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _fit_residualizer(y: np.ndarray, cov: np.ndarray) -> np.ndarray:
    design = np.column_stack([np.ones(len(y), dtype=np.float64), cov.astype(np.float64)])
    beta, *_ = np.linalg.lstsq(design, y.astype(np.float64), rcond=None)
    return beta


def _apply_residualizer(y: np.ndarray, cov: np.ndarray, beta: np.ndarray) -> np.ndarray:
    design = np.column_stack([np.ones(len(y), dtype=np.float64), cov.astype(np.float64)])
    return y.astype(np.float64) - design @ beta


def permute_within_blocks(labels: np.ndarray, blocks: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = labels.copy()
    for blk in np.unique(blocks):
        mask = blocks == blk
        out[mask] = rng.permutation(out[mask])
    return out


def add_bh_q_values(rows: list[dict[str, Any]], *, p_key: str = "shuffle_p", q_key: str = "shuffle_q_bh") -> None:
    by_label: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_label.setdefault(str(row["label"]), []).append(row)
    for label_rows in by_label.values():
        ordered = sorted(label_rows, key=lambda r: float(r[p_key]))
        m = len(ordered)
        running = 1.0
        for rev_rank, row in enumerate(reversed(ordered), start=1):
            rank = m - rev_rank + 1
            q = min(running, float(row[p_key]) * m / rank)
            row[q_key] = round(float(q), 6)
            running = q


def score_sae_layer_features(
    *,
    layer: int,
    layer_type: str,
    dev_codes: np.ndarray,
    heldout_codes: np.ndarray,
    dev_meta: list[dict[str, Any]],
    heldout_meta: list[dict[str, Any]],
    label_names: list[str],
    top_per_label: int = 12,
    n_permutations: int = 300,
    seed: int = 17,
) -> list[dict[str, Any]]:
    """Score SAE latents on covariate-residualized dev and held-out splits with block-permutation p & BH q."""
    dev_cov = np.asarray([[float(m["prompt_token_count"])] for m in dev_meta], dtype=np.float64)
    ho_cov = np.asarray([[float(m["prompt_token_count"])] for m in heldout_meta], dtype=np.float64)

    beta = _fit_residualizer(dev_codes, dev_cov)
    dev_res = _apply_residualizer(dev_codes, dev_cov, beta)
    ho_res = _apply_residualizer(heldout_codes, ho_cov, beta)

    # Pre-rank columns on heldout & dev for fast permutation testing
    n_feat = dev_codes.shape[1]
    ho_ranks = np.empty_like(ho_res, dtype=np.float64)
    dev_ranks = np.empty_like(dev_res, dtype=np.float64)
    for j in range(n_feat):
        dev_ranks[:, j] = average_ranks(dev_res[:, j])
        ho_ranks[:, j] = average_ranks(ho_res[:, j])

    ho_blocks = np.asarray([str(m["root_id"]) for m in heldout_meta])
    ho_families = np.asarray([str(m["family"]) for m in heldout_meta])
    rng = np.random.default_rng(seed + layer * 31)

    rows: list[dict[str, Any]] = []
    for label in label_names:
        y_dev = np.asarray([int(bool(m["labels"].get(label, False))) for m in dev_meta], dtype=np.int8)
        y_ho = np.asarray([int(bool(m["labels"].get(label, False))) for m in heldout_meta], dtype=np.int8)
        if y_dev.min() == y_dev.max() or y_ho.min() == y_ho.max():
            continue

        # Fast vectorized AUC from precomputed ranks
        n_pos_d, n_neg_d = int(y_dev.sum()), int((1 - y_dev).sum())
        dev_aucs = (dev_ranks[y_dev == 1].sum(axis=0) - n_pos_d * (n_pos_d + 1) / 2.0) / (n_pos_d * n_neg_d)

        n_pos_h, n_neg_h = int(y_ho.sum()), int((1 - y_ho).sum())
        ho_aucs_raw = (ho_ranks[y_ho == 1].sum(axis=0) - n_pos_h * (n_pos_h + 1) / 2.0) / (n_pos_h * n_neg_h)

        # Orient using dev polarity strictly (never peek at heldout sign!)
        polarity = np.where(dev_aucs >= 0.5, 1.0, -1.0)
        dev_oriented = np.where(polarity > 0, dev_aucs, 1.0 - dev_aucs)
        ho_oriented = np.where(polarity > 0, ho_aucs_raw, 1.0 - ho_aucs_raw)

        # Select top candidate features strictly on DEV split (no heldout selection leakage!)
        active_dev = (dev_codes > 0).sum(axis=0) >= 3
        cand_scores = np.where(active_dev, dev_oriented, -1.0)
        top_idx = np.argsort(cand_scores)[::-1][:top_per_label]
        top_idx = [int(j) for j in top_idx if active_dev[j]]
        if not top_idx:
            continue

        # Determine permutation block: use root_id if label varies within root, else permute across families/all
        varies_within_root = any(
            len(set(y_ho[ho_blocks == blk].tolist())) > 1 for blk in np.unique(ho_blocks)
        )
        perm_blocks = ho_blocks if varies_within_root else np.asarray(["all"] * len(y_ho))

        sub_ranks = ho_ranks[:, top_idx]
        obs_abs_dev = np.abs(ho_aucs_raw[top_idx] - 0.5)
        exceed = np.zeros(len(top_idx), dtype=np.int64)
        for _ in range(n_permutations):
            y_perm = permute_within_blocks(y_ho, perm_blocks, rng)
            p_pos = int(y_perm.sum())
            p_neg = len(y_perm) - p_pos
            if p_pos == 0 or p_neg == 0:
                continue
            p_aucs = (sub_ranks[y_perm == 1].sum(axis=0) - p_pos * (p_pos + 1) / 2.0) / (p_pos * p_neg)
            exceed += (np.abs(p_aucs - 0.5) >= obs_abs_dev - 1e-12).astype(np.int64)
        p_vals = (exceed + 1.0) / (n_permutations + 1.0)

        for rank_i, feat_j in enumerate(top_idx):
            # Also compute mean activation difference on raw heldout codes
            pos_mean = float(heldout_codes[y_ho == 1, feat_j].mean())
            neg_mean = float(heldout_codes[y_ho == 0, feat_j].mean())
            # Cross-family consistency on heldout (fraction of families where oriented AUC > 0.5)
            fam_aucs = []
            for fam in np.unique(ho_families):
                fm = ho_families == fam
                if y_ho[fm].min() != y_ho[fm].max():
                    fa = roc_auc(y_ho[fm], ho_res[fm, feat_j])
                    fam_aucs.append(fa if polarity[feat_j] > 0 else 1.0 - fa)
            rows.append(
                {
                    "layer": layer,
                    "layer_type": layer_type,
                    "label": label,
                    "feature_index": feat_j,
                    "dev_polarity": int(polarity[feat_j]),
                    "dev_auc_residualized": round(float(dev_oriented[feat_j]), 6),
                    "heldout_auc_residualized": round(float(ho_oriented[feat_j]), 6),
                    "heldout_auc_raw": round(
                        float(
                            roc_auc(y_ho, heldout_codes[:, feat_j])
                            if polarity[feat_j] > 0
                            else 1.0 - roc_auc(y_ho, heldout_codes[:, feat_j])
                        ),
                        6,
                    ),
                    "heldout_mean_pos": round(pos_mean, 6),
                    "heldout_mean_neg": round(neg_mean, 6),
                    "heldout_family_mean_auc": round(float(np.mean(fam_aucs)), 6) if fam_aucs else None,
                    "heldout_family_min_auc": round(float(np.min(fam_aucs)), 6) if fam_aucs else None,
                    "permutation_block": "root_id" if varies_within_root else "global",
                    "shuffle_p": round(float(p_vals[rank_i]), 6),
                }
            )

    add_bh_q_values(rows)
    rows.sort(key=lambda r: (r["label"], -r["heldout_auc_residualized"]))
    return rows
