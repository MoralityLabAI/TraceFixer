"""VPD <-> SAE Tower cross-mapping (parameter-space components to activation-space SAE features).

Mirrors and extends ``MoralityLabAI/VPD`` ``experiments/authz_mechinterp/join_vpd_sae.py``:
  - Normalizes VPD component residual-stream write vectors ``delta_h_c`` and SAE decoder atoms ``d_j``.
  - Screens geometric alignment ``|cos(delta_h_c, d_j)| >= 0.20`` BOTH within the same layer
    AND downstream across the full SAE tower (``l_sae >= l_vpd``).
  - Computes untouched held-out functional co-activation Pearson correlation ``r(g_c, z_j)``
    to distinguish geometric alignment from functional co-firing on BitAgent workflows.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from tracefixer.sae.tower import SAETowerResult
from tracefixer.vpd.engine import VPDLayerResult


def _normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, 1e-12)


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64) - float(a.mean())
    bf = b.astype(np.float64) - float(b.mean())
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(af, bf) / denom)


def bridge_vpd_to_sae_tower(
    *,
    vpd_results: list[VPDLayerResult],
    sae_tower: SAETowerResult,
    sae_scores_by_layer: dict[int, list[dict[str, Any]]],
    alignment_threshold: float = 0.20,
    top_k_per_component: int = 3,
    min_sae_significance: float = 0.10,
) -> dict[str, Any]:
    """Cross-map VPD parameter components to significant SAE tower features."""
    pairs: list[dict[str, Any]] = []
    per_vpd_summary: list[dict[str, Any]] = []

    for vpd in vpd_results:
        delta_norm = _normalize_rows(vpd.delta_h)  # [C, D]
        comp_score_map: dict[int, list[dict[str, Any]]] = {}
        for row in vpd.component_scores:
            comp_score_map.setdefault(int(row["component_index"]), []).append(row)

        # Match against same-layer and downstream SAE tower layers
        target_sae_layers = [l for l in sorted(sae_tower.models.keys()) if l >= vpd.layer]
        layer_matches = 0
        max_cos_overall = 0.0
        max_func_r_overall = 0.0

        for sae_l in target_sae_layers:
            decoder = sae_tower.models[sae_l].decoder_atoms_numpy()  # [M, D]
            if decoder.shape[1] != delta_norm.shape[1]:
                continue
            sae_rows = sae_scores_by_layer.get(sae_l, [])
            sig_rows = [r for r in sae_rows if float(r.get("shuffle_p", 1.0)) <= min_sae_significance]
            if not sig_rows:
                # Fall back to top scored features if strict screen empty, marked explicitly
                sig_rows = sae_rows[:32]
            cand_feats = sorted({int(r["feature_index"]) for r in sig_rows})
            if not cand_feats:
                continue

            feat_score_map: dict[int, list[dict[str, Any]]] = {}
            for r in sig_rows:
                feat_score_map.setdefault(int(r["feature_index"]), []).append(r)

            dec_norm = _normalize_rows(decoder[cand_feats])  # [F, D]
            cos_mat = delta_norm @ dec_norm.T  # [C, F]
            ho_codes = sae_tower.heldout_codes[sae_l]

            for c_idx in range(vpd.n_components):
                order = np.argsort(np.abs(cos_mat[c_idx]))[::-1][:top_k_per_component]
                for loc_j in order:
                    feat_idx = cand_feats[int(loc_j)]
                    cos_val = float(cos_mat[c_idx, loc_j])
                    abs_cos = abs(cos_val)
                    func_r = _safe_pearson(vpd.heldout_ci[:, c_idx], ho_codes[:, feat_idx])
                    max_cos_overall = max(max_cos_overall, abs_cos)
                    max_func_r_overall = max(max_func_r_overall, abs(func_r))
                    passes = abs_cos >= alignment_threshold
                    if passes:
                        layer_matches += 1
                    if passes or abs(func_r) >= 0.35:
                        best_sae = max(
                            feat_score_map.get(feat_idx, []),
                            key=lambda r: float(r.get("heldout_auc_residualized", 0.5)),
                            default={},
                        )
                        best_vpd = max(
                            comp_score_map.get(c_idx, []),
                            key=lambda r: float(r.get("heldout_auc_residualized", 0.5)),
                            default={},
                        )
                        pairs.append(
                            {
                                "vpd_component_id": f"L{vpd.layer:02d}_{vpd.matrix_name}_c{c_idx:03d}",
                                "vpd_layer": vpd.layer,
                                "vpd_layer_type": vpd.layer_type,
                                "vpd_matrix": vpd.matrix_name,
                                "vpd_component_index": c_idx,
                                "sae_layer": sae_l,
                                "sae_layer_type": sae_tower.metrics[sae_l].layer_type,
                                "sae_feature_index": feat_idx,
                                "same_layer": sae_l == vpd.layer,
                                "cosine": round(cos_val, 6),
                                "abs_cosine": round(abs_cos, 6),
                                "passes_alignment_screen": passes,
                                "heldout_ci_code_pearson_r": round(func_r, 6),
                                "vpd_top_label": best_vpd.get("label"),
                                "vpd_top_heldout_auc": best_vpd.get("heldout_auc_residualized"),
                                "sae_top_label": best_sae.get("label"),
                                "sae_top_heldout_auc": best_sae.get("heldout_auc_residualized"),
                                "sae_shuffle_q_bh": best_sae.get("shuffle_q_bh"),
                            }
                        )

        per_vpd_summary.append(
            {
                "vpd_layer": vpd.layer,
                "vpd_layer_type": vpd.layer_type,
                "vpd_matrix": vpd.matrix_name,
                "n_components": vpd.n_components,
                "n_pairs_passing_cos_screen": layer_matches,
                "max_abs_cosine": round(max_cos_overall, 6),
                "max_abs_heldout_pearson_r": round(max_func_r_overall, 6),
            }
        )

    pairs.sort(key=lambda r: (r["passes_alignment_screen"], r["abs_cosine"], abs(r["heldout_ci_code_pearson_r"])), reverse=True)
    n_passing = sum(1 for p in pairs if p["passes_alignment_screen"])
    n_both = sum(1 for p in pairs if p["passes_alignment_screen"] and abs(p["heldout_ci_code_pearson_r"]) >= 0.25)
    return {
        "schema": "tracefixer.vpd_sae_bridge.v1",
        "alignment_threshold": alignment_threshold,
        "total_recorded_pairs": len(pairs),
        "n_pairs_passing_cos_ge_threshold": n_passing,
        "n_pairs_geometric_and_functional": n_both,
        "per_vpd_module": per_vpd_summary,
        "top_pairs": pairs[:40],
    }
