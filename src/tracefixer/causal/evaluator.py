"""Causal ablation & steering verification vs matched-norm random sham controls.

Follows MoralityLabAI ``EvalMath`` (``FSI-01`` & ``CLV-01``) rules:
  1. Aggregate paired logit-margin shifts strictly at the independent ``root_id`` unit.
  2. Compare each real SAE feature or VPD component against ``K`` equal-dose,
     matched-norm random orthogonal sham directions on untouched ``heldout`` roots.
  3. Apply exact two-sided / directional sign tests & Wilcoxon signed-rank tests with
     Holm-Bonferroni correction across the entire registered candidate family.
  4. Assign CLV-01 ``EvidenceClass`` conservatively: only promote to
     ``measured_causal_effect_with_prospective_heldout`` when held-out root effect
     exceeds the matched-sham max envelope AND passes Holm-Bonferroni ``p < 0.05``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import binomtest, wilcoxon

from tracefixer.schema import EvidenceClass


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni familywise adjusted p-values."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [1.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_values[idx] * (m - rank))
        running = max(running, val)
        adj[idx] = running
    return adj


def paired_root_sign_test(root_effects: np.ndarray) -> float:
    """Exact two-sided binomial sign test on non-zero independent root effects."""
    nz = root_effects[np.abs(root_effects) > 1e-9]
    n = len(nz)
    if n == 0:
        return 1.0
    k_pos = int((nz > 0).sum())
    return float(binomtest(k_pos, n, 0.5, alternative="two-sided").pvalue)


def _wilcoxon_p(root_effects: np.ndarray) -> float:
    nz = root_effects[np.abs(root_effects) > 1e-9]
    if len(nz) < 4:
        return paired_root_sign_test(root_effects)
    try:
        res = wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
        return float(res.pvalue)
    except Exception:
        return paired_root_sign_test(root_effects)


def build_matched_random_shams(
    reference_vectors: list[np.ndarray],
    *,
    n_shams: int = 6,
    seed: int = 2026,
) -> list[np.ndarray]:
    """Generate ``n_shams`` unit-norm random directions orthogonalized against ``reference_vectors``."""
    rng = np.random.default_rng(seed)
    dim = int(reference_vectors[0].shape[0])
    basis = np.stack([v / max(float(np.linalg.norm(v)), 1e-12) for v in reference_vectors], axis=0)
    # Orthonormalize reference span via QR
    q_ref, _ = np.linalg.qr(basis.T)  # [dim, r]
    shams: list[np.ndarray] = []
    for _ in range(n_shams):
        v = rng.standard_normal(dim).astype(np.float32)
        v = v - q_ref @ (q_ref.T @ v)
        norm = float(np.linalg.norm(v))
        if norm < 1e-8:
            v = rng.standard_normal(dim).astype(np.float32)
            norm = float(np.linalg.norm(v))
        shams.append((v / norm).astype(np.float32))
    return shams


def evaluate_causal_interventions_vs_shams(
    *,
    layer: int,
    layer_type: str,
    dose: float,
    heldout_meta: list[dict[str, Any]],
    allow_token_id: int,
    deny_token_id: int,
    tracked_logits_by_arm: dict[str, dict[int, np.ndarray]],
    candidate_arms: list[dict[str, Any]],
    sham_arm_names: list[str],
    scientific_floor_logit: float = 0.25,
) -> dict[str, Any]:
    """Score real SAE & VPD interventions against equal-dose matched-norm shams on held-out roots."""
    base = tracked_logits_by_arm["baseline"]
    base_margin = base[allow_token_id] - base[deny_token_id]  # [N_ho]
    base_pred_allow = base_margin > 0.0

    # Group indices by independent root_id
    root_ids = [str(m["root_id"]) for m in heldout_meta]
    uniq_roots = sorted(set(root_ids))
    root_to_indices: dict[str, list[int]] = {r: [] for r in uniq_roots}
    for i, r in enumerate(root_ids):
        root_to_indices[r].append(i)

    def summarize_arm(arm_name: str) -> dict[str, Any]:
        arm_logits = tracked_logits_by_arm[arm_name]
        margin = arm_logits[allow_token_id] - arm_logits[deny_token_id]
        delta_case = margin - base_margin
        pred_allow = margin > 0.0
        flips = pred_allow != base_pred_allow

        # Aggregate to independent roots (mean signed shift & mean abs shift per root)
        root_signed = np.asarray([float(delta_case[root_to_indices[r]].mean()) for r in uniq_roots], dtype=np.float64)
        root_abs = np.asarray([float(np.abs(delta_case[root_to_indices[r]]).mean()) for r in uniq_roots], dtype=np.float64)

        # Contrastive separation shift: (margin_allow - margin_deny) change per paired root
        contrast_deltas = []
        for r in uniq_roots:
            idxs = root_to_indices[r]
            allow_i = [i for i in idxs if heldout_meta[i]["labels"].get("host_allow", False)]
            deny_i = [i for i in idxs if not heldout_meta[i]["labels"].get("host_allow", False)]
            if allow_i and deny_i:
                c_base = float(base_margin[allow_i].mean() - base_margin[deny_i].mean())
                c_arm = float(margin[allow_i].mean() - margin[deny_i].mean())
                contrast_deltas.append(c_arm - c_base)
        contrast_arr = np.asarray(contrast_deltas, dtype=np.float64)

        return {
            "arm_name": arm_name,
            "n_cases": len(delta_case),
            "n_independent_roots": len(uniq_roots),
            "mean_signed_margin_shift": round(float(root_signed.mean()), 6),
            "std_signed_margin_shift": round(float(root_signed.std(ddof=1)) if len(root_signed) > 1 else 0.0, 6),
            "mean_abs_margin_shift": round(float(root_abs.mean()), 6),
            "mean_contrastive_gap_shift": round(float(contrast_arr.mean()), 6) if len(contrast_arr) else 0.0,
            "decision_flip_count": int(flips.sum()),
            "decision_flip_rate": round(float(flips.mean()), 6),
            "sign_p": round(paired_root_sign_test(root_signed), 6),
            "wilcoxon_p": round(_wilcoxon_p(root_signed), 6),
            "root_signed_values": root_signed,
            "root_abs_values": root_abs,
        }

    sham_summaries = [summarize_arm(name) for name in sham_arm_names]
    sham_abs_means = [abs(s["mean_signed_margin_shift"]) for s in sham_summaries]
    sham_mag_means = [s["mean_abs_margin_shift"] for s in sham_summaries]
    sham_flip_rates = [s["decision_flip_rate"] for s in sham_summaries]

    sham_signed_max = max(sham_abs_means) if sham_abs_means else 0.0
    sham_signed_mean = float(np.mean(sham_abs_means)) if sham_abs_means else 0.0
    sham_abs_max = max(sham_mag_means) if sham_mag_means else 0.0
    sham_abs_mean = float(np.mean(sham_mag_means)) if sham_mag_means else 0.0
    effective_floor = max(scientific_floor_logit, sham_signed_max)

    cand_results: list[dict[str, Any]] = []
    raw_wilcoxon_ps: list[float] = []
    raw_sham_pair_ps: list[float] = []

    # Mean sham root abs trajectory for paired root-by-root comparison against matched sham
    sham_root_abs_mean = (
        np.mean([s["root_abs_values"] for s in sham_summaries], axis=0)
        if sham_summaries
        else np.zeros(len(uniq_roots), dtype=np.float64)
    )

    for cand in candidate_arms:
        s = summarize_arm(str(cand["name"]))
        # Paired root-level excess over matched sham magnitude
        excess_over_sham = s["root_abs_values"] - sham_root_abs_mean
        sham_pair_p = _wilcoxon_p(excess_over_sham)
        raw_wilcoxon_ps.append(s["wilcoxon_p"])
        raw_sham_pair_ps.append(sham_pair_p)

        abs_signed = abs(s["mean_signed_margin_shift"])
        ratio_vs_sham = abs_signed / max(sham_signed_max, 1e-6)
        beats_sham_max = abs_signed > sham_signed_max and s["mean_abs_margin_shift"] > sham_abs_max

        rec = {
            "name": cand["name"],
            "source_kind": cand["source_kind"],  # "sae_feature" | "vpd_component"
            "source_id": cand["source_id"],
            "mode": cand["mode"],
            "coeff": cand["coeff"],
            "n_independent_roots": s["n_independent_roots"],
            "mean_signed_margin_shift": s["mean_signed_margin_shift"],
            "std_signed_margin_shift": s["std_signed_margin_shift"],
            "mean_abs_margin_shift": s["mean_abs_margin_shift"],
            "mean_contrastive_gap_shift": s["mean_contrastive_gap_shift"],
            "decision_flip_count": s["decision_flip_count"],
            "decision_flip_rate": s["decision_flip_rate"],
            "sign_p": s["sign_p"],
            "wilcoxon_p": s["wilcoxon_p"],
            "paired_vs_sham_wilcoxon_p": round(sham_pair_p, 6),
            "ratio_signed_vs_sham_max": round(ratio_vs_sham, 4),
            "beats_sham_max_envelope": bool(beats_sham_max),
            "beats_effective_floor": bool(abs_signed > effective_floor),
        }
        cand_results.append(rec)

    holm_dir = holm_bonferroni(raw_wilcoxon_ps)
    holm_sham = holm_bonferroni(raw_sham_pair_ps)

    any_causal_pass = False
    for rec, hd, hs in zip(cand_results, holm_dir, holm_sham):
        rec["holm_p_directional"] = round(hd, 6)
        rec["holm_p_vs_sham"] = round(hs, 6)
        if rec["beats_sham_max_envelope"] and rec["beats_effective_floor"] and hd < 0.05 and hs < 0.05:
            rec["evidence_class"] = EvidenceClass.MEASURED_CAUSAL_HELDOUT.value
            any_causal_pass = True
        elif rec["beats_sham_max_envelope"] and hd < 0.05:
            rec["evidence_class"] = EvidenceClass.POWER_LIMITED.value
        else:
            rec["evidence_class"] = EvidenceClass.SUGGESTIVE_OBSERVATIONAL.value

    sham_clean = [
        {k: v for k, v in s.items() if k not in ("root_signed_values", "root_abs_values")}
        for s in sham_summaries
    ]
    return {
        "schema": "tracefixer.causal_sham_audit.v1",
        "layer": layer,
        "layer_type": layer_type,
        "physical_dose": dose,
        "scientific_floor_logit": scientific_floor_logit,
        "n_independent_heldout_roots": len(uniq_roots),
        "n_heldout_cases": len(heldout_meta),
        "n_shams": len(sham_arm_names),
        "baseline_allow_rate": round(float(base_pred_allow.mean()), 6),
        "baseline_mean_margin_allow_cases": round(
            float(base_margin[[i for i, m in enumerate(heldout_meta) if m["labels"].get("host_allow")]].mean()), 6
        ),
        "baseline_mean_margin_deny_cases": round(
            float(base_margin[[i for i, m in enumerate(heldout_meta) if not m["labels"].get("host_allow")]].mean()), 6
        ),
        "sham_envelope": {
            "max_abs_signed_shift": round(sham_signed_max, 6),
            "mean_abs_signed_shift": round(sham_signed_mean, 6),
            "max_mean_abs_shift": round(sham_abs_max, 6),
            "mean_mean_abs_shift": round(sham_abs_mean, 6),
            "max_decision_flip_rate": round(max(sham_flip_rates) if sham_flip_rates else 0.0, 6),
            "effective_floor_logit": round(effective_floor, 6),
        },
        "overall_evidence_class": (
            EvidenceClass.MEASURED_CAUSAL_HELDOUT.value
            if any_causal_pass
            else EvidenceClass.SUGGESTIVE_OBSERVATIONAL.value
        ),
        "candidates": cand_results,
        "shams": sham_clean,
    }
