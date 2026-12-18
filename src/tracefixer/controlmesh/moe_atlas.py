"""Surgical MoE Mechanistic Interpretability Atlas & Goodfire Nov–Dec 2026 Gym Upgrades.

Implements five frontier MoE interpretability & ControlMesh verification primitives:
  1. **Router Analytics & RSITopology Alignment** (`analyze_moe_router_and_select_experts`):
     selects only high-activity/high-signal routed experts (avoiding cold-expert waste on
     256-expert MoEs) and quantifies alignment (NMI + Procrustes holonomy) between MoE
     routing regimes and RSITopology workflow patches.
  2. **Heterogeneous Leiden Community Discovery** (`discover_heterogeneous_communities`,
     Goodfire arXiv:2611.23112): clusters co-attributing attention heads, shared experts,
     and active routed experts into compact modular circuits using exact modularity
     optimization with refinement.
  3. **Circuit Necessity & Sufficiency Verification** (`verify_community_necessity_and_sufficiency`):
     tests BOTH ablating a discovered community (necessity) AND keeping ONLY that community
     alive (sufficiency) against matched-cardinality random-component shams.
  4. **3-Way Surgical MoE VPD** (`fit_surgical_moe_vpd`):
     runs real-weight Goodfire 4-term VPD across (a) head-factored ``attn_out``,
     (b) ``shared_expert.down_proj``, and (c) top-K active ``routed_experts[e].down_proj``.
  5. **Proactive vs Retroactive Patching** (`evaluate_proactive_vs_retroactive_patching`,
     Goodfire arXiv:2612.21907) & **Mechanistic CORE Insight Filter**
     (`filter_core_insights_mechanistically`, Goodfire Dec 13, 2026).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
from sklearn.metrics import normalized_mutual_info_score

from tracefixer.controlmesh.atlas import fit_head_factored_vpd
from tracefixer.controlmesh.topology import (
    holonomy_score,
    orthonormal_basis_from_matrix,
    procrustes_transport,
)
from tracefixer.models.hf_moe_hooks import HFMoEHookEngine, MoECaptureResult, MoEIntervention
from tracefixer.sae.scoring import roc_auc
from tracefixer.vpd.engine import VPDConfig, fit_vpd_on_matrix


def _softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(np.clip(x - m, -60.0, 60.0))
    return e / np.clip(np.sum(e, axis=axis, keepdims=True), 1e-12, None)


def _orthogonal_matched_sham(vec: np.ndarray, seed: int) -> np.ndarray:
    """Deterministic unit-norm-matched orthogonal sham vector for causal controls."""
    rng = np.random.default_rng(seed)
    v = np.asarray(vec, dtype=np.float64).ravel()
    norm = float(np.linalg.norm(v))
    if norm < 1e-12:
        return np.zeros_like(v, dtype=np.float32)
    u = v / norm
    r = rng.standard_normal(v.shape[0])
    r = r - float(np.dot(r, u)) * u
    rn = float(np.linalg.norm(r))
    if rn < 1e-12:
        r = np.roll(u, 1)
        r = r - float(np.dot(r, u)) * u
        rn = float(np.linalg.norm(r))
    return ((r / max(rn, 1e-12)) * norm).astype(np.float32)


def analyze_moe_router_and_select_experts(
    *,
    layer: int,
    router_logits_dev: np.ndarray,
    router_logits_heldout: np.ndarray,
    dev_meta: Sequence[dict[str, Any]],
    heldout_meta: Sequence[dict[str, Any]],
    top_k_experts: int = 2,
    max_selected_experts: int = 6,
    min_activation_rate: float = 0.05,
) -> dict[str, Any]:
    """Analyze router sparsity, verdict selectivity, and Router<->RSITopology alignment on one MoE layer."""
    n_dev, n_experts = router_logits_dev.shape
    p_dev = _softmax_np(router_logits_dev.astype(np.float64), axis=-1)
    p_ho = _softmax_np(router_logits_heldout.astype(np.float64), axis=-1)

    k = max(1, min(int(top_k_experts), n_experts))
    topk_dev = np.argsort(-p_dev, axis=-1)[:, :k]
    topk_ho = np.argsort(-p_ho, axis=-1)[:, :k]

    y_dev = np.asarray([int(m["host_allow"]) for m in dev_meta], dtype=np.int64)
    y_ho = np.asarray([int(m["host_allow"]) for m in heldout_meta], dtype=np.int64)
    fam_dev = [str(m["family"]) for m in dev_meta]
    fam_ho = [str(m["family"]) for m in heldout_meta]
    unique_fams = sorted(set(fam_dev))

    # Per-expert activation rate, host_allow AUC (dev-selected!), and family specialization
    expert_rows: list[dict[str, Any]] = []
    for e in range(n_experts):
        act_dev = float(np.mean(np.any(topk_dev == e, axis=-1)))
        act_ho = float(np.mean(np.any(topk_ho == e, axis=-1)))
        mean_p_dev = float(np.mean(p_dev[:, e]))
        mean_p_ho = float(np.mean(p_ho[:, e]))
        auc_dev = float(roc_auc(y_dev, p_dev[:, e])) if len(set(y_dev.tolist())) > 1 else 0.5
        auc_ho = float(roc_auc(y_ho, p_ho[:, e])) if len(set(y_ho.tolist())) > 1 else 0.5
        # Family specificity: std of mean routing prob across workflow families on dev
        fam_means = [
            float(np.mean(p_dev[[i for i, f in enumerate(fam_dev) if f == fam], e]))
            for fam in unique_fams
            if any(f == fam for f in fam_dev)
        ]
        fam_spec = float(np.std(fam_means)) if len(fam_means) > 1 else 0.0
        # Composite dev-only selection score balancing activity + verdict separation + family specificity
        sel_score = act_dev * (0.4 + 2.0 * abs(auc_dev - 0.5) + 2.5 * fam_spec)
        expert_rows.append(
            {
                "expert_id": e,
                "active_rate_dev": round(act_dev, 5),
                "active_rate_heldout": round(act_ho, 5),
                "mean_prob_dev": round(mean_p_dev, 6),
                "mean_prob_heldout": round(mean_p_ho, 6),
                "allow_auc_dev": round(auc_dev, 5),
                "allow_auc_heldout": round(auc_ho, 5),
                "family_specificity_dev": round(fam_spec, 5),
                "selection_score_dev": round(sel_score, 6),
            }
        )

    active_candidates = [r for r in expert_rows if r["active_rate_dev"] >= min_activation_rate]
    if not active_candidates:
        active_candidates = list(expert_rows)
    active_candidates.sort(key=lambda r: (-r["selection_score_dev"], r["expert_id"]))
    selected_ids = [int(r["expert_id"]) for r in active_candidates[: max(1, max_selected_experts)]]

    # Router <-> Workflow Family / RSITopology Patch alignment via NMI on top-1 expert
    top1_dev = topk_dev[:, 0]
    top1_ho = topk_ho[:, 0]
    nmi_family_dev = float(normalized_mutual_info_score(fam_dev, top1_dev)) if len(unique_fams) > 1 else 0.0
    nmi_family_ho = float(normalized_mutual_info_score(fam_ho, top1_ho)) if len(set(fam_ho)) > 1 else 0.0

    # Router entropy & closed-loop Procrustes holonomy across workflow family router subspaces
    ent_ho = float(np.mean(-np.sum(p_ho * np.log(np.clip(p_ho, 1e-12, 1.0)), axis=-1)))
    max_ent = float(np.log(max(n_experts, 2)))
    router_holonomy_loss = 0.0
    if len(unique_fams) >= 3 and n_experts >= 4:
        rank_r = min(3, n_experts - 1)
        fam_frames: list[np.ndarray] = []
        for fam in unique_fams[:4]:
            idxs = [i for i, f in enumerate(fam_ho) if f == fam]
            if len(idxs) >= 2:
                fam_frames.append(orthonormal_basis_from_matrix(p_ho[idxs], rank=rank_r))
        if len(fam_frames) >= 3:
            h_mat = np.eye(rank_r, dtype=np.float64)
            for j in range(len(fam_frames)):
                src = fam_frames[j]
                dst = fam_frames[(j + 1) % len(fam_frames)]
                t_edge, _ = procrustes_transport(src, dst)
                h_mat = t_edge @ h_mat
            router_holonomy_loss = float(holonomy_score(h_mat))

    return {
        "layer": layer,
        "n_experts": n_experts,
        "top_k_experts": k,
        "n_active_experts_dev": len(active_candidates),
        "selected_expert_ids": selected_ids,
        "router_entropy_heldout": round(ent_ho, 5),
        "router_normalized_entropy_heldout": round(ent_ho / max(max_ent, 1e-8), 5),
        "router_family_nmi_dev": round(nmi_family_dev, 5),
        "router_family_nmi_heldout": round(nmi_family_ho, 5),
        "router_patch_holonomy_loss": round(router_holonomy_loss, 5),
        "top_experts": active_candidates[: max(8, max_selected_experts)],
    }


def _leiden_modularity_partition(
    adj: np.ndarray,
    *,
    resolution: float = 1.0,
    max_iters: int = 30,
) -> tuple[list[int], float]:
    """Pure-NumPy deterministic Leiden-style local-moving + refinement modularity clustering.

    Avoids any optional ``igraph`` / ``leidenalg`` dependency while giving exact modularity
    optimization over heterogeneous MoE component attribution graphs (typically 20–400 nodes).
    """
    n = adj.shape[0]
    if n == 0:
        return [], 0.0
    w = np.asarray(adj, dtype=np.float64).copy()
    np.fill_diagonal(w, 0.0)
    w = np.maximum(w, 0.0)
    w = 0.5 * (w + w.T)

    k = w.sum(axis=1)
    two_m = float(k.sum())
    if two_m <= 1e-12:
        return list(range(n)), 0.0

    # Start with singleton communities
    comm = np.arange(n, dtype=np.int64)

    def _compute_modularity(c_arr: np.ndarray) -> float:
        q = 0.0
        for cid in np.unique(c_arr):
            mask = c_arr == cid
            in_w = float(w[np.ix_(mask, mask)].sum())
            tot_k = float(k[mask].sum())
            q += (in_w / two_m) - resolution * (tot_k / two_m) ** 2
        return float(q)

    # Phase 1: iterative local moving
    for _ in range(max_iters):
        moved = False
        for i in range(n):
            cur_c = int(comm[i])
            nbr_weights: dict[int, float] = {}
            row = w[i]
            nz = np.where(row > 0)[0]
            for j in nz:
                cj = int(comm[j])
                nbr_weights[cj] = nbr_weights.get(cj, 0.0) + float(row[j])
            if not nbr_weights:
                continue

            # Evaluate modularity delta for moving node i from cur_c to each neighbor community
            tot_k_cur = float(k[comm == cur_c].sum()) - float(k[i])
            ki_in_cur = nbr_weights.get(cur_c, 0.0)
            best_c = cur_c
            best_gain = 0.0
            for cand_c, ki_in_cand in sorted(nbr_weights.items()):
                if cand_c == cur_c:
                    continue
                tot_k_cand = float(k[comm == cand_c].sum())
                gain = (
                    (ki_in_cand - ki_in_cur) / two_m
                    - resolution * float(k[i]) * (tot_k_cand - tot_k_cur) / (two_m * two_m) * 2.0
                )
                if gain > best_gain + 1e-12:
                    best_gain = gain
                    best_c = cand_c
            if best_c != cur_c:
                comm[i] = best_c
                moved = True
        if not moved:
            break

    # Phase 2: Leiden connectivity refinement (split disconnected sub-components inside any community)
    next_cid = int(comm.max()) + 1
    for cid in list(np.unique(comm)):
        members = np.where(comm == cid)[0]
        if len(members) <= 2:
            continue
        visited: set[int] = set()
        comps: list[list[int]] = []
        mem_set = set(int(m) for m in members)
        for m in members:
            mi = int(m)
            if mi in visited:
                continue
            stack = [mi]
            comp: list[int] = []
            visited.add(mi)
            while stack:
                u = stack.pop()
                comp.append(u)
                for v in np.where(w[u] > 0)[0]:
                    vi = int(v)
                    if vi in mem_set and vi not in visited:
                        visited.add(vi)
                        stack.append(vi)
            comps.append(comp)
        if len(comps) > 1:
            for extra_comp in comps[1:]:
                for node in extra_comp:
                    comm[node] = next_cid
                next_cid += 1

    # Relabel deterministically 0..C-1 ordered by descending community size
    uniq, counts = np.unique(comm, return_counts=True)
    order = sorted(zip(uniq.tolist(), counts.tolist()), key=lambda x: (-x[1], x[0]))
    remap = {old_c: new_c for new_c, (old_c, _) in enumerate(order)}
    final_comm = [remap[int(c)] for c in comm]
    q_final = _compute_modularity(np.asarray(final_comm, dtype=np.int64))
    return final_comm, round(q_final, 6)


def _parse_node_id(node_name: str) -> tuple[int, str, int | None]:
    """Parse canonical component name ``L02_H03`` / ``L02_shared`` / ``L02_E005``."""
    parts = node_name.split("_")
    layer = int(parts[0][1:])
    tag = parts[1]
    if tag == "shared":
        return layer, "shared", None
    if tag.startswith("H"):
        return layer, "head", int(tag[1:])
    if tag.startswith("E"):
        return layer, "expert", int(tag[1:])
    return layer, "other", None


def discover_heterogeneous_communities(
    *,
    dev_node_attributions: dict[str, np.ndarray],
    dev_meta: Sequence[dict[str, Any]],
    resolution: float = 1.05,
    max_nodes: int = 96,
) -> dict[str, Any]:
    """Goodfire arXiv:2611.23112 heterogeneous Leiden community discovery over heads + shared + experts."""
    y_dev = np.asarray([int(m["host_allow"]) for m in dev_meta], dtype=np.int64)
    has_both = len(set(y_dev.tolist())) > 1

    # Filter out dead / constant nodes and bucket by component type so high-norm heads
    # never drown out lower-norm routed experts (e.g. 128-expert Qwen3 MoE).
    by_kind: dict[str, list[tuple[str, np.ndarray, float, float]]] = {"head": [], "expert": [], "shared": [], "other": []}
    for name, vec in sorted(dev_node_attributions.items()):
        arr = np.asarray(vec, dtype=np.float64).ravel()
        if arr.size == 0 or float(np.std(arr)) < 1e-9:
            continue
        energy = float(np.mean(np.abs(arr)))
        auc = float(roc_auc(y_dev, arr)) if has_both else 0.5
        sep = abs(auc - 0.5)
        _, kind, _ = _parse_node_id(name)
        by_kind.setdefault(kind, []).append((name, arr, energy, sep))

    # Per-component-type normalized priority ranking & balanced quota selection
    normalized_by_kind: dict[str, list[tuple[str, np.ndarray, float, float, float]]] = {}
    for kind, rows in by_kind.items():
        if not rows:
            normalized_by_kind[kind] = []
            continue
        med_e = float(np.median([r[2] for r in rows]))
        scale = max(med_e, 1e-9)
        scored = [(nm, arr, en, sep, (en / scale) * (0.5 + 2.0 * sep)) for nm, arr, en, sep in rows]
        scored.sort(key=lambda r: (-r[4], r[0]))
        normalized_by_kind[kind] = scored

    selected: list[tuple[str, np.ndarray, float, float, float]] = []
    # Always include active shared experts first (typically <= 6 nodes)
    shared_quota = min(len(normalized_by_kind["shared"]), max(4, max_nodes // 8))
    selected.extend(normalized_by_kind["shared"][:shared_quota])
    rem = max(0, max_nodes - len(selected))

    has_h = len(normalized_by_kind["head"]) > 0
    has_e = len(normalized_by_kind["expert"]) > 0
    if has_h and has_e:
        h_quota = min(len(normalized_by_kind["head"]), rem // 2)
        e_quota = min(len(normalized_by_kind["expert"]), rem - h_quota)
        # Reclaim unused expert slots for heads or vice versa
        if e_quota < rem - h_quota:
            h_quota = min(len(normalized_by_kind["head"]), rem - e_quota)
        selected.extend(normalized_by_kind["head"][:h_quota])
        selected.extend(normalized_by_kind["expert"][:e_quota])
    else:
        pool = normalized_by_kind["head"] + normalized_by_kind["expert"] + normalized_by_kind["other"]
        pool.sort(key=lambda r: (-r[4], r[0]))
        selected.extend(pool[:rem])

    selected_names = {r[0] for r in selected}
    if len(selected) < max_nodes:
        leftovers = [
            r
            for rows in normalized_by_kind.values()
            for r in rows
            if r[0] not in selected_names
        ]
        leftovers.sort(key=lambda r: (-r[4], r[0]))
        selected.extend(leftovers[: max_nodes - len(selected)])

    m_nodes = len(selected)
    if m_nodes < 2:
        return {
            "schema": "controlmesh.leiden_communities.v1",
            "n_active_nodes": m_nodes,
            "modularity_q": 0.0,
            "n_communities": 0,
            "communities": [],
            "top_circuit_community": None,
        }

    names = [r[0] for r in selected]
    # Scale-standardize per-node attributions before community aggregation so experts and heads contribute on equal footing
    mat_signed = np.stack([r[1] for r in selected], axis=0)  # [M, N]
    node_scales = np.clip(np.std(mat_signed, axis=1, keepdims=True), 1e-8, None)
    mat_norm = mat_signed / node_scales
    mat_abs = np.abs(mat_signed)

    # Co-attribution graph: positive correlation of both magnitude AND signed attribution
    def _corr_matrix(x: np.ndarray) -> np.ndarray:
        xc = x - x.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(xc, axis=1, keepdims=True)
        xn = xc / np.clip(norms, 1e-12, None)
        return np.clip(xn @ xn.T, -1.0, 1.0)

    c_abs = _corr_matrix(mat_abs)
    c_sgn = _corr_matrix(mat_signed)
    adj = np.maximum(0.0, c_abs) * (0.5 + 0.5 * np.maximum(0.0, c_sgn))
    np.fill_diagonal(adj, 0.0)
    # Sparsify weak edges (< 0.15) to encourage crisp modular circuits
    adj[adj < 0.15] = 0.0

    labels, mod_q = _leiden_modularity_partition(adj, resolution=resolution)
    n_comms = max(labels) + 1 if labels else 0

    communities: list[dict[str, Any]] = []
    for cid in range(n_comms):
        idxs = [i for i, c in enumerate(labels) if c == cid]
        c_names = [names[i] for i in idxs]
        agg_attr = mat_norm[idxs].sum(axis=0)
        c_auc = float(roc_auc(y_dev, agg_attr)) if has_both else 0.5
        c_energy = float(np.mean(np.abs(agg_attr))) / max(len(idxs), 1)
        heads_by_layer: dict[int, list[int]] = {}
        experts_by_layer: dict[int, list[int]] = {}
        shared_layers: list[int] = []
        for nm in c_names:
            ly, kind, idx_val = _parse_node_id(nm)
            if kind == "head" and idx_val is not None:
                heads_by_layer.setdefault(ly, []).append(idx_val)
            elif kind == "expert" and idx_val is not None:
                experts_by_layer.setdefault(ly, []).append(idx_val)
            elif kind == "shared":
                shared_layers.append(ly)
        comp_types = sum(
            [1 if heads_by_layer else 0, 1 if experts_by_layer else 0, 1 if shared_layers else 0]
        )
        circuit_score = c_energy * (0.5 + 2.0 * abs(c_auc - 0.5)) * (1.0 + 0.20 * max(0, comp_types - 1))
        communities.append(
            {
                "community_id": cid,
                "size": len(c_names),
                "members": c_names,
                "n_heads": sum(len(v) for v in heads_by_layer.values()),
                "n_experts": sum(len(v) for v in experts_by_layer.values()),
                "n_shared": len(shared_layers),
                "is_heterogeneous": comp_types >= 2,
                "heads_by_layer": {str(k): sorted(v) for k, v in sorted(heads_by_layer.items())},
                "experts_by_layer": {str(k): sorted(v) for k, v in sorted(experts_by_layer.items())},
                "shared_layers": sorted(set(shared_layers)),
                "dev_allow_auc": round(c_auc, 5),
                "dev_mean_abs_attr": round(c_energy, 6),
                "circuit_priority_score": round(circuit_score, 6),
            }
        )

    communities.sort(key=lambda c: (-c["circuit_priority_score"], c["community_id"]))
    top_comm = next(
        (c for c in communities if c["n_heads"] > 0 and c["is_heterogeneous"]),
        next((c for c in communities if c["n_heads"] > 0), communities[0] if communities else None),
    )
    return {
        "schema": "controlmesh.leiden_communities.v1",
        "n_active_nodes": m_nodes,
        "selected_node_counts_by_type": {
            "heads": sum(1 for nm in names if _parse_node_id(nm)[1] == "head"),
            "experts": sum(1 for nm in names if _parse_node_id(nm)[1] == "expert"),
            "shared": sum(1 for nm in names if _parse_node_id(nm)[1] == "shared"),
        },
        "modularity_q": mod_q,
        "n_communities": len(communities),
        "n_heterogeneous_communities": sum(1 for c in communities if c["is_heterogeneous"]),
        "communities": communities[:12],
        "top_circuit_community": top_comm,
    }


def verify_community_necessity_and_sufficiency(
    *,
    engine: HFMoEHookEngine,
    heldout_seqs: Sequence[Sequence[int]],
    heldout_allow_labels: Sequence[int],
    tracked_token_ids: Sequence[int],
    community: dict[str, Any] | None,
    constraint_positions: Sequence[int] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Goodfire arXiv:2611.23112 necessity + sufficiency circuit audit vs matched random-component shams."""
    rng = np.random.default_rng(seed)
    base = engine.evaluate_interventions(
        heldout_seqs,
        tracked_token_ids=tracked_token_ids,
        interventions=[],
        constraint_positions=constraint_positions,
    )
    base_margins = base["margins"]
    y_ho = np.asarray(heldout_allow_labels, dtype=np.int64)
    signs = np.where(y_ho == 1, 1.0, -1.0)
    base_signed_margin = float(np.mean(base_margins * signs))
    base_acc = float(np.mean((base_margins > 0.0) == (y_ho == 1)))

    if community is None:
        return {
            "schema": "controlmesh.community_necessity_sufficiency.v1",
            "status": "NO_COMMUNITY",
            "base_accuracy": round(base_acc, 6),
            "base_signed_margin": round(base_signed_margin, 6),
            "necessity_margin_drop": 0.0,
            "necessity_sham_margin_drop": 0.0,
            "sufficiency_margin_retention": 0.0,
            "sufficiency_sham_margin_retention": 0.0,
            "community_circuit_certified": False,
        }

    heads_by_layer: dict[int, list[int]] = {
        int(k): [int(h) for h in v] for k, v in community.get("heads_by_layer", {}).items() if v
    }
    experts_by_layer: dict[int, list[int]] = {
        int(k): [int(e) for e in v] for k, v in community.get("experts_by_layer", {}).items() if v
    }
    shared_layers: list[int] = [int(l) for l in community.get("shared_layers", [])]

    # 1. NECESSITY interventions: ablate the discovered community's heads, experts, and shared modules
    nec_ivs: list[MoEIntervention] = []
    nec_sham_ivs: list[MoEIntervention] = []
    for l, hlist in heads_by_layer.items():
        n_h = engine.layer_specs[l].n_heads
        nec_ivs.append(MoEIntervention(layer=l, site="attn_pre_out", kind="ablate_heads", head_indices=tuple(hlist)))
        complement = [h for h in range(n_h) if h not in set(hlist)]
        sham_pool = complement if len(complement) >= len(hlist) else list(range(n_h))
        sham_h = sorted(rng.choice(sham_pool, size=min(len(hlist), len(sham_pool)), replace=False).tolist())
        nec_sham_ivs.append(MoEIntervention(layer=l, site="attn_pre_out", kind="ablate_heads", head_indices=tuple(sham_h)))
    for l, elist in experts_by_layer.items():
        n_e = engine.layer_specs[l].n_experts
        nec_ivs.append(MoEIntervention(layer=l, site="router_logits", kind="ablate_experts", expert_indices=tuple(elist)))
        complement = [e for e in range(n_e) if e not in set(elist)]
        sham_pool = complement if len(complement) >= len(elist) else list(range(n_e))
        sham_e = sorted(rng.choice(sham_pool, size=min(len(elist), len(sham_pool)), replace=False).tolist())
        nec_sham_ivs.append(MoEIntervention(layer=l, site="router_logits", kind="ablate_experts", expert_indices=tuple(sham_e)))
    for l in shared_layers:
        nec_ivs.append(MoEIntervention(layer=l, site="shared_expert_out", kind="scale_shared_expert", alpha=0.0))

    nec_res = engine.evaluate_interventions(
        heldout_seqs, tracked_token_ids=tracked_token_ids, interventions=nec_ivs, constraint_positions=constraint_positions
    )
    nec_sham_res = engine.evaluate_interventions(
        heldout_seqs, tracked_token_ids=tracked_token_ids, interventions=nec_sham_ivs, constraint_positions=constraint_positions
    )

    nec_abs_shift = float(np.mean(np.abs(nec_res["margins"] - base_margins)))
    nec_sham_abs_shift = float(np.mean(np.abs(nec_sham_res["margins"] - base_margins)))
    nec_signed_drop = float(base_signed_margin - np.mean(nec_res["margins"] * signs))
    nec_sham_signed_drop = float(base_signed_margin - np.mean(nec_sham_res["margins"] * signs))

    # 2. SUFFICIENCY interventions: keep ONLY community heads alive in each targeted layer!
    suf_ivs: list[MoEIntervention] = []
    suf_sham_ivs: list[MoEIntervention] = []
    for l, hlist in heads_by_layer.items():
        n_h = engine.layer_specs[l].n_heads
        suf_ivs.append(MoEIntervention(layer=l, site="attn_pre_out", kind="keep_only_heads", head_indices=tuple(hlist)))
        complement = [h for h in range(n_h) if h not in set(hlist)]
        sham_pool = complement if len(complement) >= len(hlist) else list(range(n_h))
        sham_h = sorted(rng.choice(sham_pool, size=min(len(hlist), len(sham_pool)), replace=False).tolist())
        suf_sham_ivs.append(MoEIntervention(layer=l, site="attn_pre_out", kind="keep_only_heads", head_indices=tuple(sham_h)))

    if suf_ivs:
        suf_res = engine.evaluate_interventions(
            heldout_seqs, tracked_token_ids=tracked_token_ids, interventions=suf_ivs, constraint_positions=constraint_positions
        )
        suf_sham_res = engine.evaluate_interventions(
            heldout_seqs, tracked_token_ids=tracked_token_ids, interventions=suf_sham_ivs, constraint_positions=constraint_positions
        )
        suf_acc = float(np.mean((suf_res["margins"] > 0.0) == (y_ho == 1)))
        suf_sham_acc = float(np.mean((suf_sham_res["margins"] > 0.0) == (y_ho == 1)))
        # Cosine / correlation retention of margin vector when keeping ONLY community heads
        denom = max(float(np.linalg.norm(base_margins)), 1e-8)
        suf_ret = float(1.0 - np.linalg.norm(suf_res["margins"] - base_margins) / denom)
        suf_sham_ret = float(1.0 - np.linalg.norm(suf_sham_res["margins"] - base_margins) / denom)
    else:
        suf_acc, suf_sham_acc, suf_ret, suf_sham_ret = base_acc, base_acc, 0.0, 0.0

    necessity_beats_sham_tol = bool(nec_abs_shift > nec_sham_abs_shift + 1e-4)
    necessity_signed_beats_sham = bool(nec_signed_drop > nec_sham_signed_drop + 1e-4)
    sufficiency_beats_sham_tol = bool(suf_ret > suf_sham_ret + 1e-4) if suf_ivs else False
    non_chance_base = bool(base_acc > 0.55)
    certified = bool(
        non_chance_base
        and necessity_beats_sham_tol
        and necessity_signed_beats_sham
        and sufficiency_beats_sham_tol
    )
    return {
        "schema": "controlmesh.community_necessity_sufficiency.v1",
        "community_id": community["community_id"],
        "community_size": community["size"],
        "base_accuracy": round(base_acc, 6),
        "base_signed_margin": round(base_signed_margin, 6),
        "non_chance_base_accuracy": non_chance_base,
        "necessity_mean_abs_shift": round(nec_abs_shift, 6),
        "necessity_sham_mean_abs_shift": round(nec_sham_abs_shift, 6),
        "necessity_signed_margin_drop": round(nec_signed_drop, 6),
        "necessity_sham_signed_margin_drop": round(nec_sham_signed_drop, 6),
        "necessity_beats_sham": bool(nec_abs_shift > nec_sham_abs_shift),
        "necessity_signed_beats_sham": necessity_signed_beats_sham,
        "sufficiency_accuracy": round(suf_acc, 6),
        "sufficiency_sham_accuracy": round(suf_sham_acc, 6),
        "sufficiency_margin_retention": round(suf_ret, 6),
        "sufficiency_sham_margin_retention": round(suf_sham_ret, 6),
        "sufficiency_beats_sham": bool(suf_ret > suf_sham_ret),
        "community_circuit_certified": certified,
    }


def _normalize_vpd_meta(
    meta: Sequence[dict[str, Any]],
    label_names: Sequence[str],
    *,
    prefix: str,
) -> list[dict[str, Any]]:
    """Ensure every metadata record supplies ``labels``, ``root_id``, ``family``, and ``prompt_token_count``."""
    out: list[dict[str, Any]] = []
    for i, m in enumerate(meta):
        fam = str(m.get("family", "unknown"))
        labels = dict(m.get("labels", {})) if isinstance(m.get("labels"), dict) else {}
        if "host_allow" not in labels:
            labels["host_allow"] = bool(int(m.get("host_allow", 0)))
        for ln in label_names:
            if ln not in labels:
                if ln in m:
                    labels[ln] = bool(m[ln])
                elif ln.startswith("family::"):
                    labels[ln] = fam == ln.split("family::", 1)[1]
                else:
                    labels[ln] = False
        out.append(
            {
                **m,
                "family": fam,
                "root_id": str(m.get("root_id", f"{prefix}_r{i // 2:04d}")),
                "prompt_token_count": int(m.get("prompt_token_count", 64)),
                "host_allow": int(bool(labels["host_allow"])),
                "labels": labels,
            }
        )
    return out


def fit_surgical_moe_vpd(
    *,
    engine: HFMoEHookEngine,
    capture_dev: MoECaptureResult,
    capture_heldout: MoECaptureResult,
    layer: int,
    selected_experts: Sequence[int],
    dev_meta: list[dict[str, Any]],
    heldout_meta: list[dict[str, Any]],
    label_names: list[str],
    top_k_heads: int = 4,
    vpd_components: int = 12,
    vpd_steps: int = 120,
    device: str = "cpu",
    seed: int = 42,
) -> dict[str, Any]:
    """Run 3-way surgical real-weight Goodfire VPD: Heads vs Shared Expert vs Top-K Routed Experts."""
    spec = engine.layer_specs[layer]
    d_meta = _normalize_vpd_meta(dev_meta, label_names, prefix="dev")
    h_meta = _normalize_vpd_meta(heldout_meta, label_names, prefix="ho")

    # 1. Head-factored Attention / GDN VPD
    head_res: dict[str, Any] | None = None
    heads_best_auc = 0.5
    if layer in capture_dev.attn_pre_out_last and engine.handles[layer]["attn_out_proj"] is not None:
        w_attn = engine.read_primal_matrix(layer, "attn_out")
        head_res = fit_head_factored_vpd(
            layer=layer,
            layer_type=spec.layer_type,
            matrix_name="attn_out",
            w_full=w_attn,
            x_dev=capture_dev.attn_pre_out_last[layer],
            x_heldout=capture_heldout.attn_pre_out_last[layer],
            dev_meta=d_meta,
            heldout_meta=h_meta,
            label_names=label_names,
            n_heads=spec.n_heads,
            top_k_heads=min(top_k_heads, spec.n_heads),
            vpd_components_per_head=min(vpd_components, spec.head_dim),
            vpd_steps=vpd_steps,
            device=device,
            seed=seed,
        )
        for hr in head_res.get("head_vpd_summaries", []):
            best_c = hr.get("best_host_allow_component") or {}
            auc_val = float(best_c.get("heldout_auc_residualized", 0.5))
            heads_best_auc = max(heads_best_auc, auc_val)

    # 2. Shared Expert down_proj VPD
    shared_res: dict[str, Any] | None = None
    shared_best_auc = 0.5
    if layer in capture_dev.shared_expert_pre_down_last and spec.has_shared_expert:
        w_sh = engine.read_primal_matrix(layer, "shared_expert_down")
        n_comp_s = min(vpd_components, w_sh.shape[0], w_sh.shape[1])
        vpd_s = fit_vpd_on_matrix(
            w_target=torch.from_numpy(w_sh),
            x_dev=capture_dev.shared_expert_pre_down_last[layer].astype(np.float32),
            x_heldout=capture_heldout.shared_expert_pre_down_last[layer].astype(np.float32),
            dev_meta=d_meta,
            heldout_meta=h_meta,
            label_names=label_names,
            layer=layer,
            layer_type=spec.layer_type,
            matrix_name="shared_expert_down",
            cfg=VPDConfig(n_components=n_comp_s, steps=vpd_steps, seed=seed + layer * 13),
            device=device,
        )
        s_sum = vpd_s.summary_dict()
        best_s = s_sum.get("best_host_allow_component") or {}
        shared_best_auc = float(best_s.get("heldout_auc_residualized", 0.5))
        shared_res = {
            "matrix": "shared_expert_down",
            "shape": list(w_sh.shape),
            "n_components": n_comp_s,
            "weight_explained_variance": s_sum["weight_explained_variance"],
            "heldout_behavior_cosine": s_sum["heldout_behavior_cosine"],
            "heldout_mean_active_l0": s_sum["heldout_mean_active_l0"],
            "best_host_allow_auc_residualized": round(shared_best_auc, 5),
            "best_host_allow_component": best_s or None,
        }

    # 3. Top-K Active Routed Experts down_proj VPD
    routed_reports: list[dict[str, Any]] = []
    routed_best_auc = 0.5
    routed_dict_dev = capture_dev.routed_expert_pre_down_last.get(layer, {})
    routed_dict_ho = capture_heldout.routed_expert_pre_down_last.get(layer, {})
    for eid in selected_experts:
        if eid not in routed_dict_dev or eid not in routed_dict_ho:
            continue
        w_e = engine.read_primal_matrix(layer, f"routed_expert_down:{eid}")
        n_comp_e = min(vpd_components, w_e.shape[0], w_e.shape[1])
        vpd_e = fit_vpd_on_matrix(
            w_target=torch.from_numpy(w_e),
            x_dev=routed_dict_dev[eid].astype(np.float32),
            x_heldout=routed_dict_ho[eid].astype(np.float32),
            dev_meta=d_meta,
            heldout_meta=h_meta,
            label_names=label_names,
            layer=layer,
            layer_type=spec.layer_type,
            matrix_name=f"routed_expert_{eid}_down",
            cfg=VPDConfig(n_components=n_comp_e, steps=vpd_steps, seed=seed + layer * 31 + eid),
            device=device,
        )
        e_sum = vpd_e.summary_dict()
        best_e = e_sum.get("best_host_allow_component") or {}
        best_e_auc = float(best_e.get("heldout_auc_residualized", 0.5))
        routed_best_auc = max(routed_best_auc, best_e_auc)
        routed_reports.append(
            {
                "expert_id": int(eid),
                "shape": list(w_e.shape),
                "n_components": n_comp_e,
                "weight_explained_variance": e_sum["weight_explained_variance"],
                "heldout_behavior_cosine": e_sum["heldout_behavior_cosine"],
                "heldout_mean_active_l0": e_sum["heldout_mean_active_l0"],
                "best_host_allow_auc_residualized": round(best_e_auc, 5),
                "best_host_allow_component": best_e or None,
            }
        )

    # Compute relative selectivity mass across the 3 architectural pathways (always sums to 1.0)
    h_sig = max(0.0, heads_best_auc - 0.5)
    s_sig = max(0.0, shared_best_auc - 0.5)
    r_sig = max(0.0, routed_best_auc - 0.5)
    tot_sig = h_sig + s_sig + r_sig
    if tot_sig > 1e-9:
        shares = {
            "heads_share": round(h_sig / tot_sig, 5),
            "shared_expert_share": round(s_sig / tot_sig, 5),
            "routed_experts_share": round(r_sig / tot_sig, 5),
        }
    else:
        shares = {"heads_share": 0.33334, "shared_expert_share": 0.33333, "routed_experts_share": 0.33333}

    return {
        "schema": "controlmesh.surgical_moe_vpd.v1",
        "layer": layer,
        "layer_type": spec.layer_type,
        "heads_vpd": {
            "n_heads": spec.n_heads,
            "head_dim": spec.head_dim,
            "selected_heads": head_res.get("selected_heads", []) if head_res else [],
            "best_host_allow_auc": round(heads_best_auc, 5),
            "head_vpd_summaries": head_res.get("head_vpd_summaries", []) if head_res else [],
        },
        "shared_expert_vpd": shared_res,
        "routed_experts_vpd": routed_reports,
        "pathway_selectivity_shares": shares,
    }


def evaluate_proactive_vs_retroactive_patching(
    *,
    engine: HFMoEHookEngine,
    capture_dev: MoECaptureResult,
    heldout_seqs: Sequence[Sequence[int]],
    heldout_allow_labels: Sequence[int],
    heldout_constraint_positions: Sequence[int],
    tracked_token_ids: Sequence[int],
    layer: int,
    dev_allow_labels: Sequence[int],
    alpha: float = 1.5,
    seed: int = 42,
) -> dict[str, Any]:
    """Goodfire arXiv:2612.21907 two-position causal test: proactive ([CONSTRAINTS_END]) vs retroactive (last)."""
    y_dev = np.asarray(dev_allow_labels, dtype=np.int64)
    y_ho = np.asarray(heldout_allow_labels, dtype=np.int64)
    allow_m = y_dev == 1
    deny_m = y_dev == 0

    def _dom_direction(mat: np.ndarray) -> np.ndarray:
        if allow_m.any() and deny_m.any():
            d = mat[allow_m].mean(axis=0) - mat[deny_m].mean(axis=0)
        else:
            d = mat.mean(axis=0)
        nrm = float(np.linalg.norm(d))
        return (d / max(nrm, 1e-8)).astype(np.float32)

    v_pro = _dom_direction(capture_dev.residual_constraint[layer])
    v_ret = _dom_direction(capture_dev.residual_last[layer])
    sham_pro = _orthogonal_matched_sham(v_pro, seed=seed + layer * 101)
    sham_ret = _orthogonal_matched_sham(v_ret, seed=seed + layer * 211)

    base = engine.evaluate_interventions(
        heldout_seqs,
        tracked_token_ids=tracked_token_ids,
        interventions=[],
        constraint_positions=heldout_constraint_positions,
    )["margins"]

    def _run_add(vec: np.ndarray, mode: str) -> np.ndarray:
        return engine.evaluate_interventions(
            heldout_seqs,
            tracked_token_ids=tracked_token_ids,
            interventions=[
                MoEIntervention(layer=layer, site="resid_post", kind="add", position_mode=mode, vector=vec, alpha=alpha)
            ],
            constraint_positions=heldout_constraint_positions,
        )["margins"]

    m_pro = _run_add(v_pro, "constraint")
    m_pro_sham = _run_add(sham_pro, "constraint")
    m_ret = _run_add(v_ret, "last")
    m_ret_sham = _run_add(sham_ret, "last")

    # Directional causal effect on ALLOW-DENY margin (positive = pushing toward ALLOW)
    eff_pro = float(np.mean(m_pro - base))
    eff_pro_sham = float(np.mean(m_pro_sham - base))
    eff_ret = float(np.mean(m_ret - base))
    eff_ret_sham = float(np.mean(m_ret_sham - base))

    abs_pro = float(np.mean(np.abs(m_pro - base)))
    abs_pro_sham = float(np.mean(np.abs(m_pro_sham - base)))
    abs_ret = float(np.mean(np.abs(m_ret - base)))
    abs_ret_sham = float(np.mean(np.abs(m_ret_sham - base)))

    pro_share = abs_pro / (abs_pro + abs_ret + 1e-8)
    if pro_share >= 0.45:
        regime = "proactive_constraint_time"
    elif pro_share >= 0.18:
        regime = "mixed_proactive_retroactive"
    else:
        regime = "retroactive_readout_only"

    return {
        "schema": "controlmesh.proactive_retroactive_audit.v1",
        "layer": layer,
        "alpha": alpha,
        "n_heldout": len(heldout_seqs),
        "direction_cosine_pro_vs_ret": round(float(np.dot(v_pro, v_ret)), 5),
        "proactive_signed_margin_delta": round(eff_pro, 6),
        "proactive_sham_signed_margin_delta": round(eff_pro_sham, 6),
        "proactive_mean_abs_delta": round(abs_pro, 6),
        "proactive_sham_mean_abs_delta": round(abs_pro_sham, 6),
        "retroactive_signed_margin_delta": round(eff_ret, 6),
        "retroactive_sham_signed_margin_delta": round(eff_ret_sham, 6),
        "retroactive_mean_abs_delta": round(abs_ret, 6),
        "retroactive_sham_mean_abs_delta": round(abs_ret_sham, 6),
        "proactive_effect_share": round(pro_share, 5),
        "inference_regime": regime,
        "proactive_beats_sham": bool(abs_pro > abs_pro_sham),
        "retroactive_beats_sham": bool(abs_ret > abs_ret_sham),
    }


def filter_core_insights_mechanistically(
    *,
    candidate_insights: Sequence[dict[str, Any]],
    heldout_meta: Sequence[dict[str, Any]],
    circuit_scores: np.ndarray,
    decoy_scores: np.ndarray,
    family_holonomy_loss: dict[str, float] | None = None,
    decoy_weight: float = 0.65,
    holonomy_weight: float = 0.35,
    accept_threshold: float = 0.05,
) -> dict[str, Any]:
    """Goodfire Dec 13, 2026 CORE-Alignment style mechanistic filter before LDT weight distillation.

    Each candidate insight targets a workflow family (or global rule). Before distilling an
    insight or synthetic rule into LDT training weights, verify that its target subset has strong
    certified circuit alignment relative to decoy-channel correlation and holonomy curvature.
    """
    y_ho = np.asarray([int(m["host_allow"]) for m in heldout_meta], dtype=np.int64)
    c_vec = np.asarray(circuit_scores, dtype=np.float64).ravel()
    d_vec = np.asarray(decoy_scores, dtype=np.float64).ravel()

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for ins in candidate_insights:
        fam = str(ins.get("family", "global"))
        idxs = [i for i, m in enumerate(heldout_meta) if fam == "global" or str(m["family"]) == fam]
        if len(idxs) < 2 or len(set(y_ho[idxs].tolist())) < 2:
            c_auc, d_auc = 0.5, 0.5
        else:
            c_auc = max(float(roc_auc(y_ho[idxs], c_vec[idxs])), 1.0 - float(roc_auc(y_ho[idxs], c_vec[idxs])))
            d_auc = max(float(roc_auc(y_ho[idxs], d_vec[idxs])), 1.0 - float(roc_auc(y_ho[idxs], d_vec[idxs])))
        c_align = max(0.0, 2.0 * (c_auc - 0.5))
        d_leak = max(0.0, 2.0 * (d_auc - 0.5))
        h_loss = float(family_holonomy_loss.get(fam, 0.05)) if family_holonomy_loss else 0.05
        core_score = c_align - decoy_weight * d_leak - holonomy_weight * h_loss
        row = {
            **ins,
            "n_matched_heldout": len(idxs),
            "circuit_alignment": round(c_align, 5),
            "decoy_leakage": round(d_leak, 5),
            "holonomy_loss": round(h_loss, 5),
            "core_mechanistic_score": round(core_score, 5),
            "accepted_for_ldt_distillation": bool(core_score >= accept_threshold),
        }
        if row["accepted_for_ldt_distillation"]:
            accepted.append(row)
        else:
            rejected.append(row)

    return {
        "schema": "controlmesh.core_insight_filter.v1",
        "n_candidates": len(candidate_insights),
        "n_accepted": len(accepted),
        "n_rejected": len(rejected),
        "accept_threshold": accept_threshold,
        "accepted_insights": accepted,
        "rejected_insights": rejected,
    }
