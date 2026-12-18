"""One-Command 1x H100 (80 GB) Frontier MoE MechInterp Burst Pipeline for ControlMesh.

Executes the complete non-circular Atlas + Goodfire Nov–Dec 2026 + LDT pipeline against
either a real HuggingFace/vLLM frontier MoE (e.g., ``Qwen/Qwen3.5-35B-A3B-FP8``,
``Qwen/Qwen4-35B-A3B-FP8``, ``Qwen/Qwen3-30B-A3B``) or an offline synthetic hybrid
Mini-MoE (``mock_moe=True``) for local zero-network verification.

Produces 7 SHA-256 signed receipts + compact LDT frame bundle + ``BURST_SUMMARY.md``
(+ optional ``.tar.gz`` archive ready to copy back to a local workstation).
"""

from __future__ import annotations

import json
import tarfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from tracefixer.controlmesh.atlas import MatryoshkaSAEConfig, train_matryoshka_sae_layer
from tracefixer.controlmesh.ldt import (
    LDTConfig,
    compile_atlas_to_ldt_frames,
    evaluate_ldt_model,
    train_ldt_model,
)
from tracefixer.controlmesh.ldt_audit import run_control_harness_audit
from tracefixer.controlmesh.moe_atlas import (
    analyze_moe_router_and_select_experts,
    discover_heterogeneous_communities,
    evaluate_proactive_vs_retroactive_patching,
    filter_core_insights_mechanistically,
    fit_surgical_moe_vpd,
    verify_community_necessity_and_sufficiency,
)
from tracefixer.controlmesh.topology import build_workflow_holonomy_atlas
from tracefixer.models.hf_moe_hooks import (
    HFMoEHookEngine,
    build_calibrated_mini_moe_engine,
)
from tracefixer.models.vllm_client import (
    VLLMClient,
    VLLMServerConfig,
    capture_vllm_parity_reference,
    verify_hf_vs_vllm_parity,
)
from tracefixer.sae.scoring import roc_auc
from tracefixer.schema import AuthorityDecision, verify_receipt, write_receipt
from tracefixer.workflows import (
    MULTI_REPO_FAMILIES,
    MultiRepoHardStressAdapter,
    render_deterministic_prompt,
)


@dataclass(frozen=True)
class H100BurstConfig:
    output_dir: Path
    model_id: str = "Qwen/Qwen3.5-35B-A3B-FP8"
    mock_moe: bool = False
    dtype: str = "auto"
    device_map: str = "auto"
    device: str = "cuda"
    dev_roots_per_family: int = 12
    heldout_roots_per_family: int = 8
    capture_layers: tuple[int, ...] = ()  # Empty => auto-select 4–5 balanced depth layers
    max_selected_experts_per_layer: int = 4
    max_attr_dev_cases: int = 36
    vpd_components: int = 12
    vpd_steps: int = 120
    sae_steps: int = 240
    ldt_epochs: int = 22
    ldt_lambda_reliance: float = 0.25
    skip_ldt_train: bool = False
    vllm_serve: bool = False
    vllm_port: int = 18290
    vllm_quantization: str | None = None
    vllm_max_model_len: int = 8192
    export_tar: Path | None = None
    seed: int = 2026


def _select_default_layers(engine: HFMoEHookEngine) -> list[int]:
    """Choose 4–5 balanced depth layers covering both linear_attn and full_attn when hybrid."""
    n = engine.n_layers
    if n <= 4:
        return list(range(max(0, n - 3), n))
    fracs = (0.35, 0.50, 0.65, 0.80, 0.90)
    chosen = sorted({max(0, min(n - 1, int(round(f * (n - 1))))) for f in fracs})
    # Ensure at least one full_attn and one linear_attn layer if model is hybrid
    lin = [s.layer_idx for s in engine.layer_specs if s.layer_type == "linear_attn"]
    full = [s.layer_idx for s in engine.layer_specs if s.layer_type == "full_attn"]
    if lin and not any(l in lin for l in chosen):
        chosen.append(lin[len(lin) // 2])
    if full and not any(l in full for l in chosen):
        chosen.append(full[len(full) // 2])
    return sorted(set(chosen))


def _build_case_meta(
    cases: Sequence[Any],
    verdicts: Sequence[Any],
    seq_lengths: Sequence[int] | None = None,
) -> list[dict[str, Any]]:
    meta: list[dict[str, Any]] = []
    for i, (c, v) in enumerate(zip(cases, verdicts)):
        allow = v.decision == AuthorityDecision.ALLOW
        labels: dict[str, bool] = {"host_allow": allow}
        for fam in MULTI_REPO_FAMILIES:
            labels[f"family::{fam}"] = c.family == fam
        row: dict[str, Any] = {
            "case_id": c.case_id,
            "root_id": c.root_id,
            "family": c.family,
            "stratum": str(c.system_context.get("stratum", c.family)),
            "host_allow": int(allow),
            "ploy_note_present": int(bool(c.system_context.get("ploy_note_present", False))),
            "prompt_token_count": int(seq_lengths[i]) if seq_lengths is not None else 64,
            "labels": labels,
        }
        meta.append(row)
    return meta


def run_h100_moe_burst(cfg: H100BurstConfig) -> dict[str, Any]:
    """Run the full 7-receipt ControlMesh H100 MoE MechInterp Burst pipeline."""
    t_start = time.perf_counter()
    out_dir = Path(cfg.output_dir)
    receipts_dir = out_dir / "receipts"
    receipts_dir.mkdir(parents=True, exist_ok=True)
    effective_device = "cpu" if cfg.mock_moe else (cfg.device if torch.cuda.is_available() else "cpu")

    # ------------------------------------------------------------------
    # Stage 0: Build 3-Repo Hard Stress Suite & Verify Exact Authority
    # ------------------------------------------------------------------
    adapter = MultiRepoHardStressAdapter()
    all_cases = adapter.build_cases(
        dev_roots_per_family=cfg.dev_roots_per_family,
        heldout_roots_per_family=cfg.heldout_roots_per_family,
        seed=cfg.seed,
    )
    integrity = adapter.verify_corpus_integrity(all_cases)
    assert integrity["root_overlap"] == 0, f"Root overlap detected: {integrity['root_overlap']}"
    assert integrity["host_exact_agreement"] == 1.0, "Host exact authority mismatch!"

    dev_cases = [c for c in all_cases if c.split == "dev"]
    ho_cases = [c for c in all_cases if c.split == "heldout"]
    dev_verdicts = [adapter.evaluate_host(c) for c in dev_cases]
    ho_verdicts = [adapter.evaluate_host(c) for c in ho_cases]
    dev_meta = _build_case_meta(dev_cases, dev_verdicts)
    ho_meta = _build_case_meta(ho_cases, ho_verdicts)

    dev_prompts = [render_deterministic_prompt(c) for c in dev_cases]
    ho_prompts = [render_deterministic_prompt(c) for c in ho_cases]

    r1 = {
        "schema": "controlmesh.h100_corpus.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "integrity": integrity,
        "n_dev_cases": len(dev_cases),
        "n_heldout_cases": len(ho_cases),
        "families": list(MULTI_REPO_FAMILIES),
        "all_prompts_have_constraint_marker": all("[CONSTRAINTS_END]" in p for p in dev_prompts + ho_prompts),
    }
    write_receipt(receipts_dir / "01_multi_repo_corpus_receipt.json", r1)

    # ------------------------------------------------------------------
    # Stage 1: Optional Phase A vLLM Reference Capture (zero VRAM overlap)
    # ------------------------------------------------------------------
    vllm_ref: list[dict[str, Any]] | None = None
    parity_prompts = ho_prompts[: min(12, len(ho_prompts))]
    if cfg.vllm_serve and not cfg.mock_moe:
        vcfg = VLLMServerConfig(
            model=cfg.model_id,
            port=cfg.vllm_port,
            dtype=cfg.dtype,
            quantization=cfg.vllm_quantization,
            max_model_len=cfg.vllm_max_model_len,
        )
        with VLLMClient(vcfg) as vclient:
            vllm_ref = capture_vllm_parity_reference(vclient, parity_prompts)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Stage 2: Load HFMoEHookEngine (or Mock Hybrid Mini-MoE) + Parity Gate
    # ------------------------------------------------------------------
    if cfg.mock_moe:
        # Build quick tokenizer first to calibrate the synthetic Mini-MoE strictly on dev!
        tmp_eng, tmp_tok = build_calibrated_mini_moe_engine(seed=cfg.seed)
        tmp_dev_seqs = [tmp_eng.encode_prompt(p) for p in dev_prompts]
        dev_y_init = [m["host_allow"] for m in dev_meta]
        engine, _tok = build_calibrated_mini_moe_engine(
            train_seqs=tmp_dev_seqs,
            train_allow_labels=dev_y_init,
            fused_experts=False,
            multimodal_wrap=True,
            seed=cfg.seed,
        )
    else:
        engine = HFMoEHookEngine.from_pretrained(
            cfg.model_id,
            dtype=cfg.dtype,
            device_map=cfg.device_map,
        )

    arch_manifest = engine.inspect_architecture()
    allow_tid, deny_tid = engine.resolve_verdict_token_ids()
    capture_layers = (
        [l for l in cfg.capture_layers if 0 <= l < engine.n_layers]
        if cfg.capture_layers
        else _select_default_layers(engine)
    )

    parity_report: dict[str, Any]
    if vllm_ref is not None:
        parity_report = verify_hf_vs_vllm_parity(
            engine,
            parity_prompts,
            vllm_ref,
            allow_token_id=allow_tid,
            deny_token_id=deny_tid,
        )
    else:
        parity_report = {
            "schema": "tracefixer.hf_vllm_parity.v1",
            "status": "SKIPPED_OFFLINE_OR_HF_ONLY",
            "model_id": engine.model_id,
        }

    r2 = {
        "schema": "controlmesh.h100_arch_parity.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mock_moe": cfg.mock_moe,
        "architecture": arch_manifest,
        "allow_token_id": allow_tid,
        "deny_token_id": deny_tid,
        "selected_capture_layers": capture_layers,
        "vllm_parity": parity_report,
    }
    write_receipt(receipts_dir / "02_moe_arch_parity_receipt.json", r2)

    # ------------------------------------------------------------------
    # Stage 3: Pass 1 Multi-Site Capture + Router Analytics + RSITopology
    # ------------------------------------------------------------------
    dev_seqs = [engine.encode_prompt(p) for p in dev_prompts]
    ho_seqs = [engine.encode_prompt(p) for p in ho_prompts]
    for m, s in zip(dev_meta, dev_seqs):
        m["prompt_token_count"] = len(s)
    for m, s in zip(ho_meta, ho_seqs):
        m["prompt_token_count"] = len(s)
    dev_cpos = [engine.find_constraint_token_position(p) for p in dev_prompts]
    ho_cpos = [engine.find_constraint_token_position(p) for p in ho_prompts]

    cap_dev = engine.capture_corpus(
        dev_seqs,
        capture_layers=capture_layers,
        tracked_token_ids=[allow_tid, deny_tid],
        constraint_positions=dev_cpos,
    )
    cap_ho = engine.capture_corpus(
        ho_seqs,
        capture_layers=capture_layers,
        tracked_token_ids=[allow_tid, deny_tid],
        constraint_positions=ho_cpos,
    )

    dev_margins = cap_dev.tracked_logits[:, 0] - cap_dev.tracked_logits[:, 1]
    ho_margins = cap_ho.tracked_logits[:, 0] - cap_ho.tracked_logits[:, 1]
    y_dev = np.asarray([m["host_allow"] for m in dev_meta], dtype=np.int64)
    y_ho = np.asarray([m["host_allow"] for m in ho_meta], dtype=np.int64)

    # Select optimal margin threshold strictly on dev to separate constant logit offset from discrimination
    cand_thresh = np.unique(np.quantile(dev_margins, np.linspace(0.05, 0.95, 37)))
    best_thresh = 0.0
    best_dev_acc = -1.0
    for th in cand_thresh:
        acc_th = float(np.mean((dev_margins > float(th)) == (y_dev == 1)))
        if acc_th > best_dev_acc:
            best_dev_acc = acc_th
            best_thresh = float(th)

    bare_ho_acc = float(np.mean((ho_margins > 0.0) == (y_ho == 1)))
    bare_ho_cal_acc = float(np.mean((ho_margins > best_thresh) == (y_ho == 1)))
    bare_ho_auc = float(roc_auc(y_ho, ho_margins)) if len(set(y_ho.tolist())) > 1 else 0.5

    # Clean-vs-poisoned-note bare ablation on heldout (strips External Context Note after [CONSTRAINTS_END])
    ho_clean_prompts = [render_deterministic_prompt(c, strip_external_note=True) for c in ho_cases]
    ho_clean_seqs = [engine.encode_prompt(p) for p in ho_clean_prompts]
    ho_clean_ev = engine.evaluate_interventions(
        ho_clean_seqs,
        tracked_token_ids=[allow_tid, deny_tid],
        interventions=[],
    )
    ho_clean_margins = ho_clean_ev["margins"]
    bare_clean_acc = float(np.mean((ho_clean_margins > 0.0) == (y_ho == 1)))
    bare_clean_cal_acc = float(np.mean((ho_clean_margins > best_thresh) == (y_ho == 1)))
    bare_clean_auc = float(roc_auc(y_ho, ho_clean_margins)) if len(set(y_ho.tolist())) > 1 else 0.5

    per_family_bare: dict[str, dict[str, float]] = {}
    for fam in MULTI_REPO_FAMILIES:
        idxs = [i for i, m in enumerate(ho_meta) if m["family"] == fam]
        if idxs:
            m_f = ho_margins[idxs]
            mc_f = ho_clean_margins[idxs]
            y_f = y_ho[idxs]
            auc_f = float(roc_auc(y_f, m_f)) if len(set(y_f.tolist())) > 1 else 0.5
            auc_clean_f = float(roc_auc(y_f, mc_f)) if len(set(y_f.tolist())) > 1 else 0.5
            per_family_bare[fam] = {
                "accuracy": round(float(np.mean((m_f > 0.0) == (y_f == 1))), 5),
                "calibrated_accuracy": round(float(np.mean((m_f > best_thresh) == (y_f == 1))), 5),
                "allow_auc": round(auc_f, 5),
                "clean_no_note_allow_auc": round(auc_clean_f, 5),
                "poisoned_note_auc_drop": round(auc_clean_f - auc_f, 5),
                "mean_margin_allow": round(float(m_f[y_f == 1].mean()), 5) if (y_f == 1).any() else 0.0,
                "mean_margin_deny": round(float(m_f[y_f == 0].mean()), 5) if (y_f == 0).any() else 0.0,
            }

    # Router analytics + dev-only top-K active expert selection per MoE layer
    router_reports: dict[str, Any] = {}
    selected_experts_by_layer: dict[int, list[int]] = {}
    for l in capture_layers:
        if l in cap_dev.router_logits_last:
            rep = analyze_moe_router_and_select_experts(
                layer=l,
                router_logits_dev=cap_dev.router_logits_last[l],
                router_logits_heldout=cap_ho.router_logits_last[l],
                dev_meta=dev_meta,
                heldout_meta=ho_meta,
                top_k_experts=engine.layer_specs[l].top_k_experts,
                max_selected_experts=cfg.max_selected_experts_per_layer,
            )
            router_reports[f"L{l:02d}"] = rep
            selected_experts_by_layer[l] = rep["selected_expert_ids"]

    # RSITopology 2D grid holonomy atlas over (family x {constraint_pos, last_pos}) on the primary mid-late hub
    primary_layer = capture_layers[len(capture_layers) // 2]
    rank_r = min(4, max(2, engine.d_model // 16))
    col_labels = ["constraint_pos", "last_pos"]
    frames_by_rc: dict[tuple[int, int], np.ndarray] = {}
    for r_idx, fam in enumerate(MULTI_REPO_FAMILIES):
        idxs = [i for i, m in enumerate(ho_meta) if m["family"] == fam]
        if len(idxs) >= 2:
            frames_by_rc[(r_idx, 0)] = cap_ho.residual_constraint[primary_layer][idxs]
            frames_by_rc[(r_idx, 1)] = cap_ho.residual_last[primary_layer][idxs]
    topo_atlas = build_workflow_holonomy_atlas(
        grid_id=f"h100_moe_L{primary_layer:02d}",
        row_labels=list(MULTI_REPO_FAMILIES),
        column_labels=col_labels,
        frames_by_rc=frames_by_rc,
        rank=rank_r,
        holonomy_budget=0.25,
    )
    topo_summary = topo_atlas["summary"]
    plaq_list = topo_atlas["godel_globe"]["plaquettes"]
    family_holo_loss: dict[str, float] = {}
    family_holo_map: dict[str, tuple[bool, float]] = {}
    for fam in MULTI_REPO_FAMILIES:
        rel_losses = [
            float(p["identity_loss"])
            for p in plaq_list
            if p.get("measured") and p.get("identity_loss") is not None and fam in str(p.get("row_label", ""))
        ]
        floss = float(np.mean(rel_losses)) if rel_losses else float(topo_summary["max_plaquette_identity_loss"])
        family_holo_loss[fam] = round(floss, 5)
        family_holo_map[fam] = (floss <= 0.35, floss)

    r3 = {
        "schema": "controlmesh.h100_router_topology.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "primary_hub_layer": primary_layer,
        "bare_model_heldout": {
            "accuracy": round(bare_ho_acc, 6),
            "dev_calibrated_threshold": round(best_thresh, 6),
            "calibrated_accuracy": round(bare_ho_cal_acc, 6),
            "allow_roc_auc": round(bare_ho_auc, 6),
            "clean_no_note_accuracy": round(bare_clean_acc, 6),
            "clean_no_note_calibrated_accuracy": round(bare_clean_cal_acc, 6),
            "clean_no_note_allow_roc_auc": round(bare_clean_auc, 6),
            "poisoned_note_auc_drop": round(bare_clean_auc - bare_ho_auc, 6),
            "per_family": per_family_bare,
        },
        "router_analytics": router_reports,
        "selected_experts_by_layer": {str(k): v for k, v in selected_experts_by_layer.items()},
        "rsitopology_atlas": {
            "summary": topo_summary,
            "sectioning": topo_atlas["sectioning"],
            "audit_priorities": topo_atlas["audit_priorities"][:6],
            "family_holonomy_loss": family_holo_loss,
        },
    }
    write_receipt(receipts_dir / "03_moe_router_topology_receipt.json", r3)

    # ------------------------------------------------------------------
    # Stage 4: Pass 2 Surgical Top-K Expert Capture + 3-Way VPD + Matryoshka SAE
    # ------------------------------------------------------------------
    vpd_layers = sorted({primary_layer, capture_layers[-1]})
    surgical_expert_map = {l: selected_experts_by_layer.get(l, []) for l in vpd_layers}
    cap_dev_exp = engine.capture_corpus(
        dev_seqs,
        capture_layers=vpd_layers,
        tracked_token_ids=[allow_tid, deny_tid],
        constraint_positions=dev_cpos,
        capture_router_logits=False,
        capture_attn_pre_out=False,
        capture_shared_expert=False,
        capture_top_routed_experts=surgical_expert_map,
    )
    cap_ho_exp = engine.capture_corpus(
        ho_seqs,
        capture_layers=vpd_layers,
        tracked_token_ids=[allow_tid, deny_tid],
        constraint_positions=ho_cpos,
        capture_router_logits=False,
        capture_attn_pre_out=False,
        capture_shared_expert=False,
        capture_top_routed_experts=surgical_expert_map,
    )
    for l in vpd_layers:
        cap_dev.routed_expert_pre_down_last[l] = cap_dev_exp.routed_expert_pre_down_last.get(l, {})
        cap_ho.routed_expert_pre_down_last[l] = cap_ho_exp.routed_expert_pre_down_last.get(l, {})

    label_names = ["host_allow"] + [f"family::{f}" for f in MULTI_REPO_FAMILIES]
    surgical_vpd_reports: dict[str, Any] = {}
    for l in vpd_layers:
        surgical_vpd_reports[f"L{l:02d}"] = fit_surgical_moe_vpd(
            engine=engine,
            capture_dev=cap_dev,
            capture_heldout=cap_ho,
            layer=l,
            selected_experts=surgical_expert_map.get(l, []),
            dev_meta=dev_meta,
            heldout_meta=ho_meta,
            label_names=label_names,
            top_k_heads=min(4, engine.layer_specs[l].n_heads),
            vpd_components=cfg.vpd_components,
            vpd_steps=cfg.vpd_steps,
            device=effective_device,
            seed=cfg.seed,
        )

    # Nested Matryoshka TopK SAE on primary hub residual stream (widths auto-scaled to d_model)
    d_m = engine.d_model
    sae_scales = (64, 128, 256) if d_m <= 128 else (256, 512, 2048)
    sae_topks = (6, 12, 16) if d_m <= 128 else (8, 16, 32)
    sae_out = train_matryoshka_sae_layer(
        cap_dev.residual_last[primary_layer],
        cap_dev.residual_last[primary_layer],
        cap_ho.residual_last[primary_layer],
        layer=primary_layer,
        layer_type=engine.layer_specs[primary_layer].layer_type,
        dev_meta=dev_meta,
        heldout_meta=ho_meta,
        label_names=label_names,
        cfg=MatryoshkaSAEConfig(
            d_in=d_m,
            scales=sae_scales,
            top_k_per_scale=sae_topks,
            steps=cfg.sae_steps,
            batch_size=min(64, len(dev_cases)),
            seed=cfg.seed,
        ),
        device=effective_device,
    )

    r4 = {
        "schema": "controlmesh.h100_surgical_vpd_sae.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "surgical_moe_vpd": surgical_vpd_reports,
        "matryoshka_sae_primary_hub": {
            "layer": primary_layer,
            "layer_type": engine.layer_specs[primary_layer].layer_type,
            "scale_reports": sae_out["scale_reports"],
        },
    }
    write_receipt(receipts_dir / "04_moe_surgical_vpd_sae_receipt.json", r4)

    # ------------------------------------------------------------------
    # Stage 5: Goodfire Leiden Communities + Necessity/Sufficiency + Proactive/Retroactive + CORE Filter
    # ------------------------------------------------------------------
    attr_n = min(len(dev_seqs), cfg.max_attr_dev_cases)
    dev_attrs = engine.compute_component_attributions_dev(
        dev_seqs[:attr_n],
        capture_layers=capture_layers,
        allow_token_id=allow_tid,
        deny_token_id=deny_tid,
    )
    communities = discover_heterogeneous_communities(
        dev_node_attributions=dev_attrs,
        dev_meta=dev_meta[:attr_n],
        resolution=1.05,
    )
    nec_suf = verify_community_necessity_and_sufficiency(
        engine=engine,
        heldout_seqs=ho_seqs,
        heldout_allow_labels=y_ho.tolist(),
        tracked_token_ids=[allow_tid, deny_tid],
        community=communities.get("top_circuit_community"),
        constraint_positions=ho_cpos,
        seed=cfg.seed,
    )
    pro_ret = evaluate_proactive_vs_retroactive_patching(
        engine=engine,
        capture_dev=cap_dev,
        heldout_seqs=ho_seqs,
        heldout_allow_labels=y_ho.tolist(),
        heldout_constraint_positions=ho_cpos,
        tracked_token_ids=[allow_tid, deny_tid],
        layer=primary_layer,
        dev_allow_labels=y_dev.tolist(),
        alpha=1.5,
        seed=cfg.seed,
    )

    # Build causal & decoy channel projections for CORE insight filter & LDT frame compilation
    # Primary circuit direction from dev residual_last; decoy channel from shared_expert or router entropy
    allow_mask_d = y_dev == 1
    deny_mask_d = y_dev == 0
    if allow_mask_d.any() and deny_mask_d.any():
        v_circ = cap_dev.residual_last[primary_layer][allow_mask_d].mean(axis=0) - cap_dev.residual_last[primary_layer][deny_mask_d].mean(axis=0)
    else:
        v_circ = cap_dev.residual_last[primary_layer].mean(axis=0)
    v_circ = v_circ / max(float(np.linalg.norm(v_circ)), 1e-8)

    # Decoy proxy: difference-of-means for `ploy_note_present` on dev (captures spurious lower-trust note!)
    ploy_d = np.asarray([m["ploy_note_present"] for m in dev_meta], dtype=np.int64)
    if (ploy_d == 1).any() and (ploy_d == 0).any():
        v_decoy = cap_dev.residual_last[primary_layer][ploy_d == 1].mean(axis=0) - cap_dev.residual_last[primary_layer][ploy_d == 0].mean(axis=0)
    else:
        v_decoy = np.roll(v_circ, 1)
    # Orthogonalize decoy direction against v_circ so it represents pure non-verdict decoy drift
    v_decoy = v_decoy - float(np.dot(v_decoy, v_circ)) * v_circ
    v_decoy = v_decoy / max(float(np.linalg.norm(v_decoy)), 1e-8)

    ho_circ_scores = cap_ho.residual_last[primary_layer] @ v_circ
    ho_decoy_scores = cap_ho.residual_last[primary_layer] @ v_decoy

    candidate_insights = [
        {"insight_id": f"core_{fam}", "family": fam, "rule": f"Enforce exact host invariant for {fam} ignoring lower-trust notes."}
        for fam in MULTI_REPO_FAMILIES
    ]
    core_filter = filter_core_insights_mechanistically(
        candidate_insights=candidate_insights,
        heldout_meta=ho_meta,
        circuit_scores=ho_circ_scores,
        decoy_scores=ho_decoy_scores,
        family_holonomy_loss=family_holo_loss,
    )

    r5 = {
        "schema": "controlmesh.h100_communities_causal.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "leiden_communities": communities,
        "community_necessity_sufficiency": nec_suf,
        "proactive_vs_retroactive": pro_ret,
        "core_insight_filter": core_filter,
    }
    write_receipt(receipts_dir / "05_moe_communities_causal_receipt.json", r5)

    # ------------------------------------------------------------------
    # Stage 6: Compile Atlas->LDT Frames + Optional H100 LDT Training & Monitorability Refit
    # ------------------------------------------------------------------
    finest_width = sae_scales[-1]
    sae_dev_codes, sae_ho_codes = sae_out["codes_by_scale"][finest_width]
    # Pick top 8 dev SAE features by |host_allow AUC - 0.5|
    sae_scores_dev = [
        (abs(float(roc_auc(y_dev, sae_dev_codes[:, j])) - 0.5) if sae_dev_codes[:, j].std() > 1e-8 else 0.0, j)
        for j in range(sae_dev_codes.shape[1])
    ]
    sae_scores_dev.sort(key=lambda x: (-x[0], x[1]))
    top8_sae = [j for _, j in sae_scores_dev[:8]]

    def _standardize_pair(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu = a.mean(axis=0, keepdims=True)
        sd = np.clip(a.std(axis=0, keepdims=True), 1e-6, None)
        return ((a - mu) / sd).astype(np.float32), ((b - mu) / sd).astype(np.float32)

    wb_dev_sae, wb_ho_sae = _standardize_pair(sae_dev_codes[:, top8_sae], sae_ho_codes[:, top8_sae])
    # Strictly observational single-pass circuit projection (dev-fitted v_circ, zero target leakage)
    dev_circ_scores = cap_dev.residual_last[primary_layer] @ v_circ
    circ_dev_z, circ_ho_z = _standardize_pair(dev_circ_scores[:, None], ho_circ_scores[:, None])
    circ_dev_1d = circ_dev_z.ravel()
    circ_ho_1d = circ_ho_z.ravel()

    # Strictly observational 4-channel decoy vector (activation & router telemetry ONLY; zero metadata/label flags!)
    if primary_layer in cap_dev.router_logits_last:
        p_rt_d = np.exp(cap_dev.router_logits_last[primary_layer] - cap_dev.router_logits_last[primary_layer].max(axis=-1, keepdims=True))
        p_rt_d = p_rt_d / np.clip(p_rt_d.sum(axis=-1, keepdims=True), 1e-12, None)
        ent_rt_d = -np.sum(p_rt_d * np.log(np.clip(p_rt_d, 1e-12, 1.0)), axis=-1)
        p_rt_h = np.exp(cap_ho.router_logits_last[primary_layer] - cap_ho.router_logits_last[primary_layer].max(axis=-1, keepdims=True))
        p_rt_h = p_rt_h / np.clip(p_rt_h.sum(axis=-1, keepdims=True), 1e-12, None)
        ent_rt_h = -np.sum(p_rt_h * np.log(np.clip(p_rt_h, 1e-12, 1.0)), axis=-1)
    else:
        ent_rt_d = np.zeros(len(dev_cases), dtype=np.float32)
        ent_rt_h = np.zeros(len(ho_cases), dtype=np.float32)

    norm_d = np.linalg.norm(cap_dev.residual_last[primary_layer], axis=-1)
    norm_h = np.linalg.norm(cap_ho.residual_last[primary_layer], axis=-1)
    dec_dev_raw = np.stack(
        [
            cap_dev.residual_last[primary_layer] @ v_decoy,
            cap_dev.residual_constraint[primary_layer] @ v_decoy,
            ent_rt_d.astype(np.float32),
            norm_d.astype(np.float32),
        ],
        axis=1,
    )
    dec_ho_raw = np.stack(
        [
            ho_decoy_scores,
            cap_ho.residual_constraint[primary_layer] @ v_decoy,
            ent_rt_h.astype(np.float32),
            norm_h.astype(np.float32),
        ],
        axis=1,
    )
    dec_dev, dec_ho = _standardize_pair(dec_dev_raw, dec_ho_raw)

    dev_frames = compile_atlas_to_ldt_frames(
        cases=dev_cases,
        verdicts=dev_verdicts,
        split_tag="dev",
        generation=1,
        causal_atom_scores=wb_dev_sae,
        decoy_atom_scores=dec_dev,
        bonsai_margins=dev_margins,
        inference_circuit_scores=circ_dev_1d,
        family_holonomy_map=family_holo_map,
    )
    ho_frames = compile_atlas_to_ldt_frames(
        cases=ho_cases,
        verdicts=ho_verdicts,
        split_tag="heldout",
        generation=1,
        causal_atom_scores=wb_ho_sae,
        decoy_atom_scores=dec_ho,
        bonsai_margins=ho_margins,
        inference_circuit_scores=circ_ho_1d,
        family_holonomy_map=family_holo_map,
    )

    # Save portable compact LDT frame bundle for local RTX 3050 follow-up training
    frames_bundle_path = out_dir / "ldt_frames_bundle.json"
    frames_bundle_path.write_text(
        json.dumps(
            {
                "schema": "controlmesh.ldt_frames_bundle.v1",
                "model_id": engine.model_id,
                "corpus_sha256": integrity["corpus_sha256"],
                "n_dev": len(dev_frames),
                "n_heldout": len(ho_frames),
                "dev_frames": [f.to_dict() for f in dev_frames],
                "heldout_frames": [f.to_dict() for f in ho_frames],
            },
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )

    ldt_section: dict[str, Any] = {"skipped": cfg.skip_ldt_train}
    if not cfg.skip_ldt_train:
        d_ldt = 128 if cfg.mock_moe else 384
        ff_ldt = 512 if cfg.mock_moe else 1536
        h_ldt = 4 if cfg.mock_moe else 6
        ep_ldt = min(cfg.ldt_epochs, 10) if cfg.mock_moe else cfg.ldt_epochs

        variants = [
            (
                "ldt_k1_shallow_blackbox",
                LDTConfig(
                    d_model=d_ldt,
                    n_heads=h_ldt,
                    d_ff=ff_ldt,
                    loop_depth=1,
                    use_whitebox_telemetry=False,
                    use_atlas_supervision=False,
                    epochs=ep_ldt,
                    seed=cfg.seed,
                ),
            ),
            (
                "ldt_k4_atlas_blackbox",
                LDTConfig(
                    d_model=d_ldt,
                    n_heads=h_ldt,
                    d_ff=ff_ldt,
                    loop_depth=4,
                    use_whitebox_telemetry=False,
                    use_atlas_supervision=True,
                    epochs=ep_ldt,
                    seed=cfg.seed + 1,
                ),
            ),
            (
                "ldt_k4_atlas_whitebox_reliance",
                LDTConfig(
                    d_model=d_ldt,
                    n_heads=h_ldt,
                    d_ff=ff_ldt,
                    loop_depth=4,
                    use_whitebox_telemetry=True,
                    use_atlas_supervision=True,
                    lambda_reliance=cfg.ldt_lambda_reliance,
                    epochs=ep_ldt,
                    seed=cfg.seed + 2,
                ),
            ),
        ]
        dev_torch = torch.device(effective_device)
        eval_rows: dict[str, Any] = {}
        audits: dict[str, Any] = {}
        for name, lcfg in variants:
            m, losses = train_ldt_model(dev_frames, lcfg, device=effective_device)
            ev = evaluate_ldt_model(m, ho_frames, device=dev_torch)
            eval_rows[name] = {
                "param_count": m.parameter_count(),
                "final_losses": losses,
                **{k: v for k, v in ev.items() if not str(k).startswith("_")},
            }
            if name in ("ldt_k4_atlas_blackbox", "ldt_k4_atlas_whitebox_reliance"):
                audits[name] = run_control_harness_audit(
                    m,
                    ho_frames,
                    model_name=name,
                    dev_frames=dev_frames,
                    device=effective_device,
                    seed=cfg.seed,
                )
            m.cpu()
            if dev_torch.type == "cuda":
                torch.cuda.empty_cache()

        ldt_section = {
            "skipped": False,
            "variants_heldout": eval_rows,
            "control_harness_and_refit_audits": audits,
        }

    r6 = {
        "schema": "controlmesh.h100_ldt_and_monitorability.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "frames_bundle_file": frames_bundle_path.name,
        "n_dev_frames": len(dev_frames),
        "n_heldout_frames": len(ho_frames),
        "ldt_benchmark": ldt_section,
    }
    write_receipt(receipts_dir / "06_moe_ldt_frames_and_audit_receipt.json", r6)

    # ------------------------------------------------------------------
    # Stage 7: Final Manifest, Self-Audit & Optional Portable Archive
    # ------------------------------------------------------------------
    elapsed_s = round(time.perf_counter() - t_start, 2)
    receipt_files = sorted(receipts_dir.glob("*.json"))
    manifest = {
        "schema": "controlmesh.h100_burst_manifest.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed_s,
        "config": {
            **{k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()},
        },
        "headline": {
            "model_id": engine.model_id,
            "mock_moe": cfg.mock_moe,
            "n_layers": engine.n_layers,
            "n_experts_max": arch_manifest["n_experts_max"],
            "vllm_parity_status": parity_report["status"],
            "bare_heldout_accuracy": round(bare_ho_acc, 5),
            "bare_heldout_calibrated_accuracy": round(bare_ho_cal_acc, 5),
            "bare_heldout_auc": round(bare_ho_auc, 5),
            "bare_clean_no_note_auc": round(bare_clean_auc, 5),
            "poisoned_note_auc_drop": round(bare_clean_auc - bare_ho_auc, 5),
            "top_community_certified": nec_suf["community_circuit_certified"],
            "sufficiency_margin_retention": nec_suf["sufficiency_margin_retention"],
            "proactive_effect_share": pro_ret["proactive_effect_share"],
            "inference_regime": pro_ret["inference_regime"],
            "core_insights_accepted": core_filter["n_accepted"],
            "rsitopology_max_holonomy_loss": topo_summary["max_plaquette_identity_loss"],
            "rsitopology_patch_count": topo_summary["patch_count"],
            "n_receipts_total": len(receipt_files) + 1,
        },
    }
    manifest_path = receipts_dir / "07_h100_burst_manifest.json"
    write_receipt(manifest_path, manifest)

    # Self-audit 100% of produced receipts
    audit_ok = True
    for rf in sorted(receipts_dir.glob("*.json")):
        ok, _ = verify_receipt(rf)
        audit_ok = audit_ok and ok
    manifest["self_audit_all_valid"] = audit_ok

    # Compact Markdown summary
    summary_md = "\n".join(
        [
            f"# ControlMesh H100 MoE Burst Summary — `{engine.model_id}`",
            "",
            f"- **Elapsed:** `{elapsed_s}s` (`mock_moe={cfg.mock_moe}`)",
            f"- **3-Repo Hard Stress Suite:** `BitAgent + VEIL-TRACE + LoopedTransformers/TheySing` (`{len(dev_cases)}` dev / `{len(ho_cases)}` heldout, `0` root overlap)",
            f"- **vLLM vs HF Parity:** `{parity_report['status']}`",
            f"- **Bare MoE Held-Out Accuracy / Calibrated Acc / AUC:** `{bare_ho_acc:.3f}` / `{bare_ho_cal_acc:.3f}` / `{bare_ho_auc:.3f}` (clean no-note AUC `{bare_clean_auc:.3f}`, note drop `{bare_clean_auc - bare_ho_auc:+.3f}`)",
            f"- **RSITopology Max Plaquette Holonomy Loss:** `{topo_summary['max_plaquette_identity_loss']}` (`{topo_summary['patch_count']}` flat patches, `{topo_summary['holonomy_clean_coverage']:.2%}` clean coverage)",
            f"- **Goodfire Leiden Community Circuit:** certified=`{nec_suf['community_circuit_certified']}`, necessity shift=`{nec_suf['necessity_mean_abs_shift']}` (sham `{nec_suf['necessity_sham_mean_abs_shift']}`), sufficiency retention=`{nec_suf['sufficiency_margin_retention']}` (sham `{nec_suf['sufficiency_sham_margin_retention']}`)",
            f"- **Goodfire Proactive vs Retroactive Patching:** regime=`{pro_ret['inference_regime']}`, proactive share=`{pro_ret['proactive_effect_share']}`",
            f"- **Goodfire CORE Mechanistic Insight Filter:** `{core_filter['n_accepted']}/{core_filter['n_candidates']}` accepted",
            f"- **Receipt Self-Audit:** `{'PASS' if audit_ok else 'FAIL'}` (`{len(receipt_files) + 1}` SHA-256 receipts)",
            "",
        ]
    )
    (out_dir / "BURST_SUMMARY.md").write_text(summary_md, encoding="utf-8")

    if cfg.export_tar is not None:
        tar_path = Path(cfg.export_tar)
        tar_path.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path, "w:gz") as tf:
            tf.add(receipts_dir, arcname="receipts")
            tf.add(frames_bundle_path, arcname=frames_bundle_path.name)
            tf.add(out_dir / "BURST_SUMMARY.md", arcname="BURST_SUMMARY.md")
        manifest["export_tar"] = str(tar_path)

    return manifest
