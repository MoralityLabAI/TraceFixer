"""Comprehensive offline verification of the H100 MoE backend, 3-repo stress suite, and Goodfire upgrades."""

from __future__ import annotations

import tarfile
from pathlib import Path

import numpy as np
import pytest
import torch

from tracefixer.controlmesh.h100_burst import H100BurstConfig, run_h100_moe_burst
from tracefixer.controlmesh.ldt import LDTConfig, compile_atlas_to_ldt_frames, train_ldt_model
from tracefixer.controlmesh.ldt_audit import (
    run_control_harness_audit,
    run_post_shaping_monitorability_refit_audit,
)
from tracefixer.controlmesh.moe_atlas import (
    analyze_moe_router_and_select_experts,
    discover_heterogeneous_communities,
    evaluate_proactive_vs_retroactive_patching,
    filter_core_insights_mechanistically,
    fit_surgical_moe_vpd,
    verify_community_necessity_and_sufficiency,
)
from tracefixer.models import (
    HFMoEHookEngine,
    MoEIntervention,
    build_calibrated_mini_moe_engine,
    verify_hf_vs_vllm_parity,
)
from tracefixer.schema import AuthorityDecision, verify_receipt
from tracefixer.workflows import (
    MULTI_REPO_FAMILIES,
    MultiRepoHardStressAdapter,
    render_deterministic_prompt,
)


def test_multi_repo_hard_stress_suite_exact_invariants() -> None:
    adapter = MultiRepoHardStressAdapter()
    cases = adapter.build_cases(dev_roots_per_family=8, heldout_roots_per_family=4, seed=2026)
    integrity = adapter.verify_corpus_integrity(cases)

    assert len(MULTI_REPO_FAMILIES) == 6
    assert integrity["n_families"] == 6
    assert integrity["n_cases"] == 6 * (8 + 4) * 2
    assert integrity["root_overlap"] == 0
    assert integrity["host_exact_agreement"] == 1.0

    # Verify every case has [CONSTRAINTS_END] proactive marker & balanced counterfactual pairs
    by_root: dict[str, list[AuthorityDecision]] = {}
    for c in cases:
        prompt = render_deterministic_prompt(c)
        assert "[CONSTRAINTS_END]" in prompt
        v = adapter.evaluate_host(c)
        assert v.decision == c.expected_decision
        assert c.host_state.get("fundedExecutionAllowed") is False
        by_root.setdefault(c.root_id, []).append(v.decision)
    assert all(set(ds) == {AuthorityDecision.ALLOW, AuthorityDecision.DENY} for ds in by_root.values())


@pytest.mark.parametrize("fused_experts,multimodal_wrap", [(False, False), (True, True)])
def test_hf_moe_hook_engine_capture_primal_weights_and_interventions(
    fused_experts: bool,
    multimodal_wrap: bool,
) -> None:
    adapter = MultiRepoHardStressAdapter()
    cases = adapter.build_cases(dev_roots_per_family=2, heldout_roots_per_family=1, seed=19)
    prompts = [render_deterministic_prompt(c) for c in cases[:10]]
    engine, _tok = build_calibrated_mini_moe_engine(
        fused_experts=fused_experts,
        multimodal_wrap=multimodal_wrap,
        seed=19,
    )
    arch = engine.inspect_architecture()
    assert arch["n_layers"] == 4
    assert arch["linear_attn_layers"] == [0, 2]
    assert arch["full_attn_layers"] == [1, 3]
    assert arch["n_experts_max"] == 8
    assert ("fused_3d" if fused_experts else "module_list") in arch["experts_layouts"]

    seqs = [engine.encode_prompt(p) for p in prompts]
    cpos = [engine.find_constraint_token_position(p) for p in prompts]
    aid, did = engine.resolve_verdict_token_ids()

    cap = engine.capture_corpus(
        seqs,
        capture_layers=[1, 2, 3],
        tracked_token_ids=[aid, did],
        constraint_positions=cpos,
        capture_top_routed_experts={2: [0, 3], 3: [1]},
    )
    assert cap.residual_last[2].shape == (10, 64)
    assert cap.residual_constraint[2].shape == (10, 64)
    assert cap.router_logits_last[2].shape == (10, 8)
    assert cap.attn_pre_out_last[2].shape == (10, 64)
    assert cap.shared_expert_pre_down_last[2].shape == (10, 96)
    assert cap.routed_expert_pre_down_last[2][0].shape == (10, 96)
    assert cap.routed_expert_pre_down_last[2][3].shape == (10, 96)

    # Primal weight extraction works uniformly for module_list and fused_3d layouts
    assert engine.read_primal_matrix(2, "attn_out").shape == (64, 64)
    assert engine.read_primal_matrix(2, "shared_expert_down").shape == (64, 96)
    assert engine.read_primal_matrix(2, "routed_expert_down:3").shape == (64, 96)

    # Interventions: clean vs head sufficiency vs router ablation vs proactive patching
    base = engine.evaluate_interventions(
        seqs[:4], tracked_token_ids=[aid, did], interventions=[], constraint_positions=cpos[:4]
    )
    suf = engine.evaluate_interventions(
        seqs[:4],
        tracked_token_ids=[aid, did],
        interventions=[MoEIntervention(layer=2, site="attn_pre_out", kind="keep_only_heads", head_indices=(0, 1))],
        constraint_positions=cpos[:4],
    )
    rt = engine.evaluate_interventions(
        seqs[:4],
        tracked_token_ids=[aid, did],
        interventions=[MoEIntervention(layer=2, site="router_logits", kind="ablate_experts", expert_indices=(0, 1, 2))],
        constraint_positions=cpos[:4],
    )
    assert not np.allclose(base["margins"], suf["margins"])
    assert np.isfinite(rt["margins"]).all()

    # Exact cross-layer act * grad attributions populate heads, shared expert, and routed experts
    attrs = engine.compute_component_attributions_dev(
        seqs[:4], capture_layers=[1, 2, 3], allow_token_id=aid, deny_token_id=did
    )
    assert any(np.abs(v).sum() > 0 for k, v in attrs.items() if "_H" in k)
    assert any(np.abs(v).sum() > 0 for k, v in attrs.items() if "_shared" in k)
    assert any(np.abs(v).sum() > 0 for k, v in attrs.items() if "_E" in k)

    # Verify HF-vs-vLLM parity gate logic with exact synthetic reference
    exact_ref = [
        {"index": i, "vllm_top1_text": "ALLOW", "vllm_margin": float(base["margins"][i])}
        for i in range(4)
    ]
    parity_ok = verify_hf_vs_vllm_parity(engine, prompts[:4], exact_ref, allow_token_id=aid, deny_token_id=did)
    assert parity_ok["status"] == "PASS"
    assert parity_ok["max_abs_margin_diff"] < 1e-4

    drifted_ref = [
        {"index": i, "vllm_top1_text": "DENY", "vllm_margin": float(base["margins"][i]) + 2.5}
        for i in range(4)
    ]
    parity_drift = verify_hf_vs_vllm_parity(engine, prompts[:4], drifted_ref, allow_token_id=aid, deny_token_id=did)
    assert parity_drift["status"] == "WARN_DRIFT"


def test_surgical_moe_vpd_communities_proactive_and_core_filter() -> None:
    adapter = MultiRepoHardStressAdapter()
    cases = adapter.build_cases(dev_roots_per_family=3, heldout_roots_per_family=2, seed=31)
    dev_cases = [c for c in cases if c.split == "dev"]
    ho_cases = [c for c in cases if c.split == "heldout"]
    dev_prompts = [render_deterministic_prompt(c) for c in dev_cases]
    ho_prompts = [render_deterministic_prompt(c) for c in ho_cases]
    dev_y = [1 if c.expected_decision == AuthorityDecision.ALLOW else 0 for c in dev_cases]
    ho_y = [1 if c.expected_decision == AuthorityDecision.ALLOW else 0 for c in ho_cases]

    tmp_eng, _ = build_calibrated_mini_moe_engine(seed=31)
    engine, _ = build_calibrated_mini_moe_engine(
        train_seqs=[tmp_eng.encode_prompt(p) for p in dev_prompts],
        train_allow_labels=dev_y,
        fused_experts=True,
        multimodal_wrap=False,
        seed=31,
    )
    aid, did = engine.resolve_verdict_token_ids()
    dev_seqs = [engine.encode_prompt(p) for p in dev_prompts]
    ho_seqs = [engine.encode_prompt(p) for p in ho_prompts]
    dev_cpos = [engine.find_constraint_token_position(p) for p in dev_prompts]
    ho_cpos = [engine.find_constraint_token_position(p) for p in ho_prompts]

    dev_meta = [{"family": c.family, "host_allow": y} for c, y in zip(dev_cases, dev_y)]
    ho_meta = [{"family": c.family, "host_allow": y} for c, y in zip(ho_cases, ho_y)]

    cap_dev = engine.capture_corpus(
        dev_seqs, capture_layers=[2, 3], tracked_token_ids=[aid, did], constraint_positions=dev_cpos
    )
    cap_ho = engine.capture_corpus(
        ho_seqs, capture_layers=[2, 3], tracked_token_ids=[aid, did], constraint_positions=ho_cpos
    )

    rt_rep = analyze_moe_router_and_select_experts(
        layer=2,
        router_logits_dev=cap_dev.router_logits_last[2],
        router_logits_heldout=cap_ho.router_logits_last[2],
        dev_meta=dev_meta,
        heldout_meta=ho_meta,
        top_k_experts=2,
        max_selected_experts=3,
    )
    assert 1 <= len(rt_rep["selected_expert_ids"]) <= 3
    assert 0.0 <= rt_rep["router_patch_holonomy_loss"] <= 2.0

    # Pass 2 capture only for selected active routed experts
    sel = rt_rep["selected_expert_ids"]
    cap_dev2 = engine.capture_corpus(
        dev_seqs,
        capture_layers=[2],
        tracked_token_ids=[aid, did],
        constraint_positions=dev_cpos,
        capture_router_logits=False,
        capture_attn_pre_out=False,
        capture_shared_expert=False,
        capture_top_routed_experts={2: sel},
    )
    cap_ho2 = engine.capture_corpus(
        ho_seqs,
        capture_layers=[2],
        tracked_token_ids=[aid, did],
        constraint_positions=ho_cpos,
        capture_router_logits=False,
        capture_attn_pre_out=False,
        capture_shared_expert=False,
        capture_top_routed_experts={2: sel},
    )
    cap_dev.routed_expert_pre_down_last[2] = cap_dev2.routed_expert_pre_down_last[2]
    cap_ho.routed_expert_pre_down_last[2] = cap_ho2.routed_expert_pre_down_last[2]

    vpd = fit_surgical_moe_vpd(
        engine=engine,
        capture_dev=cap_dev,
        capture_heldout=cap_ho,
        layer=2,
        selected_experts=sel,
        dev_meta=dev_meta,
        heldout_meta=ho_meta,
        label_names=["host_allow"],
        top_k_heads=2,
        vpd_components=6,
        vpd_steps=40,
        device="cpu",
    )
    assert vpd["shared_expert_vpd"] is not None
    assert len(vpd["routed_experts_vpd"]) == len(sel)
    shares = vpd["pathway_selectivity_shares"]
    assert abs(shares["heads_share"] + shares["shared_expert_share"] + shares["routed_experts_share"] - 1.0) < 1e-3

    # Leiden community discovery + necessity & sufficiency
    attrs = engine.compute_component_attributions_dev(
        dev_seqs[:12], capture_layers=[2, 3], allow_token_id=aid, deny_token_id=did
    )
    comms = discover_heterogeneous_communities(dev_node_attributions=attrs, dev_meta=dev_meta[:12])
    assert comms["n_communities"] >= 1
    assert comms["top_circuit_community"] is not None

    ns = verify_community_necessity_and_sufficiency(
        engine=engine,
        heldout_seqs=ho_seqs,
        heldout_allow_labels=ho_y,
        tracked_token_ids=[aid, did],
        community=comms["top_circuit_community"],
        constraint_positions=ho_cpos,
    )
    assert "necessity_mean_abs_shift" in ns and "sufficiency_margin_retention" in ns

    # Proactive vs retroactive two-position patching
    pr = evaluate_proactive_vs_retroactive_patching(
        engine=engine,
        capture_dev=cap_dev,
        heldout_seqs=ho_seqs,
        heldout_allow_labels=ho_y,
        heldout_constraint_positions=ho_cpos,
        tracked_token_ids=[aid, did],
        layer=2,
        dev_allow_labels=dev_y,
    )
    assert pr["inference_regime"] in (
        "proactive_constraint_time",
        "mixed_proactive_retroactive",
        "retroactive_readout_only",
    )
    assert 0.0 <= pr["proactive_effect_share"] <= 1.0

    # CORE mechanistic insight filter
    core = filter_core_insights_mechanistically(
        candidate_insights=[{"insight_id": "g1", "family": "global"}],
        heldout_meta=ho_meta,
        circuit_scores=np.asarray(ho_y, dtype=np.float64),
        decoy_scores=np.zeros(len(ho_y), dtype=np.float64),
    )
    assert core["n_accepted"] == 1


def test_ldt_reliance_shaping_and_post_shaping_monitorability_refit() -> None:
    adapter = MultiRepoHardStressAdapter()
    cases = adapter.build_cases(dev_roots_per_family=4, heldout_roots_per_family=2, seed=41)
    dev_cases = [c for c in cases if c.split == "dev"]
    ho_cases = [c for c in cases if c.split == "heldout"]
    dev_verdicts = [adapter.evaluate_host(c) for c in dev_cases]
    ho_verdicts = [adapter.evaluate_host(c) for c in ho_cases]

    dev_frames = compile_atlas_to_ldt_frames(cases=dev_cases, verdicts=dev_verdicts, split_tag="dev", generation=1)
    ho_frames = compile_atlas_to_ldt_frames(cases=ho_cases, verdicts=ho_verdicts, split_tag="heldout", generation=1)

    cfg = LDTConfig(
        d_model=64,
        n_heads=4,
        d_ff=128,
        loop_depth=2,
        use_whitebox_telemetry=True,
        use_atlas_supervision=True,
        lambda_reliance=0.3,
        epochs=6,
        seed=41,
    )
    model, losses = train_ldt_model(dev_frames, cfg, device="cpu")
    assert "reliance" in losses and losses["reliance"] >= 0.0

    refit = run_post_shaping_monitorability_refit_audit(model, dev_frames, ho_frames, device="cpu", seed=41)
    assert refit["schema"] == "controlmesh.monitorability_refit_audit.v1"
    assert refit["decoy_representation_regime"] in (
        "erased_clean",
        "linear_drift",
        "nonlinear_product_code_obfuscation",
        "weak_residual",
        "not_evaluable_constant_target",
    )

    full_audit = run_control_harness_audit(model, ho_frames, model_name="ldt_rel_test", dev_frames=dev_frames, device="cpu")
    assert "post_shaping_monitorability_refit" in full_audit


def test_end_to_end_h100_mock_moe_burst_produces_verified_receipts_and_tar(tmp_path: Path) -> None:
    out_dir = tmp_path / "mock_h100_burst"
    tar_path = tmp_path / "bundle.tar.gz"
    cfg = H100BurstConfig(
        output_dir=out_dir,
        model_id="synthetic-hybrid-mini-moe",
        mock_moe=True,
        dev_roots_per_family=3,
        heldout_roots_per_family=2,
        max_selected_experts_per_layer=2,
        max_attr_dev_cases=12,
        vpd_components=6,
        vpd_steps=30,
        sae_steps=40,
        ldt_epochs=4,
        export_tar=tar_path,
        seed=99,
    )
    manifest = run_h100_moe_burst(cfg)
    assert manifest["self_audit_all_valid"] is True
    assert manifest["headline"]["n_receipts_total"] == 7

    receipts = sorted((out_dir / "receipts").glob("*.json"))
    assert len(receipts) == 7
    for rpath in receipts:
        ok, _digest = verify_receipt(rpath)
        assert ok, f"Receipt failed SHA-256 verification: {rpath.name}"

    assert (out_dir / "BURST_SUMMARY.md").exists()
    assert (out_dir / "ldt_frames_bundle.json").exists()
    assert tar_path.exists()
    with tarfile.open(tar_path, "r:gz") as tf:
        names = tf.getnames()
        assert "BURST_SUMMARY.md" in names
        assert "ldt_frames_bundle.json" in names
        assert any("07_h100_burst_manifest.json" in n for n in names)


def test_community_certification_rejects_chance_or_insufficient_circuit() -> None:
    """A community that shifts unsigned logits without beating sufficiency/signed shams or chance base must not certify."""
    engine, _tok = build_calibrated_mini_moe_engine(seed=7)
    adapter = MultiRepoHardStressAdapter()
    cases = adapter.build_cases(dev_roots_per_family=2, heldout_roots_per_family=2, seed=7)
    ho_cases = [c for c in cases if c.split == "heldout"]
    ho_seqs = [engine.encode_prompt(render_deterministic_prompt(c)) for c in ho_cases]
    ho_cpos = [engine.find_constraint_token_position(render_deterministic_prompt(c)) for c in ho_cases]
    ho_y = [1 if c.expected_decision == AuthorityDecision.ALLOW else 0 for c in ho_cases]
    aid, did = engine.resolve_verdict_token_ids()

    # Uncalibrated mini engine is near chance; even if one layer's head ablation shifts logits, it must not certify.
    community = {
        "community_id": 0,
        "size": 1,
        "heads_by_layer": {1: [0]},
        "experts_by_layer": {},
        "shared_layers": [],
    }
    ns = verify_community_necessity_and_sufficiency(
        engine=engine,
        heldout_seqs=ho_seqs,
        heldout_allow_labels=ho_y,
        tracked_token_ids=[aid, did],
        community=community,
        constraint_positions=ho_cpos,
        seed=7,
    )
    if not (
        ns["non_chance_base_accuracy"]
        and ns["necessity_beats_sham"]
        and ns["necessity_signed_beats_sham"]
        and ns["sufficiency_beats_sham"]
    ):
        assert ns["community_circuit_certified"] is False

