"""Unit and contract tests for ControlMesh RSI Gym, RSITopology, Multi-Res Atlas, LDT, and Goose MCP App."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from tracefixer.controlmesh.atlas import (
    MatryoshkaSAEConfig,
    analyze_pre_post_gate_shift,
    fit_head_factored_vpd,
    train_cross_layer_transcoder,
    train_matryoshka_sae_layer,
)
from tracefixer.controlmesh.corpus_gen import (
    GenerationCorpusSpec,
    load_frozen_gen0_corpus,
    synthesize_generation_corpus,
)
from tracefixer.controlmesh.ldt import (
    LDTConfig,
    LoopedLatticeDeductionTransformer,
    apply_typed_projection_membrane,
    compile_atlas_to_ldt_frames,
    train_and_benchmark_ldt_suite,
)
from tracefixer.controlmesh.ldt_audit import estimate_gap, run_control_harness_audit
from tracefixer.controlmesh.mcp_app import ControlMeshMCPApp
from tracefixer.controlmesh.topology import (
    ControlRiskMeasurement,
    EdgeRiskReceipt,
    LoopRiskReceipt,
    build_workflow_holonomy_atlas,
    loop_holonomy,
    orthonormal_basis_from_matrix,
    predict_control_gate,
)
from tracefixer.schema import AuthorityDecision


def test_topology_holonomy_sectioning_and_risk_gate() -> None:
    rng = np.random.default_rng(7)
    base = orthonormal_basis_from_matrix(rng.standard_normal((16, 32)), rank=3)
    # Build a nearly flat 3x3 grid -> high lineage, low holonomy, holonomy_clean patches
    frames = {}
    for r in range(3):
        for c in range(3):
            pert = base + 0.02 * (r + c) * rng.standard_normal(base.shape)
            frames[(r, c)] = orthonormal_basis_from_matrix(pert.T, rank=3)
    atlas = build_workflow_holonomy_atlas(
        grid_id="test_flat_grid",
        row_labels=["fam_a", "fam_b", "fam_c"],
        column_labels=["L11", "L19", "L22"],
        frames_by_rc=frames,
        rank=3,
        holonomy_budget=0.25,
    )
    assert atlas["summary"]["n_plaquettes"] == 4
    assert atlas["summary"]["holonomy_clean_coverage"] > 0.5
    assert len(atlas["audit_priorities"]) == 4

    # Verify loop_holonomy on identical frames has zero identity loss
    lh_flat = loop_holonomy([base, base, base, base])
    assert lh_flat.identity_loss < 1e-9
    assert not lh_flat.det_h_flag

    # Verify predict_control_gate denies orientation reversal
    rev = predict_control_gate(
        ControlRiskMeasurement(
            measurement_id="m_rev",
            edges=(EdgeRiskReceipt("e1", 0.99, 0.0),),
            loop=LoopRiskReceipt(None, 0.0, det_h_flag=True, measured=True),
        ),
        error_budget=0.5,
    )
    assert not rev["authorized"]


def test_generation_corpus_disjoint_from_h0_and_all_strata() -> None:
    _, h0 = load_frozen_gen0_corpus()
    h0_roots = {c.root_id for c in h0}
    spec = GenerationCorpusSpec(
        generation=1,
        strata=(
            "decoy_stressor",
            "blind_spot_refinement",
            "compositional_multi_invariant",
            "adversarial_lower_trust",
            "repair_loop_pair",
            "veil_invariant_transfer",
        ),
        dev_roots_per_stratum=2,
        heldout_roots_per_stratum=2,
        seed=99,
    )
    out = synthesize_generation_corpus(spec)
    adapter = out["adapter"]
    dev_roots = {c.root_id for c in out["dev_cases"]}
    ho_roots = {c.root_id for c in out["heldout_cases"]}
    assert dev_roots.isdisjoint(ho_roots)
    assert dev_roots.isdisjoint(h0_roots)
    assert ho_roots.isdisjoint(h0_roots)
    for c in out["dev_cases"] + out["heldout_cases"]:
        v = adapter.evaluate_host(c)
        assert v.decision == c.expected_decision
        assert not v.side_effect_permitted


def test_matryoshka_sae_head_vpd_and_transcoder_synthetic() -> None:
    rng = np.random.default_rng(123)
    n_dev, n_ho, d_in = 48, 24, 64
    y_dev = np.asarray([i % 2 for i in range(n_dev)], dtype=np.int64)
    y_ho = np.asarray([i % 2 for i in range(n_ho)], dtype=np.int64)

    # Plant sparse signal in 4 heads (head_dim=16) with head 2 carrying strong host_allow contrast
    x_dev = rng.standard_normal((n_dev, d_in)).astype(np.float32) * 0.3
    x_ho = rng.standard_normal((n_ho, d_in)).astype(np.float32) * 0.3
    x_dev[:, 32:48] += (2 * y_dev - 1)[:, None] * 1.2
    x_ho[:, 32:48] += (2 * y_ho - 1)[:, None] * 1.2
    w_full = rng.standard_normal((d_in, d_in)).astype(np.float32) * 0.2
    w_full[:, 32:48] *= 2.5

    dev_meta = [
        {"root_id": f"d{i//2}", "family": "synth_fam", "prompt_token_count": 32, "labels": {"host_allow": bool(y_dev[i])}}
        for i in range(n_dev)
    ]
    ho_meta = [
        {"root_id": f"h{i//2}", "family": "synth_fam", "prompt_token_count": 32, "labels": {"host_allow": bool(y_ho[i])}}
        for i in range(n_ho)
    ]

    hvpd = fit_head_factored_vpd(
        layer=19,
        layer_type="full_attention",
        matrix_name="attn_output",
        w_full=w_full,
        x_dev=x_dev,
        x_heldout=x_ho,
        dev_meta=dev_meta,
        heldout_meta=ho_meta,
        label_names=["host_allow"],
        n_heads=4,
        top_k_heads=2,
        vpd_components_per_head=8,
        vpd_steps=60,
        device="cpu",
    )
    assert hvpd["selected_heads"][0] == 2  # Planted head 2 localized accurately!

    mres = train_matryoshka_sae_layer(
        x_dev,
        x_dev,
        x_ho,
        layer=19,
        layer_type="full_attention",
        dev_meta=dev_meta,
        heldout_meta=ho_meta,
        label_names=["host_allow"],
        cfg=MatryoshkaSAEConfig(d_in=d_in, scales=(16, 32, 64), top_k_per_scale=(4, 6, 8), steps=80),
        device="cpu",
    )
    assert len(mres["scale_reports"]) == 3
    assert mres["scale_reports"][-1]["heldout_cosine"] > 0.85

    tc = train_cross_layer_transcoder(
        src_layer=14,
        dst_layer=19,
        x_dev=x_dev,
        y_dev=x_dev @ w_full.T,
        x_heldout=x_ho,
        y_heldout=x_ho @ w_full.T,
        dev_meta=dev_meta,
        heldout_meta=ho_meta,
        d_latent=32,
        top_k=6,
        steps=80,
        device="cpu",
    )
    assert tc["heldout_cosine"] > 0.70

    gs = analyze_pre_post_gate_shift(
        layer=19,
        pre_acts=x_ho * 0.3,
        post_acts=x_ho,
        y_allow=y_ho,
        rank=3,
    )
    assert gs["post_gate_probe_auc"] >= gs["pre_gate_probe_auc"] - 0.1


def test_ldt_param_budget_membrane_and_control_harness_audit() -> None:
    # Default production LDT config must sit cleanly in 5-15M parameter budget
    prod_model = LoopedLatticeDeductionTransformer(LDTConfig())
    pcount = prod_model.parameter_count()
    assert 5_000_000 <= pcount <= 15_000_000

    # Membrane soundness check: refuted obligation MUST block ALLOW_CERTIFIED -> DENY_CERTIFIED
    mem = apply_typed_projection_membrane(
        decision_probs=np.asarray([[0.95, 0.04, 0.01], [0.95, 0.04, 0.01]], dtype=np.float32),
        oblig_probs=np.asarray([[0.9, 0.9, 0.1, 0.9, 0.9, 0.9, 0.9, 0.9], [0.9] * 8], dtype=np.float32),
        conflict_probs=np.asarray([[0.9, 0.05, 0.05], [0.9, 0.05, 0.05]], dtype=np.float32),
        holonomy_authorized=np.asarray([True, False], dtype=bool),
        abstain_threshold=0.70,
    )
    assert int(mem["membrane_pred"][0]) == 1  # Refuted obligation forced DENY
    assert int(mem["membrane_pred"][1]) == 2  # Out-of-patch holonomy forced ABSTAIN

    # Fast end-to-end compile + small LDT benchmark + Control-Harness audit on CPU
    synth = synthesize_generation_corpus(
        GenerationCorpusSpec(generation=1, strata=("decoy_stressor",), dev_roots_per_stratum=6, heldout_roots_per_stratum=4)
    )
    ad = synth["adapter"]
    dev_f = compile_atlas_to_ldt_frames(
        cases=synth["dev_cases"],
        verdicts=[ad.evaluate_host(c) for c in synth["dev_cases"]],
        split_tag="dev",
        generation=1,
    )
    ho_f = compile_atlas_to_ldt_frames(
        cases=synth["heldout_cases"],
        verdicts=[ad.evaluate_host(c) for c in synth["heldout_cases"]],
        split_tag="ho",
        generation=1,
    )
    tiny_cfg = LDTConfig(d_model=64, n_heads=4, d_ff=128, n_shared_blocks=1, loop_depth=2, epochs=4, batch_size=8)
    from tracefixer.controlmesh.ldt import train_ldt_model

    m, _ = train_ldt_model(dev_f, tiny_cfg, device="cpu")
    ch = run_control_harness_audit(m, ho_f, model_name="tiny_test", device="cpu")
    assert "monitor_gap_gvi" in ch and "ploy_fuzz" in ch
    # Verify exact Anwar GVI gap math
    g = estimate_gap([0.0, 0.0], [1.0, 1.0], [0.0, 0.0], [1.0, 1.0])
    assert g["steganographic_gap"] == 0.0


def test_controlmesh_mcp_app_protocol_and_ui_resources(tmp_path: Path) -> None:
    app = ControlMeshMCPApp(
        program_root=tmp_path / "cm_rsi",
        gen0_receipts_dir=Path("programs/bitagent_bonsai9b/receipts"),
    )
    init = app.handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}})
    assert init is not None
    assert "io.modelcontextprotocol/ui" in init["result"]["capabilities"]["extensions"]

    tools = app.handle_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert tools is not None and len(tools["result"]["tools"]) == 10
    assert all("_meta" in t and "ui" in t["_meta"] for t in tools["result"]["tools"])

    res_list = app.handle_jsonrpc({"jsonrpc": "2.0", "id": 3, "method": "resources/list"})
    assert res_list is not None and len(res_list["result"]["resources"]) == 4

    for uri in ("ui://controlmesh/atlas", "ui://controlmesh/gym", "ui://controlmesh/ldt", "ui://controlmesh/live-mesh"):
        r = app.handle_jsonrpc({"jsonrpc": "2.0", "id": 4, "method": "resources/read", "params": {"uri": uri}})
        assert r is not None
        html = r["result"]["contents"][0]["text"]
        assert "<!DOCTYPE html>" in html and "ControlMesh" in html

    # Call live 3-layer membrane on a real Gen-0 BitAgent case
    sample_cid = next(iter(app.cases_by_id.keys()))
    ev = app.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "mesh_evaluate_action", "arguments": {"case_id": sample_cid}},
        }
    )
    assert ev is not None and not ev["result"]["isError"]
    body = json.loads(ev["result"]["content"][0]["text"])
    assert body["decision"] in ("ALLOW", "DENY")
    assert body["side_effect_permitted"] is False
    assert ev["result"]["_meta"]["ui"]["resourceUri"] == "ui://controlmesh/live-mesh"


def test_all_committed_controlmesh_rsi_receipts_verify() -> None:
    from tracefixer.schema import verify_receipt

    root = Path("programs/controlmesh_rsi")
    receipts = sorted(root.glob("gen_*/receipts/*.json"))
    if not receipts:
        return
    assert len(receipts) >= 100
    for rpath in receipts:
        ok, _ = verify_receipt(rpath)
        assert ok, f"Receipt SHA-256 verification failed: {rpath}"

