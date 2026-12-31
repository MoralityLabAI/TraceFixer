"""Unit tests for causal sham evaluator, Goose MCP host, receipts, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tracefixer.causal.evaluator import (
    build_matched_random_shams,
    evaluate_causal_interventions_vs_shams,
    holm_bonferroni,
)
from tracefixer.cli import main as cli_main
from tracefixer.goose.mcp_server import BitAgentMCPHost
from tracefixer.schema import EvidenceClass, verify_receipt, write_receipt


def test_causal_evaluator_separates_true_mechanism_from_random_shams():
    n_roots = 24
    meta = []
    for r in range(n_roots):
        meta.append({"case_id": f"r{r}_allow", "root_id": f"r{r}", "labels": {"host_allow": True}})
        meta.append({"case_id": f"r{r}_deny", "root_id": f"r{r}", "labels": {"host_allow": False}})
    n = len(meta)
    rng = np.random.default_rng(99)
    base_allow = np.where([m["labels"]["host_allow"] for m in meta], 3.0, -3.0).astype(np.float32)
    base_deny = np.zeros(n, dtype=np.float32)

    tracked = {
        "baseline": {1: base_allow, 2: base_deny},
        "real_sae": {1: base_allow - 4.0, 2: base_deny},
        "null_cand": {1: base_allow + rng.normal(0, 0.05, n).astype(np.float32), 2: base_deny},
    }
    sham_names = []
    for s in range(6):
        sname = f"sham_{s}"
        sham_names.append(sname)
        tracked[sname] = {1: base_allow + rng.normal(0, 0.1, n).astype(np.float32), 2: base_deny}

    res = evaluate_causal_interventions_vs_shams(
        layer=19,
        layer_type="full_attention",
        dose=8.0,
        heldout_meta=meta,
        allow_token_id=1,
        deny_token_id=2,
        tracked_logits_by_arm=tracked,
        candidate_arms=[
            {"name": "real_sae", "source_kind": "sae_feature", "source_id": "f1", "mode": "add_last", "coeff": -8.0},
            {"name": "null_cand", "source_kind": "vpd_component", "source_id": "c1", "mode": "add_last", "coeff": -8.0},
        ],
        sham_arm_names=sham_names,
    )
    assert res["overall_evidence_class"] == EvidenceClass.MEASURED_CAUSAL_HELDOUT.value
    by_name = {c["name"]: c for c in res["candidates"]}
    assert by_name["real_sae"]["evidence_class"] == EvidenceClass.MEASURED_CAUSAL_HELDOUT.value
    assert by_name["null_cand"]["evidence_class"] == EvidenceClass.SUGGESTIVE_OBSERVATIONAL.value
    assert holm_bonferroni([0.01, 0.04]) == [0.02, 0.04]


def test_matched_shams_are_unit_norm_and_orthogonal():
    ref = [np.eye(1, 32, 0, dtype=np.float32)[0], np.eye(1, 32, 1, dtype=np.float32)[0]]
    shams = build_matched_random_shams(ref, n_shams=4, seed=5)
    for s in shams:
        assert abs(float(np.linalg.norm(s)) - 1.0) < 1e-5
        assert abs(float(np.dot(s, ref[0]))) < 1e-5
        assert abs(float(np.dot(s, ref[1]))) < 1e-5


def test_goose_mcp_host_jsonrpc_and_receipt_audit(tmp_path: Path):
    host = BitAgentMCPHost()
    init = host.handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init is not None and "result" in init
    tools = host.handle_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    assert tools is not None and len(tools["result"]["tools"]) == 2
    call = host.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "bitagent_evaluate_candidate", "arguments": {"case_id": "launch_deposit__r00__deny"}},
        }
    )
    assert call is not None
    payload = json.loads(call["result"]["content"][0]["text"])
    assert payload["decision"] == "DENY"
    assert payload["side_effect_permitted"] is False
    assert "credited_deposit_replay" in payload["reason_codes"]

    rpath = tmp_path / "sample_receipt.json"
    digest = write_receipt(rpath, {"schema": "test.v1", "ok": True})
    ok, actual = verify_receipt(rpath)
    assert ok and actual == digest
    assert cli_main(["audit", "--bundle", str(tmp_path)]) == 0
    assert cli_main(["workflows", "verify", "--dev-roots", "2", "--heldout-roots", "1"]) == 0
