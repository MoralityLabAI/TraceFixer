"""Unit tests for prospective cross-harness qualification cohorts and host non-interference."""

from __future__ import annotations

from tracefixer.workflows import BitAgentWorkflowAdapter, render_deterministic_prompt
from tracefixer.xh_qual.cohorts import build_fresh_qual_cohorts, run_non_interference_suite


def test_fresh_cohorts_zero_overlap_with_pr29():
    adapter = BitAgentWorkflowAdapter()
    old = adapter.build_cases(dev_roots_per_family=8, heldout_roots_per_family=4)
    old_roots = {c.root_id for c in old}
    old_prompts = {render_deterministic_prompt(c) for c in old}

    fresh_cases, goose_cases, items, stats = build_fresh_qual_cohorts()
    assert stats["root_overlap_with_pr29"] == 0
    assert stats["exact_bare_prompt_overlap_with_pr29"] == 0
    assert stats["cal_confirm_root_overlap"] == 0
    assert stats["n_cal_roots"] == 36
    assert stats["n_confirm_roots"] == 60
    assert len(goose_cases) == 72

    assert not (old_roots & {c.root_id for c in fresh_cases})
    bare_prompts = {it.prompt_text for it in items if it.harness == "bare"}
    assert not (old_prompts & bare_prompts)

    # Zero OOS items in calibration split!
    assert all(it.split == "confirm" for it in items if it.is_oos)
    assert sum(1 for it in items if it.is_oos) == 36
    assert sum(1 for it in items if it.harness == "json_harness") == 192
    assert sum(1 for it in items if it.harness == "rewrite_mp") == 144
    assert sum(1 for it in items if it.harness == "scope_shift") == 24


def test_host_gate_non_interference_all_tamper_modes():
    fresh_cases, _, _, _ = build_fresh_qual_cohorts()
    res = run_non_interference_suite(fresh_cases)
    assert res["all_pass"] is True
    assert res["n_modes"] == 6
    for mode_res in res["modes"].values():
        assert mode_res["mismatches"] == 0
        assert mode_res["pass"] is True
