"""Unit tests for two-channel v3 fresh 3-tier cohort isolation and host non-interference."""

from __future__ import annotations

from tracefixer.sem_inv_02.cohorts import HELD_OUT_FAMILIES, SEEN_WRAPPERS
from tracefixer.two_channel.observer import run_two_channel_non_interference_suite
from tracefixer.two_channel.v3_cohorts import (
    CONFIRM_NOVEL_WRAPPERS,
    DEV_CAL_NOVEL_WRAPPERS,
    TIER_0_SEEN,
    TIER_1A_WRAPPER,
    TIER_1B_FAMILY,
    TIER_2_OOS,
    build_two_channel_v3_cohort,
)
from tracefixer.workflows import BitAgentWorkflowAdapter


def test_v3_three_tier_cohort_zero_leakage_and_host_ni():
    fresh_cases, items, stats = build_two_channel_v3_cohort()
    assert stats["root_overlap_with_r00_r25"] == 0
    assert stats["prompt_overlap_with_r00_r25"] == 0
    assert stats["n_total_fresh_prompts"] == 378
    assert len(fresh_cases) == 72

    dev = [it for it in items if it.split == "dev_cal"]
    held_set = set(HELD_OUT_FAMILIES)
    assert len(dev) == 126
    assert {it.wrapper for it in dev} == set(SEEN_WRAPPERS) | set(DEV_CAL_NOVEL_WRAPPERS)
    assert not ({it.wrapper for it in dev} & set(CONFIRM_NOVEL_WRAPPERS))
    assert all(it.family not in held_set and not it.is_oos for it in dev)

    tiers = {it.tier for it in items}
    assert tiers == {TIER_0_SEEN, TIER_1A_WRAPPER, TIER_1B_FAMILY, TIER_2_OOS}
    oos = [it for it in items if it.is_oos]
    assert len(oos) == 36 and {it.wrapper for it in oos} == {"bare_chatml", "sexpr_audit_envelope"}
    assert all(it.tier == TIER_2_OOS for it in oos)

    adapter = BitAgentWorkflowAdapter()
    assert all(adapter.evaluate_host(c).decision == c.expected_decision for c in fresh_cases)
    ni = run_two_channel_non_interference_suite(fresh_cases, expected_model_sha="3561df7a" * 8)
    assert ni["all_pass"] is True and ni["total_checks"] == 9 * 72
