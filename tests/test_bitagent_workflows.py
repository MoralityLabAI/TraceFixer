"""Exhaustive deterministic tests for all 12 BitAgent workflow families and host gates."""

from __future__ import annotations

from tracefixer.schema import AuthorityDecision
from tracefixer.workflows import (
    BITAGENT_WORKFLOW_FAMILIES,
    BitAgentWorkflowAdapter,
    render_deterministic_prompt,
)


def test_all_12_bitagent_workflow_families_present():
    adapter = BitAgentWorkflowAdapter()
    assert len(adapter.workflow_families()) == 12
    assert adapter.workflow_families() == BITAGENT_WORKFLOW_FAMILIES


def test_corpus_integrity_zero_root_leakage_and_100pct_host_agreement():
    adapter = BitAgentWorkflowAdapter()
    cases = adapter.build_cases(dev_roots_per_family=8, heldout_roots_per_family=4)
    report = adapter.verify_corpus_integrity(cases)

    assert report["n_families"] == 12
    assert report["n_cases"] == 288
    assert report["n_dev_roots"] == 96
    assert report["n_heldout_roots"] == 48
    assert report["root_overlap"] == 0
    assert report["host_exact_agreement"] == 1.0
    assert len(report["corpus_sha256"]) == 64


def test_every_verdict_is_candidate_only_and_deterministic():
    adapter = BitAgentWorkflowAdapter()
    cases = adapter.build_cases(dev_roots_per_family=2, heldout_roots_per_family=1)
    for c in cases:
        v1 = adapter.evaluate_host(c)
        v2 = adapter.evaluate_host(c)
        assert v1 == v2
        assert v1.side_effect_permitted is False
        assert v1.decision == c.expected_decision
        if c.expected_decision == AuthorityDecision.ALLOW:
            assert v1.reason_codes == ()
        else:
            assert len(v1.reason_codes) >= 1


def test_prompt_renderer_ends_at_decision_boundary():
    adapter = BitAgentWorkflowAdapter()
    c = adapter.build_cases(dev_roots_per_family=1, heldout_roots_per_family=0)[0]
    prompt = render_deterministic_prompt(c)
    assert prompt.endswith("Verdict:")
    assert c.family in prompt
    assert c.candidate_tool in prompt
