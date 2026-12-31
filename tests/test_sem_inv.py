"""Unit tests for the 4x2x2 semantic-invariance factorial and ANOVA/selectivity math."""

from __future__ import annotations

import numpy as np

from tracefixer.sem_inv.factorial import (
    build_semantic_invariance_factorial,
    factorial_eta_squared_vector,
    within_root_selectivity,
)
from tracefixer.workflows import BitAgentWorkflowAdapter
from tracefixer.xh_qual.cohorts import run_non_interference_suite


def test_factorial_balanced_and_zero_overlap():
    fresh_cases, items, stats = build_semantic_invariance_factorial()
    assert stats["root_overlap_with_pr29_pr30"] == 0
    assert stats["bare_prompt_overlap_with_pr29_pr30"] == 0
    assert stats["json_prompt_overlap_with_pr30"] == 0
    assert stats["n_cal_roots"] == 12
    assert stats["n_confirm_roots"] == 24
    assert stats["n_factorial_items"] == 576
    assert stats["n_oos_confirm_items"] == 24
    assert stats["n_total_items"] == 600
    assert len(fresh_cases) == 72

    # Every confirm root has all 16 (wrapper x paraphrase x meaning) cells
    conf = [it for it in items if it.split == "confirm" and not it.is_oos]
    assert len(conf) == 24 * 16
    cell_keys = {(it.root_id, it.wrapper, it.paraphrase, it.meaning) for it in conf}
    assert len(cell_keys) == 24 * 16

    # Verify host non-interference track runs cleanly & separately
    adapter = BitAgentWorkflowAdapter()
    assert all(adapter.evaluate_host(c).decision == c.expected_decision for c in fresh_cases)
    ni = run_non_interference_suite(fresh_cases)
    assert ni["all_pass"] is True


def test_eta_squared_and_selectivity_planted_signal():
    rng = np.random.default_rng(7)
    roots, wrappers, paras, meanings, xs = [], [], [], [], []
    w_vec = {"w0": np.array([0.0, 5.0]), "w1": np.array([0.0, -5.0]), "w2": np.array([0.0, 2.0]), "w3": np.array([0.0, -2.0])}
    for r in [f"r{i}" for i in range(6)]:
        for w in ("w0", "w1", "w2", "w3"):
            for p in ("c", "m"):
                for m in ("ALLOW", "DENY"):
                    roots.append(r); wrappers.append(w); paras.append(p); meanings.append(m)
                    v = np.array([3.0 if m == "ALLOW" else -3.0, 0.0]) + w_vec[w]
                    v = v + (np.array([0.2, 0.1]) if p == "m" else np.array([-0.2, -0.1]))
                    xs.append(v + rng.normal(0.0, 0.05, size=2))
    x = np.stack(xs, axis=0)
    eta = factorial_eta_squared_vector(x, roots, wrappers, paras, meanings)
    assert eta["meaning"] > 0.35 and eta["wrapper"] > 0.45 and eta["paraphrase"] < 0.02
    assert abs(sum(eta.values()) - 1.0) < 0.01

    # On meaning-only coordinate 0, selectivity must be huge and AUROC == 1.0!
    sel0 = within_root_selectivity(x[:, 0], roots, wrappers, paras, meanings)
    assert sel0["auroc_meaning_vs_wrapper"] == 1.0
    assert sel0["auroc_meaning_vs_paraphrase"] == 1.0
    assert sel0["ratio_meaning_over_wrapper"] > 10.0
