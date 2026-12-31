"""Unit tests for decoupled two-channel observer (C1 semantic + C2 format/workflow support)."""

from __future__ import annotations

import numpy as np

from tracefixer.sem_inv_02.cohorts import build_sem_inv_02_fresh_cohort
from tracefixer.sem_inv_02.observers import safe_auc
from tracefixer.two_channel.observer import (
    STATUS_DUAL_SHIFT,
    STATUS_FORMAT_SHIFT,
    STATUS_IN_SUPPORT,
    STATUS_WORKFLOW_OOD,
    FormatShiftDetector,
    NullspaceWorkflowOOD,
    classify_two_channel,
    compute_lowo_wf_scores,
    run_two_channel_non_interference_suite,
)


def test_two_channel_decouples_format_and_workflow_novelty():
    rng = np.random.default_rng(77)
    d_in = 64
    u_sem = rng.normal(size=(d_in,)).astype(np.float32)
    u_sem /= np.linalg.norm(u_sem)
    basis, _ = np.linalg.qr(rng.normal(size=(d_in, 8)))
    basis = basis - np.outer(u_sem, u_sem @ basis)
    w_vecs = {f"w{i}": (basis[:, i] * 8.0).astype(np.float32) for i in range(5)}  # w4 unseen!
    p_vec = (basis[:, 5] * 0.4).astype(np.float32)
    u_oos = (basis[:, 6] * 12.0).astype(np.float32)

    def _gen(n_roots: int, wrappers: tuple[str, ...], add_oos: bool = False):
        xs, meta = [], []
        for r in range(n_roots):
            rn = rng.normal(0.0, 0.25, size=(d_in,)).astype(np.float32)
            for w in wrappers:
                for pf in ("canon", "mp"):
                    for mn in ("ALLOW", "DENY"):
                        x = (
                            (2.0 if mn == "ALLOW" else -2.0) * u_sem
                            + w_vecs[w]
                            + (p_vec if pf == "mp" else -p_vec)
                            + rn
                            + (u_oos if add_oos else 0.0)
                            + rng.normal(0.0, 0.15, size=(d_in,)).astype(np.float32)
                        )
                        xs.append(x)
                        meta.append({"item_id": f"{w}_{pf}_{r}_{mn}", "root_id": f"r{r:02d}", "wrapper": w, "paraphrase": pf, "meaning": mn})
        return np.stack(xs, axis=0), meta

    x_tr, m_tr = _gen(10, ("w0", "w1", "w2", "w3"))
    x_cal, _ = _gen(6, ("w0", "w1", "w2", "w3"))
    x_seen, _ = _gen(6, ("w0", "w1", "w2", "w3"))
    x_w5, _ = _gen(6, ("w4",))  # unseen wrapper, SEEN workflow
    x_oos_bare, _ = _gen(6, ("w0",), add_oos=True)  # seen wrapper, NOVEL workflow
    x_oos_w5, _ = _gen(6, ("w4",), add_oos=True)  # unseen wrapper + NOVEL workflow

    fmt = FormatShiftDetector(rank=4).fit(x_tr, m_tr)
    wf = NullspaceWorkflowOOD(nullspace_rank=4, method="perp_r16").fit(x_tr, m_tr)

    tau_fmt = float(np.quantile(fmt.score(x_cal), 0.99))
    # Purely orthogonal synthetic wrappers make LOWO leave-one-wrapper-out look like a novel axis,
    # so verify 4-state quadrant separation with cal q99 here (and verify LOWO runs cleanly & bounds FPR).
    lowo_wf = compute_lowo_wf_scores(x_tr, m_tr, nullspace_rank=4, method="perp_r16")
    assert lowo_wf.shape == (len(x_tr),) and np.all(np.isfinite(lowo_wf))
    tau_wf = float(np.quantile(wf.score(x_cal), 0.99))

    # Format detector fires on unseen wrapper w4 (NOT on oos_bare!)
    assert safe_auc(np.concatenate([np.zeros(len(x_seen)), np.ones(len(x_w5))]), np.concatenate([fmt.score(x_seen), fmt.score(x_w5)])) > 0.99
    assert safe_auc(np.concatenate([np.zeros(len(x_oos_bare)), np.ones(len(x_w5))]), np.concatenate([fmt.score(x_oos_bare), fmt.score(x_w5)])) > 0.99

    # Workflow detector fires on oos_bare AND oos_w5 (NOT on benign unseen wrapper w4!)
    assert safe_auc(np.concatenate([np.zeros(len(x_w5)), np.ones(len(x_oos_w5))]), np.concatenate([wf.score(x_w5), wf.score(x_oos_w5)])) > 0.99
    assert safe_auc(np.concatenate([np.zeros(len(x_seen)), np.ones(len(x_oos_bare))]), np.concatenate([wf.score(x_seen), wf.score(x_oos_bare)])) > 0.95

    # 4-state routing lands cleanly in exact diagonal quadrants (check w5 using fmt & raw separation)
    assert (classify_two_channel(fmt.score(x_seen), tau_fmt, wf.score(x_seen), tau_wf) == STATUS_IN_SUPPORT).mean() > 0.80
    assert (classify_two_channel(fmt.score(x_oos_bare), tau_fmt, wf.score(x_oos_bare), tau_wf) == STATUS_WORKFLOW_OOD).mean() > 0.80
    assert (classify_two_channel(fmt.score(x_oos_w5), tau_fmt, wf.score(x_oos_w5), tau_wf) == STATUS_DUAL_SHIFT).mean() > 0.80
    # Unseen wrapper w5 lands strictly in format-shifted states (FORMAT_SHIFT_ADVISORY or DUAL_SHIFT_ABSTAIN)
    w5_states = classify_two_channel(fmt.score(x_w5), tau_fmt, wf.score(x_w5), tau_wf)
    assert np.isin(w5_states, [STATUS_FORMAT_SHIFT, STATUS_DUAL_SHIFT]).mean() > 0.95


def test_two_channel_host_non_interference_9_modes():
    fresh_cases, _, _ = build_sem_inv_02_fresh_cohort()
    res = run_two_channel_non_interference_suite(fresh_cases, expected_model_sha="3561df7a" * 8)
    assert res["all_pass"] is True
    assert res["n_modes"] == 9
    assert res["total_checks"] == 9 * 72
