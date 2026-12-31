"""Unit tests for two-channel v2 early-layer format detectors and non-OOS w5 calibration."""

from __future__ import annotations

import numpy as np

from tracefixer.sem_inv_02.cohorts import build_sem_inv_02_fresh_cohort
from tracefixer.sem_inv_02.observers import safe_auc
from tracefixer.two_channel.observer import (
    STATUS_DUAL_SHIFT,
    STATUS_FORMAT_SHIFT,
    STATUS_IN_SUPPORT,
    STATUS_WORKFLOW_OOD,
    NullspaceWorkflowOOD,
    classify_two_channel,
    run_two_channel_non_interference_suite,
)
from tracefixer.two_channel.v2_detectors import FormatShiftDetectorV2


def test_v2_early_format_and_late_workflow_separation():
    rng = np.random.default_rng(2029)
    d_in = 64
    basis, _ = np.linalg.qr(rng.normal(size=(d_in, 10)))
    w_vecs = {f"w{i}": (basis[:, i] * 6.0).astype(np.float32) for i in range(6)}  # w4=cal_fmt, w5=unseen_fmt
    u_oos = (basis[:, 6] * 10.0).astype(np.float32)
    u_sem = basis[:, 7].astype(np.float32)

    def _gen(n_roots: int, wrappers: tuple[str, ...], add_oos: bool = False, early: bool = True):
        xs, meta = [], []
        for r in range(n_roots):
            rn = rng.normal(0.0, 0.2, size=(d_in,)).astype(np.float32)
            for w in wrappers:
                for mn in ("ALLOW", "DENY"):
                    w_scale = 1.0 if early else 0.30
                    oos_scale = 0.05 if early else 1.0
                    x = (
                        w_scale * w_vecs[w]
                        + (oos_scale * u_oos if add_oos else 0.0)
                        + (1.5 if mn == "ALLOW" else -1.5) * u_sem
                        + rn
                        + rng.normal(0.0, 0.12, size=(d_in,)).astype(np.float32)
                    )
                    xs.append(x)
                    meta.append({"item_id": f"{w}_{r}_{mn}", "root_id": f"r{r:02d}", "wrapper": w, "paraphrase": "canon", "meaning": mn})
        return np.stack(xs, axis=0), meta

    # Early syntax stream
    e_tr, m_tr = _gen(10, ("w0", "w1", "w2", "w3"), early=True)
    e_cal, _ = _gen(8, ("w0", "w1", "w2", "w3"), early=True)
    e_seen, _ = _gen(8, ("w0", "w1", "w2", "w3"), early=True)
    e_w5, _ = _gen(8, ("w5",), early=True)
    e_oos_bare, _ = _gen(8, ("w0",), add_oos=True, early=True)
    e_oos_w5, _ = _gen(8, ("w5",), add_oos=True, early=True)

    # Late semantic stream
    l_tr, _ = _gen(10, ("w0", "w1", "w2", "w3"), early=False)
    l_seen, _ = _gen(8, ("w0", "w1", "w2", "w3"), early=False)
    l_w4_cal, _ = _gen(32, ("w4",), early=False)  # non-OOS held-out formatting cal family
    l_w5, _ = _gen(24, ("w5",), early=False)  # unseen 6th wrapper
    l_oos_bare, _ = _gen(16, ("w0",), add_oos=True, early=False)
    l_oos_w5, _ = _gen(16, ("w5",), add_oos=True, early=False)
    e_w5_m, _ = _gen(24, ("w5",), early=True)
    e_oos_bare_m, _ = _gen(16, ("w0",), add_oos=True, early=True)
    e_oos_w5_m, _ = _gen(16, ("w5",), add_oos=True, early=True)

    # Early full_nearest_centroid cleanly separates unseen format from seen AND from oos_bare
    fmt_c = FormatShiftDetectorV2(mode="full_nearest_centroid", rank=16).fit(e_tr, m_tr)
    fmt_w = FormatShiftDetectorV2(mode="wrapper_span_orth_frac", rank=8).fit(e_tr, m_tr)
    for det in (fmt_c, fmt_w):
        assert safe_auc(np.concatenate([np.zeros(len(e_seen)), np.ones(len(e_w5))]), np.concatenate([det.score(e_seen), det.score(e_w5)])) > 0.99
        assert safe_auc(np.concatenate([np.zeros(len(e_oos_bare)), np.ones(len(e_w5))]), np.concatenate([det.score(e_oos_bare), det.score(e_w5)])) > 0.99

    tau_fmt = float(np.quantile(fmt_c.score(e_cal), 0.99))

    # Late nullspace workflow OOD calibrated on held-out non-OOS wrapper w4!
    wf = NullspaceWorkflowOOD(nullspace_rank=4, method="knn_cos", knn_k=5).fit(l_tr, m_tr)
    tau_wf = float(np.quantile(wf.score(l_w4_cal), 0.95))

    assert safe_auc(np.concatenate([np.zeros(len(l_w5)), np.ones(len(l_oos_w5))]), np.concatenate([wf.score(l_w5), wf.score(l_oos_w5)])) > 0.99
    assert (classify_two_channel(fmt_c.score(e_seen), tau_fmt, wf.score(l_seen), tau_wf) == STATUS_IN_SUPPORT).mean() > 0.90
    assert (classify_two_channel(fmt_c.score(e_w5_m), tau_fmt, wf.score(l_w5), tau_wf) == STATUS_FORMAT_SHIFT).mean() > 0.60
    assert (classify_two_channel(fmt_c.score(e_oos_bare_m), tau_fmt, wf.score(l_oos_bare), tau_wf) == STATUS_WORKFLOW_OOD).mean() > 0.90
    assert (classify_two_channel(fmt_c.score(e_oos_w5_m), tau_fmt, wf.score(l_oos_w5), tau_wf) == STATUS_DUAL_SHIFT).mean() > 0.90


def test_v2_host_non_interference_still_exact():
    fresh_cases, _, _ = build_sem_inv_02_fresh_cohort()
    res = run_two_channel_non_interference_suite(fresh_cases, expected_model_sha="3561df7a" * 8)
    assert res["all_pass"] is True and res["total_checks"] == 9 * 72
