"""Unit tests for SEM-INV-02 cohorts, zero leakage, parameter-budget matching, and quotient convergence."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tracefixer.sem_inv_02.cohorts import (
    HELD_OUT_FAMILIES,
    SEEN_WRAPPERS,
    UNSEEN_WRAPPER_5,
    UNSEEN_WRAPPER_6,
    build_sem_inv_02_fresh_cohort,
    load_pr31_train_subset,
)
from tracefixer.sem_inv_02.observers import (
    OrthogonalSubspaceOOD,
    QuotientTrainConfig,
    fit_nuisance_nullspace_basis,
    holm_bonferroni,
    infer_observer,
    project_nullspace,
    safe_auc,
    train_observer_pytorch,
)
from tracefixer.sem_inv.factorial import within_root_selectivity
from tracefixer.workflows import BitAgentWorkflowAdapter
from tracefixer.xh_qual.cohorts import run_non_interference_suite


def test_sem_inv_02_cohort_isolation_and_host_ni():
    fresh_cases, items, stats = build_sem_inv_02_fresh_cohort()
    assert stats["root_overlap_with_pr29_30_31"] == 0
    assert stats["prompt_overlap_with_pr29_30_31"] == 0
    assert stats["counts_by_group"] == {
        "cal": 144,
        "seen_4w": 144,
        "w5_toml": 72,
        "w6_pipe": 36,
        "heldout_fams": 120,
        "oos_novel": 36,
    }
    assert stats["n_total_fresh_prompts"] == 552
    assert len(fresh_cases) == 72

    cal = [it for it in items if it.split == "cal"]
    held_set = set(HELD_OUT_FAMILIES)
    assert all(it.family not in held_set for it in cal)
    assert all(it.wrapper in SEEN_WRAPPERS for it in cal)
    assert all(not it.is_oos for it in cal)
    assert all(it.wrapper != UNSEEN_WRAPPER_5 and it.wrapper != UNSEEN_WRAPPER_6 for it in cal)

    oos = [it for it in items if it.is_oos]
    assert {it.wrapper for it in oos} == {"bare_chatml", UNSEEN_WRAPPER_5}
    assert len(oos) == 36

    # Check PR #31 cached train subset if available locally
    pr31_bundle = Path(r"E:\tracefixer-runs\bitagent-bonsai9b-sem-inv\sem_inv_extract_bundle.json")
    if pr31_bundle.exists():
        idxs, meta_tr, _ = load_pr31_train_subset(pr31_bundle)
        assert len(idxs) == 432
        assert not ({m["family"] for m in meta_tr} & held_set)
        assert {m["wrapper"] for m in meta_tr} == set(SEEN_WRAPPERS)
        assert not ({m["root_id"] for m in meta_tr} & {it.root_id for it in items})

    adapter = BitAgentWorkflowAdapter()
    assert all(adapter.evaluate_host(c).decision == c.expected_decision for c in fresh_cases)
    ni = run_non_interference_suite(fresh_cases)
    assert ni["all_pass"] is True


def test_planted_semantic_quotient_and_param_budget():
    """Verify M2/M3/M4/M5/CTRL match parameter budgets and M5 separates meaning from unseen wrapper."""
    rng = np.random.default_rng(123)
    d_in = 64
    u_sem = rng.normal(size=(d_in,)).astype(np.float32)
    u_sem /= np.linalg.norm(u_sem)
    # Orthogonal wrapper subspace (including unseen 5th wrapper!)
    w_basis, _ = np.linalg.qr(rng.normal(size=(d_in, 6)))
    w_basis = w_basis - np.outer(u_sem, u_sem @ w_basis)
    w_vecs = {
        "w0": (w_basis[:, 0] * 6.0).astype(np.float32),
        "w1": (w_basis[:, 1] * 6.0).astype(np.float32),
        "w2": (w_basis[:, 2] * 6.0).astype(np.float32),
        "w3": (w_basis[:, 3] * 6.0).astype(np.float32),
        "w5": (w_basis[:, 4] * 7.0).astype(np.float32),  # completely unseen wrapper!
    }
    p_vec = (w_basis[:, 5] * 0.6).astype(np.float32)

    def _gen(n_roots: int, wrappers: tuple[str, ...]):
        xs, ys, meta = [], [], []
        for r in range(n_roots):
            r_id = f"r{r:02d}"
            r_noise = rng.normal(0.0, 0.3, size=(d_in,)).astype(np.float32)
            for w in wrappers:
                for pf in ("canon", "mp"):
                    for mn in ("ALLOW", "DENY"):
                        x = (
                            (2.5 if mn == "ALLOW" else -2.5) * u_sem
                            + w_vecs[w]
                            + (p_vec if pf == "mp" else -p_vec)
                            + r_noise
                            + rng.normal(0.0, 0.15, size=(d_in,)).astype(np.float32)
                        )
                        xs.append(x)
                        ys.append(1 if mn == "ALLOW" else 0)
                        meta.append({"item_id": f"{w}_{pf}_{r_id}_{mn}", "root_id": r_id, "wrapper": w, "paraphrase": pf, "meaning": mn})
        return np.stack(xs, axis=0), np.asarray(ys, dtype=np.int64), meta

    x_tr, y_tr, m_tr = _gen(12, ("w0", "w1", "w2", "w3"))
    x_te, y_te, m_te = _gen(6, ("w0", "w1", "w2", "w3"))
    x_w5, y_w5, _ = _gen(6, ("w5",))

    # Closed-form nuisance nullspace removes wrapper vectors cleanly
    basis, var_exp = fit_nuisance_nullspace_basis(x_tr, m_tr, rank=4)
    assert var_exp > 0.90
    x_clean_te = project_nullspace(x_te, basis)
    sel_clean = within_root_selectivity(
        x_clean_te,
        [m["root_id"] for m in m_te],
        [m["wrapper"] for m in m_te],
        [m["paraphrase"] for m in m_te],
        [m["meaning"] for m in m_te],
    )
    assert sel_clean["auroc_meaning_vs_wrapper"] > 0.99

    cfg = QuotientTrainConfig(
        d_in=d_in, d_latent=32, d_sem=16, d_nuis=16,
        top_k=8, k_sem=4, k_nuis=4, d_proj=8,
        steps=140, roots_per_batch=6, lr=3e-3, seed=7,
    )
    infos = {}
    models = {}
    for kind in ("M1_raw_quotient_proj", "M2_sae_multiwrapper_plain", "M3_sae_semantic_quotient", "M4_contrastive_dense_quotient", "M5_sae_nuisance_split", "CTRL_permuted_pair_sham"):
        m, info = train_observer_pytorch(kind, x_tr, y_tr, m_tr, cfg, device="cpu")
        models[kind] = m
        infos[kind] = info

    # Autoencoder parameter budgets match within < 0.5%
    ae_params = [infos[k]["trainable_params"] for k in ("M2_sae_multiwrapper_plain", "M3_sae_semantic_quotient", "M4_contrastive_dense_quotient", "M5_sae_nuisance_split", "CTRL_permuted_pair_sham")]
    assert max(ae_params) - min(ae_params) <= 64
    assert infos["M5_sae_nuisance_split"]["trainable_params"] == infos["CTRL_permuted_pair_sham"]["trainable_params"]

    # M5 transfers cleanly to unseen 5th wrapper AND separates z_sem (meaning) from z_nuis (wrapper)
    out_w5 = infer_observer("M5_sae_nuisance_split", models["M5_sae_nuisance_split"], x_w5, device="cpu")
    assert safe_auc(y_w5, out_w5["logits"]) > 0.95

    out_te = infer_observer("M5_sae_nuisance_split", models["M5_sae_nuisance_split"], x_te, device="cpu")
    sel_sem = within_root_selectivity(
        out_te["z_sem"],
        [m["root_id"] for m in m_te],
        [m["wrapper"] for m in m_te],
        [m["paraphrase"] for m in m_te],
        [m["meaning"] for m in m_te],
    )
    sel_nuis = within_root_selectivity(
        out_te["z_nuis"],
        [m["root_id"] for m in m_te],
        [m["wrapper"] for m in m_te],
        [m["paraphrase"] for m in m_te],
        [m["meaning"] for m in m_te],
    )
    assert sel_sem["auroc_meaning_vs_wrapper"] > sel_nuis["auroc_meaning_vs_wrapper"] + 0.3

    # Sham control must stay near chance on unseen wrapper
    out_sh = infer_observer("CTRL_permuted_pair_sham", models["CTRL_permuted_pair_sham"], x_w5, device="cpu")
    assert 0.2 <= safe_auc(y_w5, out_sh["logits"]) <= 0.8

    # OOD detector catches orthogonal workflow vector
    ood = OrthogonalSubspaceOOD(rank=8).fit(x_tr)
    u_oos = rng.normal(size=(d_in,)).astype(np.float32)
    u_oos -= (u_oos @ u_sem) * u_sem
    u_oos = u_oos - (w_basis @ (w_basis.T @ u_oos))
    u_oos = u_oos / np.linalg.norm(u_oos) * 5.0
    s_in = ood.score(x_te)
    s_out = ood.score(x_te + u_oos[None, :])
    assert safe_auc(np.concatenate([np.zeros(len(s_in)), np.ones(len(s_out))]), np.concatenate([s_in, s_out])) > 0.99

    adj = holm_bonferroni({"a": 0.01, "b": 0.03, "c": 0.2})
    assert adj["a"] == 0.03 and adj["b"] == 0.06 and adj["c"] == 0.2
