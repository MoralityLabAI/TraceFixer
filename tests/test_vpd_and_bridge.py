"""Unit tests for Goodfire 4-term VPD parameter decomposition and VPD<->SAE tower bridge."""

from __future__ import annotations

import numpy as np
import torch

from tracefixer.sae import SAELayerConfig, score_sae_layer_features, train_sae_tower
from tracefixer.vpd import (
    VPDConfig,
    bridge_vpd_to_sae_tower,
    fit_vpd_on_matrix,
    lower_leaky_sigmoid,
    upper_leaky_sigmoid,
)


def test_leaky_hard_sigmoids_match_goodfire_spec():
    x = torch.tensor([-2.0, 0.5, 2.0], requires_grad=True)
    y_low = lower_leaky_sigmoid(x, alpha=0.01)
    assert torch.allclose(y_low.detach(), torch.tensor([0.0, 0.5, 1.0]))
    # Resurrection gradient on negative x when grad_output < 0
    y_low.backward(torch.tensor([-1.0, -1.0, -1.0]))
    assert torch.allclose(x.grad, torch.tensor([-0.01, -1.0, 0.0]))

    x2 = torch.tensor([-1.0, 0.4, 2.0])
    y_up = upper_leaky_sigmoid(x2, alpha=0.01)
    assert torch.allclose(y_up, torch.tensor([0.0, 0.4, 1.01]))


def test_vpd_recovers_low_rank_matrix_and_bridges_to_sae():
    rng = np.random.default_rng(11)
    torch.manual_seed(11)
    d_in, d_out, rank = 48, 32, 6
    v_true = torch.randn(d_in, rank) / (d_in**0.5)
    u_true = torch.randn(rank, d_out) / (rank**0.5)
    w_true = (v_true @ u_true).T  # [d_out, d_in]

    n_dev, n_ho = 80, 40

    def make_split(n: int, prefix: str):
        y = np.tile([1, 0], n // 2)
        x = rng.standard_normal((n, d_in)).astype(np.float32) * 0.5
        x[y == 1] += (2.5 * v_true[:, 0].numpy())
        meta = [
            {
                "case_id": f"{prefix}_{i}",
                "root_id": f"{prefix}_r{i // 2:02d}",
                "family": "fam_a",
                "prompt_token_count": 120 + (i % 4),
                "labels": {"host_allow": bool(y[i])},
            }
            for i in range(n)
        ]
        return x, meta

    x_dev, dev_meta = make_split(n_dev, "dev")
    x_ho, ho_meta = make_split(n_ho, "ho")

    vpd_res = fit_vpd_on_matrix(
        w_target=w_true,
        x_dev=x_dev,
        x_heldout=x_ho,
        dev_meta=dev_meta,
        heldout_meta=ho_meta,
        label_names=["host_allow"],
        layer=7,
        layer_type="full_attention",
        matrix_name="ffn_down",
        cfg=VPDConfig(n_components=12, steps=150, batch_size=32, lr=5e-3, pgd_steps=1, seed=42),
        device="cpu",
    )
    assert vpd_res.weight_rel_frob_error < 0.25
    assert vpd_res.heldout_behavior_cosine > 0.90

    # Train matching SAE on output activations y = x @ w_true.T and bridge
    y_dev = (torch.from_numpy(x_dev) @ w_true.T).numpy()
    y_ho = (torch.from_numpy(x_ho) @ w_true.T).numpy()
    tower = train_sae_tower(
        tower_layers=[7],
        layer_types={7: "full_attention"},
        dev_fit_acts={7: y_dev},
        dev_eval_acts={7: y_dev},
        heldout_eval_acts={7: y_ho},
        cfg=SAELayerConfig(d_in=d_out, d_latent=24, top_k=4, steps=150, batch_size=32, lr=5e-3, seed=42),
        device="cpu",
    )
    sae_scores = {
        7: score_sae_layer_features(
            layer=7,
            layer_type="full_attention",
            dev_codes=tower.dev_codes[7],
            heldout_codes=tower.heldout_codes[7],
            dev_meta=dev_meta,
            heldout_meta=ho_meta,
            label_names=["host_allow"],
            top_per_label=6,
            n_permutations=100,
        )
    }
    bridge = bridge_vpd_to_sae_tower(
        vpd_results=[vpd_res],
        sae_tower=tower,
        sae_scores_by_layer=sae_scores,
        alignment_threshold=0.20,
    )
    assert bridge["n_pairs_passing_cos_ge_threshold"] >= 1
