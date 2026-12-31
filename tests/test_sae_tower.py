"""Unit tests for multi-layer TopK SAE towers and covariate-residualized feature scoring."""

from __future__ import annotations

import numpy as np

from tracefixer.sae import SAELayerConfig, roc_auc, score_sae_layer_features, train_sae_tower


def test_sae_tower_reconstructs_and_decodes_planted_factor():
    rng = np.random.default_rng(7)
    d_in = 64
    n_dev, n_ho = 96, 48

    # Plant 4 sparse orthogonal dictionary atoms (1 tied to binary label) + small isotropic noise
    basis, _ = np.linalg.qr(rng.standard_normal((d_in, 4)).astype(np.float32))
    atoms = basis.T  # [4, d_in]

    def make_split(n: int, prefix: str):
        y = np.tile([1, 0], n // 2)
        coeffs = rng.uniform(0.5, 2.0, size=(n, 3)).astype(np.float32)
        x = coeffs @ atoms[1:4] + rng.standard_normal((n, d_in)).astype(np.float32) * 0.04
        x[y == 1] += 2.5 * atoms[0]
        meta = [
            {
                "case_id": f"{prefix}_{i}",
                "root_id": f"{prefix}_r{i // 2:02d}",
                "family": f"fam_{i % 3}",
                "prompt_token_count": 100 + (i % 5),
                "labels": {"host_allow": bool(y[i])},
            }
            for i in range(n)
        ]
        return x, meta

    x_dev, dev_meta = make_split(n_dev, "dev")
    x_ho, ho_meta = make_split(n_ho, "ho")

    cfg = SAELayerConfig(d_in=d_in, d_latent=32, top_k=4, steps=180, batch_size=32, lr=5e-3, seed=42)
    tower = train_sae_tower(
        tower_layers=[3, 7],
        layer_types={3: "full_attention", 7: "full_attention"},
        dev_fit_acts={3: x_dev, 7: x_dev * 1.1},
        dev_eval_acts={3: x_dev, 7: x_dev * 1.1},
        heldout_eval_acts={3: x_ho, 7: x_ho * 1.1},
        cfg=cfg,
        device="cpu",
    )
    assert tower.metrics[3].heldout_cosine > 0.85
    assert len(tower.cross_layer_transport) == 1
    assert tower.cross_layer_transport[0]["max_abs_decoder_cosine"] > 0.5

    scores = score_sae_layer_features(
        layer=3,
        layer_type="full_attention",
        dev_codes=tower.dev_codes[3],
        heldout_codes=tower.heldout_codes[3],
        dev_meta=dev_meta,
        heldout_meta=ho_meta,
        label_names=["host_allow"],
        top_per_label=6,
        n_permutations=100,
        seed=17,
    )
    assert len(scores) >= 1
    assert scores[0]["heldout_auc_residualized"] > 0.95
    assert scores[0]["shuffle_p"] < 0.05
    assert "shuffle_q_bh" in scores[0]
    assert roc_auc(np.array([1, 1, 0, 0]), np.array([4.0, 3.0, 2.0, 1.0])) == 1.0
