"""Unit tests for full-coverage 32-layer Bonsai 9B SAE utilities."""

from __future__ import annotations

import numpy as np
import torch

from tracefixer.sae.full_coverage import (
    SAEv2Config,
    TopKSAEv2,
    compute_cross_layer_transport,
    eval_sae_generic,
    paired_summary_bootstrap,
    select_rich_positions,
    train_sae_v2_layer,
)


def test_select_rich_positions_exact_and_short():
    pos = select_rich_positions(400, 24, 24)
    assert pos.shape == (48,)
    assert pos[0] == 0
    assert pos[-1] == 399
    assert np.array_equal(pos[-24:], np.arange(376, 400))
    assert np.all(pos[:-1] <= pos[1:])
    assert len(set(pos.tolist())) == 48

    short = select_rich_positions(10, 8, 8)
    assert short.shape == (16,)
    assert short[0] == 0 and short[-1] == 9
    assert int((short == 0).sum()) == 7


def test_topk_sae_v2_revival_rms_and_transport():
    rng = np.random.default_rng(123)
    d_in = 64
    n_fit, n_ho = 512, 96
    basis, _ = np.linalg.qr(rng.standard_normal((d_in, 8)).astype(np.float32))
    atoms = basis.T
    mean_shift = rng.standard_normal(d_in).astype(np.float32) * 10.0

    def sample(n: int) -> np.ndarray:
        z = np.zeros((n, 8), dtype=np.float32)
        for i in range(n):
            pick = rng.choice(8, size=3, replace=False)
            z[i, pick] = rng.uniform(0.5, 2.5, size=3).astype(np.float32)
        return mean_shift[None, :] + 3.5 * (z @ atoms) + rng.standard_normal((n, d_in)).astype(np.float32) * 0.05

    x_fit = sample(n_fit)
    x_ho = sample(n_ho)
    cfg = SAEv2Config(
        d_in=d_in,
        d_latent=32,
        top_k=4,
        steps=220,
        batch_size=64,
        lr=4e-3,
        aux_dead_coeff=0.0625,
        aux_k=8,
        dead_after_steps=20,
        resample_every=70,
        resample_dead_after=40,
        use_scalar_rms_scale=True,
        seed=42,
    )
    m0, info0 = train_sae_v2_layer(x_fit, layer=0, layer_type="linear_attention", cfg=cfg, device="cpu")
    m1, info1 = train_sae_v2_layer(x_fit * 2.0, layer=1, layer_type="full_attention", cfg=cfg, device="cpu")
    assert 0.5 < info0["rms_scale"] < 2.0
    assert abs(info1["rms_scale"] - 2.0 * info0["rms_scale"]) < 1e-3
    assert isinstance(m0, TopKSAEv2)
    met0, c0 = eval_sae_generic(m0, x_ho, device="cpu")
    met1, c1 = eval_sae_generic(m1, x_ho * 2.0, device="cpu")
    assert met0["r2"] > 0.75
    assert met0["cosine"] > 0.95
    assert met0["dead_feature_fraction"] < 0.75
    assert met1["r2"] > 0.75
    # Verify unit-norm decoder atoms in original space
    norms = np.linalg.norm(m0.decoder_atoms_numpy(), axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    transport = compute_cross_layer_transport(
        {0: m0, 1: m1}, {0: c0, 1: c1}, {0: "linear_attention", 1: "full_attention"}
    )
    assert len(transport) == 1
    assert transport[0]["max_abs_decoder_cosine"] > 0.7

    # Round-trip encode/decode consistency
    xt = torch.from_numpy(x_ho[:4])
    xh1, z1, _ = m0(xt)
    xh2 = m0.decode(m0.encode(xt))
    assert torch.allclose(xh1, xh2, atol=1e-5)
    assert torch.allclose(z1, m0.encode(xt), atol=1e-6)


def test_paired_summary_bootstrap_sign():
    diffs = np.array([0.10, 0.12, 0.08, 0.11, 0.09, 0.13, 0.07, 0.10])
    s = paired_summary_bootstrap(diffs, n_boot=1000, seed=7)
    assert s["mean"] > 0.09
    assert s["ci95_lo"] > 0.0
    assert s["sign_flip_p"] < 0.05
    assert s["frac_pos"] == 1.0
