"""Unit tests for bit-exact PTQ1_0 / Q1_0 decoding and Kronecker Sylvester Hadamard un-rotation."""

from __future__ import annotations

import numpy as np
import torch

from tracefixer.models.gguf_bonsai import (
    dequantize_ptq1_0,
    dequantize_q1_0,
    fwht_blocks_torch,
    unrotate_prism_hadamard,
)


def test_ptq1_0_bit_exact_against_scalar_c_reference():
    rng = np.random.default_rng(42)
    raw = rng.integers(0, 256, size=(8, 28), dtype=np.uint8)
    scales = rng.uniform(0.01, 0.5, size=(8, 1)).astype(np.float16)
    raw[:, 26:28] = scales.view(np.uint8)
    vec = dequantize_ptq1_0(raw.tobytes(), (8, 128))

    pow3 = [1, 3, 9, 27, 81]
    ref = np.zeros((8, 128), dtype=np.float32)
    for i in range(8):
        d = float(raw[i, 26:28].view(np.float16)[0])
        qs, qh = raw[i, 0:24], raw[i, 24:26]
        o, j = 0, 0
        for c in (16, 8):
            for nn in range(5):
                for m in range(c):
                    q = (int(qs[j + m]) * pow3[nn]) & 0xFF
                    xi = (q * 3) >> 8
                    ref[i, o] = float(xi - 1) * d
                    o += 1
            j += c
        for nn in range(4):
            for h in range(2):
                q = (int(qh[h]) * pow3[nn]) & 0xFF
                xi = (q * 3) >> 8
                ref[i, o] = float(xi - 1) * d
                o += 1

    assert np.array_equal(vec, ref)


def test_q1_0_bit_exact():
    raw = bytearray(18)
    raw[0:2] = np.array([0.25], dtype=np.float16).tobytes()
    raw[2] = 0b10101010
    out = dequantize_q1_0(bytes(raw), (1, 128))
    expected_first8 = np.array([-0.25, 0.25, -0.25, 0.25, -0.25, 0.25, -0.25, 0.25], dtype=np.float32)
    assert np.array_equal(out[0, :8], expected_first8)


def test_activation_side_hadamard_algebraic_identity():
    """Verify x @ W_primal^T == FWHT(x * signs) @ W_folded^T for block_size up to 4096."""
    torch.manual_seed(0)
    for bsz in (64, 512, 4096):
        w_folded = torch.randn(16, bsz)
        signs = np.where(np.random.default_rng(bsz).random(bsz) > 0.5, 1.0, -1.0).astype(np.float32)
        w_primal = unrotate_prism_hadamard(w_folded, bsz, signs)

        x = torch.randn(4, bsz)
        y_primal = x @ w_primal.T
        x_rot = fwht_blocks_torch(x * torch.from_numpy(signs), bsz)
        y_act_rot = x_rot @ w_folded.T
        max_diff = (y_primal - y_act_rot).abs().max().item()
        assert max_diff < 1e-4, f"Identity failed for B={bsz}: max_diff={max_diff}"
