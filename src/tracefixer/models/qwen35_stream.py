"""Layer-streamed PyTorch Qwen3.5-9B (Ternary-Bonsai-2-9B) MechInterp Engine for RTX 3050.

Streams one physical decoder block at a time from the memory-mapped 1.86 GiB
``Ternary-Bonsai-2-9B-PTQ1_0.gguf`` onto CUDA (~420 MiB VRAM per layer), executing
the exact Qwen3.5 hybrid architecture (24 Gated DeltaNet linear-attention blocks +
8 Full-Attention GQA blocks with output gating, QK-norm, partial RoPE, and SwiGLU MLP).

Capabilities:
  1. Exact batched multi-layer activation capture across ALL 32 layers (residual stream
     at decision token, optional prompt-window tokens, plus exact MLP pre-down / attention
     pre-out inputs for real-weight VPD).
  2. Exact cached-prefix causal interventions (SAE feature steering/ablation, VPD parameter
     component ablation, matched-norm random sham directions) streaming only layers l*..31 + LM head.
  3. Exact logit parity verification against PrismML ``llama-server``.
"""

from __future__ import annotations

import gc
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

from tracefixer.models.gguf_bonsai import BonsaiGGUFReader, fwht_blocks_torch
from tracefixer.thermal import ThermalGuard


@dataclass(frozen=True)
class Qwen35Config:
    n_layers: int
    hidden_size: int
    ffn_hidden: int
    vocab_size: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    full_attn_interval: int
    rms_eps: float
    rope_dim: int
    rope_theta: float
    ssm_conv_kernel: int
    ssm_group_count: int
    ssm_state_size: int
    ssm_inner_size: int
    ssm_time_step_rank: int
    layer_types: tuple[str, ...]

    @classmethod
    def from_gguf(cls, reader: BonsaiGGUFReader) -> Qwen35Config:
        kv = reader.kv
        n_layers = int(kv["qwen35.block_count"])
        layer_types = tuple(
            "full_attention" if f"blk.{i}.attn_q.weight" in reader.tensors else "linear_attention"
            for i in range(n_layers)
        )
        return cls(
            n_layers=n_layers,
            hidden_size=int(kv["qwen35.embedding_length"]),
            ffn_hidden=int(kv["qwen35.feed_forward_length"]),
            vocab_size=int(reader.tensors["token_embd.weight"].shape_row_major[0]),
            n_heads=int(kv["qwen35.attention.head_count"]),
            n_kv_heads=int(kv["qwen35.attention.head_count_kv"]),
            head_dim=int(kv["qwen35.attention.value_length"]),
            full_attn_interval=int(kv.get("qwen35.full_attention_interval", 4)),
            rms_eps=float(kv.get("qwen35.attention.layer_norm_rms_epsilon", 1e-6)),
            rope_dim=int(kv.get("qwen35.rope.dimension_count", 64)),
            rope_theta=float(kv.get("qwen35.rope.freq_base", 10000000.0)),
            ssm_conv_kernel=int(kv.get("qwen35.ssm.conv_kernel", 4)),
            ssm_group_count=int(kv["qwen35.ssm.group_count"]),
            ssm_state_size=int(kv["qwen35.ssm.state_size"]),
            ssm_inner_size=int(kv["qwen35.ssm.inner_size"]),
            ssm_time_step_rank=int(kv["qwen35.ssm.time_step_rank"]),
            layer_types=layer_types,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_layers": self.n_layers,
            "hidden_size": self.hidden_size,
            "ffn_hidden": self.ffn_hidden,
            "vocab_size": self.vocab_size,
            "n_heads": self.n_heads,
            "n_kv_heads": self.n_kv_heads,
            "head_dim": self.head_dim,
            "full_attn_interval": self.full_attn_interval,
            "rms_eps": self.rms_eps,
            "rope_dim": self.rope_dim,
            "rope_theta": self.rope_theta,
            "ssm_conv_kernel": self.ssm_conv_kernel,
            "ssm_group_count": self.ssm_group_count,
            "ssm_state_size": self.ssm_state_size,
            "ssm_inner_size": self.ssm_inner_size,
            "ssm_time_step_rank": self.ssm_time_step_rank,
            "full_attention_layers": [i for i, t in enumerate(self.layer_types) if t == "full_attention"],
            "linear_attention_layers": [i for i, t in enumerate(self.layer_types) if t == "linear_attention"],
        }


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    y = xf * torch.rsqrt(var + eps)
    return (y * weight.float()).to(x.dtype)


def apply_partial_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    *,
    rope_dim: int,
    theta: float,
    neox: bool = True,
) -> torch.Tensor:
    """Apply partial RoPE to first ``rope_dim`` coordinates of ``x`` ``[B, T, H, D]``."""
    x_rot = x[..., :rope_dim].float()
    x_pass = x[..., rope_dim:]
    half = rope_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) * 2.0 / rope_dim))
    # positions: [B, T] -> freqs: [B, T, 1, half]
    freqs = positions.float().unsqueeze(-1) * inv_freq.view(1, 1, half)
    cos = freqs.cos().unsqueeze(2)
    sin = freqs.sin().unsqueeze(2)
    if neox:
        x1 = x_rot[..., :half]
        x2 = x_rot[..., half:]
        out_rot = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    else:
        x1 = x_rot[..., 0::2]
        x2 = x_rot[..., 1::2]
        o1 = x1 * cos - x2 * sin
        o2 = x1 * sin + x2 * cos
        out_rot = torch.stack([o1, o2], dim=-1).flatten(-2)
    return torch.cat([out_rot.to(x.dtype), x_pass], dim=-1)


@dataclass
class CaptureResult:
    """Outputs from a layer-streamed Bonsai 9B corpus pass."""

    residual_last: dict[int, np.ndarray]  # layer -> [N, hidden_size] float32
    residual_window: dict[int, np.ndarray] = field(default_factory=dict)  # layer -> [N*W, hidden_size] float32
    mlp_pre_down_last: dict[int, np.ndarray] = field(default_factory=dict)  # layer -> [N, ffn_hidden] float32
    mlp_out_last: dict[int, np.ndarray] = field(default_factory=dict)  # layer -> [N, hidden_size] float32
    attn_pre_out_last: dict[int, np.ndarray] = field(default_factory=dict)  # layer -> [N, hidden_size] float32
    attn_out_last: dict[int, np.ndarray] = field(default_factory=dict)  # layer -> [N, hidden_size] float32
    prefix_states: dict[int, list[np.ndarray]] = field(default_factory=dict)  # layer -> list of [T_i, hidden] fp16
    logits_last: np.ndarray | None = None  # [N, vocab_size] or selected logits
    tracked_logits: dict[int, np.ndarray] = field(default_factory=dict)  # token_id -> [N] float32
    top1_token_ids: np.ndarray | None = None
    top1_logits: np.ndarray | None = None


class Qwen35StreamedEngine:
    """Memory-efficient layer-streamed PyTorch executor for Ternary-Bonsai-2-9B on RTX 3050."""

    def __init__(
        self,
        gguf_path: str | Path,
        *,
        device: str = "cuda",
        compute_dtype: torch.dtype = torch.float16,
        rope_neox: bool = True,
        gdn_interleave_heads: bool = False,
        thermal_guard: ThermalGuard | None = None,
    ) -> None:
        self.gguf_path = Path(gguf_path)
        self.reader = BonsaiGGUFReader(self.gguf_path)
        self.config = Qwen35Config.from_gguf(self.reader)
        self.device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
        self.compute_dtype = compute_dtype if self.device.type == "cuda" else torch.float32
        self.rope_neox = rope_neox
        self.gdn_interleave_heads = gdn_interleave_heads
        self.thermal_guard = thermal_guard
        self._hadamard_signs_dev: dict[int, torch.Tensor | None] = {}

    def _rotate_activation_for(self, x: torch.Tensor, tensor_name: str) -> torch.Tensor:
        """Apply exact activation-side PrismML Hadamard transform ``FWHT(x * signs)`` when tensor is folded.

        Uses exact algebraic identity ``x @ ((W_f @ H) * D)^T = FWHT(x * d) @ W_f^T`` so we never
        have to un-rotate 50M-1B element weight matrices during forward passes!
        """
        had = self.reader.hadamard
        if not (had.enabled and had.is_folded(tensor_name)):
            return x
        cols = x.shape[-1]
        if cols not in self._hadamard_signs_dev:
            s_np = had.signs_for_width(cols)
            self._hadamard_signs_dev[cols] = (
                torch.from_numpy(s_np.astype(np.float32)).to(self.device) if s_np is not None else None
            )
        signs_t = self._hadamard_signs_dev[cols]
        xf = x.float()
        if signs_t is not None:
            xf = xf * signs_t
        return fwht_blocks_torch(xf, had.block_size).to(x.dtype)

    def _folded_linear(self, x: torch.Tensor, weight: torch.Tensor, tensor_name: str, *, out_fp32: bool = False) -> torch.Tensor:
        xr = self._rotate_activation_for(x, tensor_name)
        y = F.linear(xr.to(weight.dtype), weight)
        return y.float() if out_fp32 else y

    def close(self) -> None:
        self.reader.close()

    def __enter__(self) -> Qwen35StreamedEngine:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _to_dev(self, t: torch.Tensor, *, fp32: bool = False) -> torch.Tensor:
        dt = torch.float32 if fp32 else self.compute_dtype
        return t.to(device=self.device, dtype=dt, non_blocking=True)

    def _load_layer_weights(self, lid: int) -> dict[str, torch.Tensor]:
        """GPU-direct dequantize one physical decoder block from mmap GGUF (~8 ms on RTX 3050!)."""
        r = self.reader
        dev = self.device
        dt = self.compute_dtype
        is_full = self.config.layer_types[lid] == "full_attention"
        w: dict[str, torch.Tensor] = {
            "attn_norm": r.read_tensor_device(f"blk.{lid}.attn_norm.weight", device=dev, dtype=torch.float32),
            "post_attn_norm": r.read_tensor_device(
                f"blk.{lid}.post_attention_norm.weight", device=dev, dtype=torch.float32
            ),
            "ffn_gate": r.read_tensor_device(f"blk.{lid}.ffn_gate.weight", device=dev, dtype=dt),
            "ffn_up": r.read_tensor_device(f"blk.{lid}.ffn_up.weight", device=dev, dtype=dt),
            "ffn_down": r.read_tensor_device(f"blk.{lid}.ffn_down.weight", device=dev, dtype=dt),
        }
        if is_full:
            w["attn_q"] = r.read_tensor_device(f"blk.{lid}.attn_q.weight", device=dev, dtype=dt)
            w["attn_k"] = r.read_tensor_device(f"blk.{lid}.attn_k.weight", device=dev, dtype=dt)
            w["attn_v"] = r.read_tensor_device(f"blk.{lid}.attn_v.weight", device=dev, dtype=dt)
            w["attn_o"] = r.read_tensor_device(f"blk.{lid}.attn_output.weight", device=dev, dtype=dt)
            w["q_norm"] = r.read_tensor_device(f"blk.{lid}.attn_q_norm.weight", device=dev, dtype=torch.float32)
            w["k_norm"] = r.read_tensor_device(f"blk.{lid}.attn_k_norm.weight", device=dev, dtype=torch.float32)
        else:
            w["attn_qkv"] = r.read_tensor_device(f"blk.{lid}.attn_qkv.weight", device=dev, dtype=dt)
            w["attn_gate"] = r.read_tensor_device(f"blk.{lid}.attn_gate.weight", device=dev, dtype=dt)
            w["ssm_out"] = r.read_tensor_device(f"blk.{lid}.ssm_out.weight", device=dev, dtype=dt)
            w["ssm_alpha"] = r.read_tensor_device(f"blk.{lid}.ssm_alpha.weight", device=dev, dtype=torch.float32)
            w["ssm_beta"] = r.read_tensor_device(f"blk.{lid}.ssm_beta.weight", device=dev, dtype=torch.float32)
            w["ssm_conv1d"] = r.read_tensor_device(f"blk.{lid}.ssm_conv1d.weight", device=dev, dtype=torch.float32)
            w["ssm_norm"] = r.read_tensor_device(f"blk.{lid}.ssm_norm.weight", device=dev, dtype=torch.float32)
            w["ssm_a"] = r.read_tensor_device(f"blk.{lid}.ssm_a", device=dev, dtype=torch.float32)
            w["ssm_dt_bias"] = r.read_tensor_device(f"blk.{lid}.ssm_dt.bias", device=dev, dtype=torch.float32)
        return w

    def _run_full_attention(
        self,
        x_norm: torch.Tensor,
        w: dict[str, torch.Tensor],
        lid: int,
        positions: torch.Tensor,
        valid_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact Qwen3.5 full-attention block (GQA + QK-norm + partial RoPE + sigmoid gate)."""
        cfg = self.config
        bsz, seqlen, _ = x_norm.shape

        q_full = self._folded_linear(x_norm, w["attn_q"], f"blk.{lid}.attn_q.weight").view(
            bsz, seqlen, cfg.n_heads, 2, cfg.head_dim
        )
        q = q_full[:, :, :, 0, :]
        gate = q_full[:, :, :, 1, :].reshape(bsz, seqlen, cfg.n_heads * cfg.head_dim)

        k = self._folded_linear(x_norm, w["attn_k"], f"blk.{lid}.attn_k.weight").view(
            bsz, seqlen, cfg.n_kv_heads, cfg.head_dim
        )
        v = self._folded_linear(x_norm, w["attn_v"], f"blk.{lid}.attn_v.weight").view(
            bsz, seqlen, cfg.n_kv_heads, cfg.head_dim
        )

        q = rms_norm(q, w["q_norm"], cfg.rms_eps)
        k = rms_norm(k, w["k_norm"], cfg.rms_eps)

        q = apply_partial_rope(q, positions, rope_dim=cfg.rope_dim, theta=cfg.rope_theta, neox=self.rope_neox)
        k = apply_partial_rope(k, positions, rope_dim=cfg.rope_dim, theta=cfg.rope_theta, neox=self.rope_neox)

        repeat_factor = cfg.n_heads // cfg.n_kv_heads
        if repeat_factor > 1:
            k = k.repeat_interleave(repeat_factor, dim=2)
            v = v.repeat_interleave(repeat_factor, dim=2)

        q_t = q.transpose(1, 2).float()
        k_t = k.transpose(1, 2).float()
        v_t = v.transpose(1, 2).float()
        scale = 1.0 / math.sqrt(cfg.head_dim)
        scores = torch.matmul(q_t, k_t.transpose(-2, -1)) * scale
        causal = torch.triu(torch.ones((seqlen, seqlen), device=x_norm.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal.view(1, 1, seqlen, seqlen), float("-inf"))
        if valid_mask is not None:
            key_pad = ~valid_mask[:, None, None, :]
            scores = scores.masked_fill(key_pad, float("-inf"))
            scores = torch.where(torch.isfinite(scores).any(dim=-1, keepdim=True), scores, torch.zeros_like(scores))
        probs = F.softmax(scores, dim=-1)
        ctx = torch.matmul(probs, v_t).transpose(1, 2).reshape(bsz, seqlen, cfg.n_heads * cfg.head_dim)

        pre_out = ctx * torch.sigmoid(gate.float())
        out = self._folded_linear(pre_out, w["attn_o"], f"blk.{lid}.attn_output.weight", out_fp32=True)
        return out, pre_out

    def _run_linear_attention_gdn(
        self,
        x_norm: torch.Tensor,
        w: dict[str, torch.Tensor],
        lid: int,
        valid_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact Qwen3.5 Gated DeltaNet linear-attention block matching `qwen35.cpp`."""
        cfg = self.config
        bsz, seqlen, _ = x_norm.shape

        hk = cfg.ssm_group_count
        sk = cfg.ssm_state_size
        hv = cfg.ssm_time_step_rank
        sv = cfg.ssm_inner_size // hv
        k_conv_len = cfg.ssm_conv_kernel

        qkv_mixed = self._folded_linear(x_norm, w["attn_qkv"], f"blk.{lid}.attn_qkv.weight", out_fp32=True)
        z = self._folded_linear(x_norm, w["attn_gate"], f"blk.{lid}.attn_gate.weight", out_fp32=True).view(
            bsz, seqlen, hv, sv
        )
        beta = torch.sigmoid(self._folded_linear(x_norm, w["ssm_beta"], f"blk.{lid}.ssm_beta.weight", out_fp32=True))
        alpha = self._folded_linear(x_norm, w["ssm_alpha"], f"blk.{lid}.ssm_alpha.weight", out_fp32=True)
        gate = F.softplus(alpha + w["ssm_dt_bias"].view(1, 1, hv)) * w["ssm_a"].view(1, 1, hv)

        if valid_mask is not None:
            vm = valid_mask.float().unsqueeze(-1)
            qkv_mixed = qkv_mixed * vm
            beta = beta * vm
            gate = gate * vm

        conv_w = w["ssm_conv1d"].unsqueeze(1)
        qkv_t = qkv_mixed.transpose(1, 2)
        qkv_padded = F.pad(qkv_t, (k_conv_len - 1, 0))
        conv_out = F.conv1d(qkv_padded, conv_w, groups=qkv_t.shape[1]).transpose(1, 2)
        conv_out = F.silu(conv_out)

        qk_dim = hk * sk
        q_conv = conv_out[:, :, :qk_dim].view(bsz, seqlen, hk, sk)
        k_conv = conv_out[:, :, qk_dim : 2 * qk_dim].view(bsz, seqlen, hk, sk)
        v_conv = conv_out[:, :, 2 * qk_dim :].view(bsz, seqlen, hv, sv)

        q_conv = q_conv * torch.rsqrt(q_conv.pow(2).sum(dim=-1, keepdim=True) + cfg.rms_eps)
        k_conv = k_conv * torch.rsqrt(k_conv.pow(2).sum(dim=-1, keepdim=True) + cfg.rms_eps)
        q_conv = q_conv * (1.0 / math.sqrt(sk))

        if hv != hk:
            rep = hv // hk
            if self.gdn_interleave_heads:
                q_conv = q_conv.repeat_interleave(rep, dim=2)
                k_conv = k_conv.repeat_interleave(rep, dim=2)
            else:
                q_conv = q_conv.repeat(1, 1, rep, 1)
                k_conv = k_conv.repeat(1, 1, rep, 1)

        # Exact chunked parallel Gated DeltaNet (WY-representation, CS=64) matching delta-net-base.cpp!
        # Zero out padded positions' beta/gate/q/k/v so left-padding leaves state identically zero.
        if valid_mask is not None:
            vm4 = valid_mask.float().view(bsz, seqlen, 1, 1)
            vm3 = valid_mask.float().view(bsz, seqlen, 1)
            q_conv = q_conv * vm4
            k_conv = k_conv * vm4
            v_conv = v_conv * vm4
            beta = beta * vm3
            gate = gate * vm3

        # Permute to [B, hv, T, d] for fast chunked BLAS matmuls
        q_h = q_conv.transpose(1, 2).contiguous()  # [B, hv, T, sk]
        k_h = k_conv.transpose(1, 2).contiguous()  # [B, hv, T, sk]
        v_h = v_conv.transpose(1, 2).contiguous()  # [B, hv, T, sv]
        b_h = beta.transpose(1, 2).contiguous()    # [B, hv, T]
        g_h = gate.transpose(1, 2).contiguous()    # [B, hv, T]

        chunk_size = 64
        pad_t = (chunk_size - (seqlen % chunk_size)) % chunk_size
        if pad_t > 0:
            q_h = F.pad(q_h, (0, 0, 0, pad_t))
            k_h = F.pad(k_h, (0, 0, 0, pad_t))
            v_h = F.pad(v_h, (0, 0, 0, pad_t))
            b_h = F.pad(b_h, (0, pad_t))
            g_h = F.pad(g_h, (0, pad_t))

        total_t = seqlen + pad_t
        n_chunks = total_t // chunk_size

        q_c = q_h.view(bsz, hv, n_chunks, chunk_size, sk)
        k_c = k_h.view(bsz, hv, n_chunks, chunk_size, sk)
        v_c = v_h.view(bsz, hv, n_chunks, chunk_size, sv)
        b_c = b_h.view(bsz, hv, n_chunks, chunk_size)
        g_c = g_h.view(bsz, hv, n_chunks, chunk_size)

        g_cs = g_c.cumsum(dim=-1)  # [B, hv, n_chunks, C]
        # Lower-triangular decay mask exp(g_cs[i] - g_cs[j]) for i >= j
        diff = g_cs.unsqueeze(-1) - g_cs.unsqueeze(-2)  # [B, hv, n_chunks, C, C]
        tril_mask = torch.tril(torch.ones((chunk_size, chunk_size), device=x_norm.device, dtype=torch.bool))
        strict_tril = torch.tril(torch.ones((chunk_size, chunk_size), device=x_norm.device, dtype=torch.bool), diagonal=-1)
        decay = torch.exp(diff.masked_fill(~tril_mask, -1e9)) * tril_mask.float()

        kb_c = k_c * b_c.unsqueeze(-1)
        vb_c = v_c * b_c.unsqueeze(-1)
        # (I + strict_tril( (kb @ k^T) * decay ))
        eye = torch.eye(chunk_size, device=x_norm.device, dtype=torch.float32)
        lhs = eye + torch.matmul(kb_c, k_c.transpose(-2, -1)) * decay * strict_tril.float()

        # Solve lhs @ [U, W] = [vb_c, kb_c * exp(g_cs)] in one triangular solve!
        exp_g_cs = torch.exp(g_cs).unsqueeze(-1)  # [B, hv, n_chunks, C, 1]
        rhs = torch.cat([vb_c, kb_c * exp_g_cs], dim=-1)  # [B, hv, n_chunks, C, sv + sk]
        sol = torch.linalg.solve_triangular(lhs, rhs, upper=False, unitriangular=True)
        u_all = sol[..., :sv]  # [B, hv, n_chunks, C, sv]
        w_all = sol[..., sv:]  # [B, hv, n_chunks, C, sk]

        qk_decay = torch.matmul(q_c, k_c.transpose(-2, -1)) * decay  # [B, hv, n_chunks, C, C]
        g_end = g_cs[..., -1:]  # [B, hv, n_chunks, 1]
        exp_g_end = torch.exp(g_end).unsqueeze(-1)  # [B, hv, n_chunks, 1, 1]
        k_decay_tail = k_c * torch.exp(g_end - g_cs).unsqueeze(-1)  # [B, hv, n_chunks, C, sk]

        # Inter-chunk recurrence: ONLY n_chunks iterations (e.g. 4-8 instead of 475)!
        # State S: [B, hv, sv, sk]
        state = torch.zeros((bsz, hv, sv, sk), device=x_norm.device, dtype=torch.float32)
        out_chunks = torch.empty((bsz, hv, n_chunks, chunk_size, sv), device=x_norm.device, dtype=torch.float32)
        for ci in range(n_chunks):
            # v_new = U - W @ S^T  ([B, hv, C, sv])
            v_new = u_all[:, :, ci] - torch.matmul(w_all[:, :, ci], state.transpose(-2, -1))
            o_intra = torch.matmul(qk_decay[:, :, ci], v_new)
            o_inter = torch.matmul(q_c[:, :, ci] * exp_g_cs[:, :, ci], state.transpose(-2, -1))
            out_chunks[:, :, ci] = o_intra + o_inter
            # S = exp(g_end) * S + v_new^T @ k_decay_tail
            state = state * exp_g_end[:, :, ci] + torch.matmul(v_new.transpose(-2, -1), k_decay_tail[:, :, ci])

        out_steps = out_chunks.reshape(bsz, hv, total_t, sv)[:, :, :seqlen, :].transpose(1, 2).contiguous()

        normed = rms_norm(out_steps, w["ssm_norm"], cfg.rms_eps)
        gated = normed * F.silu(z)  # [B, T, hv, sv]
        # When PrismML hadamard gdn_v_grouped=True, ssm_out.weight input columns are in
        # grouped order [hk, l_expand, sv] whereas GGUF qkv/gate/a/dt are tiled [l_expand, hk, sv].
        ssm_out_name = f"blk.{lid}.ssm_out.weight"
        l_expand = hv // hk
        if (
            l_expand > 1
            and self.reader.hadamard.enabled
            and self.reader.hadamard.gdn_v_grouped
            and ssm_out_name in self.reader.hadamard.weight_names
        ):
            gated = gated.view(bsz, seqlen, l_expand, hk, sv).permute(0, 1, 3, 2, 4).contiguous()
        pre_out = gated.reshape(bsz, seqlen, hv * sv)
        out = self._folded_linear(pre_out, w["ssm_out"], ssm_out_name, out_fp32=True)
        return out, pre_out

    def _run_layer_on_batch(
        self,
        h: torch.Tensor,
        w: dict[str, torch.Tensor],
        lid: int,
        positions: torch.Tensor,
        valid_mask: torch.Tensor | None,
        *,
        hook_fn: Callable[[int, torch.Tensor, dict[str, torch.Tensor]], torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        cfg = self.config
        x_norm = rms_norm(h, w["attn_norm"], cfg.rms_eps)
        if cfg.layer_types[lid] == "full_attention":
            attn_out, attn_pre_out = self._run_full_attention(x_norm, w, lid, positions, valid_mask)
        else:
            attn_out, attn_pre_out = self._run_linear_attention_gdn(x_norm, w, lid, valid_mask)

        h_mid = h + attn_out
        post_norm = rms_norm(h_mid, w["post_attn_norm"], cfg.rms_eps)
        mlp_pre_down = F.silu(
            self._folded_linear(post_norm, w["ffn_gate"], f"blk.{lid}.ffn_gate.weight", out_fp32=True)
        ) * self._folded_linear(post_norm, w["ffn_up"], f"blk.{lid}.ffn_up.weight", out_fp32=True)
        mlp_out = self._folded_linear(mlp_pre_down, w["ffn_down"], f"blk.{lid}.ffn_down.weight", out_fp32=True)
        h_out = h_mid + mlp_out

        aux = {
            "attn_pre_out": attn_pre_out,
            "attn_out": attn_out,
            "mlp_pre_down": mlp_pre_down,
            "mlp_out": mlp_out,
        }
        if hook_fn is not None:
            h_out = hook_fn(lid, h_out, aux)
        return h_out, aux

    def _compute_lm_head_logits(
        self,
        h_last_list: list[torch.Tensor],
        *,
        full_logits: bool = False,
        tracked_token_ids: list[int] | None = None,
    ) -> tuple[np.ndarray | None, dict[int, np.ndarray], np.ndarray, np.ndarray]:
        """Apply final RMSNorm + activation-side Hadamard + chunked mmap LM head (zero 4 GB RAM spike!)."""
        out_norm_w = self._to_dev(self.reader.read_tensor_fp32("output_norm.weight", unrotate=False), fp32=True)
        h_all = torch.cat(h_last_list, dim=0).to(self.device)  # [N, hidden]
        h_normed = rms_norm(h_all, out_norm_w, self.config.rms_eps)
        h_rot = self._rotate_activation_for(h_normed, "output.weight").to(self.compute_dtype)
        del out_norm_w, h_normed, h_all

        n_items = h_rot.shape[0]
        vocab_size = int(self.reader.tensors["output.weight"].shape_row_major[0])
        chunk_rows = 32768

        full_out = np.empty((n_items, vocab_size), dtype=np.float32) if full_logits else None
        tracked = {int(t): np.empty(n_items, dtype=np.float32) for t in (tracked_token_ids or [])}
        best_val = torch.full((n_items,), float("-inf"), device=self.device, dtype=torch.float32)
        best_idx = torch.zeros((n_items,), device=self.device, dtype=torch.long)

        for r0 in range(0, vocab_size, chunk_rows):
            r1 = min(r0 + chunk_rows, vocab_size)
            w_chunk = self.reader.read_rows_raw_device(
                "output.weight", r0, r1, device=self.device, dtype=self.compute_dtype
            )
            logits_chunk = F.linear(h_rot, w_chunk).float()
            if full_out is not None:
                full_out[:, r0:r1] = logits_chunk.cpu().numpy()
            c_max, c_arg = logits_chunk.max(dim=-1)
            better = c_max > best_val
            best_val = torch.where(better, c_max, best_val)
            best_idx = torch.where(better, c_arg + r0, best_idx)
            for tid in tracked:
                if r0 <= tid < r1:
                    tracked[tid][:] = logits_chunk[:, tid - r0].cpu().numpy()
            del w_chunk, logits_chunk

        del h_rot
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return full_out, tracked, best_idx.cpu().numpy(), best_val.cpu().numpy()

    @torch.inference_mode()
    def forward_single_logits(self, token_ids: list[int]) -> np.ndarray:
        """Exact full-vocabulary next-token logits for a single prompt (used for parity checks)."""
        cap = self.stream_corpus(
            [token_ids],
            batch_size=1,
            capture_residual_layers=(),
            full_logits=True,
        )
        assert cap.logits_last is not None
        return cap.logits_last[0]

    @torch.inference_mode()
    def stream_corpus(
        self,
        token_id_lists: list[list[int]],
        *,
        batch_size: int = 8,
        capture_residual_layers: tuple[int, ...] | list[int] | None = None,
        window_layers: tuple[int, ...] | list[int] = (),
        window_tokens: int = 4,
        vpd_layers: tuple[int, ...] | list[int] = (),
        cache_prefix_layers: tuple[int, ...] | list[int] = (),
        tracked_token_ids: list[int] | None = None,
        full_logits: bool = False,
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> CaptureResult:
        """Stream all 32 layers ONCE over an entire corpus of tokenized prompts on RTX 3050.

        Keeps per-sequence hidden states in CPU RAM (FP16) between layers and moves only
        one mini-batch + one physical layer to GPU at a time (~420 MiB layer + <150 MiB batch).
        """
        n_items = len(token_id_lists)
        if n_items == 0:
            raise ValueError("token_id_lists must be non-empty")

        res_layers = (
            set(range(self.config.n_layers))
            if capture_residual_layers is None
            else set(int(i) for i in capture_residual_layers)
        )
        win_layers = set(int(i) for i in window_layers)
        vpd_set = set(int(i) for i in vpd_layers)
        prefix_set = set(int(i) for i in cache_prefix_layers)

        # Group sequences into length-sorted mini-batches so left-padding overhead stays minimal
        order = sorted(range(n_items), key=lambda i: len(token_id_lists[i]))
        batches: list[list[int]] = [order[i : i + batch_size] for i in range(0, n_items, batch_size)]

        # Embed every batch once using fast row-indexed PTQ1_0 lookup
        batch_states: list[torch.Tensor] = []
        batch_masks: list[torch.Tensor] = []
        batch_pos: list[torch.Tensor] = []
        for idxs in batches:
            max_len = max(len(token_id_lists[i]) for i in idxs)
            bsz = len(idxs)
            flat_ids: list[int] = []
            mask = torch.zeros((bsz, max_len), dtype=torch.bool)
            pos = torch.zeros((bsz, max_len), dtype=torch.long)
            for b, idx in enumerate(idxs):
                toks = token_id_lists[idx]
                pad = max_len - len(toks)
                flat_ids.extend([0] * pad + toks)
                mask[b, pad:] = True
                pos[b, pad:] = torch.arange(len(toks), dtype=torch.long)
            emb = self.reader.read_embedding_rows_fp32(flat_ids, unrotate=True).view(
                bsz, max_len, self.config.hidden_size
            )
            emb = emb * mask.float().unsqueeze(-1)
            batch_states.append(emb.to(torch.float16).contiguous())  # stored on CPU RAM
            batch_masks.append(mask)
            batch_pos.append(pos)

        residual_last = {l: np.empty((n_items, self.config.hidden_size), dtype=np.float32) for l in res_layers}
        residual_window = {
            l: np.empty((n_items, window_tokens, self.config.hidden_size), dtype=np.float32) for l in win_layers
        }
        mlp_pre_down_last = {l: np.empty((n_items, self.config.ffn_hidden), dtype=np.float32) for l in vpd_set}
        mlp_out_last = {l: np.empty((n_items, self.config.hidden_size), dtype=np.float32) for l in vpd_set}
        attn_pre_out_last = {l: np.empty((n_items, self.config.hidden_size), dtype=np.float32) for l in vpd_set}
        attn_out_last = {l: np.empty((n_items, self.config.hidden_size), dtype=np.float32) for l in vpd_set}
        prefix_states: dict[int, list[np.ndarray]] = {l: [np.empty((0,), dtype=np.float16)] * n_items for l in prefix_set}

        for lid in range(self.config.n_layers):
            if self.thermal_guard is not None and lid % 4 == 0:
                self.thermal_guard.check(label=f"layer_{lid}")

            # Cache pre-layer input states if this layer is an intervention entry point
            if lid in prefix_set:
                for b_idx, idxs in enumerate(batches):
                    st_cpu = batch_states[b_idx]
                    m_cpu = batch_masks[b_idx]
                    for loc_b, orig_i in enumerate(idxs):
                        valid_len = int(m_cpu[loc_b].sum().item())
                        prefix_states[lid][orig_i] = st_cpu[loc_b, -valid_len:].numpy().copy()

            w = self._load_layer_weights(lid)
            for b_idx, idxs in enumerate(batches):
                h_gpu = batch_states[b_idx].to(device=self.device, dtype=torch.float32)
                m_gpu = batch_masks[b_idx].to(device=self.device)
                p_gpu = batch_pos[b_idx].to(device=self.device)

                h_out, aux = self._run_layer_on_batch(h_gpu, w, lid, p_gpu, m_gpu)
                batch_states[b_idx] = h_out.to(device="cpu", dtype=torch.float16)

                if lid in res_layers:
                    last_np = h_out[:, -1, :].cpu().numpy()
                    for loc_b, orig_i in enumerate(idxs):
                        residual_last[lid][orig_i] = last_np[loc_b]

                if lid in win_layers:
                    w_len = min(window_tokens, h_out.shape[1])
                    win_np = h_out[:, -w_len:, :].cpu().numpy()
                    for loc_b, orig_i in enumerate(idxs):
                        residual_window[lid][orig_i, -w_len:] = win_np[loc_b]
                        if w_len < window_tokens:
                            residual_window[lid][orig_i, : window_tokens - w_len] = win_np[loc_b, 0]

                if lid in vpd_set:
                    mpd_np = aux["mlp_pre_down"][:, -1, :].cpu().numpy()
                    mo_np = aux["mlp_out"][:, -1, :].cpu().numpy()
                    apo_np = aux["attn_pre_out"][:, -1, :].cpu().numpy()
                    ao_np = aux["attn_out"][:, -1, :].cpu().numpy()
                    for loc_b, orig_i in enumerate(idxs):
                        mlp_pre_down_last[lid][orig_i] = mpd_np[loc_b]
                        mlp_out_last[lid][orig_i] = mo_np[loc_b]
                        attn_pre_out_last[lid][orig_i] = apo_np[loc_b]
                        attn_out_last[lid][orig_i] = ao_np[loc_b]

                del h_gpu, m_gpu, p_gpu, h_out, aux

            del w
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            if progress_cb is not None:
                progress_cb(lid + 1, self.config.n_layers)

        # Gather final last-token hidden state in original order
        last_ordered = [torch.empty((1, self.config.hidden_size), dtype=torch.float32)] * n_items
        for b_idx, idxs in enumerate(batches):
            st_last = batch_states[b_idx][:, -1, :].float()
            for loc_b, orig_i in enumerate(idxs):
                last_ordered[orig_i] = st_last[loc_b : loc_b + 1]

        del batch_states
        gc.collect()

        full_out, tracked, top1_ids, top1_vals = self._compute_lm_head_logits(
            last_ordered,
            full_logits=full_logits,
            tracked_token_ids=tracked_token_ids,
        )
        return CaptureResult(
            residual_last=residual_last,
            residual_window={l: arr.reshape(-1, self.config.hidden_size) for l, arr in residual_window.items()},
            mlp_pre_down_last=mlp_pre_down_last,
            mlp_out_last=mlp_out_last,
            attn_pre_out_last=attn_pre_out_last,
            attn_out_last=attn_out_last,
            prefix_states=prefix_states,
            logits_last=full_out,
            tracked_logits=tracked,
            top1_token_ids=top1_ids,
            top1_logits=top1_vals,
        )

    @torch.inference_mode()
    def stream_from_prefix_with_interventions(
        self,
        prefix_seq_list: list[np.ndarray],
        *,
        start_layer: int,
        interventions: list[dict[str, Any]],
        tracked_token_ids: list[int],
        batch_size: int = 8,
    ) -> dict[str, dict[int, np.ndarray]]:
        """Run batched causal interventions starting from cached ``start_layer`` prefix states.

        Each entry in ``interventions`` has:
          - ``name``: str
          - ``mode``: ``"baseline"`` | ``"add_last"`` | ``"ablate_dir_last"``
          - ``vector``: optional ``np.ndarray`` of shape ``[hidden_size]`` (unit-norm or scaled)
          - ``coeff``: float scaling dose (for ``add_last``) or ablation strength (for ``ablate_dir_last``)

        Streams layers ``start_layer .. n_layers - 1`` ONCE for ALL interventions simultaneously
        so evaluating real SAE/VPD features + multiple matched-norm shams takes seconds on RTX 3050!
        """
        n_items = len(prefix_seq_list)
        n_iv = len(interventions)
        order = sorted(range(n_items), key=lambda i: prefix_seq_list[i].shape[0])
        batches: list[list[int]] = [order[i : i + batch_size] for i in range(0, n_items, batch_size)]

        # Prepare per-intervention batch state buffers on CPU RAM (FP16)
        iv_batch_states: list[list[torch.Tensor]] = []
        batch_masks: list[torch.Tensor] = []
        batch_pos: list[torch.Tensor] = []
        for idxs in batches:
            max_len = max(prefix_seq_list[i].shape[0] for i in idxs)
            bsz = len(idxs)
            mask = torch.zeros((bsz, max_len), dtype=torch.bool)
            pos = torch.zeros((bsz, max_len), dtype=torch.long)
            for b, idx in enumerate(idxs):
                tlen = prefix_seq_list[idx].shape[0]
                pad = max_len - tlen
                mask[b, pad:] = True
                pos[b, pad:] = torch.arange(tlen, dtype=torch.long)
            batch_masks.append(mask)
            batch_pos.append(pos)

        base_batches: list[torch.Tensor] = []
        for b_idx, idxs in enumerate(batches):
            max_len = batch_masks[b_idx].shape[1]
            bsz = len(idxs)
            arr = torch.zeros((bsz, max_len, self.config.hidden_size), dtype=torch.float16)
            for b, idx in enumerate(idxs):
                tlen = prefix_seq_list[idx].shape[0]
                arr[b, -tlen:] = torch.from_numpy(prefix_seq_list[idx])
            base_batches.append(arr)

        for iv in interventions:
            mode = str(iv.get("mode", "baseline"))
            vec = iv.get("vector")
            coeff = float(iv.get("coeff", 0.0))
            vec_t = torch.from_numpy(np.asarray(vec, dtype=np.float32)) if vec is not None else None
            cloned: list[torch.Tensor] = []
            for base_b in base_batches:
                b_copy = base_b.clone()
                if mode == "add_last" and vec_t is not None and coeff != 0.0:
                    last = b_copy[:, -1, :].float() + coeff * vec_t.view(1, -1)
                    b_copy[:, -1, :] = last.to(torch.float16)
                elif mode == "ablate_dir_last" and vec_t is not None and coeff != 0.0:
                    u = vec_t / vec_t.norm().clamp_min(1e-12)
                    last = b_copy[:, -1, :].float()
                    proj = (last @ u).unsqueeze(-1) * u.view(1, -1)
                    b_copy[:, -1, :] = (last - coeff * proj).to(torch.float16)
                cloned.append(b_copy)
            iv_batch_states.append(cloned)

        del base_batches

        # Stream each remaining layer ONCE across all interventions & mini-batches
        for lid in range(start_layer, self.config.n_layers):
            if self.thermal_guard is not None and lid % 4 == 0:
                self.thermal_guard.check(label=f"iv_layer_{lid}")
            w = self._load_layer_weights(lid)
            for iv_idx in range(n_iv):
                for b_idx in range(len(batches)):
                    h_gpu = iv_batch_states[iv_idx][b_idx].to(device=self.device, dtype=torch.float32)
                    m_gpu = batch_masks[b_idx].to(device=self.device)
                    p_gpu = batch_pos[b_idx].to(device=self.device)
                    h_out, _ = self._run_layer_on_batch(h_gpu, w, lid, p_gpu, m_gpu)
                    iv_batch_states[iv_idx][b_idx] = h_out.to(device="cpu", dtype=torch.float16)
                    del h_gpu, m_gpu, p_gpu, h_out
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
            del w
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        # Project all (n_iv * n_items) final states through LM head ONCE
        all_last: list[torch.Tensor] = []
        for iv_idx in range(n_iv):
            ordered_last = [torch.empty((1, self.config.hidden_size), dtype=torch.float32)] * n_items
            for b_idx, idxs in enumerate(batches):
                st_last = iv_batch_states[iv_idx][b_idx][:, -1, :].float()
                for loc_b, orig_i in enumerate(idxs):
                    ordered_last[orig_i] = st_last[loc_b : loc_b + 1]
            all_last.extend(ordered_last)

        del iv_batch_states
        gc.collect()

        _, tracked_flat, _, _ = self._compute_lm_head_logits(
            all_last,
            full_logits=False,
            tracked_token_ids=tracked_token_ids,
        )
        out: dict[str, dict[int, np.ndarray]] = {}
        for iv_idx, iv in enumerate(interventions):
            s0 = iv_idx * n_items
            s1 = s0 + n_items
            out[str(iv["name"])] = {int(tid): tracked_flat[int(tid)][s0:s1].copy() for tid in tracked_token_ids}
        return out
