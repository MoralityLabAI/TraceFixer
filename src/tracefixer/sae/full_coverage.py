"""Full 32-layer Bonsai 9B BitAgent SAE coverage utilities.

Provides:
  1. Deterministic strided+tail token selection (``select_rich_positions``) so early,
     middle, and late layers see diverse prompt structure as well as the decision token.
  2. Disk-backed single-pass 32-layer streaming extraction (``stream_corpus_to_disk``)
     that reuses ``Qwen35StreamedEngine`` while keeping RTX 3050 VRAM and host RAM bounded.
  3. ``TopKSAEv2`` with scalar RMS centering (angle/FVU-preserving across 32 depths),
     warmup+cosine LR schedule, gradient clipping, AuxK revival, and periodic dead-atom
     resampling on high-error dev residuals.
  4. Paired split evaluation metrics and non-parametric paired comparison helpers.
"""

from __future__ import annotations

import gc
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from tracefixer.models.qwen35_stream import Qwen35StreamedEngine
from tracefixer.schema import sha256_file


def select_rich_positions(seq_len: int, n_strided: int, n_tail: int) -> np.ndarray:
    """Select ``n_strided`` evenly spaced body positions + ``n_tail`` contiguous tail positions."""
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")
    total_want = n_strided + n_tail
    if total_want <= 0:
        raise ValueError("n_strided + n_tail must be positive")
    if seq_len <= total_want:
        # Repeat earliest valid index on the left (matching left-pad semantics) so length is exact
        pad_n = total_want - seq_len
        return np.concatenate([np.zeros(pad_n, dtype=np.int64), np.arange(seq_len, dtype=np.int64)])

    tail_start = seq_len - n_tail
    tail_pos = np.arange(tail_start, seq_len, dtype=np.int64)
    if n_strided == 0:
        return tail_pos
    body_pos = np.linspace(0, tail_start - 1, num=n_strided, dtype=np.int64)
    return np.concatenate([body_pos, tail_pos])


@dataclass(frozen=True)
class SAEv2Config:
    d_in: int = 4096
    d_latent: int = 1024
    top_k: int = 32
    steps: int = 1200
    batch_size: int = 128
    lr: float = 2e-3
    min_lr_ratio: float = 0.05
    warmup_frac: float = 0.05
    grad_clip: float = 1.0
    aux_dead_coeff: float = 0.0625
    aux_k: int = 64
    dead_after_steps: int = 40
    resample_every: int = 300
    resample_dead_after: int = 150
    max_resample_frac: float = 0.25
    use_scalar_rms_scale: bool = True
    seed: int = 42


class TopKSAEv2(nn.Module):
    """Centered, scalar-RMS-scaled TopK SAE with unit-norm decoder columns."""

    def __init__(self, d_in: int, d_latent: int, top_k: int) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_latent = d_latent
        self.top_k = min(top_k, d_latent)

        self.register_buffer("pre_bias", torch.zeros(d_in))
        self.register_buffer("rms_scale", torch.tensor(1.0))
        self.encoder = nn.Linear(d_in, d_latent, bias=True)
        self.decoder = nn.Linear(d_latent, d_in, bias=False)
        nn.init.kaiming_uniform_(self.decoder.weight, a=5**0.5)
        self.normalize_decoder_()
        with torch.no_grad():
            self.encoder.weight.copy_(self.decoder.weight.T)
            self.encoder.bias.zero_()

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        norms = self.decoder.weight.norm(dim=0, keepdim=True).clamp_min(1e-8)
        self.decoder.weight.div_(norms)

    def _to_unit(self, x: Tensor) -> Tensor:
        return (x - self.pre_bias) / self.rms_scale.clamp_min(1e-6)

    def _from_unit(self, u: Tensor) -> Tensor:
        return u * self.rms_scale + self.pre_bias

    def encode_pre_acts_unit(self, u: Tensor) -> Tensor:
        return F.relu(self.encoder(u))

    def topk_mask(self, pre: Tensor, k: int) -> Tensor:
        if k >= pre.shape[-1]:
            return pre
        vals, idx = torch.topk(pre, k=k, dim=-1)
        out = torch.zeros_like(pre)
        out.scatter_(-1, idx, vals)
        return out

    def encode(self, x: Tensor) -> Tensor:
        u = self._to_unit(x)
        return self.topk_mask(self.encode_pre_acts_unit(u), self.top_k)

    def decode(self, z: Tensor) -> Tensor:
        return self._from_unit(self.decoder(z))

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        u = self._to_unit(x)
        pre = self.encode_pre_acts_unit(u)
        z = self.topk_mask(pre, self.top_k)
        u_hat = self.decoder(z)
        return self._from_unit(u_hat), z, pre

    def forward_unit(self, u: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        pre = self.encode_pre_acts_unit(u)
        z = self.topk_mask(pre, self.top_k)
        u_hat = self.decoder(z)
        return u_hat, z, pre

    def decoder_atoms_numpy(self) -> np.ndarray:
        """Unit-norm decoder atoms shaped ``[d_latent, d_in]`` in original residual space."""
        return self.decoder.weight.detach().float().cpu().T.numpy().copy()


def _reset_adam_rows(opt: torch.optim.Adam, param: nn.Parameter, dim: int, idx: Tensor) -> None:
    st = opt.state.get(param)
    if not st:
        return
    for key in ("exp_avg", "exp_avg_sq"):
        buf = st.get(key)
        if buf is None:
            continue
        if dim == 0:
            buf[idx] = 0.0
        else:
            buf[:, idx] = 0.0


@torch.no_grad()
def _resample_dead_atoms(
    model: TopKSAEv2,
    opt: torch.optim.Adam,
    u_fit: Tensor,
    dead_idx: Tensor,
    gen: torch.Generator,
    max_samples: int = 2048,
) -> int:
    n_fit = u_fit.shape[0]
    n_dead = int(dead_idx.numel())
    if n_dead == 0:
        return 0
    if n_fit > max_samples:
        pick = torch.randint(0, n_fit, (max_samples,), generator=gen).to(u_fit.device)
        u_sub = u_fit[pick]
    else:
        u_sub = u_fit
    u_hat, _, _ = model.forward_unit(u_sub)
    errs = (u_sub - u_hat).pow(2).sum(dim=-1)
    probs = (errs + 1e-8)
    probs = (probs / probs.sum()).cpu()
    chosen = torch.multinomial(probs, num_samples=n_dead, replacement=(n_dead > probs.numel()), generator=gen)
    new_vecs = F.normalize(u_sub[chosen.to(u_fit.device)] - u_hat[chosen.to(u_fit.device)], dim=-1, eps=1e-8)

    # Set decoder columns and scaled encoder rows; zero encoder bias on revived atoms
    enc_norm = model.encoder.weight.norm(dim=1).clamp_min(1e-6)
    alive_mask = torch.ones(model.d_latent, dtype=torch.bool, device=u_fit.device)
    alive_mask[dead_idx] = False
    target_enc_norm = float(enc_norm[alive_mask].mean().item() * 0.25) if alive_mask.any() else 0.5
    model.decoder.weight[:, dead_idx] = new_vecs.T
    model.encoder.weight[dead_idx, :] = new_vecs * target_enc_norm
    model.encoder.bias[dead_idx] = 0.0
    model.normalize_decoder_()

    _reset_adam_rows(opt, model.decoder.weight, dim=1, idx=dead_idx)
    _reset_adam_rows(opt, model.encoder.weight, dim=0, idx=dead_idx)
    _reset_adam_rows(opt, model.encoder.bias, dim=0, idx=dead_idx)
    return n_dead


def _eval_sae_v2(
    model: TopKSAEv2,
    x_np: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> tuple[dict[str, float | int], np.ndarray]:
    model.eval()
    n = int(x_np.shape[0])
    codes = np.empty((n, model.d_latent), dtype=np.float32)
    sse = 0.0
    cos_sum = 0.0
    l0_sum = 0.0
    col_mean = np.zeros(model.d_in, dtype=np.float64)
    col_sq = np.zeros(model.d_in, dtype=np.float64)
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            xb_np = np.asarray(x_np[start : start + batch_size], dtype=np.float32)
            col_mean += xb_np.sum(axis=0, dtype=np.float64)
            col_sq += np.square(xb_np, dtype=np.float64).sum(axis=0)
            xb = torch.from_numpy(xb_np).to(device)
            xh, z, _ = model(xb)
            sse += float((xb - xh).pow(2).sum().item())
            cos_sum += float(F.cosine_similarity(xb, xh, dim=-1).sum().item())
            l0_sum += float((z > 0).float().sum().item())
            codes[start : start + xb_np.shape[0]] = z.cpu().numpy()

    mu = col_mean / max(n, 1)
    var = float(np.maximum(col_sq / max(n, 1) - np.square(mu), 0.0).mean())
    mse = sse / max(n * model.d_in, 1)
    fvu = mse / max(var, 1e-12)
    r2 = 1.0 - fvu
    active = int((codes > 0).any(axis=0).sum())
    return (
        {
            "n_rows": n,
            "fvu": round(float(fvu), 6),
            "r2": round(float(r2), 6),
            "cosine": round(float(cos_sum / max(n, 1)), 6),
            "mean_l0": round(float(l0_sum / max(n, 1)), 3),
            "active_features": active,
            "dead_feature_fraction": round(1.0 - active / max(model.d_latent, 1), 6),
        },
        codes,
    )


def eval_sae_generic(
    model: nn.Module,
    x_np: np.ndarray,
    device: str | torch.device = "cuda",
    batch_size: int = 512,
) -> tuple[dict[str, float | int], np.ndarray]:
    """Evaluate either ``TopKSAE`` or ``TopKSAEv2`` on an arbitrary activation matrix."""
    dev = torch.device(device if (str(device) == "cuda" and torch.cuda.is_available()) else "cpu")
    orig_dev = next(model.parameters()).device
    model = model.to(dev)
    model.eval()
    n = int(x_np.shape[0])
    d_latent = int(model.d_latent)  # type: ignore[attr-defined]
    d_in = int(model.d_in)  # type: ignore[attr-defined]
    codes = np.empty((n, d_latent), dtype=np.float32)
    sse = 0.0
    cos_sum = 0.0
    l0_sum = 0.0
    col_mean = np.zeros(d_in, dtype=np.float64)
    col_sq = np.zeros(d_in, dtype=np.float64)
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            xb_np = np.asarray(x_np[start : start + batch_size], dtype=np.float32)
            col_mean += xb_np.sum(axis=0, dtype=np.float64)
            col_sq += np.square(xb_np, dtype=np.float64).sum(axis=0)
            xb = torch.from_numpy(xb_np).to(dev)
            xh, z, _ = model(xb)
            sse += float((xb - xh).pow(2).sum().item())
            cos_sum += float(F.cosine_similarity(xb, xh, dim=-1).sum().item())
            l0_sum += float((z > 0).float().sum().item())
            codes[start : start + xb_np.shape[0]] = z.cpu().numpy()
    if orig_dev != dev:
        model.to(orig_dev)

    mu = col_mean / max(n, 1)
    var = float(np.maximum(col_sq / max(n, 1) - np.square(mu), 0.0).mean())
    mse = sse / max(n * d_in, 1)
    fvu = mse / max(var, 1e-12)
    active = int((codes > 0).any(axis=0).sum())
    return (
        {
            "n_rows": n,
            "fvu": round(float(fvu), 6),
            "r2": round(float(1.0 - fvu), 6),
            "cosine": round(float(cos_sum / max(n, 1)), 6),
            "mean_l0": round(float(l0_sum / max(n, 1)), 3),
            "active_features": active,
            "dead_feature_fraction": round(1.0 - active / max(d_latent, 1), 6),
        },
        codes,
    )


def train_sae_v2_layer(
    x_train_fit: np.ndarray,
    *,
    layer: int,
    layer_type: str,
    cfg: SAEv2Config,
    sample_weights: np.ndarray | None = None,
    device: str = "cuda",
) -> tuple[TopKSAEv2, dict[str, Any]]:
    """Train one ``TopKSAEv2`` strictly on dev-fit rows (optional sampling weights for joint mix)."""
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    seed = cfg.seed + layer * 997
    gen = torch.Generator(device="cpu").manual_seed(seed)
    torch.manual_seed(seed)

    x_fit_t = torch.from_numpy(np.asarray(x_train_fit, dtype=np.float32)).to(dev)
    n_fit, d_in = x_fit_t.shape
    model = TopKSAEv2(d_in=d_in, d_latent=cfg.d_latent, top_k=cfg.top_k).to(dev)
    with torch.no_grad():
        mu = x_fit_t.mean(dim=0)
        model.pre_bias.copy_(mu)
        u_fit = x_fit_t - mu
        if cfg.use_scalar_rms_scale:
            rms = u_fit.pow(2).mean().sqrt().clamp_min(1e-6)
        else:
            rms = torch.tensor(1.0, device=dev)
        model.rms_scale.copy_(rms)
        u_fit = (u_fit / rms).contiguous()
    del x_fit_t

    prob_cpu: Tensor | None = None
    if sample_weights is not None:
        sw = torch.from_numpy(np.asarray(sample_weights, dtype=np.float64))
        sw = sw.clamp_min(0.0)
        prob_cpu = sw / sw.sum().clamp_min(1e-12)

    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    last_fired = torch.zeros(cfg.d_latent, dtype=torch.long, device=dev)
    bsz = min(cfg.batch_size, n_fit)
    warmup_steps = max(1, int(round(cfg.steps * cfg.warmup_frac)))
    total_resampled = 0

    t0 = time.perf_counter()
    model.train()
    for step in range(cfg.steps):
        if step < warmup_steps:
            lr_now = cfg.lr * float(step + 1) / float(warmup_steps)
        else:
            prog = float(step - warmup_steps) / max(1, cfg.steps - warmup_steps)
            cos_w = 0.5 * (1.0 + math.cos(math.pi * prog))
            lr_now = cfg.lr * (cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * cos_w)
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        if prob_cpu is not None:
            idx = torch.multinomial(prob_cpu, num_samples=bsz, replacement=True, generator=gen).to(dev)
        else:
            idx = torch.randint(0, n_fit, (bsz,), generator=gen).to(dev)
        ub = u_fit[idx]
        u_hat, z, pre = model.forward_unit(ub)
        err = ub - u_hat
        loss = err.pow(2).mean()

        fired = (z > 0).any(dim=0)
        last_fired = torch.where(fired, torch.full_like(last_fired, step), last_fired)
        dead_mask = (step - last_fired) > cfg.dead_after_steps
        if cfg.aux_dead_coeff > 0.0 and dead_mask.any():
            dead_pre = pre * dead_mask.float().unsqueeze(0)
            k_aux = min(cfg.aux_k, int(dead_mask.sum().item()))
            aux_z = model.topk_mask(dead_pre, k_aux)
            aux_hat = model.decoder(aux_z)
            aux_loss = (err.detach() - aux_hat).pow(2).mean()
            loss = loss + cfg.aux_dead_coeff * aux_loss

        opt.zero_grad(set_to_none=True)
        loss.backward()
        if cfg.grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        model.normalize_decoder_()

        if (
            cfg.resample_every > 0
            and (step + 1) % cfg.resample_every == 0
            and (step + 1) < int(cfg.steps * 0.8)
        ):
            r_mask = (step - last_fired) > cfg.resample_dead_after
            dead_idx = torch.nonzero(r_mask, as_tuple=False).squeeze(-1)
            max_r = max(1, int(cfg.d_latent * cfg.max_resample_frac))
            if dead_idx.numel() > max_r:
                perm_d = torch.randperm(dead_idx.numel(), generator=gen)[:max_r].to(dev)
                dead_idx = dead_idx[perm_d]
            if dead_idx.numel() > 0:
                n_res = _resample_dead_atoms(model, opt, u_fit, dead_idx, gen)
                last_fired[dead_idx] = step
                total_resampled += n_res

    elapsed_s = time.perf_counter() - t0
    rms_val = float(model.rms_scale.item())
    del u_fit
    return model.cpu(), {
        "layer": layer,
        "layer_type": layer_type,
        "n_train_rows": n_fit,
        "rms_scale": round(rms_val, 6),
        "total_resampled": total_resampled,
        "train_elapsed_s": round(elapsed_s, 3),
        "cfg": asdict(cfg),
    }


def compute_cross_layer_transport(
    models: dict[int, nn.Module],
    eval_codes: dict[int, np.ndarray],
    layer_types: dict[int, str],
) -> list[dict[str, Any]]:
    """Compute consecutive-layer decoder cosine transport across ALL ordered layers."""
    ordered = sorted(models.keys())
    out: list[dict[str, Any]] = []
    for l_src, l_dst in zip(ordered[:-1], ordered[1:]):
        a_src = models[l_src].decoder_atoms_numpy()  # type: ignore[operator]
        a_dst = models[l_dst].decoder_atoms_numpy()  # type: ignore[operator]
        sim = np.abs(a_src @ a_dst.T)
        max_per_src = sim.max(axis=1)
        src_active = (eval_codes[l_src] > 0).any(axis=0)
        dst_active = (eval_codes[l_dst] > 0).any(axis=0)
        # Also compute best-match mean across ALL atoms (not only active)
        mean_top_active = float(max_per_src[src_active].mean()) if src_active.any() else 0.0
        strong_frac = float((max_per_src[src_active] >= 0.35).mean()) if src_active.any() else 0.0
        out.append(
            {
                "from_layer": l_src,
                "from_type": layer_types.get(l_src, "unknown"),
                "to_layer": l_dst,
                "to_type": layer_types.get(l_dst, "unknown"),
                "active_src": int(src_active.sum()),
                "active_dst": int(dst_active.sum()),
                "max_abs_decoder_cosine": round(float(max_per_src[src_active].max()) if src_active.any() else 0.0, 6),
                "mean_max_abs_decoder_cosine": round(mean_top_active, 6),
                "fraction_aligned_ge_0p35": round(strong_frac, 6),
            }
        )
    return out


def paired_summary_bootstrap(
    diffs: np.ndarray,
    *,
    n_boot: int = 4000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired mean, median, win rate, sign-flip p-value, and percentile bootstrap 95% CI."""
    arr = np.asarray(diffs, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"n": 0, "mean": 0.0, "median": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "sign_flip_p": 1.0, "frac_pos": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(boot_means, [0.025, 0.975])
    obs_abs = abs(float(arr.mean()))
    signs = rng.choice([-1.0, 1.0], size=(n_boot, n))
    perm_means = np.abs((arr[None, :] * signs).mean(axis=1))
    p_val = (int((perm_means >= obs_abs - 1e-12).sum()) + 1.0) / (n_boot + 1.0)
    return {
        "n": n,
        "mean": round(float(arr.mean()), 6),
        "median": round(float(np.median(arr)), 6),
        "ci95_lo": round(float(lo), 6),
        "ci95_hi": round(float(hi), 6),
        "sign_flip_p": round(float(p_val), 6),
        "frac_pos": round(float((arr > 0).mean()), 4),
    }


@torch.inference_mode()
def stream_corpus_to_disk(
    eng: Qwen35StreamedEngine,
    token_id_lists: list[list[int]],
    out_dir: Path,
    *,
    tag: str,
    batch_size: int = 4,
    n_strided: int = 24,
    n_tail: int = 24,
    save_win4: bool = False,
    cache_prefix_layers: tuple[int, ...] | list[int] = (),
    cache_prefix_indices: set[int] | None = None,
    tracked_token_ids: list[int] | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Stream all 32 Bonsai 9B layers ONCE and write each layer immediately to disk (FP16)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n_items = len(token_id_lists)
    if n_items == 0:
        raise ValueError("token_id_lists must be non-empty")

    n_rich = n_strided + n_tail
    h_dim = eng.config.hidden_size
    n_layers = eng.config.n_layers
    prefix_set = set(int(i) for i in cache_prefix_layers)
    rich_pos_by_item = [select_rich_positions(len(t), n_strided, n_tail) for t in token_id_lists]

    order = sorted(range(n_items), key=lambda i: len(token_id_lists[i]))
    batches: list[list[int]] = [order[i : i + batch_size] for i in range(0, n_items, batch_size)]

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
        emb = eng.reader.read_embedding_rows_fp32(flat_ids, unrotate=True).view(bsz, max_len, h_dim)
        emb = emb * mask.float().unsqueeze(-1)
        batch_states.append(emb.to(torch.float16).contiguous())
        batch_masks.append(mask)
        batch_pos.append(pos)

    file_hashes: dict[str, str] = {}
    t0 = time.perf_counter()

    for lid in range(n_layers):
        if eng.thermal_guard is not None and lid % 4 == 0:
            eng.thermal_guard.check(label=f"{tag}_layer_{lid:02d}")

        if lid in prefix_set:
            keep = cache_prefix_indices if cache_prefix_indices is not None else set(range(n_items))
            prefix_map: dict[str, np.ndarray] = {}
            for b_idx, idxs in enumerate(batches):
                st_cpu = batch_states[b_idx]
                m_cpu = batch_masks[b_idx]
                for loc_b, orig_i in enumerate(idxs):
                    if orig_i in keep:
                        valid_len = int(m_cpu[loc_b].sum().item())
                        prefix_map[f"i_{orig_i:04d}"] = st_cpu[loc_b, -valid_len:].numpy().copy()
            pf_path = out_dir / f"{tag}_prefix_L{lid:02d}.npz"
            np.savez(pf_path, **prefix_map)
            file_hashes[pf_path.name] = sha256_file(pf_path)
            del prefix_map

        last_arr = np.empty((n_items, h_dim), dtype=np.float32)
        rich_arr = np.empty((n_items, n_rich, h_dim), dtype=np.float16)
        win4_arr = np.empty((n_items, 4, h_dim), dtype=np.float16) if save_win4 else None

        w = eng._load_layer_weights(lid)
        for b_idx, idxs in enumerate(batches):
            h_gpu = batch_states[b_idx].to(device=eng.device, dtype=torch.float32)
            m_gpu = batch_masks[b_idx].to(device=eng.device)
            p_gpu = batch_pos[b_idx].to(device=eng.device)

            h_out, aux = eng._run_layer_on_batch(h_gpu, w, lid, p_gpu, m_gpu)
            h_cpu_fp16 = h_out.to(device="cpu", dtype=torch.float16)
            batch_states[b_idx] = h_cpu_fp16
            h_cpu_fp32_last = h_out[:, -1, :].cpu().numpy()

            max_len = h_cpu_fp16.shape[1]
            for loc_b, orig_i in enumerate(idxs):
                last_arr[orig_i] = h_cpu_fp32_last[loc_b]
                seq_len = len(token_id_lists[orig_i])
                pad = max_len - seq_len
                rpos = pad + rich_pos_by_item[orig_i]
                rich_arr[orig_i] = h_cpu_fp16[loc_b, rpos].numpy()
                if win4_arr is not None:
                    w_len = min(4, seq_len)
                    w_slice = h_cpu_fp16[loc_b, max_len - w_len : max_len].numpy()
                    win4_arr[orig_i, 4 - w_len :] = w_slice
                    if w_len < 4:
                        win4_arr[orig_i, : 4 - w_len] = w_slice[0]

            del h_gpu, m_gpu, p_gpu, h_out, aux

        del w
        if eng.device.type == "cuda":
            torch.cuda.empty_cache()

        p_last = out_dir / f"{tag}_last_L{lid:02d}.npy"
        np.save(p_last, last_arr)
        file_hashes[p_last.name] = sha256_file(p_last)
        del last_arr

        p_rich = out_dir / f"{tag}_rich_L{lid:02d}.npy"
        np.save(p_rich, rich_arr)
        file_hashes[p_rich.name] = sha256_file(p_rich)
        del rich_arr

        if win4_arr is not None:
            p_w4 = out_dir / f"{tag}_win4_L{lid:02d}.npy"
            np.save(p_w4, win4_arr)
            file_hashes[p_w4.name] = sha256_file(p_w4)
            del win4_arr

        if progress_cb is not None:
            progress_cb(lid + 1, n_layers)

    last_ordered = [torch.empty((1, h_dim), dtype=torch.float32)] * n_items
    for b_idx, idxs in enumerate(batches):
        st_last = batch_states[b_idx][:, -1, :].float()
        for loc_b, orig_i in enumerate(idxs):
            last_ordered[orig_i] = st_last[loc_b : loc_b + 1]
    del batch_states
    gc.collect()

    tracked_ids = list(tracked_token_ids or [])
    _, tracked, top1_ids, top1_vals = eng._compute_lm_head_logits(
        last_ordered,
        full_logits=False,
        tracked_token_ids=tracked_ids,
    )
    logits_payload = {
        "tag": tag,
        "n_items": n_items,
        "n_strided": n_strided,
        "n_tail": n_tail,
        "save_win4": save_win4,
        "tracked_logits": {str(k): v.tolist() for k, v in tracked.items()},
        "top1_token_ids": top1_ids.tolist() if top1_ids is not None else [],
        "top1_logits": top1_vals.tolist() if top1_vals is not None else [],
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "file_hashes": file_hashes,
    }
    p_log = out_dir / f"{tag}_stream_manifest.json"
    p_log.write_text(json.dumps(logits_payload, indent=2) + "\n", encoding="utf-8")
    return logits_payload
