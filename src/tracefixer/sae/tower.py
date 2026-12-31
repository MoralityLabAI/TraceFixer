"""Multi-layer TopK Sparse Autoencoder (SAE) Tower for Bonsai 9B hybrid backbones.

Trains unit-norm-decoder TopK SAEs across selected early/mid/late Gated DeltaNet
and Full-Attention layers strictly on ``dev`` roots, evaluates reconstruction
fidelity (FVU, R^2, cosine, active features) on untouched ``heldout`` roots, and
computes cross-layer decoder transport matrices across the tower hierarchy.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass(frozen=True)
class SAELayerConfig:
    d_in: int = 4096
    d_latent: int = 512
    top_k: int = 16
    steps: int = 450
    batch_size: int = 64
    lr: float = 2e-3
    aux_dead_coeff: float = 0.05
    aux_k: int = 32
    seed: int = 42


class TopKSAE(nn.Module):
    """Centered TopK Sparse Autoencoder with unit-norm decoder columns."""

    def __init__(self, d_in: int, d_latent: int, top_k: int) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_latent = d_latent
        self.top_k = min(top_k, d_latent)

        self.pre_bias = nn.Parameter(torch.zeros(d_in))
        self.encoder = nn.Linear(d_in, d_latent, bias=True)
        self.decoder = nn.Linear(d_latent, d_in, bias=False)
        nn.init.kaiming_uniform_(self.decoder.weight, a=5**0.5)
        self.normalize_decoder_()
        with torch.no_grad():
            # Tied-transpose initialization improves early stability and prevents dead latents
            self.encoder.weight.copy_(self.decoder.weight.T)
            self.encoder.bias.zero_()

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        # Columns of decoder.weight [d_in, d_latent] are the dictionary atoms
        norms = self.decoder.weight.norm(dim=0, keepdim=True).clamp_min(1e-8)
        self.decoder.weight.div_(norms)

    def encode_pre_acts(self, x: Tensor) -> Tensor:
        return F.relu(self.encoder(x - self.pre_bias))

    def topk_mask(self, pre: Tensor, k: int) -> Tensor:
        if k >= pre.shape[-1]:
            return pre
        vals, idx = torch.topk(pre, k=k, dim=-1)
        out = torch.zeros_like(pre)
        out.scatter_(-1, idx, vals)
        return out

    def encode(self, x: Tensor) -> Tensor:
        return self.topk_mask(self.encode_pre_acts(x), self.top_k)

    def decode(self, z: Tensor) -> Tensor:
        return self.decoder(z) + self.pre_bias

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        pre = self.encode_pre_acts(x)
        z = self.topk_mask(pre, self.top_k)
        x_hat = self.decode(z)
        return x_hat, z, pre

    def decoder_atoms_numpy(self) -> np.ndarray:
        """Return decoder atoms shaped ``[d_latent, d_in]`` (row-indexed by feature_index)."""
        return self.decoder.weight.detach().float().cpu().T.numpy().copy()


@dataclass
class SAELayerMetrics:
    layer: int
    layer_type: str
    d_in: int
    d_latent: int
    top_k: int
    n_train_rows: int
    n_heldout_rows: int
    dev_fvu: float
    dev_r2: float
    dev_cosine: float
    heldout_fvu: float
    heldout_r2: float
    heldout_cosine: float
    heldout_mean_l0: float
    active_features_dev: int
    active_features_heldout: int
    dead_feature_fraction_dev: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SAETowerResult:
    models: dict[int, TopKSAE]
    metrics: dict[int, SAELayerMetrics]
    dev_codes: dict[int, np.ndarray]
    heldout_codes: dict[int, np.ndarray]
    cross_layer_transport: list[dict[str, Any]]


def _eval_recon(model: TopKSAE, x_np: np.ndarray, device: torch.device) -> tuple[float, float, float, float, np.ndarray]:
    model.eval()
    with torch.inference_mode():
        x_t = torch.from_numpy(x_np.astype(np.float32)).to(device)
        x_hat, z, _ = model(x_t)
        resid = x_t - x_hat
        mse = float(resid.pow(2).mean().item())
        centered = x_t - x_t.mean(dim=0, keepdim=True)
        var = float(centered.pow(2).mean().item())
        fvu = mse / max(var, 1e-12)
        r2 = 1.0 - fvu
        cos = float(F.cosine_similarity(x_t, x_hat, dim=-1).mean().item())
        l0 = float((z > 0).float().sum(dim=-1).mean().item())
        codes = z.cpu().numpy()
    return fvu, r2, cos, l0, codes


def train_sae_layer(
    x_train_fit: np.ndarray,
    x_dev_eval: np.ndarray,
    x_heldout_eval: np.ndarray,
    *,
    layer: int,
    layer_type: str,
    cfg: SAELayerConfig,
    device: str = "cuda",
) -> tuple[TopKSAE, SAELayerMetrics, np.ndarray, np.ndarray]:
    """Train one TopK SAE on ``x_train_fit`` (dev-only) and evaluate on dev + heldout."""
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed + layer * 997)
    torch.manual_seed(cfg.seed + layer * 997)

    x_fit_t = torch.from_numpy(x_train_fit.astype(np.float32)).to(dev)
    n_fit = x_fit_t.shape[0]
    model = TopKSAE(d_in=x_fit_t.shape[1], d_latent=cfg.d_latent, top_k=cfg.top_k).to(dev)
    with torch.no_grad():
        model.pre_bias.copy_(x_fit_t.mean(dim=0))

    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    last_fired = torch.zeros(cfg.d_latent, dtype=torch.long, device=dev)
    bsz = min(cfg.batch_size, n_fit)

    model.train()
    for step in range(cfg.steps):
        perm = torch.randint(0, n_fit, (bsz,), generator=gen).to(dev)
        xb = x_fit_t[perm]
        x_hat, z, pre = model(xb)
        err = xb - x_hat
        loss = err.pow(2).mean()

        # AuxK dead-feature revival loss
        fired = (z > 0).any(dim=0)
        last_fired = torch.where(fired, torch.full_like(last_fired, step), last_fired)
        dead_mask = (step - last_fired) > 25
        if cfg.aux_dead_coeff > 0.0 and dead_mask.any():
            dead_pre = pre * dead_mask.float().unsqueeze(0)
            aux_z = model.topk_mask(dead_pre, min(cfg.aux_k, int(dead_mask.sum().item())))
            aux_hat = model.decoder(aux_z)
            aux_loss = (err.detach() - aux_hat).pow(2).mean()
            loss = loss + cfg.aux_dead_coeff * aux_loss

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        model.normalize_decoder_()

    dev_fvu, dev_r2, dev_cos, _dev_l0, dev_codes = _eval_recon(model, x_dev_eval, dev)
    ho_fvu, ho_r2, ho_cos, ho_l0, ho_codes = _eval_recon(model, x_heldout_eval, dev)

    active_dev = int((dev_codes > 0).any(axis=0).sum())
    active_ho = int((ho_codes > 0).any(axis=0).sum())
    metrics = SAELayerMetrics(
        layer=layer,
        layer_type=layer_type,
        d_in=int(x_fit_t.shape[1]),
        d_latent=cfg.d_latent,
        top_k=cfg.top_k,
        n_train_rows=int(n_fit),
        n_heldout_rows=int(x_heldout_eval.shape[0]),
        dev_fvu=round(dev_fvu, 6),
        dev_r2=round(dev_r2, 6),
        dev_cosine=round(dev_cos, 6),
        heldout_fvu=round(ho_fvu, 6),
        heldout_r2=round(ho_r2, 6),
        heldout_cosine=round(ho_cos, 6),
        heldout_mean_l0=round(ho_l0, 3),
        active_features_dev=active_dev,
        active_features_heldout=active_ho,
        dead_feature_fraction_dev=round(1.0 - active_dev / max(cfg.d_latent, 1), 6),
    )
    return model.cpu(), metrics, dev_codes, ho_codes


def train_sae_tower(
    *,
    tower_layers: list[int],
    layer_types: dict[int, str],
    dev_fit_acts: dict[int, np.ndarray],
    dev_eval_acts: dict[int, np.ndarray],
    heldout_eval_acts: dict[int, np.ndarray],
    cfg: SAELayerConfig,
    device: str = "cuda",
) -> SAETowerResult:
    """Train a standardized multi-layer SAE tower and compute cross-layer feature transport."""
    models: dict[int, TopKSAE] = {}
    metrics: dict[int, SAELayerMetrics] = {}
    dev_codes: dict[int, np.ndarray] = {}
    heldout_codes: dict[int, np.ndarray] = {}

    ordered = sorted(tower_layers)
    for lid in ordered:
        model, met, d_c, h_c = train_sae_layer(
            dev_fit_acts[lid],
            dev_eval_acts[lid],
            heldout_eval_acts[lid],
            layer=lid,
            layer_type=layer_types.get(lid, "unknown"),
            cfg=cfg,
            device=device,
        )
        models[lid] = model
        metrics[lid] = met
        dev_codes[lid] = d_c
        heldout_codes[lid] = h_c

    # Cross-layer decoder cosine transport between consecutive layers in the tower
    transport: list[dict[str, Any]] = []
    for l_src, l_dst in zip(ordered[:-1], ordered[1:]):
        a_src = models[l_src].decoder_atoms_numpy()  # [M, D], unit norm
        a_dst = models[l_dst].decoder_atoms_numpy()  # [M, D], unit norm
        sim = np.abs(a_src @ a_dst.T)  # [M, M]
        max_per_src = sim.max(axis=1)
        # Also compute code correlation on heldout rows
        c_src = heldout_codes[l_src]
        c_dst = heldout_codes[l_dst]
        src_active = (c_src > 0).any(axis=0)
        dst_active = (c_dst > 0).any(axis=0)
        mean_top_align = float(max_per_src[src_active].mean()) if src_active.any() else 0.0
        strong_frac = float((max_per_src[src_active] >= 0.35).mean()) if src_active.any() else 0.0
        max_align = float(max_per_src.max()) if len(max_per_src) else 0.0
        transport.append(
            {
                "from_layer": l_src,
                "from_type": layer_types.get(l_src, "unknown"),
                "to_layer": l_dst,
                "to_type": layer_types.get(l_dst, "unknown"),
                "active_src": int(src_active.sum()),
                "active_dst": int(dst_active.sum()),
                "mean_max_abs_decoder_cosine": round(mean_top_align, 6),
                "max_abs_decoder_cosine": round(max_align, 6),
                "fraction_aligned_ge_0p35": round(strong_frac, 6),
            }
        )

    return SAETowerResult(
        models=models,
        metrics=metrics,
        dev_codes=dev_codes,
        heldout_codes=heldout_codes,
        cross_layer_transport=transport,
    )
