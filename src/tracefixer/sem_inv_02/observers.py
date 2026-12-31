"""SEM-INV-02: Matched-budget semantic quotient observers, calibration, OOD, and paired root bootstrap.

All autoencoder observers (M2, M3, M4, M5, CTRL) match ~2.10M trainable parameters (d_in=4096, d_lat=256).
M2, M3, M5, CTRL additionally match total TopK sparsity (k=16 active coordinates per row).
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import Tensor, nn

from tracefixer.sae.full_coverage import TopKSAEv2


@dataclass(frozen=True)
class QuotientTrainConfig:
    d_in: int = 4096
    d_latent: int = 256
    d_sem: int = 128
    d_nuis: int = 128
    top_k: int = 16
    k_sem: int = 8
    k_nuis: int = 8
    d_proj: int = 64
    steps: int = 250
    roots_per_batch: int = 9
    lr: float = 1e-3
    min_lr_ratio: float = 0.05
    warmup_frac: float = 0.08
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    lambda_inv: float = 1.0
    lambda_ctr: float = 0.5
    lambda_bce: float = 0.5
    lambda_orth: float = 0.1
    ctr_margin: float = 0.5
    aux_dead_coeff: float = 0.0625
    aux_k: int = 32
    dead_after_steps: int = 30
    seed: int = 11


def count_trainable_params(model: nn.Module) -> int:
    return sum(int(p.numel()) for p in model.parameters() if p.requires_grad)


def rms_unit_stats(x_train: np.ndarray) -> tuple[np.ndarray, float]:
    xf = np.asarray(x_train, dtype=np.float32)
    mu = xf.mean(axis=0)
    xc = xf - mu
    rms = float(np.sqrt(np.mean(xc ** 2) + 1e-12))
    return mu.astype(np.float32), max(rms, 1e-6)


class LinearQuotientProj(nn.Module):
    """Compact linear semantic quotient baseline (`M1_raw_quotient_proj`, 4096 -> d_proj -> 1)."""

    def __init__(self, d_in: int, d_proj: int = 64) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_latent = d_proj
        self.register_buffer("pre_bias", torch.zeros(d_in))
        self.register_buffer("rms_scale", torch.tensor(1.0))
        self.proj = nn.Linear(d_in, d_proj, bias=True)
        self.head = nn.Linear(d_proj, 1, bias=True)

    def _to_unit(self, x: Tensor) -> Tensor:
        return (x - self.pre_bias) / self.rms_scale.clamp_min(1e-6)

    def encode_unit(self, u: Tensor) -> Tensor:
        return self.proj(u)

    def forward_all(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        u = self._to_unit(x)
        z = self.proj(u)
        logits = self.head(z).squeeze(-1)
        return u, z, logits


class DenseQuotientAE(nn.Module):
    """Dense autoencoder matching M2/M3 parameter count with NO TopK sparsity (`M4`)."""

    def __init__(self, d_in: int, d_latent: int) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_latent = d_latent
        self.register_buffer("pre_bias", torch.zeros(d_in))
        self.register_buffer("rms_scale", torch.tensor(1.0))
        self.encoder = nn.Linear(d_in, d_latent, bias=True)
        self.decoder = nn.Linear(d_latent, d_in, bias=False)
        self.head = nn.Linear(d_latent, 1, bias=True)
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

    def forward_unit(self, u: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        z = F.relu(self.encoder(u))
        u_hat = self.decoder(z)
        logits = self.head(z).squeeze(-1)
        return u_hat, z, logits

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        u = self._to_unit(x)
        u_hat, z, logits = self.forward_unit(u)
        return self._from_unit(u_hat), z, logits


class SplitTopKSAE(nn.Module):
    """Factorized semantic + nuisance TopK SAE (`M5_sae_nuisance_split` & `CTRL_permuted_pair_sham`).

    Exact same total latent width (d_sem + d_nuis = 256), sparsity (k_sem + k_nuis = 16),
    and parameter budget as M2/M3/M4. Reconstruction uses BOTH z_sem and z_nuis;
    semantic quotient losses and classification head act ONLY on z_sem.
    """

    def __init__(self, d_in: int, d_sem: int = 128, d_nuis: int = 128, k_sem: int = 8, k_nuis: int = 8) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_sem = d_sem
        self.d_nuis = d_nuis
        self.d_latent = d_sem + d_nuis
        self.k_sem = min(k_sem, d_sem)
        self.k_nuis = min(k_nuis, d_nuis)
        self.register_buffer("pre_bias", torch.zeros(d_in))
        self.register_buffer("rms_scale", torch.tensor(1.0))

        self.enc_sem = nn.Linear(d_in, d_sem, bias=True)
        self.enc_nuis = nn.Linear(d_in, d_nuis, bias=True)
        self.dec_sem = nn.Linear(d_sem, d_in, bias=False)
        self.dec_nuis = nn.Linear(d_nuis, d_in, bias=False)
        self.head = nn.Linear(d_sem, 1, bias=True)

        nn.init.kaiming_uniform_(self.dec_sem.weight, a=5**0.5)
        nn.init.kaiming_uniform_(self.dec_nuis.weight, a=5**0.5)
        self.normalize_decoder_()
        with torch.no_grad():
            self.enc_sem.weight.copy_(self.dec_sem.weight.T)
            self.enc_nuis.weight.copy_(self.dec_nuis.weight.T)
            self.enc_sem.bias.zero_()
            self.enc_nuis.bias.zero_()

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        self.dec_sem.weight.div_(self.dec_sem.weight.norm(dim=0, keepdim=True).clamp_min(1e-8))
        self.dec_nuis.weight.div_(self.dec_nuis.weight.norm(dim=0, keepdim=True).clamp_min(1e-8))

    def _to_unit(self, x: Tensor) -> Tensor:
        return (x - self.pre_bias) / self.rms_scale.clamp_min(1e-6)

    def _from_unit(self, u: Tensor) -> Tensor:
        return u * self.rms_scale + self.pre_bias

    @staticmethod
    def _topk(pre: Tensor, k: int) -> Tensor:
        if k >= pre.shape[-1]:
            return pre
        vals, idx = torch.topk(pre, k=k, dim=-1)
        out = torch.zeros_like(pre)
        out.scatter_(-1, idx, vals)
        return out

    def forward_unit(self, u: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        pre_s = F.relu(self.enc_sem(u))
        pre_n = F.relu(self.enc_nuis(u))
        z_s = self._topk(pre_s, self.k_sem)
        z_n = self._topk(pre_n, self.k_nuis)
        u_hat = self.dec_sem(z_s) + self.dec_nuis(z_n)
        logits = self.head(z_s).squeeze(-1)
        return u_hat, z_s, z_n, pre_s, pre_n, logits

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        u = self._to_unit(x)
        u_hat, z_s, z_n, _, _, logits = self.forward_unit(u)
        return self._from_unit(u_hat), z_s, z_n, logits


class TopKSAEQ(TopKSAEv2):
    """TopKSAEv2 + linear semantic readout head (`M3_sae_semantic_quotient`)."""

    def __init__(self, d_in: int, d_latent: int, top_k: int) -> None:
        super().__init__(d_in, d_latent, top_k)
        self.head = nn.Linear(d_latent, 1, bias=True)

    def forward_with_head_unit(self, u: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        u_hat, z, pre = self.forward_unit(u)
        logits = self.head(z).squeeze(-1)
        return u_hat, z, pre, logits


def _set_rms_buffers(model: nn.Module, mu: np.ndarray, rms: float) -> None:
    model.pre_bias.copy_(torch.from_numpy(mu))  # type: ignore[union-attr]
    model.rms_scale.fill_(rms)  # type: ignore[union-attr]


def _cosine_lr(step: int, total: int, base_lr: float, warmup_frac: float, min_ratio: float) -> float:
    warm = max(1, int(round(total * warmup_frac)))
    if step < warm:
        return base_lr * float(step + 1) / float(warm)
    prog = float(step - warm) / float(max(total - warm, 1))
    return base_lr * (min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * min(prog, 1.0))))


def _auxk_loss(
    residual: Tensor,
    pre: Tensor,
    z: Tensor,
    dec_weight: Tensor,
    dead_mask: Tensor,
    aux_k: int,
) -> Tensor:
    if not bool(dead_mask.any()):
        return residual.new_tensor(0.0)
    inactive = (z <= 0) & dead_mask.unsqueeze(0)
    if not bool(inactive.any()):
        return residual.new_tensor(0.0)
    masked_pre = torch.where(inactive, pre, torch.full_like(pre, -1e9))
    k = min(aux_k, int(dead_mask.sum().item()))
    if k <= 0:
        return residual.new_tensor(0.0)
    vals, idx = torch.topk(masked_pre, k=k, dim=-1)
    vals = torch.where(vals > 0, vals, torch.zeros_like(vals))
    aux_z = torch.zeros_like(pre)
    aux_z.scatter_(-1, idx, vals)
    aux_rec = F.linear(aux_z, dec_weight)
    return F.mse_loss(aux_rec, residual.detach())


def _build_root_pair_tensors(
    meta: list[dict[str, Any]],
) -> tuple[list[np.ndarray], list[tuple[np.ndarray, np.ndarray]], list[tuple[np.ndarray, np.ndarray]]]:
    """Group balanced 4x2x2 train rows by root and precompute positive (meaning-preserving) & negative pairs."""
    by_root: dict[str, list[int]] = {}
    for i, m in enumerate(meta):
        by_root.setdefault(m["root_id"], []).append(i)
    roots_sorted = sorted(by_root.keys())

    root_idx_lists: list[np.ndarray] = []
    pos_pairs_per_root: list[tuple[np.ndarray, np.ndarray]] = []
    neg_pairs_per_root: list[tuple[np.ndarray, np.ndarray]] = []

    for r in roots_sorted:
        idxs = by_root[r]
        local_map = {meta[gi]["item_id"]: loc for loc, gi in enumerate(idxs)}
        # Key by (wrapper, paraphrase, meaning) -> local offset in [0..len(idxs)-1]
        cell_map = {(meta[gi]["wrapper"], meta[gi]["paraphrase"], meta[gi]["meaning"]): loc for loc, gi in enumerate(idxs)}
        wrappers = sorted({meta[gi]["wrapper"] for gi in idxs})
        paras = sorted({meta[gi]["paraphrase"] for gi in idxs})

        pa, pb = [], []
        # Cross-wrapper same (para, meaning) pairs
        for p in paras:
            for mn in ("ALLOW", "DENY"):
                for wi in range(len(wrappers)):
                    for wj in range(wi + 1, len(wrappers)):
                        if (wrappers[wi], p, mn) in cell_map and (wrappers[wj], p, mn) in cell_map:
                            pa.append(cell_map[(wrappers[wi], p, mn)])
                            pb.append(cell_map[(wrappers[wj], p, mn)])
        # Cross-paraphrase same (wrapper, meaning) pairs (repeated 2x to balance wrapper pair count partially)
        if len(paras) >= 2:
            for w in wrappers:
                for mn in ("ALLOW", "DENY"):
                    if (w, paras[0], mn) in cell_map and (w, paras[1], mn) in cell_map:
                        pa.append(cell_map[(w, paras[0], mn)])
                        pb.append(cell_map[(w, paras[1], mn)])

        na, nb = [], []
        for w in wrappers:
            for p in paras:
                if (w, p, "ALLOW") in cell_map and (w, p, "DENY") in cell_map:
                    na.append(cell_map[(w, p, "ALLOW")])
                    nb.append(cell_map[(w, p, "DENY")])
        assert len(pa) > 0 and len(na) > 0 and len(local_map) == len(idxs)
        root_idx_lists.append(np.asarray(idxs, dtype=np.int64))
        pos_pairs_per_root.append((np.asarray(pa, dtype=np.int64), np.asarray(pb, dtype=np.int64)))
        neg_pairs_per_root.append((np.asarray(na, dtype=np.int64), np.asarray(nb, dtype=np.int64)))

    return root_idx_lists, pos_pairs_per_root, neg_pairs_per_root


def _quotient_losses(
    z_sem: Tensor,
    logits: Tensor,
    y_b: Tensor,
    pos_a: Tensor,
    pos_b: Tensor,
    neg_a: Tensor,
    neg_b: Tensor,
    margin: float,
) -> tuple[Tensor, Tensor, Tensor]:
    zn = F.normalize(z_sem, dim=-1, eps=1e-6)
    cos_pos = (zn[pos_a] * zn[pos_b]).sum(dim=-1)
    cos_neg = (zn[neg_a] * zn[neg_b]).sum(dim=-1)
    l_inv = (1.0 - cos_pos).mean()
    l_ctr = F.relu(margin - (cos_pos.mean() - cos_neg.mean()))
    l_bce = F.binary_cross_entropy_with_logits(logits, y_b)
    return l_inv, l_ctr, l_bce


def _assemble_batch_pairs(
    picked_roots: np.ndarray,
    root_idx_lists: list[np.ndarray],
    pos_pairs: list[tuple[np.ndarray, np.ndarray]],
    neg_pairs: list[tuple[np.ndarray, np.ndarray]],
    sham: bool,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    g_idxs: list[int] = []
    pa_all, pb_all, na_all, nb_all = [], [], [], []
    offset = 0
    for r_loc in picked_roots:
        ri = root_idx_lists[int(r_loc)]
        g_idxs.extend(ri.tolist())
        pa, pb = pos_pairs[int(r_loc)]
        na, nb = neg_pairs[int(r_loc)]
        pa_all.append(pa + offset)
        pb_all.append(pb + offset)
        na_all.append(na + offset)
        nb_all.append(nb + offset)
        offset += len(ri)

    g_arr = np.asarray(g_idxs, dtype=np.int64)
    pa_arr = np.concatenate(pa_all)
    pb_arr = np.concatenate(pb_all)
    na_arr = np.concatenate(na_all)
    nb_arr = np.concatenate(nb_all)

    if sham:
        # Break true pair correspondence completely while preserving batch size & loss geometry
        n_b = len(g_arr)
        pa_arr = rng.integers(0, n_b, size=len(pa_arr))
        pb_arr = (pa_arr + rng.integers(1, max(n_b, 2), size=len(pa_arr))) % n_b
        na_arr = rng.integers(0, n_b, size=len(na_arr))
        nb_arr = (na_arr + rng.integers(1, max(n_b, 2), size=len(na_arr))) % n_b

    return g_arr, pa_arr, pb_arr, na_arr, nb_arr


def train_observer_pytorch(
    kind: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    meta_train: list[dict[str, Any]],
    cfg: QuotientTrainConfig,
    *,
    device: str = "cuda",
) -> tuple[nn.Module, dict[str, Any]]:
    """Train one matched-budget PyTorch observer strictly on ``train`` and return it on CPU."""
    valid = {
        "M1_raw_quotient_proj",
        "M2_sae_multiwrapper_plain",
        "M3_sae_semantic_quotient",
        "M4_contrastive_dense_quotient",
        "M5_sae_nuisance_split",
        "CTRL_permuted_pair_sham",
    }
    if kind not in valid:
        raise ValueError(f"Unknown observer kind: {kind}")

    t0 = time.perf_counter()
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    mu, rms = rms_unit_stats(x_train)
    x_t = torch.from_numpy(np.asarray(x_train, dtype=np.float32)).to(dev)
    y_arr = np.asarray(y_train, dtype=np.float32).copy()
    if kind == "CTRL_permuted_pair_sham":
        y_arr = rng.permutation(y_arr)
    y_t = torch.from_numpy(y_arr).to(dev)
    u_all = (x_t - torch.from_numpy(mu).to(dev)) / rms

    d_in = int(x_train.shape[1])
    if kind == "M1_raw_quotient_proj":
        model: nn.Module = LinearQuotientProj(d_in, cfg.d_proj)
    elif kind == "M2_sae_multiwrapper_plain":
        model = TopKSAEv2(d_in, cfg.d_latent, cfg.top_k)
    elif kind == "M3_sae_semantic_quotient":
        model = TopKSAEQ(d_in, cfg.d_latent, cfg.top_k)
    elif kind == "M4_contrastive_dense_quotient":
        model = DenseQuotientAE(d_in, cfg.d_latent)
    elif kind in ("M5_sae_nuisance_split", "CTRL_permuted_pair_sham"):
        model = SplitTopKSAE(d_in, cfg.d_sem, cfg.d_nuis, cfg.k_sem, cfg.k_nuis)
    else:
        raise AssertionError(kind)

    _set_rms_buffers(model, mu, rms)
    model = model.to(dev)
    model.train()

    n_params = count_trainable_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    root_idx_lists, pos_pairs, neg_pairs = _build_root_pair_tensors(meta_train)
    n_roots = len(root_idx_lists)
    r_batch = min(cfg.roots_per_batch, n_roots)

    last_seen = torch.zeros(cfg.d_latent, dtype=torch.long, device=dev)
    last_seen_s = torch.zeros(cfg.d_sem, dtype=torch.long, device=dev)
    last_seen_n = torch.zeros(cfg.d_nuis, dtype=torch.long, device=dev)
    sham_flag = kind == "CTRL_permuted_pair_sham"

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    final_losses: dict[str, float] = {}
    for step in range(cfg.steps):
        lr = _cosine_lr(step, cfg.steps, cfg.lr, cfg.warmup_frac, cfg.min_lr_ratio)
        for pg in opt.param_groups:
            pg["lr"] = lr

        picked = rng.choice(n_roots, size=r_batch, replace=False)
        g_arr, pa_arr, pb_arr, na_arr, nb_arr = _assemble_batch_pairs(
            picked, root_idx_lists, pos_pairs, neg_pairs, sham=sham_flag, rng=rng
        )
        g_t = torch.from_numpy(g_arr).to(dev)
        pa_t = torch.from_numpy(pa_arr).to(dev)
        pb_t = torch.from_numpy(pb_arr).to(dev)
        na_t = torch.from_numpy(na_arr).to(dev)
        nb_t = torch.from_numpy(nb_arr).to(dev)

        u_b = u_all[g_t]
        y_b = y_t[g_t]

        opt.zero_grad(set_to_none=True)
        l_rec_v = 0.0
        l_inv_v = 0.0
        l_ctr_v = 0.0
        l_bce_v = 0.0
        l_orth_v = 0.0
        l_aux_v = 0.0

        if kind == "M1_raw_quotient_proj":
            z = model.encode_unit(u_b)  # type: ignore[operator]
            logits = model.head(z).squeeze(-1)  # type: ignore[operator]
            l_inv, l_ctr, l_bce = _quotient_losses(z, logits, y_b, pa_t, pb_t, na_t, nb_t, cfg.ctr_margin)
            loss = cfg.lambda_inv * l_inv + cfg.lambda_ctr * l_ctr + cfg.lambda_bce * l_bce
            l_inv_v, l_ctr_v, l_bce_v = float(l_inv.item()), float(l_ctr.item()), float(l_bce.item())

        elif kind == "M2_sae_multiwrapper_plain":
            u_hat, z, pre = model.forward_unit(u_b)  # type: ignore[operator]
            res = u_b - u_hat
            l_rec = res.pow(2).mean()
            fired = (z > 0).any(dim=0)
            last_seen[fired] = step + 1
            dead = (step + 1 - last_seen) >= cfg.dead_after_steps
            l_aux = _auxk_loss(res, pre, z, model.decoder.weight, dead, cfg.aux_k)  # type: ignore[arg-type]
            loss = l_rec + cfg.aux_dead_coeff * l_aux
            l_rec_v, l_aux_v = float(l_rec.item()), float(l_aux.item())

        elif kind == "M3_sae_semantic_quotient":
            u_hat, z, pre, logits = model.forward_with_head_unit(u_b)  # type: ignore[operator]
            res = u_b - u_hat
            l_rec = res.pow(2).mean()
            fired = (z > 0).any(dim=0)
            last_seen[fired] = step + 1
            dead = (step + 1 - last_seen) >= cfg.dead_after_steps
            l_aux = _auxk_loss(res, pre, z, model.decoder.weight, dead, cfg.aux_k)  # type: ignore[arg-type]
            l_inv, l_ctr, l_bce = _quotient_losses(z, logits, y_b, pa_t, pb_t, na_t, nb_t, cfg.ctr_margin)
            loss = l_rec + cfg.aux_dead_coeff * l_aux + cfg.lambda_inv * l_inv + cfg.lambda_ctr * l_ctr + cfg.lambda_bce * l_bce
            l_rec_v, l_aux_v = float(l_rec.item()), float(l_aux.item())
            l_inv_v, l_ctr_v, l_bce_v = float(l_inv.item()), float(l_ctr.item()), float(l_bce.item())

        elif kind == "M4_contrastive_dense_quotient":
            u_hat, z, logits = model.forward_unit(u_b)  # type: ignore[operator]
            l_rec = (u_b - u_hat).pow(2).mean()
            l_inv, l_ctr, l_bce = _quotient_losses(z, logits, y_b, pa_t, pb_t, na_t, nb_t, cfg.ctr_margin)
            loss = l_rec + cfg.lambda_inv * l_inv + cfg.lambda_ctr * l_ctr + cfg.lambda_bce * l_bce
            l_rec_v = float(l_rec.item())
            l_inv_v, l_ctr_v, l_bce_v = float(l_inv.item()), float(l_ctr.item()), float(l_bce.item())

        else:  # M5_sae_nuisance_split / CTRL_permuted_pair_sham
            u_hat, z_s, z_n, pre_s, pre_n, logits = model.forward_unit(u_b)  # type: ignore[operator]
            res = u_b - u_hat
            l_rec = res.pow(2).mean()
            last_seen_s[(z_s > 0).any(dim=0)] = step + 1
            last_seen_n[(z_n > 0).any(dim=0)] = step + 1
            dead_s = (step + 1 - last_seen_s) >= cfg.dead_after_steps
            dead_n = (step + 1 - last_seen_n) >= cfg.dead_after_steps
            l_aux = 0.5 * (
                _auxk_loss(res, pre_s, z_s, model.dec_sem.weight, dead_s, cfg.aux_k // 2)  # type: ignore[arg-type]
                + _auxk_loss(res, pre_n, z_n, model.dec_nuis.weight, dead_n, cfg.aux_k // 2)  # type: ignore[arg-type]
            )
            l_inv, l_ctr, l_bce = _quotient_losses(z_s, logits, y_b, pa_t, pb_t, na_t, nb_t, cfg.ctr_margin)
            gram = model.dec_sem.weight.T @ model.dec_nuis.weight  # type: ignore[operator]
            l_orth = gram.pow(2).mean()
            loss = (
                l_rec
                + cfg.aux_dead_coeff * l_aux
                + cfg.lambda_inv * l_inv
                + cfg.lambda_ctr * l_ctr
                + cfg.lambda_bce * l_bce
                + cfg.lambda_orth * l_orth
            )
            l_rec_v, l_aux_v, l_orth_v = float(l_rec.item()), float(l_aux.item()), float(l_orth.item())
            l_inv_v, l_ctr_v, l_bce_v = float(l_inv.item()), float(l_ctr.item()), float(l_bce.item())

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        if hasattr(model, "normalize_decoder_"):
            model.normalize_decoder_()  # type: ignore[operator]

        if step == cfg.steps - 1:
            final_losses = {
                "total": round(float(loss.item()), 5),
                "rec": round(l_rec_v, 5),
                "aux": round(l_aux_v, 5),
                "inv": round(l_inv_v, 5),
                "ctr": round(l_ctr_v, 5),
                "bce": round(l_bce_v, 5),
                "orth": round(l_orth_v, 5),
            }

    peak_mib = float(torch.cuda.max_memory_allocated(dev) / (1024 * 1024)) if dev.type == "cuda" else 0.0
    model.eval()
    model.to("cpu")
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    info = {
        "kind": kind,
        "trainable_params": n_params,
        "train_elapsed_s": round(time.perf_counter() - t0, 3),
        "peak_gpu_alloc_mib": round(peak_mib, 2),
        "final_losses": final_losses,
        "cfg": asdict(cfg),
    }
    return model, info


@torch.inference_mode()
def infer_observer(
    kind: str,
    model: nn.Module,
    x_np: np.ndarray,
    *,
    device: str = "cpu",
    batch_size: int = 256,
) -> dict[str, np.ndarray]:
    """Run frozen observer inference and always restore model to CPU."""
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    model = model.to(dev)
    model.eval()
    n = int(x_np.shape[0])

    z_list, zn_list, log_list, mse_list, cos_list = [], [], [], [], []
    t0 = time.perf_counter()
    for s in range(0, n, batch_size):
        xb = torch.from_numpy(np.asarray(x_np[s : s + batch_size], dtype=np.float32)).to(dev)
        if kind == "M1_raw_quotient_proj":
            _, z, lg = model.forward_all(xb)  # type: ignore[operator]
            z_list.append(z.cpu().numpy())
            log_list.append(lg.cpu().numpy())
            mse_list.append(np.zeros(xb.shape[0], dtype=np.float32))
            cos_list.append(np.ones(xb.shape[0], dtype=np.float32))
        elif kind == "M2_sae_multiwrapper_plain":
            xh, z, _ = model(xb)
            z_list.append(z.cpu().numpy())
            mse_list.append((xb - xh).pow(2).mean(dim=-1).cpu().numpy())
            cos_list.append(F.cosine_similarity(xb, xh, dim=-1).cpu().numpy())
        elif kind == "M3_sae_semantic_quotient":
            u = model._to_unit(xb)  # type: ignore[operator]
            uh, z, _, lg = model.forward_with_head_unit(u)  # type: ignore[operator]
            xh = model._from_unit(uh)  # type: ignore[operator]
            z_list.append(z.cpu().numpy())
            log_list.append(lg.cpu().numpy())
            mse_list.append((xb - xh).pow(2).mean(dim=-1).cpu().numpy())
            cos_list.append(F.cosine_similarity(xb, xh, dim=-1).cpu().numpy())
        elif kind == "M4_contrastive_dense_quotient":
            xh, z, lg = model(xb)
            z_list.append(z.cpu().numpy())
            log_list.append(lg.cpu().numpy())
            mse_list.append((xb - xh).pow(2).mean(dim=-1).cpu().numpy())
            cos_list.append(F.cosine_similarity(xb, xh, dim=-1).cpu().numpy())
        else:  # M5 / CTRL
            xh, zs, zn, lg = model(xb)
            z_list.append(zs.cpu().numpy())
            zn_list.append(zn.cpu().numpy())
            log_list.append(lg.cpu().numpy())
            mse_list.append((xb - xh).pow(2).mean(dim=-1).cpu().numpy())
            cos_list.append(F.cosine_similarity(xb, xh, dim=-1).cpu().numpy())
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    model.to("cpu")

    out: dict[str, np.ndarray] = {
        "z_sem": np.concatenate(z_list, axis=0),
        "mse": np.concatenate(mse_list, axis=0),
        "cos": np.concatenate(cos_list, axis=0),
        "ms_per_sample": np.asarray([elapsed_ms / max(n, 1)], dtype=np.float64),
    }
    if log_list:
        out["logits"] = np.concatenate(log_list, axis=0)
    if zn_list:
        out["z_nuis"] = np.concatenate(zn_list, axis=0)
    return out


def fit_nuisance_nullspace_basis(x_train: np.ndarray, meta_train: list[dict[str, Any]], rank: int = 16) -> tuple[np.ndarray, float]:
    """Closed-form top-`rank` SVD basis of within-root wrapper & paraphrase nuisance differences."""
    root_idx_lists, pos_pairs, _ = _build_root_pair_tensors(meta_train)
    diffs = []
    for ri, (pa, pb) in zip(root_idx_lists, pos_pairs):
        diffs.append(x_train[ri[pa]] - x_train[ri[pb]])
    d_mat = np.concatenate(diffs, axis=0).astype(np.float64)
    # Center differences not strictly needed (symmetric pairs), compute economy SVD
    _, s, vt = np.linalg.svd(d_mat, full_matrices=False)
    k = min(rank, vt.shape[0])
    var_tot = float(np.sum(s ** 2))
    var_exp = float(np.sum(s[:k] ** 2) / max(var_tot, 1e-18))
    return vt[:k].astype(np.float64), round(var_exp, 5)


def project_nullspace(x: np.ndarray, basis_k: np.ndarray) -> np.ndarray:
    xf = np.asarray(x, dtype=np.float64)
    return (xf - (xf @ basis_k.T) @ basis_k).astype(np.float32)


def fit_linear_probe(x: np.ndarray, y: np.ndarray, c: float = 0.1) -> tuple[StandardScaler, LogisticRegression]:
    sc = StandardScaler()
    xs = sc.fit_transform(np.asarray(x, dtype=np.float64))
    clf = LogisticRegression(C=c, max_iter=800, random_state=42)
    clf.fit(xs, np.asarray(y, dtype=np.int64))
    return sc, clf


def score_linear_probe(sc: StandardScaler, clf: LogisticRegression, x: np.ndarray) -> np.ndarray:
    return clf.decision_function(sc.transform(np.asarray(x, dtype=np.float64)))


def fit_temperature(logits_cal: np.ndarray, y_cal: np.ndarray) -> float:
    """Fit scalar temperature T > 0 strictly on `cal` minimizing binary cross-entropy."""
    lg = np.asarray(logits_cal, dtype=np.float64)
    yy = np.asarray(y_cal, dtype=np.float64)

    def _nll(log_t: float) -> float:
        t = math.exp(log_t)
        s = np.clip(lg / t, -40.0, 40.0)
        p = 1.0 / (1.0 + np.exp(-s))
        p = np.clip(p, 1e-9, 1.0 - 1e-9)
        return float(-np.mean(yy * np.log(p) + (1.0 - yy) * np.log(1.0 - p)))

    res = minimize_scalar(_nll, bounds=(math.log(0.05), math.log(20.0)), method="bounded")
    return float(math.exp(float(res.x)))


def apply_temperature(logits: np.ndarray, temp: float) -> np.ndarray:
    s = np.clip(np.asarray(logits, dtype=np.float64) / max(temp, 1e-6), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-s))


def compute_brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, dtype=np.float64) - np.asarray(y, dtype=np.float64)) ** 2))


def compute_ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    yy = np.asarray(y, dtype=np.float64)
    pp = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(yy), 1)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (pp >= lo) & (pp <= hi if b == n_bins - 1 else pp < hi)
        if not np.any(mask):
            continue
        ece += (float(np.sum(mask)) / n) * abs(float(np.mean(pp[mask]) - np.mean(yy[mask])))
    return float(ece)


class OrthogonalSubspaceOOD:
    """Unsupervised orthogonal-subspace residual norm (zero OOS labels used in fit)."""

    def __init__(self, rank: int = 16) -> None:
        self.rank = rank
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.basis_: np.ndarray | None = None

    def fit(self, x_train: np.ndarray) -> "OrthogonalSubspaceOOD":
        xf = np.asarray(x_train, dtype=np.float64)
        self.mean_ = xf.mean(axis=0)
        std = xf.std(axis=0)
        self.std_ = np.where(std > 1e-6, std, 1.0)
        z = (xf - self.mean_) / self.std_
        _, _, vt = np.linalg.svd(z, full_matrices=False)
        k = min(self.rank, vt.shape[0])
        self.basis_ = vt[:k]
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.std_ is not None and self.basis_ is not None
        z = (np.asarray(x, dtype=np.float64) - self.mean_) / self.std_
        proj = (z @ self.basis_.T) @ self.basis_
        perp = z - proj
        num = np.linalg.norm(perp, axis=-1)
        den = np.linalg.norm(z, axis=-1) + 1e-8
        return num / den


def paired_root_bootstrap_diff(
    roots: np.ndarray,
    vals_cand: np.ndarray,
    vals_base: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired independent-root bootstrap for mean(cand - base) (e.g. per-root Brier or per-root AUROC)."""
    uniq = sorted(set(roots.tolist()))
    r_cand = np.asarray([vals_cand[roots == r].mean() for r in uniq], dtype=np.float64)
    r_base = np.asarray([vals_base[roots == r].mean() for r in uniq], dtype=np.float64)
    diff = r_cand - r_base
    obs = float(diff.mean())
    if len(diff) <= 1:
        return {"mean_diff": round(obs, 5), "ci_lo": round(obs, 5), "ci_hi": round(obs, 5), "p_two_sided": 1.0, "n_roots": len(diff)}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boots = diff[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    # Two-sided sign bootstrap p-value (exact fraction crossing zero, floored at 1/(n_boot+1))
    p_lo = (np.sum(boots <= 0.0) + 1.0) / (n_boot + 1.0)
    p_hi = (np.sum(boots >= 0.0) + 1.0) / (n_boot + 1.0)
    p_two = float(min(1.0, 2.0 * min(p_lo, p_hi)))
    return {
        "mean_diff": round(obs, 5),
        "ci_lo": round(float(lo), 5),
        "ci_hi": round(float(hi), 5),
        "p_two_sided": round(p_two, 5),
        "n_roots": len(diff),
    }


def holm_bonferroni(p_vals: dict[str, float]) -> dict[str, float]:
    items = sorted(p_vals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running = 0.0
    for i, (k, p) in enumerate(items):
        val = min(1.0, max(running, (m - i) * float(p)))
        running = val
        adj[k] = round(val, 5)
    return adj


def safe_auc(y: np.ndarray, s: np.ndarray) -> float:
    yy = np.asarray(y, dtype=np.int64)
    if len(yy) == 0 or yy.min() == yy.max():
        return float("nan")
    return float(roc_auc_score(yy, np.asarray(s, dtype=np.float64)))
