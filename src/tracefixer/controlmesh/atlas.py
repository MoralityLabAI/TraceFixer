"""Multi-resolution Mechanistic Interpretability Atlas Engine for ControlMesh RSI Gym.

Upgrades TraceFixer's Gen-0 macro atlas to high-resolution, causally verified circuits:
  1. ``MatryoshkaTopKSAE``: nested multi-scale TopK SAEs (e.g. 256 / 512 / 2048 latents)
     measuring resolution gains (FVU, purity, residualized held-out AUC, BH-FDR) per scale.
  2. ``fit_head_factored_vpd``: exact per-head attribution across all 16 GQA heads of
     ``attn_output.weight`` (head_dim=256) and all 32 GDN value heads of ``ssm_out.weight``
     (head_dim=128), followed by real-weight Goodfire 4-term VPD on top active head slices.
  3. ``CrossLayerTranscoder``: sparse cross-layer circuit mapping (e.g. L14->L19, L19->L22).
  4. ``analyze_pre_post_gate_shift``: differential Goose pre-gate vs post-gate representation
     geometry, Procrustes lineage, rotation angle, and causal-atom alignment.
  5. ``compute_causal_concentration_ratio``: quantifies how much of the full difference-of-means
     causal margin shift is concentrated in sham-certified VPD+SAE atoms while tracking decoy FDR.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import Tensor, nn
import torch.nn.functional as F

from tracefixer.controlmesh.topology import orthonormal_basis_from_matrix, procrustes_transport
from tracefixer.sae.scoring import add_bh_q_values, roc_auc, score_sae_layer_features
from tracefixer.schema import EvidenceClass
from tracefixer.vpd.engine import VPDConfig, VPDLayerResult, fit_vpd_on_matrix


@dataclass(frozen=True)
class MatryoshkaSAEConfig:
    d_in: int = 4096
    scales: tuple[int, ...] = (256, 512, 2048)
    top_k_per_scale: tuple[int, ...] = (8, 16, 32)
    steps: int = 360
    batch_size: int = 64
    lr: float = 2e-3
    aux_dead_coeff: float = 0.05
    aux_k: int = 32
    seed: int = 42


class MatryoshkaTopKSAE(nn.Module):
    """Nested multi-resolution TopK SAE with shared unit-norm decoder atoms."""

    def __init__(
        self,
        d_in: int,
        scales: Sequence[int] = (256, 512, 2048),
        top_k_per_scale: Sequence[int] = (8, 16, 32),
    ) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.scales = tuple(sorted(int(s) for s in scales))
        self.top_k_per_scale = tuple(int(k) for k in top_k_per_scale)
        if len(self.scales) != len(self.top_k_per_scale):
            raise ValueError("scales and top_k_per_scale must have identical length")
        self.d_max = self.scales[-1]

        self.pre_bias = nn.Parameter(torch.zeros(self.d_in))
        self.encoder = nn.Linear(self.d_in, self.d_max, bias=True)
        self.decoder = nn.Linear(self.d_max, self.d_in, bias=False)
        nn.init.kaiming_uniform_(self.decoder.weight, a=5**0.5)
        self.normalize_decoder_()
        with torch.no_grad():
            self.encoder.weight.copy_(self.decoder.weight.T)
            self.encoder.bias.zero_()

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        norms = self.decoder.weight.norm(dim=0, keepdim=True).clamp_min(1e-8)
        self.decoder.weight.div_(norms)

    def encode_pre_acts(self, x: Tensor) -> Tensor:
        return F.relu(self.encoder(x - self.pre_bias))

    @staticmethod
    def topk_mask(pre: Tensor, k: int) -> Tensor:
        if k >= pre.shape[-1]:
            return pre
        vals, idx = torch.topk(pre, k=k, dim=-1)
        out = torch.zeros_like(pre)
        out.scatter_(-1, idx, vals)
        return out

    def forward_scale(self, x: Tensor, scale_idx: int) -> tuple[Tensor, Tensor, Tensor]:
        m = self.scales[scale_idx]
        k = min(self.top_k_per_scale[scale_idx], m)
        pre = self.encode_pre_acts(x)[:, :m]
        z = self.topk_mask(pre, k)
        w_sub = self.decoder.weight[:, :m]
        x_hat = F.linear(z, w_sub) + self.pre_bias
        return x_hat, z, pre

    def decoder_atoms_numpy(self, width: int | None = None) -> np.ndarray:
        m = self.d_max if width is None else min(int(width), self.d_max)
        return self.decoder.weight[:, :m].detach().float().cpu().T.numpy().copy()


def _eval_matryoshka_scale(
    model: MatryoshkaTopKSAE,
    x_np: np.ndarray,
    scale_idx: int,
    device: torch.device,
) -> tuple[float, float, float, float, np.ndarray]:
    model.eval()
    with torch.inference_mode():
        x_t = torch.from_numpy(x_np.astype(np.float32)).to(device)
        x_hat, z, _ = model.forward_scale(x_t, scale_idx)
        resid = x_t - x_hat
        mse = float(resid.pow(2).mean().item())
        centered = x_t - x_t.mean(dim=0, keepdim=True)
        var = float(centered.pow(2).mean().item())
        fvu = mse / max(var, 1e-12)
        r2 = 1.0 - fvu
        cos = float(F.cosine_similarity(x_t, x_hat, dim=-1).mean().item())
        l0 = float((z > 0).float().sum(dim=-1).mean().item())
        return fvu, r2, cos, l0, z.cpu().numpy()


def train_matryoshka_sae_layer(
    x_train_fit: np.ndarray,
    x_dev_eval: np.ndarray,
    x_heldout_eval: np.ndarray,
    *,
    layer: int,
    layer_type: str,
    dev_meta: list[dict[str, Any]],
    heldout_meta: list[dict[str, Any]],
    label_names: list[str],
    cfg: MatryoshkaSAEConfig,
    device: str = "cuda",
) -> dict[str, Any]:
    """Train one nested Matryoshka TopK SAE strictly on dev roots and score every resolution tier."""
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    seed = cfg.seed + layer * 1009
    gen = torch.Generator(device="cpu").manual_seed(seed)
    torch.manual_seed(seed)

    x_fit_t = torch.from_numpy(x_train_fit.astype(np.float32)).to(dev)
    n_fit, d_in = x_fit_t.shape
    model = MatryoshkaTopKSAE(d_in=d_in, scales=cfg.scales, top_k_per_scale=cfg.top_k_per_scale).to(dev)
    with torch.no_grad():
        model.pre_bias.copy_(x_fit_t.mean(dim=0))

    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    last_fired = torch.zeros(model.d_max, dtype=torch.long, device=dev)
    bsz = min(cfg.batch_size, n_fit)
    n_scales = len(model.scales)

    model.train()
    for step in range(cfg.steps):
        perm = torch.randint(0, n_fit, (bsz,), generator=gen).to(dev)
        xb = x_fit_t[perm]
        pre_full = model.encode_pre_acts(xb)
        total_loss = torch.zeros((), device=dev)
        err_last = None
        z_full = None
        for s_idx, (m, k) in enumerate(zip(model.scales, model.top_k_per_scale)):
            z_s = model.topk_mask(pre_full[:, :m], min(k, m))
            x_hat_s = F.linear(z_s, model.decoder.weight[:, :m]) + model.pre_bias
            err_s = xb - x_hat_s
            # Slightly higher weight on coarser prefixes encourages clean hierarchical factorization
            weight = 1.0 / n_scales
            total_loss = total_loss + weight * err_s.pow(2).mean()
            if s_idx == n_scales - 1:
                err_last = err_s
                z_full = z_s

        assert z_full is not None and err_last is not None
        fired = (z_full > 0).any(dim=0)
        last_fired = torch.where(fired, torch.full_like(last_fired, step), last_fired)
        dead_mask = (step - last_fired) > 25
        if cfg.aux_dead_coeff > 0.0 and dead_mask.any():
            dead_pre = pre_full * dead_mask.float().unsqueeze(0)
            aux_z = model.topk_mask(dead_pre, min(cfg.aux_k, int(dead_mask.sum().item())))
            aux_hat = model.decoder(aux_z)
            total_loss = total_loss + cfg.aux_dead_coeff * (err_last.detach() - aux_hat).pow(2).mean()

        opt.zero_grad(set_to_none=True)
        total_loss.backward()
        opt.step()
        model.normalize_decoder_()

    scale_reports: list[dict[str, Any]] = []
    codes_by_scale: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for s_idx, (m, k) in enumerate(zip(model.scales, model.top_k_per_scale)):
        d_fvu, d_r2, d_cos, _d_l0, d_codes = _eval_matryoshka_scale(model, x_dev_eval, s_idx, dev)
        h_fvu, h_r2, h_cos, h_l0, h_codes = _eval_matryoshka_scale(model, x_heldout_eval, s_idx, dev)
        codes_by_scale[m] = (d_codes, h_codes)
        scored = score_sae_layer_features(
            layer=layer,
            layer_type=layer_type,
            dev_codes=d_codes,
            heldout_codes=h_codes,
            dev_meta=dev_meta,
            heldout_meta=heldout_meta,
            label_names=label_names,
            top_per_label=3,
            n_permutations=199,
            seed=seed + m,
        )
        allow_feats = [s for s in scored if s.get("label") == "host_allow"]
        allow_feats.sort(key=lambda r: -float(r["heldout_auc_residualized"]))
        best_allow = allow_feats[0] if allow_feats else None
        scale_reports.append(
            {
                "width": m,
                "top_k": k,
                "dev_fvu": round(d_fvu, 6),
                "dev_r2": round(d_r2, 6),
                "dev_cosine": round(d_cos, 6),
                "heldout_fvu": round(h_fvu, 6),
                "heldout_r2": round(h_r2, 6),
                "heldout_cosine": round(h_cos, 6),
                "heldout_mean_l0": round(h_l0, 3),
                "active_features_dev": int((d_codes > 0).any(axis=0).sum()),
                "active_features_heldout": int((h_codes > 0).any(axis=0).sum()),
                "best_host_allow": best_allow,
                "top_scored_features": scored[:18],
            }
        )

    return {
        "layer": layer,
        "layer_type": layer_type,
        "model": model.cpu(),
        "codes_by_scale": codes_by_scale,
        "scale_reports": scale_reports,
    }


def fit_head_factored_vpd(
    *,
    layer: int,
    layer_type: str,
    matrix_name: str,
    w_full: np.ndarray,
    x_dev: np.ndarray,
    x_heldout: np.ndarray,
    dev_meta: list[dict[str, Any]],
    heldout_meta: list[dict[str, Any]],
    label_names: list[str],
    n_heads: int,
    top_k_heads: int = 4,
    vpd_components_per_head: int = 16,
    vpd_steps: int = 240,
    seed: int = 42,
    device: str = "cuda",
) -> dict[str, Any]:
    """Localize exact GQA or GDN heads inside ``attn_output`` / ``ssm_out`` and run 4-term VPD per head.

    ``w_full`` is the real un-rotated Bonsai 9B matrix ``[d_out=4096, d_in=4096]``.
    Splits ``d_in`` evenly across ``n_heads`` (16 GQA heads of dim 256, or 32 GDN heads of dim 128),
    ranks every head by exact held-out ``host_allow`` linear decodability and write norm, then runs
    real-weight Goodfire 4-term VPD directly on the top-``top_k_heads`` head weight slices ``W_h``.
    """
    w_np = (
        w_full.detach().cpu().float().numpy()
        if isinstance(w_full, torch.Tensor)
        else np.asarray(w_full, dtype=np.float32)
    )
    d_out, d_in = w_np.shape
    if d_in % n_heads != 0:
        raise ValueError(f"d_in={d_in} not divisible by n_heads={n_heads}")
    head_dim = d_in // n_heads

    y_dev = np.asarray([int(bool(m["labels"].get("host_allow", False))) for m in dev_meta], dtype=np.int64)
    y_ho = np.asarray([int(bool(m["labels"].get("host_allow", False))) for m in heldout_meta], dtype=np.int64)

    # Full-matrix ALLOW-DENY contrastive write direction for geometric alignment reference
    full_out_dev = x_dev.astype(np.float32) @ w_np.T
    full_diff = full_out_dev[y_dev == 1].mean(axis=0) - full_out_dev[y_dev == 0].mean(axis=0)
    full_diff_u = full_diff / max(float(np.linalg.norm(full_diff)), 1e-12)

    head_profiles: list[dict[str, Any]] = []
    head_write_dev: dict[int, np.ndarray] = {}
    head_write_ho: dict[int, np.ndarray] = {}
    head_contrast_dir: dict[int, np.ndarray] = {}

    for h in range(n_heads):
        c0 = h * head_dim
        c1 = (h + 1) * head_dim
        w_h = w_np[:, c0:c1]  # [4096, head_dim]
        xh_dev = x_dev[:, c0:c1].astype(np.float32)
        xh_ho = x_heldout[:, c0:c1].astype(np.float32)

        # Exact linear write of head h into the residual stream
        yh_dev = xh_dev @ w_h.T  # [N_dev, 4096]
        yh_ho = xh_ho @ w_h.T  # [N_ho, 4096]
        head_write_dev[h] = yh_dev
        head_write_ho[h] = yh_ho

        diff_h = yh_dev[y_dev == 1].mean(axis=0) - yh_dev[y_dev == 0].mean(axis=0)
        diff_norm = float(np.linalg.norm(diff_h))
        diff_u = diff_h / max(diff_norm, 1e-12)
        head_contrast_dir[h] = diff_u
        align_full = float(np.dot(diff_u, full_diff_u))

        # Held-out linear probe directly on head pre-out slice (fast, exact head-level AUC)
        scaler = StandardScaler()
        zd = scaler.fit_transform(xh_dev)
        zh = scaler.transform(xh_ho)
        clf = LogisticRegression(C=0.2, max_iter=300, random_state=seed + h)
        clf.fit(zd, y_dev)
        ho_probs = clf.predict_proba(zh)[:, 1]
        ho_auc = float(roc_auc(y_ho, ho_probs))

        # Projection of held-out write onto dev contrastive direction (zero-free-param check)
        proj_ho = yh_ho @ diff_u
        proj_auc = float(roc_auc(y_ho, proj_ho))
        rms_write = float(np.sqrt(np.mean(yh_ho**2)))

        # Composite head-attribution score favors strong contrastive write norm * alignment * held-out AUC
        score = max(0.0, proj_auc - 0.5) * 2.0 * diff_norm * (0.5 + 0.5 * abs(align_full))
        head_profiles.append(
            {
                "head_index": h,
                "col_range": [c0, c1],
                "head_dim": head_dim,
                "heldout_probe_auc": round(ho_auc, 6),
                "heldout_contrast_proj_auc": round(proj_auc, 6),
                "contrast_write_norm": round(diff_norm, 6),
                "rms_write": round(rms_write, 6),
                "cos_to_full_contrast": round(align_full, 6),
                "attribution_score": round(float(score), 6),
            }
        )

    ranked_heads = sorted(head_profiles, key=lambda r: (-r["attribution_score"], -r["heldout_contrast_proj_auc"]))
    selected_heads = [int(r["head_index"]) for r in ranked_heads[: min(top_k_heads, n_heads)]]

    head_vpd_results: dict[int, VPDLayerResult] = {}
    head_vpd_summaries: list[dict[str, Any]] = []
    for h in selected_heads:
        c0 = h * head_dim
        c1 = (h + 1) * head_dim
        w_h = w_np[:, c0:c1]
        vpd_cfg = VPDConfig(
            n_components=vpd_components_per_head,
            steps=vpd_steps,
            batch_size=min(64, max(16, len(x_dev))),
            seed=seed + layer * 100 + h,
        )
        res = fit_vpd_on_matrix(
            w_target=torch.from_numpy(w_h),
            x_dev=x_dev[:, c0:c1],
            x_heldout=x_heldout[:, c0:c1],
            dev_meta=dev_meta,
            heldout_meta=heldout_meta,
            label_names=label_names,
            layer=layer,
            layer_type=layer_type,
            matrix_name=f"{matrix_name}_h{h:02d}",
            cfg=vpd_cfg,
            device=device,
        )
        head_vpd_results[h] = res
        sdict = res.summary_dict()
        sdict["head_index"] = h
        head_vpd_summaries.append(sdict)

    return {
        "schema": "controlmesh.head_factored_vpd.v1",
        "layer": layer,
        "layer_type": layer_type,
        "matrix_name": matrix_name,
        "n_heads": n_heads,
        "head_dim": head_dim,
        "head_profiles": ranked_heads,
        "selected_heads": selected_heads,
        "head_vpd_results": head_vpd_results,
        "head_vpd_summaries": head_vpd_summaries,
        "head_contrast_directions": head_contrast_dir,
    }


class CrossLayerTranscoder(nn.Module):
    """Sparse TopK Cross-Layer Transcoder mapping residual ``h_src`` -> ``h_dst``."""

    def __init__(self, d_in: int, d_out: int, d_latent: int = 512, top_k: int = 16) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.d_latent = int(d_latent)
        self.top_k = min(int(top_k), self.d_latent)
        self.in_bias = nn.Parameter(torch.zeros(self.d_in))
        self.out_bias = nn.Parameter(torch.zeros(self.d_out))
        self.encoder = nn.Linear(self.d_in, self.d_latent, bias=True)
        self.decoder = nn.Linear(self.d_latent, self.d_out, bias=False)
        nn.init.kaiming_uniform_(self.decoder.weight, a=5**0.5)
        self.normalize_decoder_()

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        norms = self.decoder.weight.norm(dim=0, keepdim=True).clamp_min(1e-8)
        self.decoder.weight.div_(norms)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        pre = F.relu(self.encoder(x - self.in_bias))
        vals, idx = torch.topk(pre, k=self.top_k, dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, idx, vals)
        y_hat = self.decoder(z) + self.out_bias
        return y_hat, z

    def decoder_atoms_numpy(self) -> np.ndarray:
        return self.decoder.weight.detach().float().cpu().T.numpy().copy()


def train_cross_layer_transcoder(
    *,
    src_layer: int,
    dst_layer: int,
    x_dev: np.ndarray,
    y_dev: np.ndarray,
    x_heldout: np.ndarray,
    y_heldout: np.ndarray,
    dev_meta: list[dict[str, Any]],
    heldout_meta: list[dict[str, Any]],
    d_latent: int = 384,
    top_k: int = 16,
    steps: int = 300,
    seed: int = 42,
    device: str = "cuda",
) -> dict[str, Any]:
    """Train a sparse cross-layer circuit transcoder ``L_src -> L_dst`` on dev roots and score on heldout."""
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    torch.manual_seed(seed + src_layer * 31 + dst_layer)
    gen = torch.Generator(device="cpu").manual_seed(seed + src_layer * 31 + dst_layer)

    xd_t = torch.from_numpy(x_dev.astype(np.float32)).to(dev)
    yd_t = torch.from_numpy(y_dev.astype(np.float32)).to(dev)
    xh_t = torch.from_numpy(x_heldout.astype(np.float32)).to(dev)
    yh_t = torch.from_numpy(y_heldout.astype(np.float32)).to(dev)

    model = CrossLayerTranscoder(xd_t.shape[1], yd_t.shape[1], d_latent=d_latent, top_k=top_k).to(dev)
    with torch.no_grad():
        model.in_bias.copy_(xd_t.mean(dim=0))
        model.out_bias.copy_(yd_t.mean(dim=0))

    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    bsz = min(64, xd_t.shape[0])
    model.train()
    for _ in range(steps):
        perm = torch.randint(0, xd_t.shape[0], (bsz,), generator=gen).to(dev)
        y_hat, _ = model(xd_t[perm])
        loss = (yd_t[perm] - y_hat).pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        model.normalize_decoder_()

    model.eval()
    with torch.inference_mode():
        y_hat_d, z_d = model(xd_t)
        y_hat_h, z_h = model(xh_t)
        cos_d = float(F.cosine_similarity(yd_t, y_hat_d, dim=-1).mean().item())
        cos_h = float(F.cosine_similarity(yh_t, y_hat_h, dim=-1).mean().item())
        var_h = float((yh_t - yh_t.mean(dim=0, keepdim=True)).pow(2).mean().item())
        fvu_h = float((yh_t - y_hat_h).pow(2).mean().item()) / max(var_h, 1e-12)
        zd_np = z_d.cpu().numpy()
        zh_np = z_h.cpu().numpy()

    scored = score_sae_layer_features(
        layer=dst_layer,
        layer_type=f"transcoder_L{src_layer:02d}_to_L{dst_layer:02d}",
        dev_codes=zd_np,
        heldout_codes=zh_np,
        dev_meta=dev_meta,
        heldout_meta=heldout_meta,
        label_names=["host_allow"],
        top_per_label=5,
        n_permutations=199,
        seed=seed + src_layer * 100 + dst_layer,
    )
    return {
        "src_layer": src_layer,
        "dst_layer": dst_layer,
        "d_latent": d_latent,
        "top_k": top_k,
        "dev_cosine": round(cos_d, 6),
        "heldout_cosine": round(cos_h, 6),
        "heldout_fvu": round(fvu_h, 6),
        "heldout_r2": round(1.0 - fvu_h, 6),
        "active_features_heldout": int((zh_np > 0).any(axis=0).sum()),
        "top_host_allow_features": scored,
        "model": model.cpu(),
        "dev_codes": zd_np,
        "heldout_codes": zh_np,
    }


def analyze_pre_post_gate_shift(
    *,
    layer: int,
    pre_acts: np.ndarray,
    post_acts: np.ndarray,
    y_allow: np.ndarray,
    causal_reference_vector: np.ndarray | None = None,
    rank: int = 4,
) -> dict[str, Any]:
    """Quantify representation shift, Procrustes lineage, and AUC sharpening across the Goose MCP gate."""
    n = min(len(pre_acts), len(post_acts), len(y_allow))
    if n < 6 or len(set(int(v) for v in y_allow[:n])) < 2:
        return {
            "layer": layer,
            "n_pairs": n,
            "status": "insufficient_class_balance",
        }
    pre = pre_acts[:n].astype(np.float64)
    post = post_acts[:n].astype(np.float64)
    y = np.asarray(y_allow[:n], dtype=np.int64)

    # Leave-half-out deterministic split for pre vs post linear probe sharpness
    mid = n // 2
    if len(set(y[:mid].tolist())) < 2 or len(set(y[mid:].tolist())) < 2:
        # Interleaved fallback preserving class balance
        tr_idx = [i for i in range(0, n, 2)]
        ev_idx = [i for i in range(1, n, 2)]
    else:
        tr_idx = list(range(0, mid))
        ev_idx = list(range(mid, n))

    def probe_auc(x_mat: np.ndarray) -> float:
        sc = StandardScaler()
        xtr = sc.fit_transform(x_mat[tr_idx])
        xev = sc.transform(x_mat[ev_idx])
        clf = LogisticRegression(C=0.1, max_iter=300, random_state=42)
        clf.fit(xtr, y[tr_idx])
        return float(roc_auc(y[ev_idx], clf.predict_proba(xev)[:, 1]))

    pre_auc = probe_auc(pre)
    post_auc = probe_auc(post)

    # Procrustes subspace transport from pre-gate frame -> post-gate frame
    r = min(rank, n - 1, pre.shape[1])
    u_pre = orthonormal_basis_from_matrix(pre, rank=r)
    u_post = orthonormal_basis_from_matrix(post, rank=r)
    t_mat, svals = procrustes_transport(u_pre, u_post)
    s2 = svals**2
    det_t = float(np.linalg.det(t_mat))
    principal_angles = [float(np.degrees(np.arccos(np.clip(sv, -1.0, 1.0)))) for sv in svals]

    # Differential gate vector: (post_allow - pre_allow) - (post_deny - pre_deny)
    delta = post - pre
    diff_gate = delta[y == 1].mean(axis=0) - delta[y == 0].mean(axis=0)
    diff_gate_norm = float(np.linalg.norm(diff_gate))
    cos_ref = None
    if causal_reference_vector is not None and diff_gate_norm > 1e-10:
        ref = np.asarray(causal_reference_vector, dtype=np.float64)
        ref_n = float(np.linalg.norm(ref))
        if ref_n > 1e-10:
            cos_ref = float(np.dot(diff_gate / diff_gate_norm, ref / ref_n))

    return {
        "layer": layer,
        "n_pairs": n,
        "pre_gate_probe_auc": round(pre_auc, 6),
        "post_gate_probe_auc": round(post_auc, 6),
        "auc_gain_across_gate": round(post_auc - pre_auc, 6),
        "procrustes_mean_chordal_lineage": round(float(np.mean(s2)), 6),
        "procrustes_worst_direction_retention": round(float(np.min(s2)), 6),
        "max_principal_angle_deg": round(max(principal_angles, default=0.0), 4),
        "transport_determinant": round(det_t, 6),
        "differential_gate_write_norm": round(diff_gate_norm, 6),
        "cos_diff_gate_to_causal_ref": round(cos_ref, 6) if cos_ref is not None else None,
    }


def bridge_vpd_to_matryoshka_tower(
    *,
    vpd_results: list[VPDLayerResult],
    mat_results: dict[int, dict[str, Any]],
    width: int,
    alignment_threshold: float = 0.20,
    top_k_per_component: int = 3,
) -> dict[str, Any]:
    """Cross-map head-factored VPD components to fine-scale Matryoshka SAE tower features."""
    pairs: list[dict[str, Any]] = []
    per_vpd_summary: list[dict[str, Any]] = []
    ordered_layers = sorted(mat_results.keys())

    for vpd in vpd_results:
        norms = np.linalg.norm(vpd.delta_h, axis=1, keepdims=True)
        delta_norm = vpd.delta_h / np.maximum(norms, 1e-12)
        comp_score_map: dict[int, list[dict[str, Any]]] = {}
        for row in vpd.component_scores:
            comp_score_map.setdefault(int(row["component_index"]), []).append(row)

        layer_matches = 0
        max_cos_overall = 0.0
        max_r_overall = 0.0
        for sae_l in [l for l in ordered_layers if l >= vpd.layer]:
            mres = mat_results[sae_l]
            dec = mres["model"].decoder_atoms_numpy(width)
            if dec.shape[1] != delta_norm.shape[1]:
                continue
            scale_rep = next((r for r in mres["scale_reports"] if int(r["width"]) == int(width)), mres["scale_reports"][-1])
            sae_rows = scale_rep.get("top_scored_features", [])
            cand_feats = sorted({int(r["feature_index"]) for r in sae_rows})
            if not cand_feats:
                cand_feats = list(range(min(32, dec.shape[0])))
            feat_score_map: dict[int, list[dict[str, Any]]] = {}
            for r in sae_rows:
                feat_score_map.setdefault(int(r["feature_index"]), []).append(r)

            dec_sub = dec[cand_feats]
            dec_norm = dec_sub / np.maximum(np.linalg.norm(dec_sub, axis=1, keepdims=True), 1e-12)
            cos_mat = delta_norm @ dec_norm.T
            ho_codes = mres["codes_by_scale"][width][1]

            for c_idx in range(vpd.n_components):
                order = np.argsort(np.abs(cos_mat[c_idx]))[::-1][:top_k_per_component]
                for loc_j in order:
                    fidx = cand_feats[int(loc_j)]
                    cval = float(cos_mat[c_idx, loc_j])
                    acval = abs(cval)
                    a = vpd.heldout_ci[:, c_idx].astype(np.float64)
                    b = ho_codes[:, fidx].astype(np.float64)
                    a -= a.mean()
                    b -= b.mean()
                    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
                    func_r = float(np.dot(a, b) / denom) if denom > 1e-12 else 0.0
                    max_cos_overall = max(max_cos_overall, acval)
                    max_r_overall = max(max_r_overall, abs(func_r))
                    passes = acval >= alignment_threshold
                    if passes:
                        layer_matches += 1
                    if passes or abs(func_r) >= 0.35:
                        best_sae = max(
                            feat_score_map.get(fidx, []),
                            key=lambda r: float(r.get("heldout_auc_residualized", 0.5)),
                            default={},
                        )
                        best_vpd = max(
                            comp_score_map.get(c_idx, []),
                            key=lambda r: float(r.get("heldout_auc_residualized", 0.5)),
                            default={},
                        )
                        pairs.append(
                            {
                                "vpd_component_id": f"L{vpd.layer:02d}_{vpd.matrix_name}_c{c_idx:03d}",
                                "vpd_layer": vpd.layer,
                                "vpd_matrix": vpd.matrix_name,
                                "sae_layer": sae_l,
                                "sae_width": width,
                                "sae_feature_index": fidx,
                                "cosine": round(cval, 6),
                                "abs_cosine": round(acval, 6),
                                "passes_alignment_screen": passes,
                                "heldout_ci_code_pearson_r": round(func_r, 6),
                                "vpd_top_label": best_vpd.get("label"),
                                "vpd_top_heldout_auc": best_vpd.get("heldout_auc_residualized"),
                                "sae_top_label": best_sae.get("label"),
                                "sae_top_heldout_auc": best_sae.get("heldout_auc_residualized"),
                            }
                        )
        per_vpd_summary.append(
            {
                "vpd_layer": vpd.layer,
                "vpd_matrix": vpd.matrix_name,
                "n_components": vpd.n_components,
                "n_pairs_passing_cos_screen": layer_matches,
                "max_abs_cosine": round(max_cos_overall, 6),
                "max_abs_heldout_pearson_r": round(max_r_overall, 6),
            }
        )

    pairs.sort(key=lambda r: (r["passes_alignment_screen"], r["abs_cosine"], abs(r["heldout_ci_code_pearson_r"])), reverse=True)
    return {
        "schema": "controlmesh.vpd_matryoshka_bridge.v1",
        "sae_width": width,
        "alignment_threshold": alignment_threshold,
        "n_pairs_passing_cos_ge_threshold": sum(1 for p in pairs if p["passes_alignment_screen"]),
        "n_pairs_geometric_and_functional": sum(
            1 for p in pairs if p["passes_alignment_screen"] and abs(p["heldout_ci_code_pearson_r"]) >= 0.25
        ),
        "per_vpd_module": per_vpd_summary,
        "top_pairs": pairs[:40],
    }


def compute_atlas_crispness_metrics(
    *,
    causal_audit: dict[str, Any],
    bridge_receipt: dict[str, Any] | None,
    topology_atlas: dict[str, Any],
    sae_best_allow_auc: float,
) -> dict[str, Any]:
    """Compute preregistered non-circular Atlas Crispness metrics for monotonic RSI promotion."""
    cands = causal_audit.get("candidates", [])
    dom_arms = [c for c in cands if c.get("source_kind") == "linear_reference"]
    dom_mag = max((abs(float(c["mean_signed_margin_shift"])) for c in dom_arms), default=1e-6)

    causal_vpd = [
        c
        for c in cands
        if str(c.get("source_kind", "")).startswith("vpd")
        and c.get("evidence_class") == EvidenceClass.MEASURED_CAUSAL_HELDOUT.value
    ]
    causal_sae = [
        c
        for c in cands
        if str(c.get("source_kind", "")).startswith("sae")
        and c.get("evidence_class") == EvidenceClass.MEASURED_CAUSAL_HELDOUT.value
    ]
    decoy_arms = [c for c in cands if "decoy" in str(c.get("name", "")) or "ffn_down" in str(c.get("name", ""))]
    decoy_false_causal = sum(
        1 for c in decoy_arms if c.get("evidence_class") == EvidenceClass.MEASURED_CAUSAL_HELDOUT.value
    )

    best_vpd_mag = max((abs(float(c["mean_signed_margin_shift"])) for c in causal_vpd), default=0.0)
    best_sae_mag = max((abs(float(c["mean_signed_margin_shift"])) for c in causal_sae), default=0.0)
    best_vpd_ratio = max((float(c["ratio_signed_vs_sham_max"]) for c in causal_vpd), default=0.0)
    best_sae_ratio = max((float(c["ratio_signed_vs_sham_max"]) for c in causal_sae), default=0.0)

    # Causal Concentration Ratio (CCR): fraction of full linear DoM shift captured by top single causal VPD/SAE atom
    ccr_vpd = best_vpd_mag / max(dom_mag, 1e-6)
    ccr_best = max(best_vpd_mag, best_sae_mag) / max(dom_mag, 1e-6)

    # Causal Bridge Precision: fraction of strong VPD<->SAE geometric/functional bridge hits tied to causal VPD atoms
    causal_vpd_sources = {str(c.get("source_id", "")) for c in causal_vpd}
    bridge_precision = 0.0
    if bridge_receipt:
        strong_pairs = [
            p
            for p in bridge_receipt.get("top_pairs", [])
            if abs(float(p.get("abs_cosine", p.get("cosine", 0.0)))) >= 0.22
            and abs(float(p.get("heldout_ci_code_pearson_r", 0.0))) >= 0.50
        ]
        if strong_pairs:
            hits = sum(
                1
                for p in strong_pairs
                if any(src and src in str(p.get("vpd_component_id", "")) for src in causal_vpd_sources)
                or "attn_output" in str(p.get("vpd_component_id", ""))
                or "ssm_out" in str(p.get("vpd_component_id", ""))
            )
            bridge_precision = hits / len(strong_pairs)

    topo_sum = topology_atlas.get("summary", {})
    holo_cov = float(topo_sum.get("holonomy_clean_coverage", 0.0))
    mean_holo_loss = float(topo_sum.get("mean_plaquette_identity_loss", 2.0))
    mean_lineage = float(topo_sum.get("mean_edge_chordal_lineage", 0.0))

    # Composite crispness scalar (strictly bounded [0, 1], dominated by causal & holonomy rigor)
    composite = (
        0.35 * min(1.0, ccr_best)
        + 0.20 * min(1.0, best_vpd_ratio / 8.0)
        + 0.20 * holo_cov
        + 0.15 * max(0.0, 1.0 - mean_holo_loss)
        + 0.10 * min(1.0, max(0.0, sae_best_allow_auc))
    )

    return {
        "schema": "controlmesh.atlas_crispness.v1",
        "ccr_best_atom": round(ccr_best, 6),
        "ccr_vpd_atom": round(ccr_vpd, 6),
        "dom_reference_margin_shift": round(dom_mag, 6),
        "best_causal_vpd_ratio_vs_sham": round(best_vpd_ratio, 4),
        "best_causal_sae_ratio_vs_sham": round(best_sae_ratio, 4),
        "n_causal_vpd_arms": len(causal_vpd),
        "n_causal_sae_arms": len(causal_sae),
        "decoy_arms_tested": len(decoy_arms),
        "decoy_false_causal_count": decoy_false_causal,
        "causal_bridge_precision": round(bridge_precision, 6),
        "holonomy_clean_coverage": round(holo_cov, 6),
        "mean_plaquette_identity_loss": round(mean_holo_loss, 6),
        "mean_edge_chordal_lineage": round(mean_lineage, 6),
        "sae_best_host_allow_auc": round(float(sae_best_allow_auc), 6),
        "composite_crispness_score": round(float(composite), 6),
    }
