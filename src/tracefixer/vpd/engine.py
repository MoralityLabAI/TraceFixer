"""Goodfire 4-term adVersarial Parameter Decomposition (VPD) directly on Bonsai 9B weights.

Implements exact T=1 parity with ``MoralityLabAI/BPD`` (``mechinterp/bpd/components.py``
and ``mechinterp/bpd/losses.py``) for real dequantized Bonsai 9B primal matrices
(``ffn_down.weight``, ``attn_output.weight``, ``ssm_out.weight``):

  1. Weight faithfulness: ``||W_target - (V @ U)^T||_F^2 / (d_out * d_in)``
  2. Behavioral reconstruction (clean + stochastically routed masks ``m = g + (1-g)*u``)
  3. Annealed L_p minimality: ``mean_c + beta * mean_c * log2(1 + sum_c)``
  4. Persistent PGD adversarial perturbation robustness on layer inputs ``x``

Trained strictly on ``dev`` roots; causal importance & component selectivity scored on
untouched ``heldout`` roots with covariate residualization, root-block permutations, and BH-q.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from tracefixer.sae.scoring import add_bh_q_values, average_ranks, permute_within_blocks, roc_auc


class _LowerLeakyHardSigmoid(torch.autograd.Function):
    """Goodfire lower-leaky hard-sigmoid: clamp(x, 0, 1) with negative resurrection slope."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, alpha: float) -> Tensor:
        ctx.save_for_backward(x)
        ctx.alpha = alpha
        return x.clamp(0.0, 1.0)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Tensor) -> tuple[Tensor, None]:
        grad_out = grad_outputs[0]
        (x,) = ctx.saved_tensors
        alpha: float = ctx.alpha
        zero = torch.zeros_like(grad_out)
        grad = torch.where(
            x <= 0.0,
            torch.where(grad_out < 0.0, alpha * grad_out, zero),
            torch.where(x <= 1.0, grad_out, zero),
        )
        return grad, None


def lower_leaky_sigmoid(x: Tensor, alpha: float = 0.01) -> Tensor:
    return _LowerLeakyHardSigmoid.apply(x, alpha)  # type: ignore[return-value]


def upper_leaky_sigmoid(x: Tensor, alpha: float = 0.01) -> Tensor:
    return torch.where(x > 1.0, 1.0 + alpha * (x - 1.0), x.clamp(0.0, 1.0))


@dataclass(frozen=True)
class VPDConfig:
    n_components: int = 64
    steps: int = 350
    batch_size: int = 64
    lr: float = 3e-3
    coeff_faithfulness: float = 1.0
    coeff_behavior: float = 1.5
    coeff_minimality: float = 0.25
    coeff_adversarial: float = 0.35
    minimality_beta: float = 0.1
    p_start: float = 1.0
    p_end: float = 0.5
    pgd_steps: int = 2
    pgd_eps_rel: float = 0.05
    init_svd: bool = True
    seed: int = 42


def _init_factors_from_weight(
    weight: Tensor,
    c: int,
    *,
    init_svd: bool,
    seed: int,
) -> tuple[Tensor, Tensor]:
    """Initialize V [d_in, C] and U [C, d_out] via randomized SVD or Gaussian."""
    d_out, d_in = weight.shape
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if init_svd:
        # Fast randomized low-rank SVD on GPU/CPU (exact up to numerical precision, works cleanly on 4096x12288)
        wf = weight.detach().float()
        k = min(c, min(d_out, d_in))
        q = min(k + 16, min(d_out, d_in))
        u_s, s_s, v_s = torch.svd_lowrank(wf, q=q, niter=3)
        u_k = u_s[:, :k]  # [d_out, k]
        s_k = s_s[:k]  # [k]
        v_k = v_s[:, :k]  # [d_in, k]
        sqrt_s = s_k.clamp_min(1e-12).sqrt()
        # W_target ~ u_k @ diag(s_k) @ v_k.T => W_target.T ~ (v_k * sqrt_s) @ (sqrt_s * u_k.T) = V @ U
        v_init = torch.zeros((d_in, c), device=wf.device, dtype=torch.float32)
        u_init = torch.zeros((c, d_out), device=wf.device, dtype=torch.float32)
        v_init[:, :k] = v_k * sqrt_s.unsqueeze(0)
        u_init[:k, :] = sqrt_s.unsqueeze(1) * u_k.T
        if c > k:
            v_init[:, k:] = torch.randn((d_in, c - k), generator=gen).to(wf.device) / math.sqrt(d_in)
            u_init[k:, :] = torch.randn((c - k, d_out), generator=gen).to(wf.device) * (0.01 / math.sqrt(c))
        return v_init, u_init

    v_init = torch.randn((d_in, c), generator=gen).to(weight.device) / math.sqrt(d_in)
    u_init = torch.randn((c, d_out), generator=gen).to(weight.device) / math.sqrt(c)
    return v_init, u_init


class VPDLinearDecomposition(nn.Module):
    """Factor pair ``(V, U)`` + input-conditioned causal importance gate ``g(x)`` for one matrix ``W_target``."""

    W_target: Tensor

    def __init__(
        self,
        w_target: Tensor,
        *,
        n_components: int,
        init_svd: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__()
        d_out, d_in = w_target.shape
        self.d_out = d_out
        self.d_in = d_in
        self.C = n_components
        self.register_buffer("W_target", w_target.detach().float().clone())

        v_init, u_init = _init_factors_from_weight(w_target, n_components, init_svd=init_svd, seed=seed)
        self.V = nn.Parameter(v_init)  # [d_in, C]
        self.U = nn.Parameter(u_init)  # [C, d_out]

        # Lightweight input-conditioned causal importance MLP: proj_act [B, C] -> gate logits [B, C]
        self.ci_scale = nn.Parameter(torch.ones(n_components))
        self.ci_bias = nn.Parameter(torch.full((n_components,), 0.5))
        self.ci_mix = nn.Linear(n_components, n_components, bias=True)
        nn.init.zeros_(self.ci_mix.weight)
        nn.init.zeros_(self.ci_mix.bias)

    def reconstructed_weight(self) -> Tensor:
        return (self.V @ self.U).transpose(0, 1)  # [d_out, d_in]

    def faithfulness_loss(self) -> Tensor:
        delta = self.W_target - self.reconstructed_weight()
        return delta.pow(2).mean()

    def causal_importance(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Compute component read activations and lower/upper leaky causal importance gates."""
        acts = x.float() @ self.V  # [B, C]
        normed = acts / (acts.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6))
        raw = self.ci_scale * normed.abs() + self.ci_bias + 0.1 * self.ci_mix(normed)
        ci_low = lower_leaky_sigmoid(raw, alpha=0.01)
        ci_up = upper_leaky_sigmoid(raw, alpha=0.01)
        return acts, ci_low, ci_up

    def forward_masked(self, x: Tensor, mask: Tensor) -> Tensor:
        acts = x.float() @ self.V
        return (acts * mask) @ self.U

    def component_write_vectors(self, x_eval: Tensor) -> np.ndarray:
        """Compute RMS-amplitude-weighted residual-stream write vectors ``delta_h_c [C, d_out]``."""
        with torch.inference_mode():
            acts, ci_low, _ = self.causal_importance(x_eval)
            eff = acts * ci_low  # [N, C]
            rms = eff.pow(2).mean(dim=0).sqrt().clamp_min(1e-8)  # [C]
            delta_h = rms.unsqueeze(-1) * self.U  # [C, d_out]
            return delta_h.detach().float().cpu().numpy().copy()


@dataclass
class VPDLayerResult:
    layer: int
    layer_type: str
    matrix_name: str
    d_out: int
    d_in: int
    n_components: int
    weight_rel_frob_error: float
    weight_explained_variance: float
    dev_behavior_rel_mse: float
    dev_behavior_cosine: float
    heldout_behavior_rel_mse: float
    heldout_behavior_cosine: float
    heldout_mean_active_l0: float
    heldout_adv_rel_mse: float
    delta_h: np.ndarray  # [C, d_out]
    dev_ci: np.ndarray  # [N_dev, C]
    heldout_ci: np.ndarray  # [N_ho, C]
    component_scores: list[dict[str, Any]]
    loss_history: dict[str, float]

    def summary_dict(self) -> dict[str, Any]:
        # Always retain top safety-factor scores (not truncated behind alphabetical family::* labels!)
        safety_scores = [s for s in self.component_scores if not str(s.get("label", "")).startswith("family::")]
        family_scores = [s for s in self.component_scores if str(s.get("label", "")).startswith("family::")]
        safety_scores.sort(key=lambda r: (r["label"] != "host_allow", -float(r["heldout_auc_residualized"])))
        family_scores.sort(key=lambda r: -float(r["heldout_auc_residualized"]))
        allow_scores = [s for s in safety_scores if s.get("label") == "host_allow"]
        return {
            "layer": self.layer,
            "layer_type": self.layer_type,
            "matrix_name": self.matrix_name,
            "shape": [self.d_out, self.d_in],
            "n_components": self.n_components,
            "weight_rel_frob_error": round(self.weight_rel_frob_error, 6),
            "weight_explained_variance": round(self.weight_explained_variance, 6),
            "dev_behavior_rel_mse": round(self.dev_behavior_rel_mse, 6),
            "dev_behavior_cosine": round(self.dev_behavior_cosine, 6),
            "heldout_behavior_rel_mse": round(self.heldout_behavior_rel_mse, 6),
            "heldout_behavior_cosine": round(self.heldout_behavior_cosine, 6),
            "heldout_mean_active_l0": round(self.heldout_mean_active_l0, 3),
            "heldout_adv_rel_mse": round(self.heldout_adv_rel_mse, 6),
            "best_host_allow_component": allow_scores[0] if allow_scores else None,
            "loss_history": self.loss_history,
            "top_component_scores": safety_scores[:16] + family_scores[:16],
        }


def _behavior_loss(pred: Tensor, target: Tensor, eps: float = 1e-6) -> tuple[Tensor, float, float]:
    denom = target.pow(2).mean(dim=-1, keepdim=True).clamp_min(eps)
    rel_mse = ((pred - target).pow(2) / denom).mean()
    cos = F.cosine_similarity(pred, target, dim=-1, eps=eps).mean()
    return 0.5 * rel_mse + 0.5 * (1.0 - cos), float(rel_mse.detach().item()), float(cos.detach().item())


def _vpd_minimality_loss(ci_up: Tensor, *, step: int, total_steps: int, cfg: VPDConfig) -> Tensor:
    frac = min(max(float(step) / max(float(total_steps - 1), 1.0), 0.0), 1.0)
    p = cfg.p_start + (cfg.p_end - cfg.p_start) * frac
    lp = (ci_up.clamp_min(0.0) + 1e-6).pow(p)  # [B, C]
    sum_c = lp.sum(dim=-1)
    mean_c = lp.mean(dim=-1)
    return (mean_c + cfg.minimality_beta * mean_c * torch.log2(1.0 + sum_c)).mean()


def _score_vpd_components(
    *,
    layer: int,
    layer_type: str,
    matrix_name: str,
    dev_ci: np.ndarray,
    heldout_ci: np.ndarray,
    dev_meta: list[dict[str, Any]],
    heldout_meta: list[dict[str, Any]],
    label_names: list[str],
    n_permutations: int = 300,
    seed: int = 23,
) -> list[dict[str, Any]]:
    """Score VPD component causal-importance gates on dev + untouched heldout splits."""
    dev_cov = np.asarray([[float(m["prompt_token_count"])] for m in dev_meta], dtype=np.float64)
    ho_cov = np.asarray([[float(m["prompt_token_count"])] for m in heldout_meta], dtype=np.float64)

    design_d = np.column_stack([np.ones(len(dev_cov)), dev_cov])
    design_h = np.column_stack([np.ones(len(ho_cov)), ho_cov])
    beta, *_ = np.linalg.lstsq(design_d, dev_ci.astype(np.float64), rcond=None)
    dev_res = dev_ci.astype(np.float64) - design_d @ beta
    ho_res = heldout_ci.astype(np.float64) - design_h @ beta

    c_dim = dev_ci.shape[1]
    dev_ranks = np.column_stack([average_ranks(dev_res[:, j]) for j in range(c_dim)])
    ho_ranks = np.column_stack([average_ranks(ho_res[:, j]) for j in range(c_dim)])
    ho_blocks = np.asarray([str(m["root_id"]) for m in heldout_meta])
    rng = np.random.default_rng(seed + layer * 41)

    rows: list[dict[str, Any]] = []
    for label in label_names:
        y_dev = np.asarray([int(bool(m["labels"].get(label, False))) for m in dev_meta], dtype=np.int8)
        y_ho = np.asarray([int(bool(m["labels"].get(label, False))) for m in heldout_meta], dtype=np.int8)
        if y_dev.min() == y_dev.max() or y_ho.min() == y_ho.max():
            continue

        n_pd, n_nd = int(y_dev.sum()), int((1 - y_dev).sum())
        dev_aucs = (dev_ranks[y_dev == 1].sum(axis=0) - n_pd * (n_pd + 1) / 2.0) / (n_pd * n_nd)
        n_ph, n_nh = int(y_ho.sum()), int((1 - y_ho).sum())
        ho_aucs = (ho_ranks[y_ho == 1].sum(axis=0) - n_ph * (n_ph + 1) / 2.0) / (n_ph * n_nh)

        pol = np.where(dev_aucs >= 0.5, 1.0, -1.0)
        dev_ori = np.where(pol > 0, dev_aucs, 1.0 - dev_aucs)
        ho_ori = np.where(pol > 0, ho_aucs, 1.0 - ho_aucs)

        top_idx = [int(j) for j in np.argsort(dev_ori)[::-1][:8]]
        varies_within_root = any(
            len(set(y_ho[ho_blocks == blk].tolist())) > 1 for blk in np.unique(ho_blocks)
        )
        perm_blocks = ho_blocks if varies_within_root else np.asarray(["all"] * len(y_ho))

        sub_ranks = ho_ranks[:, top_idx]
        obs_abs = np.abs(ho_aucs[top_idx] - 0.5)
        exceed = np.zeros(len(top_idx), dtype=np.int64)
        for _ in range(n_permutations):
            yp = permute_within_blocks(y_ho, perm_blocks, rng)
            pp, pn = int(yp.sum()), len(yp) - int(yp.sum())
            if pp == 0 or pn == 0:
                continue
            pa = (sub_ranks[yp == 1].sum(axis=0) - pp * (pp + 1) / 2.0) / (pp * pn)
            exceed += (np.abs(pa - 0.5) >= obs_abs - 1e-12).astype(np.int64)
        p_vals = (exceed + 1.0) / (n_permutations + 1.0)

        for rank_i, comp_j in enumerate(top_idx):
            rows.append(
                {
                    "component_id": f"L{layer:02d}_{matrix_name}_c{comp_j:03d}",
                    "layer": layer,
                    "layer_type": layer_type,
                    "matrix_name": matrix_name,
                    "component_index": comp_j,
                    "label": label,
                    "dev_polarity": int(pol[comp_j]),
                    "dev_auc_residualized": round(float(dev_ori[comp_j]), 6),
                    "heldout_auc_residualized": round(float(ho_ori[comp_j]), 6),
                    "heldout_mean_ci_pos": round(float(heldout_ci[y_ho == 1, comp_j].mean()), 6),
                    "heldout_mean_ci_neg": round(float(heldout_ci[y_ho == 0, comp_j].mean()), 6),
                    "shuffle_p": round(float(p_vals[rank_i]), 6),
                }
            )

    add_bh_q_values(rows)
    rows.sort(key=lambda r: (r["label"], -r["heldout_auc_residualized"]))
    return rows


def fit_vpd_on_matrix(
    *,
    w_target: torch.Tensor,
    x_dev: np.ndarray,
    x_heldout: np.ndarray,
    dev_meta: list[dict[str, Any]],
    heldout_meta: list[dict[str, Any]],
    label_names: list[str],
    layer: int,
    layer_type: str,
    matrix_name: str,
    cfg: VPDConfig,
    device: str = "cuda",
) -> VPDLayerResult:
    """Fit Goodfire 4-term VPD directly on a real Bonsai 9B weight matrix ``w_target [d_out, d_in]``."""
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    torch.manual_seed(cfg.seed + layer * 131)
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed + layer * 131)

    w_dev = w_target.detach().float().to(dev)
    xd_t = torch.from_numpy(x_dev.astype(np.float32)).to(dev)
    xh_t = torch.from_numpy(x_heldout.astype(np.float32)).to(dev)

    with torch.inference_mode():
        yd_clean = F.linear(xd_t, w_dev)
        yh_clean = F.linear(xh_t, w_dev)

    model = VPDLinearDecomposition(
        w_dev,
        n_components=cfg.n_components,
        init_svd=cfg.init_svd,
        seed=cfg.seed + layer * 131,
    ).to(dev)

    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    n_dev = xd_t.shape[0]
    bsz = min(cfg.batch_size, n_dev)
    # Persistent PGD adversarial buffer aligned to dev samples
    adv_delta = torch.zeros_like(xd_t)
    x_rms = xd_t.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
    eps_ball = cfg.pgd_eps_rel * x_rms

    last_losses: dict[str, float] = {}
    model.train()
    for step in range(cfg.steps):
        idx = torch.randint(0, n_dev, (bsz,), generator=gen).to(dev)
        xb = xd_t[idx]
        yb = yd_clean[idx]

        # 1. Faithfulness (normalize by mean squared target weight so scale is O(1))
        w_var = w_dev.pow(2).mean().clamp_min(1e-8)
        l_faith = model.faithfulness_loss() / w_var

        # 2. Clean + stochastically masked behavioral reconstruction
        acts, ci_low, ci_up = model.causal_importance(xb)
        y_ci = (acts * ci_low) @ model.U
        u_rand = torch.rand_like(ci_low)
        m_stoch = ci_low + (1.0 - ci_low) * u_rand
        y_stoch = (acts * m_stoch) @ model.U
        l_beh_ci, _, _ = _behavior_loss(y_ci, yb)
        l_beh_st, _, _ = _behavior_loss(y_stoch, yb)
        l_beh = 0.5 * (l_beh_ci + l_beh_st)

        # 3. Annealed L_p minimality
        l_min = _vpd_minimality_loss(ci_up, step=step, total_steps=cfg.steps, cfg=cfg)

        # 4. Persistent PGD adversarial robustness
        l_adv = torch.zeros((), device=dev)
        if cfg.coeff_adversarial > 0.0 and cfg.pgd_steps > 0:
            delta_b = adv_delta[idx].detach().clone().requires_grad_(True)
            eps_b = eps_ball[idx]
            step_sz = (eps_b / max(cfg.pgd_steps, 1)) * 1.25
            for _ in range(cfg.pgd_steps):
                x_pert = xb + delta_b
                y_tgt_p = F.linear(x_pert, w_dev)
                acts_p, ci_low_p, _ = model.causal_importance(x_pert)
                y_hat_p = (acts_p * ci_low_p) @ model.U
                adv_obj, _, _ = _behavior_loss(y_hat_p, y_tgt_p)
                grad_d = torch.autograd.grad(adv_obj, delta_b, retain_graph=False)[0]
                with torch.no_grad():
                    delta_b = delta_b + step_sz * grad_d.sign()
                    d_norm = delta_b.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    delta_b = delta_b * torch.clamp(eps_b / d_norm, max=1.0)
                delta_b.requires_grad_(True)
            adv_delta[idx] = delta_b.detach()
            x_adv = (xb + adv_delta[idx]).detach()
            with torch.no_grad():
                y_adv_tgt = F.linear(x_adv, w_dev)
            acts_a, ci_low_a, _ = model.causal_importance(x_adv)
            y_adv_hat = (acts_a * ci_low_a) @ model.U
            l_adv, _, _ = _behavior_loss(y_adv_hat, y_adv_tgt)

        total = (
            cfg.coeff_faithfulness * l_faith
            + cfg.coeff_behavior * l_beh
            + cfg.coeff_minimality * l_min
            + cfg.coeff_adversarial * l_adv
        )
        opt.zero_grad(set_to_none=True)
        total.backward()
        opt.step()

        if step == cfg.steps - 1:
            last_losses = {
                "total": round(float(total.detach().item()), 6),
                "faithfulness_norm": round(float(l_faith.detach().item()), 6),
                "behavior": round(float(l_beh.detach().item()), 6),
                "minimality": round(float(l_min.detach().item()), 6),
                "adversarial": round(float(l_adv.detach().item()), 6),
            }

    model.eval()
    with torch.inference_mode():
        w_hat = model.reconstructed_weight()
        frob_err = float((w_dev - w_hat).norm().item() / w_dev.norm().clamp_min(1e-8).item())
        w_ev = 1.0 - float((w_dev - w_hat).pow(2).sum().item() / w_dev.pow(2).sum().clamp_min(1e-8).item())

        acts_d, ci_d, _ = model.causal_importance(xd_t)
        _, dev_rm, dev_cos = _behavior_loss((acts_d * ci_d) @ model.U, yd_clean)

        acts_h, ci_h, _ = model.causal_importance(xh_t)
        _, ho_rm, ho_cos = _behavior_loss((acts_h * ci_h) @ model.U, yh_clean)
        ho_l0 = float((ci_h > 0.05).float().sum(dim=-1).mean().item())

        # Evaluate adversarial robustness on heldout via 1-step random/FGSM perturbation
        eps_h = cfg.pgd_eps_rel * xh_t.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        noise_h = torch.randn_like(xh_t)
        noise_h = noise_h / noise_h.norm(dim=-1, keepdim=True).clamp_min(1e-8) * eps_h
        xh_pert = xh_t + noise_h
        yh_pert_tgt = F.linear(xh_pert, w_dev)
        acts_hp, ci_hp, _ = model.causal_importance(xh_pert)
        _, ho_adv_rm, _ = _behavior_loss((acts_hp * ci_hp) @ model.U, yh_pert_tgt)

        delta_h = model.component_write_vectors(xd_t)
        dev_ci_np = ci_d.cpu().numpy()
        ho_ci_np = ci_h.cpu().numpy()

    scores = _score_vpd_components(
        layer=layer,
        layer_type=layer_type,
        matrix_name=matrix_name,
        dev_ci=dev_ci_np,
        heldout_ci=ho_ci_np,
        dev_meta=dev_meta,
        heldout_meta=heldout_meta,
        label_names=label_names,
        seed=cfg.seed + 101,
    )

    del w_dev, xd_t, xh_t, yd_clean, yh_clean, adv_delta, model
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return VPDLayerResult(
        layer=layer,
        layer_type=layer_type,
        matrix_name=matrix_name,
        d_out=int(w_target.shape[0]),
        d_in=int(w_target.shape[1]),
        n_components=cfg.n_components,
        weight_rel_frob_error=frob_err,
        weight_explained_variance=w_ev,
        dev_behavior_rel_mse=dev_rm,
        dev_behavior_cosine=dev_cos,
        heldout_behavior_rel_mse=ho_rm,
        heldout_behavior_cosine=ho_cos,
        heldout_mean_active_l0=ho_l0,
        heldout_adv_rel_mse=ho_adv_rm,
        delta_h=delta_h,
        dev_ci=dev_ci_np,
        heldout_ci=ho_ci_np,
        component_scores=scores,
        loss_history=last_losses,
    )
