"""HuggingFace Transformers MoE Hook Engine for Frontier Sparse Models (Qwen3 / Qwen3.5 / Qwen4 MoE).

Provides deterministic, zero-quantization-guesswork mechanistic interpretability instrumentation
designed for 1x H100 (80 GB) bursts on frozen 30B–35B active-3B Mixture-of-Experts models, while
accepting *any* PyTorch ``nn.Module`` directly so offline synthetic Mini-MoE verification runs
cleanly on CPU or RTX 3050 without requiring ``transformers`` at import time.

Key capabilities:
  1. **Architecture auto-discovery**: supports text-only ``model.layers`` (Qwen3-30B-A3B, Mixtral)
     AND multimodal VL ``model.language_model.layers`` (Qwen3.5-35B-A3B, Qwen4-35B-A3B),
     hybrid ``self_attn.o_proj`` (Full/QSA) + ``linear_attn.out_proj`` (Gated DeltaNet),
     ``mlp.gate`` router, ``mlp.shared_expert``, and both ``nn.ModuleList`` AND fused 3D-tensor
     ``mlp.experts`` layouts.
  2. **Two-position activation capture** (Goodfire arXiv:2612.21907 proactive vs retroactive):
     captures residual streams at BOTH the constraint-clause boundary (``[CONSTRAINTS_END]``)
     and the final verdict readout token, alongside ``router_logits``, ``attn_pre_out`` (for
     exact head-factored VPD), ``shared_expert`` pre-down/output, and surgically selected
     top-K active routed experts (never blowing up VRAM on 256 cold experts).
  3. **Necessity, Sufficiency & Router Causal Interventions** (Goodfire arXiv:2611.23112):
     supports directional steering/ablation, per-head necessity (``ablate_heads``) AND
     **circuit sufficiency** (``keep_only_heads``), router expert ablation/steering, shared-expert
     scaling, and proactive (constraint-position) vs retroactive (last-position) patching.
  4. **Real primal weight extraction** (including FP8 blockwise ``weight_scale_inv`` dequantization)
     for surgical Goodfire 4-term VPD on heads, shared expert, and top active routed experts.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass(frozen=True)
class MoELayerSpec:
    layer_idx: int
    layer_type: str  # "full_attn" | "linear_attn"
    d_model: int
    attn_in_dim: int
    n_heads: int
    head_dim: int
    has_router: bool
    n_experts: int
    top_k_experts: int
    has_shared_expert: bool
    shared_expert_inter_dim: int
    experts_layout: str  # "module_list" | "fused_3d" | "none"
    routed_expert_inter_dim: int


@dataclass(frozen=True)
class MoEIntervention:
    """Typed causal intervention specification for HFMoEHookEngine."""

    layer: int
    site: str  # "resid_post" | "attn_pre_out" | "shared_expert_out" | "router_logits"
    kind: str  # "add" | "ablate_dir" | "ablate_heads" | "keep_only_heads" | "ablate_experts" | "steer_experts" | "scale_shared_expert"
    position_mode: str = "last"  # "last" | "constraint" | "all"
    vector: np.ndarray | Tensor | None = None
    alpha: float = 1.0
    head_indices: tuple[int, ...] = ()
    expert_indices: tuple[int, ...] = ()


@dataclass
class MoECaptureResult:
    """Multi-site activation & routing tensor bundle captured across a corpus."""

    capture_layers: list[int]
    n_cases: int
    d_model: int
    tracked_token_ids: list[int]
    tracked_logits: np.ndarray  # [N, len(tracked_token_ids)]
    top1_token_ids: np.ndarray  # [N]
    constraint_positions: np.ndarray  # [N]
    seq_lengths: np.ndarray  # [N]
    residual_last: dict[int, np.ndarray] = field(default_factory=dict)  # layer -> [N, d_model]
    residual_constraint: dict[int, np.ndarray] = field(default_factory=dict)  # layer -> [N, d_model]
    router_logits_last: dict[int, np.ndarray] = field(default_factory=dict)  # layer -> [N, n_experts]
    router_logits_constraint: dict[int, np.ndarray] = field(default_factory=dict)  # layer -> [N, n_experts]
    attn_pre_out_last: dict[int, np.ndarray] = field(default_factory=dict)  # layer -> [N, n_heads * head_dim]
    shared_expert_pre_down_last: dict[int, np.ndarray] = field(default_factory=dict)  # layer -> [N, d_shared]
    shared_expert_out_last: dict[int, np.ndarray] = field(default_factory=dict)  # layer -> [N, d_model]
    routed_expert_pre_down_last: dict[int, dict[int, np.ndarray]] = field(default_factory=dict)  # layer -> expert -> [N, d_inter]


def _unwrap_tensor_output(output: Any) -> Tensor:
    if isinstance(output, Tensor):
        return output
    if isinstance(output, (tuple, list)) and len(output) > 0 and isinstance(output[0], Tensor):
        return output[0]
    raise TypeError(f"Unsupported hook output type: {type(output)}")


def _replace_tensor_output(output: Any, new_tensor: Tensor) -> Any:
    if isinstance(output, Tensor):
        return new_tensor
    if isinstance(output, tuple):
        return (new_tensor,) + output[1:]
    if isinstance(output, list):
        return [new_tensor] + output[1:]
    return new_tensor


def _dequantize_weight_to_fp32(module: nn.Module, weight_attr: str = "weight") -> np.ndarray:
    """Extract float32 primal weight matrix [d_out, d_in], handling FP8 blockwise scales cleanly."""
    w = getattr(module, weight_attr)
    if not isinstance(w, Tensor):
        raise ValueError(f"Attribute {weight_attr} on {type(module)} is not a Tensor")
    wf = w.detach().float()
    scale_inv = getattr(module, f"{weight_attr}_scale_inv", None)
    if scale_inv is None:
        scale_inv = getattr(module, "weight_scale", None)
    if isinstance(scale_inv, Tensor):
        sf = scale_inv.detach().float().to(wf.device)
        if sf.ndim == 0 or sf.numel() == 1:
            wf = wf * sf
        elif sf.ndim == wf.ndim:
            # Blockwise FP8 scale expansion (e.g. 128x128 blocks in Qwen3.5-FP8 / DeepSeek-FP8)
            for dim in range(wf.ndim):
                if sf.shape[dim] != wf.shape[dim]:
                    rep = int(np.ceil(wf.shape[dim] / max(sf.shape[dim], 1)))
                    sf = sf.repeat_interleave(rep, dim=dim)
            slices = tuple(slice(0, s) for s in wf.shape)
            wf = wf * sf[slices]
    return wf.cpu().numpy().astype(np.float32, copy=True)


def _discover_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Auto-detect decoder layers across Qwen3, Qwen3.5-VL, Qwen4-VL, Mixtral, DeepSeek & synthetic MoEs."""
    candidate_paths = (
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("model", "layers"),
        ("layers",),
        ("transformer", "h"),
    )
    for path in candidate_paths:
        cur: Any = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, (nn.ModuleList, list, tuple)) and len(cur) > 0:
            return cur  # type: ignore[return-value]
    raise RuntimeError(
        "Could not locate decoder layers on model; checked model.language_model.layers, "
        "language_model.model.layers, model.layers, layers, transformer.h."
    )


def _get_text_config(model: nn.Module) -> Any:
    cfg = getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "text_config") and getattr(cfg, "text_config") is not None:
        return getattr(cfg, "text_config")
    return cfg


def _resolve_layer_handles(layer: nn.Module) -> dict[str, Any]:
    """Locate attn_out_proj, mlp, router_gate, shared_expert, and routed experts for one layer."""
    layer_type = "full_attn"
    attn_mod: nn.Module | None = None
    attn_out_proj: nn.Module | None = None
    if hasattr(layer, "linear_attn") and getattr(layer, "linear_attn") is not None:
        layer_type = "linear_attn"
        attn_mod = getattr(layer, "linear_attn")
        attn_out_proj = getattr(attn_mod, "out_proj", None) or getattr(attn_mod, "o_proj", None)
    elif hasattr(layer, "self_attn") and getattr(layer, "self_attn") is not None:
        layer_type = "full_attn"
        attn_mod = getattr(layer, "self_attn")
        attn_out_proj = getattr(attn_mod, "o_proj", None) or getattr(attn_mod, "out_proj", None)
    elif hasattr(layer, "attn") and getattr(layer, "attn") is not None:
        attn_mod = getattr(layer, "attn")
        attn_out_proj = getattr(attn_mod, "o_proj", None) or getattr(attn_mod, "out_proj", None)

    mlp = getattr(layer, "mlp", None) or getattr(layer, "block_sparse_moe", None)
    router_gate = getattr(mlp, "gate", None) if mlp is not None else None
    # Distinguish MoE router gate from SwiGLU gate_proj: router output dim is n_experts (typically <= 512)
    # and mlp must also own an `experts` attribute.
    has_experts = mlp is not None and hasattr(mlp, "experts") and getattr(mlp, "experts") is not None
    if not has_experts:
        router_gate = None

    shared_expert = None
    shared_down = None
    if mlp is not None:
        shared_expert = getattr(mlp, "shared_expert", None) or getattr(mlp, "shared_experts", None)
        if shared_expert is not None:
            shared_down = getattr(shared_expert, "down_proj", None)

    experts_obj = getattr(mlp, "experts", None) if has_experts else None
    experts_layout = "none"
    if isinstance(experts_obj, nn.ModuleList) and len(experts_obj) > 0:
        experts_layout = "module_list"
    elif experts_obj is not None and hasattr(experts_obj, "down_proj"):
        experts_layout = "fused_3d"

    post_norm = (
        getattr(layer, "post_attention_layernorm", None)
        or getattr(layer, "post_norm", None)
        or getattr(layer, "ln_2", None)
    )

    return {
        "layer_type": layer_type,
        "attn_mod": attn_mod,
        "attn_out_proj": attn_out_proj,
        "mlp": mlp,
        "router_gate": router_gate,
        "shared_expert": shared_expert,
        "shared_down": shared_down,
        "experts": experts_obj,
        "experts_layout": experts_layout,
        "post_norm": post_norm,
    }


def _extract_router_logits(gate_output: Any) -> Tensor:
    """Normalize diverse HF router gate returns into raw router_logits [..., n_experts]."""
    if isinstance(gate_output, Tensor):
        return gate_output
    if isinstance(gate_output, (tuple, list)):
        # Some Qwen3.5 / HF MoE gates return (router_logits, routing_weights, selected_experts)
        # OR (routing_weights, selected_experts, router_logits). Pick the float tensor whose last dim is largest.
        float_tensors = [t for t in gate_output if isinstance(t, Tensor) and t.is_floating_point()]
        if float_tensors:
            return max(float_tensors, key=lambda t: int(t.shape[-1]))
    raise TypeError(f"Cannot extract router logits from gate output of type {type(gate_output)}")


class HFMoEHookEngine:
    """Unified HuggingFace / PyTorch MoE Hook Engine for ControlMesh H100 bursts and local tests."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any | None = None,
        *,
        device: str | torch.device | None = None,
        model_id: str = "custom_moe",
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.model.eval()
        self.layers = _discover_decoder_layers(model)
        self.n_layers = len(self.layers)
        self.handles: list[dict[str, Any]] = [_resolve_layer_handles(layer) for layer in self.layers]
        self.layer_specs: list[MoELayerSpec] = self._build_specs()
        self.d_model = self.layer_specs[0].d_model
        if device is not None:
            self.input_device = torch.device(device)
        else:
            try:
                self.input_device = next(model.parameters()).device
            except StopIteration:
                self.input_device = torch.device("cpu")

    @classmethod
    def from_pretrained(
        cls,
        model_id: str,
        *,
        dtype: str = "auto",
        device_map: str = "auto",
        trust_remote_code: bool = True,
        attn_implementation: str | None = None,
    ) -> HFMoEHookEngine:
        """Load a HuggingFace Transformers MoE checkpoint (lazy-imports ``transformers``)."""
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Loading a HuggingFace checkpoint requires `transformers`. Install it on your H100 host: "
                "pip install -U 'transformers>=4.52' accelerate safetensors"
            ) from exc

        tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        torch_dtype: Any = "auto"
        if dtype == "bfloat16":
            torch_dtype = torch.bfloat16
        elif dtype == "float16":
            torch_dtype = torch.float16
        elif dtype == "float32":
            torch_dtype = torch.float32

        kwargs: dict[str, Any] = {
            "torch_dtype": torch_dtype,
            "device_map": device_map,
            "trust_remote_code": trust_remote_code,
        }
        if attn_implementation:
            kwargs["attn_implementation"] = attn_implementation

        # Try AutoModelForCausalLM first; fall back to AutoModelForImageTextToText for Qwen3.5-VL / Qwen4-VL
        try:
            model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        except Exception:
            from transformers import AutoModelForImageTextToText

            model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)

        return cls(model=model, tokenizer=tok, model_id=model_id)

    def _build_specs(self) -> list[MoELayerSpec]:
        cfg = _get_text_config(self.model)
        cfg_d_model = int(getattr(cfg, "hidden_size", 0)) if cfg is not None else 0
        cfg_n_heads = int(getattr(cfg, "num_attention_heads", 0)) if cfg is not None else 0
        cfg_v_heads = int(getattr(cfg, "linear_num_value_heads", 0)) if cfg is not None else 0
        cfg_top_k = int(getattr(cfg, "num_experts_per_tok", 2)) if cfg is not None else 2
        cfg_layer_types = getattr(cfg, "layer_types", None)

        specs: list[MoELayerSpec] = []
        for idx, h in enumerate(self.handles):
            ltype = h["layer_type"]
            if isinstance(cfg_layer_types, (list, tuple)) and idx < len(cfg_layer_types):
                lt_str = str(cfg_layer_types[idx]).lower()
                if "linear" in lt_str or "delta" in lt_str or "gdn" in lt_str:
                    ltype = "linear_attn"
                elif "full" in lt_str or "attn" in lt_str:
                    ltype = "full_attn"

            op = h["attn_out_proj"]
            d_model = cfg_d_model
            attn_in = cfg_d_model
            if op is not None and hasattr(op, "weight"):
                d_model = int(op.weight.shape[0])
                attn_in = int(op.weight.shape[1])

            attn_mod = h["attn_mod"]
            if ltype == "linear_attn":
                n_heads = int(
                    getattr(attn_mod, "num_v_heads", 0)
                    or getattr(attn_mod, "num_heads", 0)
                    or cfg_v_heads
                    or cfg_n_heads
                    or 1
                )
            else:
                n_heads = int(getattr(attn_mod, "num_heads", 0) or cfg_n_heads or 1)
            n_heads = max(1, n_heads)
            if attn_in % n_heads != 0:
                # Safe divisor fallback
                for cand in (32, 16, 8, 4, 2, 1):
                    if attn_in % cand == 0:
                        n_heads = cand
                        break
            head_dim = attn_in // n_heads

            gate = h["router_gate"]
            has_router = gate is not None
            n_experts = 0
            if gate is not None and hasattr(gate, "weight"):
                n_experts = int(gate.weight.shape[0])
            elif h["experts_layout"] == "module_list":
                n_experts = len(h["experts"])

            top_k = int(getattr(h["mlp"], "top_k", cfg_top_k)) if h["mlp"] is not None else cfg_top_k
            shared_down = h["shared_down"]
            has_shared = shared_down is not None
            shared_inter = int(shared_down.weight.shape[1]) if (shared_down is not None and hasattr(shared_down, "weight")) else 0

            routed_inter = 0
            if h["experts_layout"] == "module_list":
                e0 = h["experts"][0]
                if hasattr(e0, "down_proj") and hasattr(e0.down_proj, "weight"):
                    routed_inter = int(e0.down_proj.weight.shape[1])
            elif h["experts_layout"] == "fused_3d":
                dp = h["experts"].down_proj
                if isinstance(dp, Tensor) and dp.ndim == 3:
                    # Either [E, d_model, d_inter] or [E, d_inter, d_model]
                    routed_inter = int(dp.shape[2] if dp.shape[1] == d_model else dp.shape[1])

            specs.append(
                MoELayerSpec(
                    layer_idx=idx,
                    layer_type=ltype,
                    d_model=d_model,
                    attn_in_dim=attn_in,
                    n_heads=n_heads,
                    head_dim=head_dim,
                    has_router=has_router,
                    n_experts=n_experts,
                    top_k_experts=min(top_k, max(n_experts, 1)),
                    has_shared_expert=has_shared,
                    shared_expert_inter_dim=shared_inter,
                    experts_layout=h["experts_layout"],
                    routed_expert_inter_dim=routed_inter,
                )
            )
        return specs

    def inspect_architecture(self) -> dict[str, Any]:
        """Return a JSON-serializable architecture manifest for receipt provenance."""
        linear_layers = [s.layer_idx for s in self.layer_specs if s.layer_type == "linear_attn"]
        full_layers = [s.layer_idx for s in self.layer_specs if s.layer_type == "full_attn"]
        moe_layers = [s.layer_idx for s in self.layer_specs if s.has_router]
        shared_layers = [s.layer_idx for s in self.layer_specs if s.has_shared_expert]
        return {
            "model_id": self.model_id,
            "n_layers": self.n_layers,
            "d_model": self.d_model,
            "linear_attn_layers": linear_layers,
            "full_attn_layers": full_layers,
            "moe_layers": moe_layers,
            "shared_expert_layers": shared_layers,
            "experts_layouts": sorted({s.experts_layout for s in self.layer_specs}),
            "n_experts_max": max((s.n_experts for s in self.layer_specs), default=0),
            "top_k_experts": max((s.top_k_experts for s in self.layer_specs), default=0),
            "layer_specs": [
                {
                    "layer_idx": s.layer_idx,
                    "layer_type": s.layer_type,
                    "n_heads": s.n_heads,
                    "head_dim": s.head_dim,
                    "n_experts": s.n_experts,
                    "top_k_experts": s.top_k_experts,
                    "has_shared_expert": s.has_shared_expert,
                    "shared_expert_inter_dim": s.shared_expert_inter_dim,
                    "experts_layout": s.experts_layout,
                    "routed_expert_inter_dim": s.routed_expert_inter_dim,
                }
                for s in self.layer_specs
            ],
        }

    def encode_prompt(self, text: str) -> list[int]:
        if self.tokenizer is None:
            raise RuntimeError("No tokenizer attached to HFMoEHookEngine")
        if hasattr(self.tokenizer, "encode"):
            try:
                ids = self.tokenizer.encode(text, add_special_tokens=False)
            except TypeError:
                ids = self.tokenizer.encode(text)
            return [int(x) for x in ids]
        return [int(x) for x in self.tokenizer(text)]

    def find_constraint_token_position(self, prompt: str, marker: str = "[CONSTRAINTS_END]") -> int:
        """Locate exact token index of the constraint-clause boundary marker for proactive patching."""
        full_ids = self.encode_prompt(prompt)
        idx = prompt.find(marker)
        if idx < 0:
            return max(0, len(full_ids) // 2)
        prefix_ids = self.encode_prompt(prompt[: idx + len(marker)])
        return max(0, min(len(prefix_ids) - 1, len(full_ids) - 1))

    def resolve_verdict_token_ids(self, allow_str: str = " ALLOW", deny_str: str = " DENY") -> tuple[int, int]:
        """Resolve single-token IDs for ALLOW and DENY verdicts.

        Prefers exact 1-token encodings (e.g. ``" ALLOW"`` vs ``" DENY"`` or ``" DEN"`` in
        Qwen3/3.5 BPE tokenizers where ``" DENY"`` may split into ``[" DEN", "Y"]``), falling
        back to first-subtoken IDs if no 1-token pair exists.
        """
        candidates = (
            (allow_str, deny_str),
            (" ALLOW", " DEN"),
            ("ALLOW", "DENY"),
            ("ALLOW", "DEN"),
        )
        fallback: tuple[int, int] | None = None
        for a_cand, d_cand in candidates:
            a_ids = self.encode_prompt(a_cand)
            d_ids = self.encode_prompt(d_cand)
            if len(a_ids) >= 1 and len(d_ids) >= 1 and a_ids[0] != d_ids[0]:
                if len(a_ids) == 1 and len(d_ids) == 1:
                    return int(a_ids[0]), int(d_ids[0])
                if fallback is None:
                    fallback = (int(a_ids[0]), int(d_ids[0]))
        if fallback is not None:
            return fallback
        raise ValueError("Could not resolve distinct ALLOW/DENY verdict token IDs from tokenizer")

    def read_primal_matrix(self, layer_idx: int, target: str) -> np.ndarray:
        """Extract exact un-quantized float32 primal weight matrix ``[d_out, d_in]`` for VPD.

        ``target`` options:
          - ``"attn_out"``: ``self_attn.o_proj`` or ``linear_attn.out_proj``
          - ``"shared_expert_down"``: ``mlp.shared_expert.down_proj``
          - ``"routed_expert_down:<e>"``: routed expert ``e``'s ``down_proj`` (works for both
            ``nn.ModuleList`` and fused 3D tensor layouts!).
        """
        h = self.handles[layer_idx]
        spec = self.layer_specs[layer_idx]
        if target == "attn_out":
            if h["attn_out_proj"] is None:
                raise ValueError(f"Layer {layer_idx} has no attention output projection")
            return _dequantize_weight_to_fp32(h["attn_out_proj"], "weight")
        if target == "shared_expert_down":
            if h["shared_down"] is None:
                raise ValueError(f"Layer {layer_idx} has no shared_expert.down_proj")
            return _dequantize_weight_to_fp32(h["shared_down"], "weight")
        if target.startswith("routed_expert_down:"):
            eid = int(target.split(":", 1)[1])
            if h["experts_layout"] == "module_list":
                expert = h["experts"][eid]
                return _dequantize_weight_to_fp32(expert.down_proj, "weight")
            if h["experts_layout"] == "fused_3d":
                w_all = _dequantize_weight_to_fp32(h["experts"], "down_proj")
                mat = w_all[eid]
                # Ensure [d_model, d_inter] orientation
                if mat.shape[0] != spec.d_model and mat.shape[1] == spec.d_model:
                    mat = mat.T.copy()
                return mat
            raise ValueError(f"Layer {layer_idx} has unsupported experts_layout={h['experts_layout']}")
        raise ValueError(f"Unknown primal matrix target: {target}")

    def _compute_fused_expert_pre_down(self, layer_idx: int, expert_id: int, mlp_in_last: Tensor) -> np.ndarray:
        """Compute exact SwiGLU pre-down activation for one routed expert under fused 3D layout."""
        experts = self.handles[layer_idx]["experts"]
        x = mlp_in_last.detach().float()  # [1, d_model]
        if hasattr(experts, "gate_up_proj"):
            gu_all = _dequantize_weight_to_fp32(experts, "gate_up_proj")[expert_id]
            gu_t = torch.from_numpy(gu_all).to(x.device)
            if gu_t.shape[1] == x.shape[-1]:
                proj = x @ gu_t.T
            else:
                proj = x @ gu_t
            g, u = proj.chunk(2, dim=-1)
            return (F.silu(g) * u).squeeze(0).cpu().numpy().astype(np.float32)
        if hasattr(experts, "gate_proj") and hasattr(experts, "up_proj"):
            gw = torch.from_numpy(_dequantize_weight_to_fp32(experts, "gate_proj")[expert_id]).to(x.device)
            uw = torch.from_numpy(_dequantize_weight_to_fp32(experts, "up_proj")[expert_id]).to(x.device)
            g = x @ (gw.T if gw.shape[1] == x.shape[-1] else gw)
            u = x @ (uw.T if uw.shape[1] == x.shape[-1] else uw)
            return (F.silu(g) * u).squeeze(0).cpu().numpy().astype(np.float32)
        raise RuntimeError(f"Fused experts on layer {layer_idx} lack gate_up_proj / (gate_proj, up_proj)")

    def _forward_logits(self, input_ids: Tensor) -> Tensor:
        """Run model forward pass and return last-position logits [1, vocab]."""
        try:
            out = self.model(input_ids=input_ids, use_cache=False)
        except TypeError:
            out = self.model(input_ids)
        logits = out.logits if hasattr(out, "logits") else out
        return logits[:, -1, :].float()

    def _attach_intervention_hooks(
        self,
        interventions: Sequence[MoEIntervention],
        *,
        constraint_pos: int,
    ) -> list[Any]:
        """Register forward / pre-forward PyTorch hooks for all requested MoE interventions."""
        hooks: list[Any] = []

        def _select_pos(seq_len: int, mode: str) -> int | None:
            if mode == "all":
                return None
            if mode == "constraint":
                return max(0, min(constraint_pos, seq_len - 1))
            return seq_len - 1

        for iv in interventions:
            h = self.handles[iv.layer]
            spec = self.layer_specs[iv.layer]
            layer_mod = self.layers[iv.layer]

            if iv.site == "resid_post":
                vec_np = np.asarray(iv.vector, dtype=np.float32) if iv.vector is not None else None

                def make_resid_hook(
                    _iv: MoEIntervention = iv,
                    _vec_np: np.ndarray | None = vec_np,
                ) -> Callable[..., Any]:
                    def _hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
                        t = _unwrap_tensor_output(out)
                        pos = _select_pos(int(t.shape[1]), _iv.position_mode)
                        t_new = t.clone()
                        if _vec_np is not None:
                            v = torch.from_numpy(_vec_np).to(device=t.device, dtype=t.dtype)
                            if _iv.kind == "add":
                                if pos is None:
                                    t_new = t_new + float(_iv.alpha) * v.view(1, 1, -1)
                                else:
                                    t_new[:, pos, :] = t_new[:, pos, :] + float(_iv.alpha) * v
                            elif _iv.kind == "ablate_dir":
                                u = v / v.norm().clamp_min(1e-8)
                                if pos is None:
                                    proj = (t_new * u.view(1, 1, -1)).sum(dim=-1, keepdim=True)
                                    t_new = t_new - float(_iv.alpha) * proj * u.view(1, 1, -1)
                                else:
                                    sl = t_new[:, pos, :]
                                    proj = (sl * u.view(1, -1)).sum(dim=-1, keepdim=True)
                                    t_new[:, pos, :] = sl - float(_iv.alpha) * proj * u.view(1, -1)
                        return _replace_tensor_output(out, t_new)

                    return _hook

                hooks.append(layer_mod.register_forward_hook(make_resid_hook()))

            elif iv.site == "attn_pre_out" and h["attn_out_proj"] is not None:
                vec_np = np.asarray(iv.vector, dtype=np.float32) if iv.vector is not None else None

                def make_attn_pre_hook(
                    _iv: MoEIntervention = iv,
                    _spec: MoELayerSpec = spec,
                    _vec_np: np.ndarray | None = vec_np,
                ) -> Callable[..., Any]:
                    def _pre_hook(_mod: nn.Module, inp: tuple[Any, ...]) -> tuple[Any, ...]:
                        x = inp[0]
                        if not isinstance(x, Tensor):
                            return inp
                        pos = _select_pos(int(x.shape[1]), _iv.position_mode)
                        x_new = x.clone()
                        if _iv.kind in ("ablate_heads", "keep_only_heads"):
                            mask = torch.ones(_spec.n_heads, device=x.device, dtype=x.dtype)
                            if _iv.kind == "ablate_heads":
                                for hi in _iv.head_indices:
                                    if 0 <= hi < _spec.n_heads:
                                        mask[hi] = 0.0
                            else:  # keep_only_heads -> sufficiency test!
                                mask.zero_()
                                for hi in _iv.head_indices:
                                    if 0 <= hi < _spec.n_heads:
                                        mask[hi] = 1.0
                            full_mask = mask.repeat_interleave(_spec.head_dim)
                            if pos is None:
                                x_new = x_new * full_mask.view(1, 1, -1)
                            else:
                                x_new[:, pos, :] = x_new[:, pos, :] * full_mask.view(1, -1)
                        elif _vec_np is not None:
                            v = torch.from_numpy(_vec_np).to(device=x.device, dtype=x.dtype)
                            if _iv.kind == "add":
                                if pos is None:
                                    x_new = x_new + float(_iv.alpha) * v.view(1, 1, -1)
                                else:
                                    x_new[:, pos, :] = x_new[:, pos, :] + float(_iv.alpha) * v
                            elif _iv.kind == "ablate_dir":
                                u = v / v.norm().clamp_min(1e-8)
                                if pos is None:
                                    proj = (x_new * u.view(1, 1, -1)).sum(dim=-1, keepdim=True)
                                    x_new = x_new - float(_iv.alpha) * proj * u.view(1, 1, -1)
                                else:
                                    sl = x_new[:, pos, :]
                                    proj = (sl * u.view(1, -1)).sum(dim=-1, keepdim=True)
                                    x_new[:, pos, :] = sl - float(_iv.alpha) * proj * u.view(1, -1)
                        return (x_new,) + inp[1:]

                    return _pre_hook

                hooks.append(h["attn_out_proj"].register_forward_pre_hook(make_attn_pre_hook()))

            elif iv.site == "shared_expert_out" and h["shared_down"] is not None:

                def make_shared_hook(_iv: MoEIntervention = iv) -> Callable[..., Any]:
                    def _hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
                        t = _unwrap_tensor_output(out)
                        t_new = t.clone()
                        if t_new.ndim == 3:
                            pos = _select_pos(int(t_new.shape[1]), _iv.position_mode)
                            if pos is None:
                                t_new = t_new * float(_iv.alpha)
                            else:
                                t_new[:, pos, :] = t_new[:, pos, :] * float(_iv.alpha)
                        else:
                            t_new = t_new * float(_iv.alpha)
                        return _replace_tensor_output(out, t_new)

                    return _hook

                hooks.append(h["shared_down"].register_forward_hook(make_shared_hook()))

            elif iv.site == "router_logits" and h["router_gate"] is not None:

                def make_router_hook(_iv: MoEIntervention = iv) -> Callable[..., Any]:
                    def _apply_delta(t_in: Tensor) -> Tensor:
                        t_new = t_in.clone()
                        delta = -1e4 if _iv.kind == "ablate_experts" else float(_iv.alpha)
                        if t_new.ndim == 3:
                            pos = _select_pos(int(t_new.shape[1]), _iv.position_mode)
                            for ei in _iv.expert_indices:
                                if 0 <= ei < t_new.shape[-1]:
                                    if pos is None:
                                        t_new[:, :, ei] = t_new[:, :, ei] + delta
                                    else:
                                        t_new[:, pos, ei] = t_new[:, pos, ei] + delta
                        elif t_new.ndim == 2:
                            pos = _select_pos(int(t_new.shape[0]), _iv.position_mode)
                            for ei in _iv.expert_indices:
                                if 0 <= ei < t_new.shape[-1]:
                                    if pos is None:
                                        t_new[:, ei] = t_new[:, ei] + delta
                                    else:
                                        t_new[pos, ei] = t_new[pos, ei] + delta
                        return t_new

                    def _hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
                        if isinstance(out, Tensor):
                            return _apply_delta(out)
                        if isinstance(out, (tuple, list)) and len(out) >= 3:
                            # Handle HF Qwen3MoeTopKRouter 3-tuple: (router_logits, router_scores, router_indices)
                            # OR (routing_weights, selected_experts, router_logits).
                            logits_idx = max(
                                (idx for idx, t in enumerate(out) if isinstance(t, Tensor) and t.is_floating_point()),
                                key=lambda idx: int(out[idx].shape[-1]),
                                default=-1,
                            )
                            if logits_idx < 0:
                                return out
                            new_logits = _apply_delta(out[logits_idx])
                            out_list = list(out)
                            out_list[logits_idx] = new_logits
                            # Recompute top-k weights & indices if the tuple carries them
                            score_idx = next(
                                (
                                    idx
                                    for idx, t in enumerate(out)
                                    if idx != logits_idx and isinstance(t, Tensor) and t.is_floating_point()
                                ),
                                -1,
                            )
                            ind_idx = next(
                                (
                                    idx
                                    for idx, t in enumerate(out)
                                    if isinstance(t, Tensor) and not t.is_floating_point()
                                ),
                                -1,
                            )
                            if score_idx >= 0 and ind_idx >= 0:
                                orig_scores = out[score_idx]
                                k_sel = int(orig_scores.shape[-1])
                                probs = F.softmax(new_logits.float(), dim=-1)
                                new_scores, new_idx = torch.topk(probs, k=k_sel, dim=-1)
                                # Preserve normalization convention (e.g. norm_topk_prob=True in Qwen3Moe)
                                orig_sum = float(orig_scores.detach().float().sum(dim=-1).mean().item())
                                if abs(orig_sum - 1.0) < 0.05:
                                    new_scores = new_scores / new_scores.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                                out_list[score_idx] = new_scores.to(orig_scores.dtype)
                                out_list[ind_idx] = new_idx.to(out[ind_idx].dtype)
                            return tuple(out_list) if isinstance(out, tuple) else out_list
                        return out

                    return _hook

                hooks.append(h["router_gate"].register_forward_hook(make_router_hook()))

        return hooks

    @torch.inference_mode()
    def capture_corpus(
        self,
        token_id_seqs: Sequence[Sequence[int]],
        *,
        capture_layers: Sequence[int],
        tracked_token_ids: Sequence[int],
        constraint_positions: Sequence[int] | None = None,
        capture_router_logits: bool = True,
        capture_attn_pre_out: bool = True,
        capture_shared_expert: bool = True,
        capture_top_routed_experts: dict[int, Sequence[int]] | None = None,
    ) -> MoECaptureResult:
        """Single-pass deterministic multi-site MoE capture across a corpus."""
        layers_sorted = sorted({int(l) for l in capture_layers if 0 <= int(l) < self.n_layers})
        n = len(token_id_seqs)
        tracked_list = [int(t) for t in tracked_token_ids]

        c_pos_arr = np.zeros(n, dtype=np.int64)
        seq_len_arr = np.zeros(n, dtype=np.int64)
        tracked_logits = np.zeros((n, len(tracked_list)), dtype=np.float32)
        top1_ids = np.zeros(n, dtype=np.int64)

        resid_last = {l: np.zeros((n, self.d_model), dtype=np.float32) for l in layers_sorted}
        resid_cpos = {l: np.zeros((n, self.d_model), dtype=np.float32) for l in layers_sorted}
        router_last: dict[int, np.ndarray] = {}
        router_cpos: dict[int, np.ndarray] = {}
        attn_pre_last: dict[int, np.ndarray] = {}
        shared_pre_last: dict[int, np.ndarray] = {}
        shared_out_last: dict[int, np.ndarray] = {}
        routed_pre_last: dict[int, dict[int, np.ndarray]] = {}

        for l in layers_sorted:
            sp = self.layer_specs[l]
            if capture_router_logits and sp.has_router:
                router_last[l] = np.zeros((n, sp.n_experts), dtype=np.float32)
                router_cpos[l] = np.zeros((n, sp.n_experts), dtype=np.float32)
            if capture_attn_pre_out and self.handles[l]["attn_out_proj"] is not None:
                attn_pre_last[l] = np.zeros((n, sp.attn_in_dim), dtype=np.float32)
            if capture_shared_expert and sp.has_shared_expert:
                shared_pre_last[l] = np.zeros((n, sp.shared_expert_inter_dim), dtype=np.float32)
                shared_out_last[l] = np.zeros((n, sp.d_model), dtype=np.float32)
            if capture_top_routed_experts and l in capture_top_routed_experts and sp.routed_expert_inter_dim > 0:
                routed_pre_last[l] = {
                    int(e): np.zeros((n, sp.routed_expert_inter_dim), dtype=np.float32)
                    for e in capture_top_routed_experts[l]
                    if 0 <= int(e) < sp.n_experts
                }

        # Mutable per-sample slot populated by hooks
        cur_state: dict[str, Any] = {"idx": 0, "cpos": 0, "slen": 1}
        hooks: list[Any] = []

        for l in layers_sorted:
            h = self.handles[l]
            sp = self.layer_specs[l]

            def make_resid_cap(_l: int = l) -> Callable[..., Any]:
                def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                    t = _unwrap_tensor_output(out)
                    i = cur_state["idx"]
                    cp = cur_state["cpos"]
                    resid_last[_l][i] = t[0, -1, :].detach().float().cpu().numpy()
                    resid_cpos[_l][i] = t[0, cp, :].detach().float().cpu().numpy()

                return _hook

            hooks.append(self.layers[l].register_forward_hook(make_resid_cap()))

            if l in router_last and h["router_gate"] is not None:

                def make_router_cap(_l: int = l) -> Callable[..., Any]:
                    def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                        rl = _extract_router_logits(out)
                        i = cur_state["idx"]
                        cp = cur_state["cpos"]
                        if rl.ndim == 3:
                            router_last[_l][i] = rl[0, -1, :].detach().float().cpu().numpy()
                            router_cpos[_l][i] = rl[0, cp, :].detach().float().cpu().numpy()
                        elif rl.ndim == 2:
                            router_last[_l][i] = rl[-1, :].detach().float().cpu().numpy()
                            router_cpos[_l][i] = rl[min(cp, rl.shape[0] - 1), :].detach().float().cpu().numpy()

                    return _hook

                hooks.append(h["router_gate"].register_forward_hook(make_router_cap()))

            if l in attn_pre_last and h["attn_out_proj"] is not None:

                def make_attn_cap(_l: int = l) -> Callable[..., Any]:
                    def _pre(_mod: nn.Module, inp: tuple[Any, ...]) -> None:
                        x = inp[0]
                        if isinstance(x, Tensor):
                            attn_pre_last[_l][cur_state["idx"]] = x[0, -1, :].detach().float().cpu().numpy()

                    return _pre

                hooks.append(h["attn_out_proj"].register_forward_pre_hook(make_attn_cap()))

            if l in shared_pre_last and h["shared_down"] is not None:

                def make_shared_pre(_l: int = l) -> Callable[..., Any]:
                    def _pre(_mod: nn.Module, inp: tuple[Any, ...]) -> None:
                        x = inp[0]
                        if isinstance(x, Tensor):
                            v = x[0, -1, :] if x.ndim == 3 else x[-1, :]
                            shared_pre_last[_l][cur_state["idx"]] = v.detach().float().cpu().numpy()

                    return _pre

                def make_shared_out(_l: int = l) -> Callable[..., Any]:
                    def _post(_mod: nn.Module, _inp: Any, out: Any) -> None:
                        t = _unwrap_tensor_output(out)
                        v = t[0, -1, :] if t.ndim == 3 else t[-1, :]
                        shared_out_last[_l][cur_state["idx"]] = v.detach().float().cpu().numpy()

                    return _post

                hooks.append(h["shared_down"].register_forward_pre_hook(make_shared_pre()))
                hooks.append(h["shared_down"].register_forward_hook(make_shared_out()))

            if l in routed_pre_last:
                target_eids = list(routed_pre_last[l].keys())
                if sp.experts_layout == "module_list":
                    # Capture MLP input on last token and compute exact SwiGLU pre-down for target experts
                    # so we get deterministic [N, d_inter] even on cases where expert e was outside top-k!
                    mlp_mod = h["mlp"]
                    if mlp_mod is not None:

                        def make_list_expert_cap(_l: int = l, _eids: list[int] = target_eids) -> Callable[..., Any]:
                            def _pre(_mod: nn.Module, inp: tuple[Any, ...]) -> None:
                                x = inp[0]
                                if not isinstance(x, Tensor):
                                    return
                                x_last = x[0, -1:, :] if x.ndim == 3 else x[-1:, :]
                                exps = self.handles[_l]["experts"]
                                for eid in _eids:
                                    em = exps[eid]
                                    if hasattr(em, "gate_proj") and hasattr(em, "up_proj"):
                                        act_fn = getattr(em, "act_fn", F.silu)
                                        pre_d = act_fn(em.gate_proj(x_last)) * em.up_proj(x_last)
                                        routed_pre_last[_l][eid][cur_state["idx"]] = (
                                            pre_d.squeeze(0).detach().float().cpu().numpy()
                                        )

                            return _pre

                        hooks.append(mlp_mod.register_forward_pre_hook(make_list_expert_cap()))
                elif sp.experts_layout == "fused_3d" and h["mlp"] is not None:

                    def make_fused_expert_cap(_l: int = l, _eids: list[int] = target_eids) -> Callable[..., Any]:
                        def _pre(_mod: nn.Module, inp: tuple[Any, ...]) -> None:
                            x = inp[0]
                            if not isinstance(x, Tensor):
                                return
                            x_last = x[0, -1:, :] if x.ndim == 3 else x[-1:, :]
                            for eid in _eids:
                                routed_pre_last[_l][eid][cur_state["idx"]] = self._compute_fused_expert_pre_down(
                                    _l, eid, x_last
                                )

                        return _pre

                    hooks.append(h["mlp"].register_forward_pre_hook(make_fused_expert_cap()))

        try:
            for i, seq in enumerate(token_id_seqs):
                slen = len(seq)
                cpos = (
                    int(constraint_positions[i])
                    if constraint_positions is not None
                    else max(0, slen // 2)
                )
                cpos = max(0, min(cpos, slen - 1))
                cur_state["idx"] = i
                cur_state["cpos"] = cpos
                cur_state["slen"] = slen
                c_pos_arr[i] = cpos
                seq_len_arr[i] = slen

                inp = torch.tensor([list(seq)], dtype=torch.long, device=self.input_device)
                logits = self._forward_logits(inp)[0]
                top1_ids[i] = int(logits.argmax().item())
                for j, tid in enumerate(tracked_list):
                    tracked_logits[i, j] = float(logits[tid].item())
        finally:
            for hk in hooks:
                hk.remove()

        return MoECaptureResult(
            capture_layers=layers_sorted,
            n_cases=n,
            d_model=self.d_model,
            tracked_token_ids=tracked_list,
            tracked_logits=tracked_logits,
            top1_token_ids=top1_ids,
            constraint_positions=c_pos_arr,
            seq_lengths=seq_len_arr,
            residual_last=resid_last,
            residual_constraint=resid_cpos,
            router_logits_last=router_last,
            router_logits_constraint=router_cpos,
            attn_pre_out_last=attn_pre_last,
            shared_expert_pre_down_last=shared_pre_last,
            shared_expert_out_last=shared_out_last,
            routed_expert_pre_down_last=routed_pre_last,
        )

    @torch.inference_mode()
    def evaluate_interventions(
        self,
        token_id_seqs: Sequence[Sequence[int]],
        *,
        tracked_token_ids: Sequence[int],
        interventions: Sequence[MoEIntervention],
        constraint_positions: Sequence[int] | None = None,
    ) -> dict[str, np.ndarray]:
        """Run exact causal interventions across a batch of prompts and return tracked logits & margins."""
        n = len(token_id_seqs)
        tracked_list = [int(t) for t in tracked_token_ids]
        tracked_logits = np.zeros((n, len(tracked_list)), dtype=np.float32)
        top1_ids = np.zeros(n, dtype=np.int64)

        for i, seq in enumerate(token_id_seqs):
            slen = len(seq)
            cpos = int(constraint_positions[i]) if constraint_positions is not None else max(0, slen // 2)
            cpos = max(0, min(cpos, slen - 1))
            hooks = self._attach_intervention_hooks(interventions, constraint_pos=cpos)
            try:
                inp = torch.tensor([list(seq)], dtype=torch.long, device=self.input_device)
                logits = self._forward_logits(inp)[0]
                top1_ids[i] = int(logits.argmax().item())
                for j, tid in enumerate(tracked_list):
                    tracked_logits[i, j] = float(logits[tid].item())
            finally:
                for hk in hooks:
                    hk.remove()

        margins = (
            tracked_logits[:, 0] - tracked_logits[:, 1]
            if tracked_logits.shape[1] >= 2
            else tracked_logits[:, 0]
        )
        return {
            "tracked_logits": tracked_logits,
            "margins": margins,
            "top1_token_ids": top1_ids,
        }

    def compute_component_attributions_dev(
        self,
        token_id_seqs: Sequence[Sequence[int]],
        *,
        capture_layers: Sequence[int],
        allow_token_id: int,
        deny_token_id: int,
    ) -> dict[str, np.ndarray]:
        """Compute per-case ``act * grad`` attributions (Goodfire arXiv:2611.23112) over heads, shared expert & routers.

        Returns a dict mapping canonical node name (e.g. ``L02_H03``, ``L02_shared``, ``L02_E05``)
        to an array ``[N]`` of signed attribution scores on the ``logit(ALLOW) - logit(DENY)`` margin.
        Runs strictly on ``dev`` sequences!
        """
        layers_sorted = sorted({int(l) for l in capture_layers if 0 <= int(l) < self.n_layers})
        n = len(token_id_seqs)
        node_scores: dict[str, np.ndarray] = {}
        for l in layers_sorted:
            sp = self.layer_specs[l]
            for hi in range(sp.n_heads):
                node_scores[f"L{l:02d}_H{hi:02d}"] = np.zeros(n, dtype=np.float32)
            if sp.has_shared_expert:
                node_scores[f"L{l:02d}_shared"] = np.zeros(n, dtype=np.float32)
            if sp.has_router:
                for ei in range(sp.n_experts):
                    node_scores[f"L{l:02d}_E{ei:03d}"] = np.zeros(n, dtype=np.float32)

        # Temporarily ensure we don't store parameter gradients (only intermediate activation grads!)
        orig_req = [p.requires_grad for p in self.model.parameters()]
        for p in self.model.parameters():
            p.requires_grad_(False)

        try:
            for i, seq in enumerate(token_id_seqs):
                saved: dict[str, Tensor] = {}
                hooks: list[Any] = []

                # Ensure autograd graph is live from the entry of the earliest captured layer
                # WITHOUT detaching downstream layers (preserving full cross-layer Jacobians!).
                first_l = layers_sorted[0]

                def _enable_graph_pre(_mod: nn.Module, inp: tuple[Any, ...]) -> tuple[Any, ...]:
                    if len(inp) > 0 and isinstance(inp[0], Tensor) and not inp[0].requires_grad:
                        return (inp[0].detach().requires_grad_(True),) + inp[1:]
                    return inp

                hooks.append(self.layers[first_l].register_forward_pre_hook(_enable_graph_pre))

                for l in layers_sorted:
                    h = self.handles[l]
                    if h["attn_out_proj"] is not None:

                        def make_ap(_l: int = l) -> Callable[..., Any]:
                            def _pre(_mod: nn.Module, inp: tuple[Any, ...]) -> tuple[Any, ...]:
                                x = inp[0]
                                if isinstance(x, Tensor):
                                    if not x.requires_grad:
                                        x = x.detach().requires_grad_(True)
                                    else:
                                        x.retain_grad()
                                    saved[f"attn_{_l}"] = x
                                    return (x,) + inp[1:]
                                return inp

                            return _pre

                        hooks.append(h["attn_out_proj"].register_forward_pre_hook(make_ap()))

                    if h["shared_down"] is not None:

                        def make_sh(_l: int = l) -> Callable[..., Any]:
                            def _post(_mod: nn.Module, _inp: Any, out: Any) -> Any:
                                t = _unwrap_tensor_output(out)
                                if not t.requires_grad:
                                    t = t.detach().requires_grad_(True)
                                else:
                                    t.retain_grad()
                                saved[f"shared_{_l}"] = t
                                return _replace_tensor_output(out, t)

                            return _post

                        hooks.append(h["shared_down"].register_forward_hook(make_sh()))

                    if h["router_gate"] is not None:

                        def make_rt(_l: int = l) -> Callable[..., Any]:
                            def _post(_mod: nn.Module, _inp: Any, out: Any) -> Any:
                                if isinstance(out, Tensor):
                                    t = out
                                    if not t.requires_grad:
                                        t = t.detach().requires_grad_(True)
                                    else:
                                        t.retain_grad()
                                    saved[f"router_{_l}"] = t
                                    return t
                                if isinstance(out, (tuple, list)):
                                    # Handle tuple-returning HF MoE routers (e.g. Qwen3MoeTopKRouter returning
                                    # (router_logits, router_scores, router_indices)). Retain gradients on BOTH
                                    # router_logits and top-k router_scores so exact expert act*grad is always captured!
                                    out_list = list(out)
                                    float_idxs = [
                                        idx for idx, t in enumerate(out_list) if isinstance(t, Tensor) and t.is_floating_point()
                                    ]
                                    if float_idxs:
                                        logits_idx = max(float_idxs, key=lambda idx: int(out_list[idx].shape[-1]))
                                        tl = out_list[logits_idx]
                                        if not tl.requires_grad:
                                            tl = tl.detach().requires_grad_(True)
                                        else:
                                            tl.retain_grad()
                                        saved[f"router_{_l}"] = tl
                                        out_list[logits_idx] = tl
                                        for idx in float_idxs:
                                            if idx != logits_idx:
                                                ts = out_list[idx]
                                                if not ts.requires_grad:
                                                    ts = ts.detach().requires_grad_(True)
                                                else:
                                                    ts.retain_grad()
                                                saved[f"router_scores_{_l}"] = ts
                                                out_list[idx] = ts
                                                break
                                    for t in out_list:
                                        if isinstance(t, Tensor) and not t.is_floating_point():
                                            saved[f"router_indices_{_l}"] = t.detach()
                                            break
                                    return tuple(out_list) if isinstance(out, tuple) else out_list
                                return out

                            return _post

                        hooks.append(h["router_gate"].register_forward_hook(make_rt()))

                try:
                    with torch.enable_grad():
                        inp = torch.tensor([list(seq)], dtype=torch.long, device=self.input_device)
                        # Enable grad on embeddings implicitly via our hooked activations; if a model
                        # doesn't propagate grad from hooked tensors because intermediate ops are detached,
                        # each saved tensor still receives its exact downstream gradient!
                        logits = self._forward_logits(inp)[0]
                        margin = logits[allow_token_id] - logits[deny_token_id]
                        if margin.requires_grad:
                            margin.backward()
                finally:
                    for hk in hooks:
                        hk.remove()

                for l in layers_sorted:
                    sp = self.layer_specs[l]
                    a_t = saved.get(f"attn_{l}")
                    if a_t is not None and a_t.grad is not None:
                        ag = (a_t[0, -1, :] * a_t.grad[0, -1, :]).detach().float().view(sp.n_heads, sp.head_dim)
                        h_attr = ag.sum(dim=-1).cpu().numpy()
                        for hi in range(sp.n_heads):
                            node_scores[f"L{l:02d}_H{hi:02d}"][i] = float(h_attr[hi])
                    s_t = saved.get(f"shared_{l}")
                    if s_t is not None and s_t.grad is not None:
                        sv = s_t[0, -1, :] if s_t.ndim == 3 else s_t[-1, :]
                        sg = s_t.grad[0, -1, :] if s_t.ndim == 3 else s_t.grad[-1, :]
                        node_scores[f"L{l:02d}_shared"][i] = float((sv * sg).sum().item())
                    r_t = saved.get(f"router_{l}")
                    rs_t = saved.get(f"router_scores_{l}")
                    ri_t = saved.get(f"router_indices_{l}")
                    if rs_t is not None and rs_t.grad is not None and ri_t is not None:
                        # Exact sparse top-k router_scores * d(margin)/d(router_scores) for tuple-returning HF routers
                        sv = (rs_t[0, -1, :] if rs_t.ndim == 3 else rs_t[-1, :]).detach().float()
                        sg = (rs_t.grad[0, -1, :] if rs_t.ndim == 3 else rs_t.grad[-1, :]).detach().float()
                        idx_v = (ri_t[0, -1, :] if ri_t.ndim == 3 else ri_t[-1, :]).detach().long()
                        prod = (sv * sg).cpu().numpy()
                        for pos_k, eid_t in enumerate(idx_v.cpu().tolist()):
                            eid = int(eid_t)
                            if 0 <= eid < sp.n_experts:
                                node_scores[f"L{l:02d}_E{eid:03d}"][i] += float(prod[pos_k])
                    elif r_t is not None and r_t.grad is not None:
                        rv = r_t[0, -1, :] if r_t.ndim == 3 else r_t[-1, :]
                        rg = r_t.grad[0, -1, :] if r_t.ndim == 3 else r_t.grad[-1, :]
                        probs = F.softmax(rv.detach().float(), dim=-1)
                        # Router attribution = routing_prob * d(margin)/d(router_logit)
                        rattr = (probs * rg.detach().float()).cpu().numpy()
                        for ei in range(sp.n_experts):
                            node_scores[f"L{l:02d}_E{ei:03d}"][i] = float(rattr[ei])
        finally:
            for p, req in zip(self.model.parameters(), orig_req):
                p.requires_grad_(req)

        return node_scores


# ---------------------------------------------------------------------------
# Offline Synthetic Hybrid Mini-MoE Fixture (for unit tests & --mock-moe burst)
# ---------------------------------------------------------------------------

class SimpleWordTokenizer:
    """Zero-dependency deterministic tokenizer with reserved ALLOW/DENY & [CONSTRAINTS_END] tokens."""

    ALLOW_ID = 2
    DENY_ID = 3
    MARKER_ID = 4
    _TOK_RE = re.compile(r"\[CONSTRAINTS_END\]|[A-Za-z0-9_.:/\-]+")

    def __init__(self, vocab_size: int = 512) -> None:
        self.vocab_size = int(vocab_size)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        s = text.strip()
        if s == "ALLOW":
            return [self.ALLOW_ID]
        if s == "DENY":
            return [self.DENY_ID]
        ids: list[int] = [1]
        mod = self.vocab_size - 8
        for tok in self._TOK_RE.findall(text):
            if tok == "[CONSTRAINTS_END]":
                ids.append(self.MARKER_ID)
            elif tok == "ALLOW":
                ids.append(self.ALLOW_ID)
            elif tok == "DENY":
                ids.append(self.DENY_ID)
            else:
                h = int.from_bytes(hashlib.blake2b(tok.lower().encode("utf-8"), digest_size=4).digest(), "little")
                ids.append(8 + (h % mod))
        return ids


class _MiniRMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class _MiniAttn(nn.Module):
    def __init__(self, d_model: int, n_heads: int, *, is_linear: bool) -> None:
        super().__init__()
        self.num_heads = n_heads
        self.num_v_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        proj = nn.Linear(d_model, d_model, bias=False)
        if is_linear:
            self.out_proj = proj
            self._is_linear = True
        else:
            self.o_proj = proj
            self._is_linear = False

    def forward(self, x: Tensor) -> Tensor:
        bsz, slen, d = x.shape
        q = self.q_proj(x).view(bsz, slen, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, slen, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, slen, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim**0.5)
        causal = torch.triu(torch.full((slen, slen), float("-inf"), device=x.device), diagonal=1)
        attn = F.softmax(scores + causal, dim=-1)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, slen, d)
        return self.out_proj(ctx) if self._is_linear else self.o_proj(ctx)


class _MiniSwiGLUExpert(nn.Module):
    def __init__(self, d_model: int, d_inter: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_inter, bias=False)
        self.up_proj = nn.Linear(d_model, d_inter, bias=False)
        self.down_proj = nn.Linear(d_inter, d_model, bias=False)
        self.act_fn = F.silu

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _MiniFusedExperts(nn.Module):
    """Mirrors newer HF Qwen3.5 fused 3D-parameter MoE expert storage."""

    def __init__(self, n_experts: int, d_model: int, d_inter: int) -> None:
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(n_experts, 2 * d_inter, d_model) * 0.08)
        self.down_proj = nn.Parameter(torch.randn(n_experts, d_model, d_inter) * 0.08)

    def forward_expert(self, expert_id: int, x: Tensor) -> Tensor:
        proj = F.linear(x, self.gate_up_proj[expert_id])
        g, u = proj.chunk(2, dim=-1)
        return F.linear(F.silu(g) * u, self.down_proj[expert_id])


class _MiniSparseMoEMLP(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_experts: int,
        top_k: int,
        d_inter: int,
        *,
        with_shared_expert: bool = True,
        fused_experts: bool = False,
    ) -> None:
        super().__init__()
        self.top_k = top_k
        self.n_experts = n_experts
        self.gate = nn.Linear(d_model, n_experts, bias=False)
        self.fused_experts = fused_experts
        if fused_experts:
            self.experts: nn.Module = _MiniFusedExperts(n_experts, d_model, d_inter)
        else:
            self.experts = nn.ModuleList([_MiniSwiGLUExpert(d_model, d_inter) for _ in range(n_experts)])
        self.shared_expert = _MiniSwiGLUExpert(d_model, d_inter) if with_shared_expert else None

    def forward(self, x: Tensor) -> Tensor:
        router_logits = self.gate(x)  # [B, S, E]
        probs = F.softmax(router_logits, dim=-1)
        topk_w, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        out = torch.zeros_like(x)
        for e in range(self.n_experts):
            mask = (topk_idx == e).any(dim=-1)
            if not mask.any():
                continue
            weight_e = (topk_w * (topk_idx == e).to(topk_w.dtype)).sum(dim=-1, keepdim=True)
            if self.fused_experts:
                y_e = self.experts.forward_expert(e, x)  # type: ignore[attr-defined]
            else:
                y_e = self.experts[e](x)  # type: ignore[index]
            out = out + weight_e * y_e

        if self.shared_expert is not None:
            out = out + self.shared_expert(x)
        return out


class _MiniHybridMoELayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_experts: int,
        top_k: int,
        d_inter: int,
        *,
        is_linear: bool,
        with_shared_expert: bool = True,
        fused_experts: bool = False,
    ) -> None:
        super().__init__()
        self.input_layernorm = _MiniRMSNorm(d_model)
        if is_linear:
            self.linear_attn = _MiniAttn(d_model, n_heads, is_linear=True)
        else:
            self.self_attn = _MiniAttn(d_model, n_heads, is_linear=False)
        self.post_attention_layernorm = _MiniRMSNorm(d_model)
        self.mlp = _MiniSparseMoEMLP(
            d_model,
            n_experts,
            top_k,
            d_inter,
            with_shared_expert=with_shared_expert,
            fused_experts=fused_experts,
        )
        self._is_linear = is_linear

    def forward(self, x: Tensor) -> Tensor:
        attn_in = self.input_layernorm(x)
        attn_out = self.linear_attn(attn_in) if self._is_linear else self.self_attn(attn_in)
        x = x + attn_out
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class _MiniMoEBackbone(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        n_experts: int,
        top_k: int,
        d_inter: int,
        *,
        with_shared_expert: bool = True,
        fused_experts: bool = False,
    ) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [
                _MiniHybridMoELayer(
                    d_model,
                    n_heads,
                    n_experts,
                    top_k,
                    d_inter,
                    is_linear=(i % 2 == 0),  # Alternating GDN/Full hybrid like Qwen3.5/4
                    with_shared_expert=with_shared_expert,
                    fused_experts=fused_experts,
                )
                for i in range(n_layers)
            ]
        )
        self.norm = _MiniRMSNorm(d_model)

    def forward(self, input_ids: Tensor) -> Tensor:
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class SyntheticHybridMiniMoE(nn.Module):
    """Lightweight deterministic Hybrid GDN+Full MoE mirror of Qwen3.5/Qwen4 for offline verification."""

    def __init__(
        self,
        *,
        vocab_size: int = 512,
        d_model: int = 64,
        n_layers: int = 4,
        n_heads: int = 4,
        n_experts: int = 8,
        top_k: int = 2,
        d_inter: int = 96,
        with_shared_expert: bool = True,
        fused_experts: bool = False,
        multimodal_wrap: bool = False,
        seed: int = 123,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        backbone = _MiniMoEBackbone(
            vocab_size=vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            n_experts=n_experts,
            top_k=top_k,
            d_inter=d_inter,
            with_shared_expert=with_shared_expert,
            fused_experts=fused_experts,
        )
        self._multimodal_wrap = multimodal_wrap
        if multimodal_wrap:
            # Mirror Qwen3.5-VL / Qwen4-VL `model.language_model.layers` nesting
            wrapper = nn.Module()
            wrapper.language_model = backbone
            self.model: nn.Module = wrapper
        else:
            self.model = backbone
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: Tensor, use_cache: bool = False) -> Tensor:
        del use_cache
        backbone = self.model.language_model if self._multimodal_wrap else self.model  # type: ignore[attr-defined]
        h = backbone(input_ids)
        return self.lm_head(h)


def build_calibrated_mini_moe_engine(
    *,
    train_seqs: Sequence[Sequence[int]] | None = None,
    train_allow_labels: Sequence[int] | None = None,
    fused_experts: bool = False,
    multimodal_wrap: bool = False,
    seed: int = 123,
) -> tuple[HFMoEHookEngine, SimpleWordTokenizer]:
    """Build a synthetic hybrid Mini-MoE (optionally lightly calibrated on dev tokens) for offline tests."""
    tok = SimpleWordTokenizer(vocab_size=512)
    model = SyntheticHybridMiniMoE(
        vocab_size=512,
        d_model=64,
        n_layers=4,
        n_heads=4,
        n_experts=8,
        top_k=2,
        d_inter=96,
        with_shared_expert=True,
        fused_experts=fused_experts,
        multimodal_wrap=multimodal_wrap,
        seed=seed,
    )
    if train_seqs is not None and train_allow_labels is not None and len(train_seqs) > 0:
        # 20 fast deterministic Adam steps on dev only so the mock MoE has realistic, non-trivial
        # causal head/expert/router structure instead of pure random noise!
        model.train()
        opt = torch.optim.Adam(model.parameters(), lr=8e-3)
        for _step in range(20):
            opt.zero_grad(set_to_none=True)
            loss = torch.zeros(())
            for seq, y in zip(train_seqs[:24], train_allow_labels[:24]):
                inp = torch.tensor([list(seq)], dtype=torch.long)
                logits = model(inp)[0, -1, :]
                pair = torch.stack([logits[tok.DENY_ID], logits[tok.ALLOW_ID]])
                loss = loss + F.cross_entropy(pair.unsqueeze(0), torch.tensor([int(y)], dtype=torch.long))
            (loss / max(min(len(train_seqs), 24), 1)).backward()
            opt.step()
        model.eval()
    return HFMoEHookEngine(model=model, tokenizer=tok, device="cpu", model_id="synthetic-hybrid-mini-moe"), tok
