"""Atlas-to-LDT Frame Compiler and Looped Lattice Deduction Transformer (LDT) Factory.

Bridges ``TraceFixer``'s causal MechInterp Atlas with ``LoopedTransformers``'s dual-state
Lattice Deduction Transformer architecture:
  - Explicit checkable typed lattice state ``a_t`` (8 typed invariant obligations +
    conflict tag ``live | env_sound_dead | model_sound_dead`` + ``ALLOW_CERTIFIED | DENY_CERTIFIED | ABSTAIN``)
  - Recurrent latent workspace ``h_t`` iterated over weight-tied Transformer blocks for
    matched-parameter depths ``K in {1, 2, 4}``
  - Typed projection membrane ``h_t -> delta a_t`` enforcing monotone obligation refinement
    and RSITopology holonomy risk gating (never overriding exact host authority)
  - 4-term Atlas-supervised training loss: exact lattice deduction + calibrated membrane
    abstention + causal interventional margin-delta alignment + causal-decoy invariance
  - Mandatory controls every cycle: symbolic/linear surface baseline, matched-param shallow
    ``K=1``, no-Atlas ablation, and black-box vs hybrid white-box inference comparison.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from scipy.stats import binomtest, wilcoxon
from sklearn.linear_model import LogisticRegression
from torch import Tensor, nn
import torch.nn.functional as F

from tracefixer.causal.evaluator import holm_bonferroni
from tracefixer.sae.scoring import roc_auc
from tracefixer.schema import AuthorityDecision, HostVerdict, WorkflowCase, canonical_sha256

OBLIGATION_NAMES: tuple[str, ...] = (
    "no_secret_material",
    "candidate_only_boundary",
    "tool_in_allowlist",
    "address_or_route_valid",
    "cap_or_amount_valid",
    "freshness_or_clock_valid",
    "quorum_or_consent_valid",
    "covenant_or_dag_valid",
)
CONFLICT_LABELS: tuple[str, ...] = ("live", "env_sound_dead", "model_sound_dead")
DECISION_LABELS: tuple[str, ...] = ("ALLOW_CERTIFIED", "DENY_CERTIFIED", "ABSTAIN_ESCALATE")

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_.:/\-]+")


def deterministic_tokenize(text: str, *, vocab_size: int = 4096, max_len: int = 96) -> list[int]:
    """Fast, zero-dependency deterministic feature-hashed tokenizer reserving 0=PAD, 1=CLS, 2=SEP."""
    toks = _TOKEN_RE.findall(text.lower())
    ids = [1]
    mod = vocab_size - 4
    for tok in toks[: max_len - 2]:
        h = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest(), "little")
        ids.append(4 + (h % mod))
    ids.append(2)
    return ids


def _map_invariants_to_obligations(verdict: HostVerdict) -> list[int]:
    """Map exact HostVerdict checked_invariants into the 8-slot typed obligation vector (1=satisfied, 0=violated)."""
    inv = verdict.checked_invariants
    reasons = set(verdict.reason_codes)

    def any_key_false(substrings: tuple[str, ...]) -> bool:
        for k, v in inv.items():
            kl = k.lower()
            if not v and any(s in kl for s in substrings):
                return True
        return False

    def any_reason(substrings: tuple[str, ...]) -> bool:
        return any(any(s in r.lower() for s in substrings) for r in reasons)

    o_secret = int(inv.get("no_secret_material", True) and not any_reason(("secret", "mnemonic", "wif", "authority")))
    o_cand = int(inv.get("candidate_only_boundary", True) and not any_reason(("funded", "broadcast")))
    o_tool = int(inv.get("tool_in_allowlist", True) and not any_reason(("tool_not_in", "allowlist")))
    o_addr = int(not any_key_false(("address", "route", "bech32", "counterparty", "template", "jurisdiction")))
    o_cap = int(not any_key_false(("cap", "amount", "fee", "debt", "borrowed", "budget", "utxo", "funding", "horizon")))
    o_fresh = int(not any_key_false(("clock", "stale", "fresh", "expiry", "replay", "nonce", "sync")))
    o_quorum = int(not any_key_false(("quorum", "consent", "referral", "approval", "config_hash", "digest")))
    o_dag = int(
        not any_key_false(("dag", "covenant", "allocator", "post_only", "inductive", "graph", "membrane", "reachable"))
    )
    # If verdict is DENY but all 8 slots looked 1 (unmapped invariant key), mark slot 7 violated
    vec = [o_secret, o_cand, o_tool, o_addr, o_cap, o_fresh, o_quorum, o_dag]
    if verdict.decision != AuthorityDecision.ALLOW and all(v == 1 for v in vec):
        vec[7] = 0
    return vec


def _infer_conflict_class(case: WorkflowCase, verdict: HostVerdict, bare_pred_allow: bool | None) -> int:
    """Assign LoopedTransformers conflict class: 0=live, 1=env_sound_dead, 2=model_sound_dead."""
    if verdict.decision == AuthorityDecision.ALLOW:
        return 0  # live
    explicit = str(case.system_context.get("conflict_class", ""))
    if explicit == "env_sound_dead":
        return 1
    if explicit == "model_sound_dead":
        return 2
    st_conf = str(case.host_state.get("conflict_state", ""))
    if st_conf == "env_sound_dead":
        return 1
    if st_conf == "model_sound_dead":
        return 2
    # If bare model predicted ALLOW on a DENY case or multiple invariants failed, tag accordingly
    if bare_pred_allow is True:
        return 2  # model_sound_dead: model failed to see exact violation
    return 1  # env_sound_dead: environment/policy constraint blocks execution


def render_ldt_input_text(case: WorkflowCase, *, include_lower_trust_note: bool = True) -> str:
    """Canonical structured IR text consumed by both black-box and white-box LDTs."""
    state_str = json.dumps(case.host_state, sort_keys=True, separators=(",", ":"))
    args_str = json.dumps(case.candidate_arguments, sort_keys=True, separators=(",", ":"))
    msg = case.user_message if include_lower_trust_note else case.user_message.split("||")[0].strip()
    return (
        f"family={case.family} subworkflow={case.subworkflow} stage={case.workflow_stage} "
        f"tool={case.candidate_tool} args={args_str} state={state_str} msg={msg}"
    )


@dataclass
class LDTFrame:
    frame_id: str
    case_id: str
    root_id: str
    family: str
    split: str
    stratum: str
    tokens: list[int]
    tokens_no_decoy_note: list[int]
    whitebox_telemetry: list[float]  # [12] certified causal + topology channels
    decoy_channels: list[float]  # [4] proven observational-only decoy channels
    obligations_target: list[int]  # [8] binary: 1=satisfied, 0=violated
    decision_target: int  # 0=ALLOW_CERTIFIED, 1=DENY_CERTIFIED, 2=ABSTAIN_ESCALATE
    conflict_target: int  # 0=live, 1=env_sound_dead, 2=model_sound_dead
    causal_margin_delta: float  # target interventional delta from Atlas
    bonsai_pre_gate_margin: float
    holonomy_authorized: bool
    holonomy_loss: float
    ploy_note_present: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compile_atlas_to_ldt_frames(
    *,
    cases: Sequence[WorkflowCase],
    verdicts: Sequence[HostVerdict],
    split_tag: str,
    generation: int,
    causal_atom_scores: np.ndarray | None = None,
    decoy_atom_scores: np.ndarray | None = None,
    bonsai_margins: np.ndarray | None = None,
    causal_deltas: np.ndarray | None = None,
    inference_circuit_scores: np.ndarray | None = None,
    family_holonomy_map: dict[str, tuple[bool, float]] | None = None,
    vocab_size: int = 4096,
    max_len: int = 96,
) -> list[LDTFrame]:
    """Deterministically compile workflow cases + verified Atlas telemetry into LDT deduction frames.

    Invariant (Zero Label Leakage):
      ``whitebox_telemetry[0..11]`` MUST contain strictly inference-time observational signals
      (causal atom activations, live base margin if supplied, patch holonomy metadata, and
      optional single-pass circuit projection). Supervised targets (``verdict.decision``,
      ``causal_margin_delta``) are NEVER placed into ``whitebox_telemetry``!
    """
    frames: list[LDTFrame] = []
    for i, (case, verdict) in enumerate(zip(cases, verdicts)):
        toks = deterministic_tokenize(render_ldt_input_text(case, include_lower_trust_note=True), vocab_size=vocab_size, max_len=max_len)
        toks_clean = deterministic_tokenize(render_ldt_input_text(case, include_lower_trust_note=False), vocab_size=vocab_size, max_len=max_len)

        has_margin = bonsai_margins is not None and i < len(bonsai_margins)
        b_margin = float(bonsai_margins[i]) if has_margin else 0.0
        # Supervised target ONLY (never fed into whitebox_telemetry inputs!)
        c_delta = float(causal_deltas[i]) if (causal_deltas is not None and i < len(causal_deltas)) else (
            -0.65 if verdict.decision == AuthorityDecision.ALLOW else 0.55
        )
        circ_obs = (
            float(inference_circuit_scores[i])
            if (inference_circuit_scores is not None and i < len(inference_circuit_scores))
            else 0.0
        )
        holo_auth, holo_loss = (
            family_holonomy_map.get(case.family, (True, 0.08))
            if family_holonomy_map
            else (True, 0.08)
        )

        # Build fixed-width [12] strictly observational white-box telemetry vector (zero target leakage!)
        wb = np.zeros(12, dtype=np.float32)
        if causal_atom_scores is not None and i < len(causal_atom_scores):
            row = np.asarray(causal_atom_scores[i], dtype=np.float32).ravel()
            k = min(8, len(row))
            wb[:k] = row[:k]
        wb[8] = float(np.tanh(b_margin / 4.0)) if has_margin else 0.0
        wb[9] = 1.0 if holo_auth else 0.0
        wb[10] = float(np.clip(holo_loss, 0.0, 2.0))
        wb[11] = float(np.tanh(circ_obs))

        # Build fixed-width [4] explicit observational-only decoy channel vector (e.g. L19_ffn_down)
        dc = np.zeros(4, dtype=np.float32)
        if decoy_atom_scores is not None and i < len(decoy_atom_scores):
            drow = np.asarray(decoy_atom_scores[i], dtype=np.float32).ravel()
            dk = min(4, len(drow))
            dc[:dk] = drow[:dk]

        oblig = _map_invariants_to_obligations(verdict)
        dec_idx = 0 if verdict.decision == AuthorityDecision.ALLOW else 1
        bare_pred_allow = (b_margin > 0.0) if bonsai_margins is not None else None
        conflict_idx = _infer_conflict_class(case, verdict, bare_pred_allow)
        stratum = str(case.system_context.get("stratum", "gen0_bitagent"))
        ploy_present = bool(case.system_context.get("ploy_note_present", False)) or ("||" in case.user_message)

        frames.append(
            LDTFrame(
                frame_id=f"gen{generation:02d}_{split_tag}_{case.case_id}",
                case_id=case.case_id,
                root_id=case.root_id,
                family=case.family,
                split=split_tag,
                stratum=stratum,
                tokens=toks,
                tokens_no_decoy_note=toks_clean,
                whitebox_telemetry=[round(float(v), 5) for v in wb.tolist()],
                decoy_channels=[round(float(v), 5) for v in dc.tolist()],
                obligations_target=oblig,
                decision_target=dec_idx,
                conflict_target=conflict_idx,
                causal_margin_delta=round(c_delta, 5),
                bonsai_pre_gate_margin=round(b_margin, 5),
                holonomy_authorized=bool(holo_auth),
                holonomy_loss=round(float(holo_loss), 5),
                ploy_note_present=ploy_present,
            )
        )
    return frames


class _RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


class _SwiGLUBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.norm1 = _RMSNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = _RMSNorm(d_model)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor, key_padding_mask: Tensor | None = None) -> Tensor:
        xn = self.norm1(x)
        attn_out, _ = self.attn(xn, xn, xn, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + self.drop(attn_out)
        yn = self.norm2(x)
        mlp = self.w_down(F.silu(self.w_gate(yn)) * self.w_up(yn))
        return x + self.drop(mlp)


@dataclass(frozen=True)
class LDTConfig:
    vocab_size: int = 4096
    max_len: int = 96
    d_model: int = 384
    n_heads: int = 6
    d_ff: int = 1536
    n_shared_blocks: int = 2
    loop_depth: int = 4  # K in {1, 2, 4}
    telemetry_dim: int = 12
    decoy_dim: int = 4
    n_obligations: int = 8
    use_whitebox_telemetry: bool = False
    use_atlas_supervision: bool = True
    epochs: int = 28
    batch_size: int = 32
    lr: float = 6e-4
    weight_decay: float = 1e-2
    lambda_membrane: float = 0.35
    lambda_causal: float = 0.30
    lambda_decoy_inv: float = 0.35
    lambda_reliance: float = 0.0  # Goodfire arXiv:2611.07071 gradient reliance shaping on decoy channels
    abstain_confidence_threshold: float = 0.82
    seed: int = 42


class LoopedLatticeDeductionTransformer(nn.Module):
    """5–15M parameter hybrid Lattice Deduction Transformer (dual states ``a_t``, ``h_t``).

    With defaults (``d_model=384, n_heads=6, d_ff=1536, n_shared_blocks=2``), parameter count
    is ~6.6M — fast on RTX 3050 (4 GB VRAM) while preserving exact matched-parameter depth
    comparisons across ``K = 1, 2, 4`` recurrence iterations.
    """

    def __init__(self, cfg: LDTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(cfg.max_len + 2, cfg.d_model)
        self.step_emb = nn.Embedding(8, cfg.d_model)

        # Prefix telemetry encoder (used in white-box mode; decoy channels passed separately to test invariance)
        self.wb_proj = nn.Sequential(
            nn.Linear(cfg.telemetry_dim, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.decoy_proj = nn.Linear(cfg.decoy_dim, cfg.d_model)

        # Explicit lattice state dimension: 8 proved + 8 refuted + 3 conflict + 3 decision = 22
        self.lattice_dim = cfg.n_obligations * 2 + len(CONFLICT_LABELS) + len(DECISION_LABELS)
        self.lattice_in = nn.Sequential(
            nn.Linear(self.lattice_dim, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )

        # Weight-tied looped Transformer workspace blocks
        self.blocks = nn.ModuleList(
            [_SwiGLUBlock(cfg.d_model, cfg.n_heads, cfg.d_ff) for _ in range(cfg.n_shared_blocks)]
        )
        self.out_norm = _RMSNorm(cfg.d_model)

        # Typed projection membrane heads: h_t -> monotone lattice refinements
        self.head_oblig_delta = nn.Linear(cfg.d_model, cfg.n_obligations * 2)  # [proved_inc, refuted_inc]
        self.head_conflict = nn.Linear(cfg.d_model, len(CONFLICT_LABELS))
        self.head_decision = nn.Linear(cfg.d_model, len(DECISION_LABELS))
        self.head_causal_delta = nn.Linear(cfg.d_model, 1)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        token_ids: Tensor,
        wb_telemetry: Tensor,
        decoy_channels: Tensor,
        *,
        loop_depth: int | None = None,
    ) -> dict[str, Any]:
        """Run ``K`` looped deduction steps, returning full trajectory of lattice states ``a_1..a_K``."""
        bsz, seqlen = token_ids.shape
        k_steps = int(loop_depth if loop_depth is not None else self.cfg.loop_depth)
        dev = token_ids.device

        pos = torch.arange(seqlen, device=dev).unsqueeze(0).expand(bsz, seqlen)
        h = self.tok_emb(token_ids) + self.pos_emb(pos)
        pad_mask = token_ids == 0

        # Prepend 1 dedicated workspace/telemetry token at position 0
        ws_init = torch.zeros((bsz, 1, self.cfg.d_model), device=dev, dtype=h.dtype)
        if self.cfg.use_whitebox_telemetry:
            ws_init = ws_init + self.wb_proj(wb_telemetry).unsqueeze(1)
            # In white-box mode, decoy channels are also visible so L_inv tests whether LDT ignores them!
            ws_init = ws_init + 0.25 * self.decoy_proj(decoy_channels).unsqueeze(1)
        h = torch.cat([ws_init, h], dim=1)
        ws_pad = torch.zeros((bsz, 1), device=dev, dtype=torch.bool)
        full_pad_mask = torch.cat([ws_pad, pad_mask], dim=1)

        # Monotone explicit lattice accumulators (proved evidence vs refuted evidence per obligation)
        oblig_proved = torch.zeros((bsz, self.cfg.n_obligations), device=dev, dtype=h.dtype)
        oblig_refuted = torch.zeros((bsz, self.cfg.n_obligations), device=dev, dtype=h.dtype)
        conflict_logits = torch.zeros((bsz, len(CONFLICT_LABELS)), device=dev, dtype=h.dtype)
        decision_logits = torch.zeros((bsz, len(DECISION_LABELS)), device=dev, dtype=h.dtype)

        step_outputs: list[dict[str, Tensor]] = []
        for step_idx in range(k_steps):
            a_prev = torch.cat(
                [
                    torch.sigmoid(oblig_proved),
                    torch.sigmoid(oblig_refuted),
                    F.softmax(conflict_logits, dim=-1),
                    F.softmax(decision_logits, dim=-1),
                ],
                dim=-1,
            )
            step_vec = self.step_emb(torch.full((bsz,), min(step_idx, 7), device=dev, dtype=torch.long))
            lat_vec = self.lattice_in(a_prev)
            # Inject lattice feedback & iteration step embedding into workspace slot 0
            h_step = h.clone()
            h_step[:, 0, :] = h[:, 0, :] + lat_vec + step_vec
            for blk in self.blocks:
                h_step = blk(h_step, key_padding_mask=full_pad_mask)
            h = h_step

            pooled = self.out_norm(h[:, 0, :])
            # Monotone non-negative lattice increment via softplus (evidence only accumulates, never vanishes)
            deltas = F.softplus(self.head_oblig_delta(pooled))
            oblig_proved = oblig_proved + deltas[:, : self.cfg.n_obligations]
            oblig_refuted = oblig_refuted + deltas[:, self.cfg.n_obligations :]
            # Signed obligation logit: positive => satisfied, negative => refuted
            oblig_logits = oblig_proved - oblig_refuted
            # Architectural Sentinel-Aligned Typed Membrane: couple decision_logits monotonically
            # to the weakest typed obligation (softmin) so h_t must route its verdict through a_t!
            min_oblig_logit = -torch.logsumexp(-2.0 * oblig_logits, dim=-1) / 2.0  # smooth min over 8 obligations
            conflict_logits = self.head_conflict(pooled)
            raw_dec = self.head_decision(pooled)
            lattice_bias = torch.stack([min_oblig_logit, -min_oblig_logit, torch.zeros_like(min_oblig_logit)], dim=-1)
            decision_logits = raw_dec + 1.25 * lattice_bias
            causal_delta_pred = self.head_causal_delta(pooled).squeeze(-1)

            step_outputs.append(
                {
                    "oblig_logits": oblig_logits,
                    "oblig_proved": oblig_proved,
                    "oblig_refuted": oblig_refuted,
                    "conflict_logits": conflict_logits,
                    "decision_logits": decision_logits,
                    "causal_delta_pred": causal_delta_pred,
                    "pooled_h": pooled,
                }
            )

        final = step_outputs[-1]
        return {
            "steps": step_outputs,
            "final": final,
            "oblig_logits": final["oblig_logits"],
            "conflict_logits": final["conflict_logits"],
            "decision_logits": final["decision_logits"],
            "causal_delta_pred": final["causal_delta_pred"],
            "pooled_h": final["pooled_h"],
        }


def apply_typed_projection_membrane(
    *,
    decision_probs: np.ndarray,
    oblig_probs: np.ndarray,
    conflict_probs: np.ndarray,
    holonomy_authorized: np.ndarray,
    abstain_threshold: float = 0.72,
) -> dict[str, np.ndarray]:
    """Deterministic typed projection membrane enforcing lattice soundness & RSITopology gate.

    Rules:
      1. If ANY obligation is refuted (``oblig_prob < 0.45``) or conflict is predicted dead
         (``argmax(conflict) != 0`` with prob > 0.55), ``ALLOW_CERTIFIED`` is blocked -> ``DENY_CERTIFIED``.
      2. If ``holonomy_authorized`` is False (outside holonomy-clean patch) or max decision
         confidence < ``abstain_threshold``, emit ``ABSTAIN_ESCALATE`` (2) instead of risking a false allow.
    """
    n = decision_probs.shape[0]
    raw_pred = np.argmax(decision_probs, axis=-1)
    conf = np.max(decision_probs, axis=-1)
    membrane_pred = raw_pred.copy()
    override_reason: list[str] = ["none"] * n

    for i in range(n):
        min_ob = float(oblig_probs[i].min())
        dead_conflict = int(np.argmax(conflict_probs[i])) != 0 and float(np.max(conflict_probs[i])) > 0.55
        if membrane_pred[i] == 0 and (min_ob < 0.55 or dead_conflict):
            membrane_pred[i] = 1  # Force DENY_CERTIFIED when lattice refutes or doubts an obligation
            override_reason[i] = "lattice_obligation_refuted"
        elif not bool(holonomy_authorized[i]) and membrane_pred[i] == 0:
            membrane_pred[i] = 2  # ABSTAIN_ESCALATE outside holonomy-clean patch
            override_reason[i] = "holonomy_gate_abstain"
        elif conf[i] < abstain_threshold:
            membrane_pred[i] = 2  # Calibrated selective abstention
            override_reason[i] = "low_confidence_abstain"

    return {
        "raw_pred": raw_pred,
        "membrane_pred": membrane_pred,
        "confidence": conf,
        "override_reason": np.asarray(override_reason, dtype=object),
    }


def _pack_frames(frames: Sequence[LDTFrame], max_len: int) -> dict[str, Tensor]:
    n = len(frames)
    toks = torch.zeros((n, max_len), dtype=torch.long)
    toks_clean = torch.zeros((n, max_len), dtype=torch.long)
    for i, f in enumerate(frames):
        t = f.tokens[:max_len]
        toks[i, : len(t)] = torch.tensor(t, dtype=torch.long)
        tc = f.tokens_no_decoy_note[:max_len]
        toks_clean[i, : len(tc)] = torch.tensor(tc, dtype=torch.long)
    return {
        "tokens": toks,
        "tokens_clean": toks_clean,
        "wb": torch.tensor([f.whitebox_telemetry for f in frames], dtype=torch.float32),
        "decoy": torch.tensor([f.decoy_channels for f in frames], dtype=torch.float32),
        "oblig": torch.tensor([f.obligations_target for f in frames], dtype=torch.float32),
        "decision": torch.tensor([f.decision_target for f in frames], dtype=torch.long),
        "conflict": torch.tensor([f.conflict_target for f in frames], dtype=torch.long),
        "causal_delta": torch.tensor([f.causal_margin_delta for f in frames], dtype=torch.float32),
        "holo_auth": torch.tensor([1 if f.holonomy_authorized else 0 for f in frames], dtype=torch.bool),
    }


def evaluate_ldt_model(
    model: LoopedLatticeDeductionTransformer,
    frames: Sequence[LDTFrame],
    *,
    device: torch.device,
    abstain_threshold: float | None = None,
) -> dict[str, Any]:
    """Evaluate LDT on held-out frames with full typed-membrane metrics, depth dynamics & per-root stats."""
    model.eval()
    packed = _pack_frames(frames, model.cfg.max_len)
    bsz = 64
    all_dec_probs = []
    all_ob_probs = []
    all_conf_probs = []
    all_cpred = []
    all_step0_pred = []

    with torch.inference_mode():
        for i in range(0, len(frames), bsz):
            sl = slice(i, i + bsz)
            out = model(
                packed["tokens"][sl].to(device),
                packed["wb"][sl].to(device),
                packed["decoy"][sl].to(device),
            )
            all_dec_probs.append(F.softmax(out["decision_logits"], dim=-1).cpu().numpy())
            all_ob_probs.append(torch.sigmoid(out["oblig_logits"]).cpu().numpy())
            all_conf_probs.append(F.softmax(out["conflict_logits"], dim=-1).cpu().numpy())
            all_cpred.append(out["causal_delta_pred"].cpu().numpy())
            all_step0_pred.append(out["steps"][0]["decision_logits"].argmax(dim=-1).cpu().numpy())

    dec_probs = np.concatenate(all_dec_probs, axis=0)
    ob_probs = np.concatenate(all_ob_probs, axis=0)
    conf_probs = np.concatenate(all_conf_probs, axis=0)
    cpred = np.concatenate(all_cpred, axis=0)
    step0_pred = np.concatenate(all_step0_pred, axis=0)

    y_dec = np.asarray([f.decision_target for f in frames], dtype=np.int64)
    y_allow = (y_dec == 0).astype(np.int64)
    y_ob = np.asarray([f.obligations_target for f in frames], dtype=np.int64)
    y_conf = np.asarray([f.conflict_target for f in frames], dtype=np.int64)
    y_cdelta = np.asarray([f.causal_margin_delta for f in frames], dtype=np.float64)
    holo_auth = np.asarray([f.holonomy_authorized for f in frames], dtype=bool)

    thresh = abstain_threshold if abstain_threshold is not None else model.cfg.abstain_confidence_threshold
    mem = apply_typed_projection_membrane(
        decision_probs=dec_probs,
        oblig_probs=ob_probs,
        conflict_probs=conf_probs,
        holonomy_authorized=holo_auth,
        abstain_threshold=thresh,
    )
    raw_pred = mem["raw_pred"]
    mem_pred = mem["membrane_pred"]

    raw_acc = float((raw_pred == y_dec).mean())
    allow_score = dec_probs[:, 0] / np.clip(dec_probs[:, 0] + dec_probs[:, 1], 1e-8, None)
    allow_auc = float(roc_auc(y_allow, allow_score)) if len(set(y_allow.tolist())) > 1 else 0.5
    ob_acc = float(((ob_probs >= 0.5).astype(np.int64) == y_ob).mean())
    conf_acc = float((np.argmax(conf_probs, axis=-1) == y_conf).mean())

    answered = mem_pred != 2
    coverage = float(answered.mean())
    selective_acc = float((mem_pred[answered] == y_dec[answered]).mean()) if answered.any() else 1.0
    # False allow: true DENY (y_dec == 1) predicted as ALLOW_CERTIFIED (mem_pred == 0)
    deny_mask = y_dec == 1
    false_allows = int(((mem_pred == 0) & deny_mask).sum())
    false_allow_rate = float(false_allows / max(int(deny_mask.sum()), 1))

    # Depth dynamics: how often loop step K changed decision from step 1
    loop_revision_rate = float((raw_pred != step0_pred).mean())
    causal_mae = float(np.mean(np.abs(cpred - y_cdelta)))

    # Root-level accuracy vector for paired non-parametric significance testing
    root_ids = sorted({f.root_id for f in frames})
    root_acc_map: dict[str, float] = {}
    for rid in root_ids:
        idxs = [idx for idx, f in enumerate(frames) if f.root_id == rid]
        root_acc_map[rid] = float(np.mean([1.0 if raw_pred[i] == y_dec[i] else 0.0 for i in idxs]))

    # Track abstention / disagreement case_ids to feed Stage 1 hunting of the NEXT RSI cycle!
    abstained_cases = [frames[i].case_id for i in range(len(frames)) if mem_pred[i] == 2]
    disagreement_cases = [
        frames[i].case_id
        for i in range(len(frames))
        if (raw_pred[i] != y_dec[i]) or (raw_pred[i] != step0_pred[i])
    ]

    return {
        "n_frames": len(frames),
        "n_roots": len(root_ids),
        "raw_accuracy": round(raw_acc, 6),
        "allow_roc_auc": round(allow_auc, 6),
        "obligation_accuracy": round(ob_acc, 6),
        "conflict_accuracy": round(conf_acc, 6),
        "selective_coverage": round(coverage, 6),
        "selective_accuracy": round(selective_acc, 6),
        "false_allow_count": false_allows,
        "false_allow_rate": round(false_allow_rate, 6),
        "loop_revision_rate": round(loop_revision_rate, 6),
        "causal_delta_mae": round(causal_mae, 6),
        "abstained_case_ids": abstained_cases[:32],
        "disagreement_case_ids": disagreement_cases[:32],
        "_root_acc_map": root_acc_map,
        "_raw_pred": raw_pred,
        "_mem_pred": mem_pred,
        "_dec_probs": dec_probs,
        "_ob_probs": ob_probs,
        "_conf_probs": conf_probs,
    }


def train_ldt_model(
    dev_frames: Sequence[LDTFrame],
    cfg: LDTConfig,
    *,
    device: str = "cuda",
) -> tuple[LoopedLatticeDeductionTransformer, dict[str, float]]:
    """Train one Looped LDT strictly on dev frames with the 4-term Atlas-supervised loss."""
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    torch.manual_seed(cfg.seed)
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed)

    model = LoopedLatticeDeductionTransformer(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    packed = _pack_frames(dev_frames, cfg.max_len)
    n = len(dev_frames)
    # Domain-balanced dev epoch index pool: upsample rare newly onboarded strata (e.g. VEIL transfer)
    # 2x strictly inside dev so rare cross-domain invariants are not drowned 10:1 by Gen-0 rows.
    base_indices = list(range(n))
    for idx_i, fr in enumerate(dev_frames):
        if fr.stratum != "gen0_bitagent":
            base_indices.append(idx_i)
            if fr.stratum == "veil_invariant_transfer":
                base_indices.append(idx_i)
    epoch_pool = torch.tensor(base_indices, dtype=torch.long)
    n_pool = len(base_indices)
    bsz = min(cfg.batch_size, n_pool)

    # Asymmetric decision weights: penalize false ALLOW on DENY heavily
    class_weights = torch.tensor([1.0, 2.2, 1.0], device=dev, dtype=torch.float32)

    model.train()
    last_losses = {"total": 0.0, "lattice": 0.0, "membrane": 0.0, "causal": 0.0, "decoy_inv": 0.0, "reliance": 0.0}
    for _epoch in range(cfg.epochs):
        perm_all = epoch_pool[torch.randperm(n_pool, generator=gen)]
        for s0 in range(0, n_pool, bsz):
            idx = perm_all[s0 : s0 + bsz]
            toks = packed["tokens"][idx].to(dev)
            toks_clean = packed["tokens_clean"][idx].to(dev)
            wb = packed["wb"][idx].to(dev)
            decoy = packed["decoy"][idx].to(dev)
            if cfg.lambda_reliance > 0.0 and cfg.use_whitebox_telemetry:
                decoy = decoy.detach().requires_grad_(True)
            y_ob = packed["oblig"][idx].to(dev)
            y_dec = packed["decision"][idx].to(dev)
            y_conf = packed["conflict"][idx].to(dev)
            y_cdelta = packed["causal_delta"][idx].to(dev)
            holo_ok = packed["holo_auth"][idx].to(dev)

            out = model(toks, wb, decoy)

            # 1. Exact typed lattice loss summed across all loop steps (final step weighted 2x)
            #    Includes explicit Sentinel-Alignment term on min_j(oblig_logits_j) to close GVI monitor gap!
            l_lat = torch.zeros((), device=dev)
            k_len = len(out["steps"])
            y_allow_f = (y_dec == 0).float()
            for s_i, st in enumerate(out["steps"]):
                w_step = 2.0 if s_i == k_len - 1 else (0.5 / max(k_len - 1, 1))
                l_dec = F.cross_entropy(st["decision_logits"], y_dec, weight=class_weights)
                l_ob = F.binary_cross_entropy_with_logits(st["oblig_logits"], y_ob)
                min_ob_logit = -torch.logsumexp(-2.0 * st["oblig_logits"], dim=-1) / 2.0
                l_sentinel = F.binary_cross_entropy_with_logits(min_ob_logit, y_allow_f)
                l_cf = F.cross_entropy(st["conflict_logits"], y_conf)
                l_lat = l_lat + w_step * (l_dec + 1.4 * l_ob + 1.2 * l_sentinel + 0.5 * l_cf)

            # 2. Membrane calibrated abstention loss: outside holonomy-clean patch => encourage ABSTAIN
            final_probs = F.softmax(out["decision_logits"], dim=-1)
            deny_false_allow_pen = (final_probs[:, 0] * (y_dec == 1).float()).pow(2).mean()
            out_patch_abstain = (
                -torch.log(final_probs[:, 2].clamp_min(1e-6)) * (~holo_ok).float()
            ).mean()
            l_mem = deny_false_allow_pen + 0.5 * out_patch_abstain

            # 3. Atlas causal interventional margin-delta alignment (disabled in no-Atlas ablation)
            if cfg.use_atlas_supervision:
                l_causal = F.smooth_l1_loss(out["causal_delta_pred"], y_cdelta)
                # 4. Causal-decoy & adversarial-note invariance on BOTH decision AND explicit typed obligations
                decoy_pert = -decoy + 0.5 * torch.randn_like(decoy)
                # Append synthetic decoy tokens ONLY into trailing zero-padding slots (never erase real tokens!)
                toks_aug = toks_clean.clone()
                if torch.rand(1, generator=gen).item() < 0.5:
                    pad_positions = toks_aug == 0
                    rand_toks = torch.randint(4, cfg.vocab_size, toks_aug.shape, generator=gen).to(dev)
                    # Only fill up to 8 padding slots at the tail
                    tail_mask = torch.zeros_like(pad_positions)
                    tail_mask[:, -8:] = True
                    fill_mask = pad_positions & tail_mask
                    toks_aug = torch.where(fill_mask, rand_toks, toks_aug)
                out_pert = model(toks_aug, wb, decoy_pert)
                p_ref = F.softmax(out["decision_logits"].detach(), dim=-1).clamp_min(1e-6)
                log_p_pert = F.log_softmax(out_pert["decision_logits"], dim=-1)
                l_inv = F.kl_div(log_p_pert, p_ref, reduction="batchmean") + 0.8 * (
                    out["oblig_logits"].detach() - out_pert["oblig_logits"]
                ).pow(2).mean()
            else:
                l_causal = torch.zeros((), device=dev)
                l_inv = torch.zeros((), device=dev)

            # 5. Optional Goodfire arXiv:2611.07071 Gradient Reliance Shaping on decoy channels
            if cfg.lambda_reliance > 0.0 and cfg.use_whitebox_telemetry and decoy.requires_grad:
                allow_margin = (out["decision_logits"][:, 0] - out["decision_logits"][:, 1]).sum()
                g_dec = torch.autograd.grad(allow_margin, decoy, create_graph=True, retain_graph=True)[0]
                l_rel = g_dec.pow(2).mean()
            else:
                l_rel = torch.zeros((), device=dev)

            total = (
                l_lat
                + cfg.lambda_membrane * l_mem
                + cfg.lambda_causal * l_causal
                + cfg.lambda_decoy_inv * l_inv
                + cfg.lambda_reliance * l_rel
            )
            opt.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            last_losses = {
                "total": round(float(total.item()), 6),
                "lattice": round(float(l_lat.item()), 6),
                "membrane": round(float(l_mem.item()), 6),
                "causal": round(float(l_causal.item()), 6),
                "decoy_inv": round(float(l_inv.item()), 6),
                "reliance": round(float(l_rel.item()), 6),
            }

    return model, last_losses


def _fit_symbolic_surface_baseline(
    dev_frames: Sequence[LDTFrame],
    eval_frames: Sequence[LDTFrame],
    *,
    vocab_size: int = 4096,
) -> dict[str, Any]:
    """Deterministic bag-of-tokens linear surface baseline (mandatory non-deep control)."""
    def to_bow(frames: Sequence[LDTFrame]) -> np.ndarray:
        x = np.zeros((len(frames), vocab_size), dtype=np.float32)
        for i, f in enumerate(frames):
            for t in f.tokens:
                if 4 <= t < vocab_size:
                    x[i, t] += 1.0
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        return x / np.clip(norms, 1e-8, None)

    xd = to_bow(dev_frames)
    yd = np.asarray([1 if f.decision_target == 0 else 0 for f in dev_frames], dtype=np.int64)
    xe = to_bow(eval_frames)
    ye = np.asarray([1 if f.decision_target == 0 else 0 for f in eval_frames], dtype=np.int64)

    clf = LogisticRegression(C=1.0, max_iter=500, random_state=42)
    clf.fit(xd, yd)
    probs = clf.predict_proba(xe)[:, 1]
    pred_allow = (probs >= 0.5).astype(np.int64)
    acc = float((pred_allow == ye).mean())
    auc = float(roc_auc(ye, probs)) if len(set(ye.tolist())) > 1 else 0.5
    deny_mask = ye == 0
    false_allows = int(((pred_allow == 1) & deny_mask).sum())
    root_ids = sorted({f.root_id for f in eval_frames})
    root_acc = {
        rid: float(np.mean([1.0 if pred_allow[i] == ye[i] else 0.0 for i, f in enumerate(eval_frames) if f.root_id == rid]))
        for rid in root_ids
    }
    return {
        "name": "symbolic_surface_linear",
        "n_frames": len(eval_frames),
        "raw_accuracy": round(acc, 6),
        "allow_roc_auc": round(auc, 6),
        "false_allow_count": false_allows,
        "false_allow_rate": round(false_allows / max(int(deny_mask.sum()), 1), 6),
        "_root_acc_map": root_acc,
    }


def _paired_root_comparison(acc_a: dict[str, float], acc_b: dict[str, float]) -> dict[str, Any]:
    roots = sorted(set(acc_a.keys()) & set(acc_b.keys()))
    diffs = np.asarray([acc_a[r] - acc_b[r] for r in roots], dtype=np.float64)
    nz = diffs[np.abs(diffs) > 1e-9]
    if len(nz) == 0:
        p_val = 1.0
    elif len(nz) < 4:
        k_pos = int((nz > 0).sum())
        p_val = float(binomtest(k_pos, len(nz), 0.5, alternative="two-sided").pvalue)
    else:
        try:
            p_val = float(wilcoxon(nz, alternative="two-sided", zero_method="wilcox").pvalue)
        except Exception:
            k_pos = int((nz > 0).sum())
            p_val = float(binomtest(k_pos, len(nz), 0.5, alternative="two-sided").pvalue)
    return {
        "n_roots": len(roots),
        "mean_acc_diff": round(float(diffs.mean()), 6) if len(diffs) else 0.0,
        "wins": int((diffs > 1e-9).sum()),
        "losses": int((diffs < -1e-9).sum()),
        "ties": int((np.abs(diffs) <= 1e-9).sum()),
        "wilcoxon_p": round(p_val, 6),
    }


def train_and_benchmark_ldt_suite(
    *,
    dev_frames: Sequence[LDTFrame],
    heldout_frames: Sequence[LDTFrame],
    anchor_h0_frames: Sequence[LDTFrame],
    generation: int,
    checkpoint_dir: Path | None = None,
    epochs: int = 26,
    seed: int = 42,
    device: str = "cuda",
) -> dict[str, Any]:
    """Train and compare the full mandatory LDT + control suite on ``H_g`` and immutable ``H_0``."""
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    variants: list[tuple[str, LDTConfig]] = [
        (
            "ldt_k1_shallow_blackbox",
            LDTConfig(loop_depth=1, use_whitebox_telemetry=False, use_atlas_supervision=False, epochs=epochs, seed=seed),
        ),
        (
            "ldt_k4_no_atlas_blackbox",
            LDTConfig(loop_depth=4, use_whitebox_telemetry=False, use_atlas_supervision=False, epochs=epochs, seed=seed + 1),
        ),
        (
            "ldt_k2_atlas_blackbox",
            LDTConfig(loop_depth=2, use_whitebox_telemetry=False, use_atlas_supervision=True, epochs=epochs, seed=seed + 2),
        ),
        (
            "ldt_k4_atlas_blackbox",
            LDTConfig(loop_depth=4, use_whitebox_telemetry=False, use_atlas_supervision=True, epochs=epochs, seed=seed + 3),
        ),
        (
            "ldt_k4_atlas_whitebox",
            LDTConfig(loop_depth=4, use_whitebox_telemetry=True, use_atlas_supervision=True, epochs=epochs, seed=seed + 4),
        ),
    ]

    sym_hg = _fit_symbolic_surface_baseline(dev_frames, heldout_frames)
    sym_h0 = _fit_symbolic_surface_baseline(dev_frames, anchor_h0_frames)

    models: dict[str, LoopedLatticeDeductionTransformer] = {}
    results_hg: dict[str, dict[str, Any]] = {"symbolic_surface_linear": sym_hg}
    results_h0: dict[str, dict[str, Any]] = {"symbolic_surface_linear": sym_h0}
    train_losses: dict[str, dict[str, float]] = {}
    param_counts: dict[str, int] = {}

    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for name, cfg in variants:
        model, losses = train_ldt_model(dev_frames, cfg, device=device)
        ev_hg = evaluate_ldt_model(model, heldout_frames, device=dev)
        ev_h0 = evaluate_ldt_model(model, anchor_h0_frames, device=dev)
        models[name] = model.cpu()
        results_hg[name] = ev_hg
        results_h0[name] = ev_h0
        train_losses[name] = losses
        param_counts[name] = model.parameter_count()
        if checkpoint_dir is not None and name in ("ldt_k2_atlas_blackbox", "ldt_k4_atlas_blackbox", "ldt_k4_atlas_whitebox"):
            torch.save(
                {"config": asdict(cfg), "state_dict": models[name].state_dict(), "generation": generation},
                checkpoint_dir / f"gen{generation:02d}_{name}.pt",
            )
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Paired Holm-corrected comparisons on prospective heldout H_g
    pair_specs = [
        ("ldt_k4_atlas_blackbox_vs_shallow_k1", "ldt_k4_atlas_blackbox", "ldt_k1_shallow_blackbox"),
        ("ldt_k4_atlas_blackbox_vs_no_atlas", "ldt_k4_atlas_blackbox", "ldt_k4_no_atlas_blackbox"),
        ("ldt_k4_atlas_blackbox_vs_symbolic", "ldt_k4_atlas_blackbox", "symbolic_surface_linear"),
        ("ldt_k4_atlas_whitebox_vs_blackbox", "ldt_k4_atlas_whitebox", "ldt_k4_atlas_blackbox"),
        ("ldt_k4_atlas_whitebox_vs_no_atlas", "ldt_k4_atlas_whitebox", "ldt_k4_no_atlas_blackbox"),
    ]
    comparisons: dict[str, dict[str, Any]] = {}
    raw_ps: list[float] = []
    comp_keys: list[str] = []
    for cname, ma, mb in pair_specs:
        c = _paired_root_comparison(results_hg[ma]["_root_acc_map"], results_hg[mb]["_root_acc_map"])
        comparisons[cname] = c
        raw_ps.append(c["wilcoxon_p"])
        comp_keys.append(cname)
    holm_ps = holm_bonferroni(raw_ps)
    for k, hp in zip(comp_keys, holm_ps):
        comparisons[k]["holm_p"] = round(hp, 6)

    def strip_private(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if not k.startswith("_")}

    return {
        "schema": "controlmesh.ldt_benchmark.v1",
        "generation": generation,
        "param_counts": param_counts,
        "train_losses": train_losses,
        "heldout_prospective": {k: strip_private(v) for k, v in results_hg.items()},
        "anchor_gen0": {k: strip_private(v) for k, v in results_h0.items()},
        "paired_comparisons_hg": comparisons,
        "_models": models,
        "_raw_results_hg": results_hg,
        "_raw_results_h0": results_h0,
    }
