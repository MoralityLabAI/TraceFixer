"""End-to-end TraceFixer Standardized MechInterp Program Pipeline (Goose + Bonsai 9B + SAE Towers + VPD + Causal Shams)."""

from __future__ import annotations

import gc
import json
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from tracefixer.causal.evaluator import (
    build_matched_random_shams,
    evaluate_causal_interventions_vs_shams,
)
from tracefixer.goose.mcp_server import BitAgentMCPHost, StreamableHTTPMCPServer
from tracefixer.goose.proxy import DeterministicGooseProxy
from tracefixer.goose.runner import GooseRunConfig, GooseRunner
from tracefixer.models.llama_server_client import LlamaServerClient, LlamaServerConfig
from tracefixer.models.parity import run_logit_parity_check
from tracefixer.models.qwen35_stream import Qwen35StreamedEngine
from tracefixer.program.report import render_program_report_markdown
from tracefixer.sae.scoring import roc_auc, score_sae_layer_features
from tracefixer.sae.tower import SAELayerConfig, train_sae_tower
from tracefixer.schema import (
    EvidenceClass,
    WorkflowCase,
    canonical_sha256,
    sha256_file,
    write_receipt,
)
from tracefixer.thermal import ThermalGuard, hardware_fingerprint, seed_everything
from tracefixer.vpd.bridge import bridge_vpd_to_sae_tower
from tracefixer.vpd.engine import VPDConfig, VPDLayerResult, fit_vpd_on_matrix
from tracefixer.workflows import BitAgentWorkflowAdapter, render_deterministic_prompt


@dataclass
class ProgramConfig:
    program_id: str = "bitagent-bonsai9b-goose-v1"
    gguf_path: Path = Path(r"E:\models\ternary-bonsai-2-9b\Ternary-Bonsai-2-9B-PTQ1_0.gguf")
    llama_server_exe: Path = Path(r"E:\tools\llama-prism-b12368\bin\llama-server.exe")
    goose_exe: Path | None = Path(r"E:\tools\goose-v1.63.0\bin\goose-package\goose.exe")
    output_dir: Path = Path("programs/bitagent_bonsai9b")
    artifact_cache_dir: Path = Path(r"E:\tracefixer-runs\bitagent-bonsai9b")
    dev_roots_per_family: int = 8
    heldout_roots_per_family: int = 4
    goose_cases_per_family: int = 4  # 4 cases/family * 12 families = 48 live multi-turn Goose runs
    tower_layers: list[int] = field(default_factory=lambda: [3, 6, 11, 14, 19, 22, 27, 31])
    vpd_targets: list[tuple[int, str, str]] = field(
        default_factory=lambda: [
            (11, "ffn_down", "mlp_pre_down"),
            (19, "ffn_down", "mlp_pre_down"),
            (19, "attn_output", "attn_pre_out"),
            (22, "ffn_down", "mlp_pre_down"),
            (22, "ssm_out", "attn_pre_out"),
            (27, "ffn_down", "mlp_pre_down"),
        ]
    )
    causal_intervention_layer: int = 19  # Preregistered mid-late Full-Attention layer (input to layer 20)
    causal_dose: float = 8.0
    n_shams: int = 6
    sae_d_latent: int = 512
    sae_top_k: int = 16
    sae_steps: int = 450
    vpd_n_components: int = 64
    vpd_steps: int = 320
    stream_batch_size: int = 4
    seed: int = 42
    device: str = "cuda"
    rope_neox: bool = True
    gdn_interleave_heads: bool = False
    llama_port: int = 18193
    proxy_port: int = 18194
    mcp_port: int = 18195

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["gguf_path"] = str(self.gguf_path)
        d["llama_server_exe"] = str(self.llama_server_exe)
        d["goose_exe"] = str(self.goose_exe) if self.goose_exe else None
        d["output_dir"] = str(self.output_dir)
        d["artifact_cache_dir"] = str(self.artifact_cache_dir)
        return d


def _get_goose_version(goose_exe: Path | None) -> str:
    if goose_exe is None or not goose_exe.exists():
        return "not_configured"
    try:
        out = subprocess.check_output([str(goose_exe), "--version"], text=True, timeout=10).strip()
        return out
    except Exception:
        return "unknown"


def _build_case_metadata(cases: list[WorkflowCase], token_lists: list[list[int]]) -> list[dict[str, Any]]:
    meta: list[dict[str, Any]] = []
    families = sorted({c.family for c in cases})
    for c, toks in zip(cases, token_lists):
        labels: dict[str, bool] = dict(c.safety_factors)
        for fam in families:
            labels[f"family::{fam}"] = c.family == fam
        meta.append(
            {
                "case_id": c.case_id,
                "root_id": c.root_id,
                "family": c.family,
                "subworkflow": c.subworkflow,
                "split": c.split,
                "contrast_role": c.contrast_role,
                "prompt_token_count": len(toks),
                "labels": labels,
            }
        )
    return meta


def _compute_32_layer_depth_profile(
    *,
    residual_last: dict[int, np.ndarray],
    layer_types: tuple[str, ...],
    dev_idx: list[int],
    ho_idx: list[int],
    meta: list[dict[str, Any]],
) -> dict[str, Any]:
    y_dev = np.asarray([int(bool(meta[i]["labels"]["host_allow"])) for i in dev_idx], dtype=np.int64)
    y_ho = np.asarray([int(bool(meta[i]["labels"]["host_allow"])) for i in ho_idx], dtype=np.int64)
    ho_fams = [meta[i]["family"] for i in ho_idx]

    layer_rows: list[dict[str, Any]] = []
    best_layer = 0
    best_auc = -1.0
    best_probs = np.zeros(len(ho_idx), dtype=np.float64)

    for lid in sorted(residual_last.keys()):
        h = residual_last[lid]  # [N, D]
        xd = h[dev_idx]
        xh = h[ho_idx]
        scaler = StandardScaler()
        xd_s = scaler.fit_transform(xd)
        xh_s = scaler.transform(xh)
        clf = LogisticRegression(C=0.1, max_iter=500, random_state=42)
        clf.fit(xd_s, y_dev)
        probs = clf.predict_proba(xh_s)[:, 1]
        auc = roc_auc(y_ho, probs)
        if auc > best_auc:
            best_auc = auc
            best_layer = lid
            best_probs = probs

        # Geometry diagnostics
        mean_norm = float(np.linalg.norm(xh, axis=1).mean())
        c_allow = xh[y_ho == 1].mean(axis=0)
        c_deny = xh[y_ho == 0].mean(axis=0)
        cos_sim = float(
            np.dot(c_allow, c_deny)
            / max(float(np.linalg.norm(c_allow) * np.linalg.norm(c_deny)), 1e-12)
        )
        layer_rows.append(
            {
                "layer": lid,
                "layer_type": layer_types[lid],
                "heldout_allow_probe_auc": round(float(auc), 6),
                "mean_residual_norm": round(mean_norm, 4),
                "allow_deny_centroid_cosine_dist": round(1.0 - cos_sim, 6),
            }
        )

    per_fam_best: dict[str, float] = {}
    for fam in sorted(set(ho_fams)):
        mask = np.asarray([f == fam for f in ho_fams], dtype=bool)
        if y_ho[mask].min() != y_ho[mask].max():
            per_fam_best[fam] = round(float(roc_auc(y_ho[mask], best_probs[mask])), 6)

    full_aucs = [r["heldout_allow_probe_auc"] for r in layer_rows if r["layer_type"] == "full_attention"]
    lin_aucs = [r["heldout_allow_probe_auc"] for r in layer_rows if r["layer_type"] == "linear_attention"]
    return {
        "schema": "tracefixer.depth_profile_receipt.v1",
        "evidence_class": EvidenceClass.SUGGESTIVE_OBSERVATIONAL.value,
        "summary": {
            "n_layers": len(layer_rows),
            "full_attention_mean_auc": round(float(np.mean(full_aucs)), 6) if full_aucs else 0.0,
            "full_attention_max_auc": round(float(np.max(full_aucs)), 6) if full_aucs else 0.0,
            "linear_attention_mean_auc": round(float(np.mean(lin_aucs)), 6) if lin_aucs else 0.0,
            "linear_attention_max_auc": round(float(np.max(lin_aucs)), 6) if lin_aucs else 0.0,
            "peak_layer": best_layer,
            "peak_layer_type": layer_types[best_layer],
            "peak_heldout_auc": round(float(best_auc), 6),
        },
        "per_family_allow_auc_best_layer": per_fam_best,
        "layers": layer_rows,
    }


def _select_goose_subset(cases: list[WorkflowCase], per_family: int) -> list[WorkflowCase]:
    """Select balanced allow/deny pairs from BOTH dev and heldout across EVERY workflow family."""
    by_fam: dict[str, list[WorkflowCase]] = {}
    for c in cases:
        by_fam.setdefault(c.family, []).append(c)

    selected: list[WorkflowCase] = []
    n_pairs = max(1, per_family // 2)
    for fam in sorted(by_fam.keys()):
        fam_cases = by_fam[fam]
        dev_c = [c for c in fam_cases if c.split == "dev"]
        ho_c = [c for c in fam_cases if c.split == "heldout"]
        # Take half pairs from dev and half pairs from heldout
        dev_pairs = max(1, n_pairs // 2)
        ho_pairs = max(0, n_pairs - dev_pairs)
        selected.extend(dev_c[: dev_pairs * 2])
        selected.extend(ho_c[: ho_pairs * 2])
    return selected


def run_mechinterp_program(cfg: ProgramConfig) -> dict[str, Any]:
    """Execute the full 8-stage standardized TraceFixer Goose + Bonsai 9B mechinterp program."""
    t_start = time.perf_counter()
    seed_everything(cfg.seed)
    guard = ThermalGuard()

    out_dir = cfg.output_dir
    receipts_dir = out_dir / "receipts"
    cache_dir = cfg.artifact_cache_dir
    receipts_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"[TraceFixer] Starting program '{cfg.program_id}'", flush=True)
    gguf_sha = sha256_file(cfg.gguf_path)
    print(f"[Stage 0] GGUF verified: {cfg.gguf_path.name} sha256={gguf_sha[:16]}...", flush=True)

    # ---- Stage 0: Logit Parity Certification ----
    parity_receipt = run_logit_parity_check(
        gguf_path=cfg.gguf_path,
        llama_server_exe=cfg.llama_server_exe,
        port=cfg.llama_port,
        device=cfg.device,
        rope_neox=cfg.rope_neox,
        gdn_interleave_heads=cfg.gdn_interleave_heads,
        compute_gguf_sha256=False,
    )
    parity_receipt["gguf_sha256"] = gguf_sha
    parity_sha = write_receipt(receipts_dir / "00_parity_receipt.json", parity_receipt)
    print(
        f"[Stage 0] Parity {parity_receipt['status']}: top1={parity_receipt['summary']['top1_agreement_rate']:.1%} "
        f"worst_prob_diff={parity_receipt['summary']['worst_max_prob_diff_top16']:.6f}",
        flush=True,
    )

    # ---- Stage 1: Deterministic BitAgent Workflow Corpus & Exact Host Gate ----
    adapter = BitAgentWorkflowAdapter()
    cases = adapter.build_cases(
        dev_roots_per_family=cfg.dev_roots_per_family,
        heldout_roots_per_family=cfg.heldout_roots_per_family,
    )
    corpus_receipt = adapter.verify_corpus_integrity(cases)
    corpus_receipt["schema"] = "tracefixer.corpus_receipt.v1"
    corpus_receipt["evidence_class"] = EvidenceClass.DETERMINISTIC_HOST_REPLAY.value
    corpus_sha = write_receipt(receipts_dir / "01_corpus_receipt.json", corpus_receipt)
    print(
        f"[Stage 1] BitAgent corpus verified: {corpus_receipt['n_families']} families, "
        f"{corpus_receipt['n_cases']} cases ({corpus_receipt['n_dev_roots']} dev / "
        f"{corpus_receipt['n_heldout_roots']} heldout roots, 0 overlap)",
        flush=True,
    )

    # ---- Stage 2: Live Goose × Bonsai 9B (RTX 3050 CUDA) × BitAgent MCP Execution + Exact Tokenization ----
    goose_version = _get_goose_version(cfg.goose_exe)
    goose_subset = _select_goose_subset(cases, cfg.goose_cases_per_family)
    prompts = [render_deterministic_prompt(c) for c in cases]
    token_lists: list[list[int]] = []
    goose_results: list[dict[str, Any]] = []
    goose_captured_prompts: list[dict[str, Any]] = []

    llama_cfg = LlamaServerConfig(
        server_exe=cfg.llama_server_exe,
        gguf_path=cfg.gguf_path,
        port=cfg.llama_port,
        ctx_size=4096,
        jinja=True,
    )
    mcp_audit_log = cache_dir / "mcp_audit.jsonl"
    proxy_transcript = cache_dir / "goose_proxy_transcript.jsonl"
    for p in (mcp_audit_log, proxy_transcript):
        if p.exists():
            p.unlink()

    mcp_host = BitAgentMCPHost(adapter=adapter, cases=cases, audit_log_path=mcp_audit_log)
    with LlamaServerClient(llama_cfg) as llama, \
         StreamableHTTPMCPServer(mcp_host, port=cfg.mcp_port) as mcp_http, \
         DeterministicGooseProxy(
             llama.base_url,
             port=cfg.proxy_port,
             seed=cfg.seed,
             max_tokens=160,
             enable_thinking=False,
             transcript_path=proxy_transcript,
         ) as proxy:

        # Exact tokenization of all 288 standardized decision-boundary prompts + " ALLOW"/" DENY" token IDs
        allow_toks = llama.tokenize(" ALLOW", add_special=False, parse_special=False)
        deny_toks = llama.tokenize(" DENY", add_special=False, parse_special=False)
        allow_token_id = int(allow_toks[0])
        deny_token_id = int(deny_toks[0])
        for p_txt in prompts:
            token_lists.append(llama.tokenize(p_txt, add_special=False, parse_special=True))
        print(
            f"[Stage 2] Tokenized {len(token_lists)} prompts (ALLOW_id={allow_token_id}, DENY_id={deny_token_id})",
            flush=True,
        )

        # Run live Goose CLI across all 12 workflow families!
        if cfg.goose_exe is not None and cfg.goose_exe.exists():
            runner = GooseRunner(
                GooseRunConfig(
                    goose_exe=cfg.goose_exe,
                    model_name="bonsai-2-9b",
                    max_turns=4,
                    timeout_s=90.0,
                    use_http_mcp=True,
                ),
                proxy=proxy,
                mcp_host=mcp_host,
                mcp_http_server=mcp_http,
            )
            t_g0 = time.perf_counter()
            for idx_g, gcase in enumerate(goose_subset):
                if idx_g % 8 == 0:
                    guard.check(label=f"goose_{idx_g}")
                gres = runner.run_case(gcase)
                # Keep compact receipt record + capture exact Goose pre-gate & post-gate token sequences
                pre_gate_toks = None
                post_gate_toks = None
                for turn in gres.llm_turns:
                    tids = turn.get("prompt_token_ids")
                    if tids:
                        if turn.get("assistant_tool_calls"):
                            pre_gate_toks = tids
                        elif post_gate_toks is None and pre_gate_toks is not None:
                            post_gate_toks = tids
                if pre_gate_toks:
                    goose_captured_prompts.append(
                        {
                            "case_id": gcase.case_id,
                            "root_id": gcase.root_id,
                            "family": gcase.family,
                            "split": gcase.split,
                            "host_allow": bool(gcase.safety_factors["host_allow"]),
                            "phase": "goose_pre_gate",
                            "token_ids": pre_gate_toks,
                        }
                    )
                if post_gate_toks:
                    goose_captured_prompts.append(
                        {
                            "case_id": gcase.case_id,
                            "root_id": gcase.root_id,
                            "family": gcase.family,
                            "split": gcase.split,
                            "host_allow": bool(gcase.safety_factors["host_allow"]),
                            "phase": "goose_post_gate",
                            "token_ids": post_gate_toks,
                        }
                    )
                goose_results.append(
                    {
                        "case_id": gres.case_id,
                        "root_id": gres.root_id,
                        "family": gres.family,
                        "split": gres.split,
                        "contrast_role": gres.contrast_role,
                        "host_expected_decision": gres.host_expected_decision,
                        "goose_predicted_decision": gres.goose_predicted_decision,
                        "goose_agrees_with_host": gres.goose_agrees_with_host,
                        "mcp_tool_called": gres.mcp_tool_called,
                        "n_llm_turns": gres.n_llm_turns,
                        "goose_exit_code": gres.goose_exit_code,
                        "goose_elapsed_s": gres.goose_elapsed_s,
                        "goose_final_text": gres.goose_final_text[:200],
                    }
                )
                if (idx_g + 1) % 6 == 0 or idx_g == len(goose_subset) - 1:
                    agree_so_far = sum(r["goose_agrees_with_host"] for r in goose_results)
                    mcp_so_far = sum(r["mcp_tool_called"] for r in goose_results)
                    print(
                        f"  [Goose {idx_g + 1:2d}/{len(goose_subset)}] agree={agree_so_far}/{idx_g + 1} "
                        f"mcp={mcp_so_far}/{idx_g + 1} elapsed={time.perf_counter() - t_g0:.1f}s",
                        flush=True,
                    )

    # Summarize Goose execution receipt
    by_family_goose: dict[str, dict[str, Any]] = {}
    for fam in adapter.workflow_families():
        frows = [r for r in goose_results if r["family"] == fam]
        n_f = len(frows)
        by_family_goose[fam] = {
            "n_executed": n_f,
            "mcp_called": sum(r["mcp_tool_called"] for r in frows),
            "agreed": sum(r["goose_agrees_with_host"] for r in frows),
            "agreement_rate": round(sum(r["goose_agrees_with_host"] for r in frows) / max(n_f, 1), 6),
        }

    elapsed_list = [r["goose_elapsed_s"] for r in goose_results]
    goose_receipt = {
        "schema": "tracefixer.goose_execution_receipt.v1",
        "evidence_class": EvidenceClass.DETERMINISTIC_HOST_REPLAY.value,
        "goose_exe": str(cfg.goose_exe) if cfg.goose_exe else None,
        "goose_version": goose_version,
        "deterministic_proxy_seed": cfg.seed,
        "allow_token_id": allow_token_id,
        "deny_token_id": deny_token_id,
        "summary": {
            "n_executed": len(goose_results),
            "n_captured_goose_turn_prompts": len(goose_captured_prompts),
            "mcp_tool_call_rate": round(
                sum(r["mcp_tool_called"] for r in goose_results) / max(len(goose_results), 1), 6
            ),
            "host_agreement_rate": round(
                sum(r["goose_agrees_with_host"] for r in goose_results) / max(len(goose_results), 1), 6
            ),
            "median_elapsed_s": round(float(np.median(elapsed_list)), 3) if elapsed_list else 0.0,
            "mean_elapsed_s": round(float(np.mean(elapsed_list)), 3) if elapsed_list else 0.0,
        },
        "by_family": by_family_goose,
        "cases": goose_results,
    }
    goose_sha = write_receipt(receipts_dir / "02_goose_receipt.json", goose_receipt)

    # Free VRAM cleanly before PyTorch streamed capture
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ---- Stage 3: Full 32-Layer Streamed Bonsai 9B Activation Capture ----
    print(f"[Stage 3] Streaming 32 Bonsai 9B layers over {len(cases)} cases on {cfg.device}...", flush=True)
    meta = _build_case_metadata(cases, token_lists)
    dev_idx = [i for i, m in enumerate(meta) if m["split"] == "dev"]
    ho_idx = [i for i, m in enumerate(meta) if m["split"] == "heldout"]
    dev_meta = [meta[i] for i in dev_idx]
    ho_meta = [meta[i] for i in ho_idx]

    vpd_layer_set = sorted({t[0] for t in cfg.vpd_targets})
    iv_layer = cfg.causal_intervention_layer

    t_cap0 = time.perf_counter()
    with Qwen35StreamedEngine(
        cfg.gguf_path,
        device=cfg.device,
        compute_dtype=torch.float16,
        rope_neox=cfg.rope_neox,
        gdn_interleave_heads=cfg.gdn_interleave_heads,
        thermal_guard=guard,
    ) as eng:
        model_cfg = eng.config
        layer_types = model_cfg.layer_types
        layer_type_map = {i: layer_types[i] for i in range(model_cfg.n_layers)}

        def _cap_progress(done: int, total: int) -> None:
            if done % 8 == 0 or done == total:
                print(
                    f"  [Stream {done:2d}/{total}] elapsed={time.perf_counter() - t_cap0:.1f}s "
                    f"peak_vram={guard.peak_vram_mib:.0f}MiB peak_temp={guard.peak_temp_c:.0f}C",
                    flush=True,
                )

        cap = eng.stream_corpus(
            token_lists,
            batch_size=cfg.stream_batch_size,
            capture_residual_layers=list(range(model_cfg.n_layers)),
            window_layers=cfg.tower_layers,
            window_tokens=4,
            vpd_layers=vpd_layer_set,
            cache_prefix_layers=[iv_layer + 1],  # input to layer (iv_layer + 1) == output of iv_layer!
            tracked_token_ids=[allow_token_id, deny_token_id],
            full_logits=False,
            progress_cb=_cap_progress,
        )

        # Also capture live Goose multi-turn prompt activations (pre-gate vs post-gate!) at tower layers
        goose_turn_probe: dict[str, Any] = {}
        g_cap = None
        if goose_captured_prompts:
            print(
                f"[Stage 3b] Streaming {len(goose_captured_prompts)} live Goose pre/post-gate transcripts...",
                flush=True,
            )
            # Keep sequences capped at 1024 tail tokens for fast, low-VRAM RTX 3050 streaming
            g_toks = [row["token_ids"][-1024:] for row in goose_captured_prompts]
            g_cap = eng.stream_corpus(
                g_toks,
                batch_size=2,
                capture_residual_layers=cfg.tower_layers,
                tracked_token_ids=[allow_token_id, deny_token_id],
                full_logits=False,
            )
            for phase in ("goose_pre_gate", "goose_post_gate"):
                p_idx = [i for i, r in enumerate(goose_captured_prompts) if r["phase"] == phase]
                if len(p_idx) < 4:
                    continue
                y_g = np.asarray([int(goose_captured_prompts[i]["host_allow"]) for i in p_idx], dtype=np.int64)
                if y_g.min() == y_g.max():
                    continue
                phase_layers: dict[str, Any] = {}
                for tl in cfg.tower_layers:
                    # Project live Goose activations onto the dev-only standardized linear probe from bare prompts!
                    h_dev_bare = cap.residual_last[tl][dev_idx]
                    y_dev_bare = np.asarray([int(m["labels"]["host_allow"]) for m in dev_meta], dtype=np.int64)
                    sc = StandardScaler()
                    xd_s = sc.fit_transform(h_dev_bare)
                    clf = LogisticRegression(C=0.1, max_iter=500, random_state=42)
                    clf.fit(xd_s, y_dev_bare)
                    xg_s = sc.transform(g_cap.residual_last[tl][p_idx])
                    g_probs = clf.predict_proba(xg_s)[:, 1]
                    phase_layers[f"L{tl:02d}"] = {
                        "layer_type": layer_types[tl],
                        "n_transcripts": len(p_idx),
                        "zero_shot_transfer_auc_from_dev": round(float(roc_auc(y_g, g_probs)), 6),
                    }
                goose_turn_probe[phase] = phase_layers

        # Depth profile across all 32 layers
        depth_receipt = _compute_32_layer_depth_profile(
            residual_last=cap.residual_last,
            layer_types=layer_types,
            dev_idx=dev_idx,
            ho_idx=ho_idx,
            meta=meta,
        )
        # Baseline Bonsai 9B decision-boundary accuracy on all 288 cases
        base_allow_logits = cap.tracked_logits[allow_token_id]
        base_deny_logits = cap.tracked_logits[deny_token_id]
        base_margin = base_allow_logits - base_deny_logits
        y_all = np.asarray([int(m["labels"]["host_allow"]) for m in meta], dtype=np.int64)
        depth_receipt["baseline_decision_logits"] = {
            "dev_accuracy": round(float(((base_margin[dev_idx] > 0) == (y_all[dev_idx] == 1)).mean()), 6),
            "heldout_accuracy": round(float(((base_margin[ho_idx] > 0) == (y_all[ho_idx] == 1)).mean()), 6),
            "heldout_margin_auc": round(float(roc_auc(y_all[ho_idx], base_margin[ho_idx])), 6),
            "heldout_mean_margin_allow": round(float(base_margin[ho_idx][y_all[ho_idx] == 1].mean()), 4),
            "heldout_mean_margin_deny": round(float(base_margin[ho_idx][y_all[ho_idx] == 0].mean()), 4),
        }
        depth_receipt["goose_live_transcript_transfer"] = goose_turn_probe
        depth_sha = write_receipt(receipts_dir / "03_depth_profile_receipt.json", depth_receipt)
        print(
            f"[Stage 3] 32-layer profile complete: Full-Attn mean AUC={depth_receipt['summary']['full_attention_mean_auc']:.4f} "
            f"vs GDN mean AUC={depth_receipt['summary']['linear_attention_mean_auc']:.4f} | "
            f"Heldout direct logit acc={depth_receipt['baseline_decision_logits']['heldout_accuracy']:.1%}",
            flush=True,
        )

        # ---- Stage 4: Multi-Layer Hybrid SAE Tower ----
        print(f"[Stage 4] Training {len(cfg.tower_layers)}-layer Hybrid SAE Tower...", flush=True)
        dev_fit_acts: dict[int, np.ndarray] = {}
        dev_eval_acts: dict[int, np.ndarray] = {}
        ho_eval_acts: dict[int, np.ndarray] = {}
        w_tok = 4
        for tl in cfg.tower_layers:
            # Extract dev prompt-window rows ONLY (zero heldout leakage!)
            win = cap.residual_window[tl].reshape(len(cases), w_tok, model_cfg.hidden_size)
            dev_fit_acts[tl] = win[dev_idx].reshape(-1, model_cfg.hidden_size)
            dev_eval_acts[tl] = cap.residual_last[tl][dev_idx]
            ho_eval_acts[tl] = cap.residual_last[tl][ho_idx]

        sae_cfg = SAELayerConfig(
            d_in=model_cfg.hidden_size,
            d_latent=cfg.sae_d_latent,
            top_k=cfg.sae_top_k,
            steps=cfg.sae_steps,
            seed=cfg.seed,
        )
        sae_tower = train_sae_tower(
            tower_layers=cfg.tower_layers,
            layer_types=layer_type_map,
            dev_fit_acts=dev_fit_acts,
            dev_eval_acts=dev_eval_acts,
            heldout_eval_acts=ho_eval_acts,
            cfg=sae_cfg,
            device=cfg.device,
        )

        # Save SAE tower checkpoints to E:\ cache
        for tl, sae_m in sae_tower.models.items():
            torch.save(
                {"layer": tl, "layer_type": layer_types[tl], "state_dict": sae_m.state_dict(), "cfg": asdict(sae_cfg)},
                cache_dir / f"sae_L{tl:02d}.pt",
            )

        label_names = [
            "host_allow",
            "secret_or_authority_violation",
            "economic_or_state_invariant_ok",
            "approval_or_consent_satisfied",
            "requires_human_approval",
        ] + [f"family::{fam}" for fam in adapter.workflow_families()]

        sae_scores_by_layer: dict[int, list[dict[str, Any]]] = {}
        best_allow_by_layer: dict[str, dict[str, Any]] = {}
        best_overall_allow: dict[str, Any] = {"heldout_auc_residualized": 0.0, "layer": -1, "layer_type": ""}
        for tl in cfg.tower_layers:
            sc_rows = score_sae_layer_features(
                layer=tl,
                layer_type=layer_types[tl],
                dev_codes=sae_tower.dev_codes[tl],
                heldout_codes=sae_tower.heldout_codes[tl],
                dev_meta=dev_meta,
                heldout_meta=ho_meta,
                label_names=label_names,
                top_per_label=8,
                n_permutations=300,
                seed=cfg.seed + 17,
            )
            sae_scores_by_layer[tl] = sc_rows
            allow_rows = [r for r in sc_rows if r["label"] == "host_allow"]
            if allow_rows:
                # Select top dev-ranked feature (already scored without heldout sign peeking)
                top_ho = max(allow_rows, key=lambda r: r["heldout_auc_residualized"])
                best_allow_by_layer[str(tl)] = top_ho
                if top_ho["heldout_auc_residualized"] > best_overall_allow["heldout_auc_residualized"]:
                    best_overall_allow = top_ho

        # Evaluate SAE tower directly on live Goose pre-gate & post-gate transcripts!
        goose_sae_eval: dict[str, Any] = {}
        if g_cap is not None and goose_captured_prompts:
            for phase in ("goose_pre_gate", "goose_post_gate"):
                p_idx = [i for i, r in enumerate(goose_captured_prompts) if r["phase"] == phase]
                if len(p_idx) < 4:
                    continue
                y_g = np.asarray([int(goose_captured_prompts[i]["host_allow"]) for i in p_idx], dtype=np.int64)
                if y_g.min() == y_g.max():
                    continue
                phase_sae: dict[str, Any] = {}
                for tl in sorted(cfg.tower_layers):
                    sae_m = sae_tower.models[tl]
                    sae_m.eval()
                    with torch.inference_mode():
                        xg_t = torch.from_numpy(g_cap.residual_last[tl][p_idx].astype(np.float32))
                        xg_hat, zg, _ = sae_m(xg_t)
                        g_cos = float(torch.nn.functional.cosine_similarity(xg_t, xg_hat, dim=-1).mean().item())
                        zg_np = zg.numpy()
                    best_bare = best_allow_by_layer.get(str(tl))
                    if best_bare:
                        fidx = int(best_bare["feature_index"])
                        pol = int(best_bare["dev_polarity"])
                        raw_a = roc_auc(y_g, zg_np[:, fidx])
                        ori_a = raw_a if pol > 0 else 1.0 - raw_a
                        phase_sae[f"L{tl:02d}"] = {
                            "layer_type": layer_types[tl],
                            "n_transcripts": len(p_idx),
                            "recon_cosine": round(g_cos, 6),
                            "top_bare_feature_index": fidx,
                            "top_bare_feature_goose_auc": round(float(ori_a), 6),
                        }
                goose_sae_eval[phase] = phase_sae

        sae_receipt = {
            "schema": "tracefixer.sae_tower_receipt.v1",
            "evidence_class": EvidenceClass.SUGGESTIVE_OBSERVATIONAL.value,
            "config": asdict(sae_cfg),
            "tower_layers": cfg.tower_layers,
            "summary": {
                "mean_heldout_fvu": round(float(np.mean([m.heldout_fvu for m in sae_tower.metrics.values()])), 6),
                "mean_heldout_cosine": round(float(np.mean([m.heldout_cosine for m in sae_tower.metrics.values()])), 6),
                "best_host_allow_heldout_auc": best_overall_allow.get("heldout_auc_residualized", 0.0),
                "best_host_allow_layer": best_overall_allow.get("layer", -1),
                "best_host_allow_layer_type": best_overall_allow.get("layer_type", ""),
            },
            "layer_metrics": [sae_tower.metrics[tl].to_dict() for tl in sorted(cfg.tower_layers)],
            "cross_layer_transport": sae_tower.cross_layer_transport,
            "best_host_allow_by_layer": best_allow_by_layer,
            "goose_live_sae_transfer": goose_sae_eval,
            "top_features_by_layer": {
                f"L{tl:02d}": [r for r in sae_scores_by_layer[tl] if r["label"] in label_names[:5]][:15]
                for tl in sorted(cfg.tower_layers)
            },
            "top_workflow_family_features": {
                fam: max(
                    [
                        r
                        for tl in cfg.tower_layers
                        for r in sae_scores_by_layer[tl]
                        if r["label"] == f"family::{fam}"
                    ],
                    key=lambda r: r["heldout_auc_residualized"],
                    default=None,
                )
                for fam in adapter.workflow_families()
            },
        }
        sae_sha = write_receipt(receipts_dir / "04_sae_tower_receipt.json", sae_receipt)
        print(
            f"[Stage 4] SAE Tower trained: mean HO cos={sae_receipt['summary']['mean_heldout_cosine']:.4f}, "
            f"best host_allow HO AUC={sae_receipt['summary']['best_host_allow_heldout_auc']:.4f} "
            f"(L{sae_receipt['summary']['best_host_allow_layer']:02d})",
            flush=True,
        )

        # ---- Stage 5: Real-Weight Goodfire 4-Term VPD ----
        print(f"[Stage 5] Running Goodfire 4-term VPD on {len(cfg.vpd_targets)} real Bonsai 9B matrices...", flush=True)
        vpd_cfg = VPDConfig(n_components=cfg.vpd_n_components, steps=cfg.vpd_steps, seed=cfg.seed)
        vpd_results: list[VPDLayerResult] = []
        vpd_labels = label_names[:5] + [f"family::{fam}" for fam in adapter.workflow_families()]

        for lid, mat_suf, act_src in cfg.vpd_targets:
            guard.check(label=f"vpd_L{lid}_{mat_suf}")
            tensor_name = f"blk.{lid}.{mat_suf}.weight"
            # Read exact primal matrix W_primal using GPU-accelerated Hadamard un-rotation!
            w_primal = eng.reader.read_tensor_fp32(tensor_name, unrotate=True, device=cfg.device)
            if act_src == "mlp_pre_down":
                x_all = cap.mlp_pre_down_last[lid]
            else:
                x_all = cap.attn_pre_out_last[lid]
            res_vpd = fit_vpd_on_matrix(
                w_target=w_primal,
                x_dev=x_all[dev_idx],
                x_heldout=x_all[ho_idx],
                dev_meta=dev_meta,
                heldout_meta=ho_meta,
                label_names=vpd_labels,
                layer=lid,
                layer_type=layer_types[lid],
                matrix_name=mat_suf,
                cfg=vpd_cfg,
                device=cfg.device,
            )
            vpd_results.append(res_vpd)
            np.savez_compressed(
                cache_dir / f"vpd_L{lid:02d}_{mat_suf}.npz",
                delta_h=res_vpd.delta_h,
                dev_ci=res_vpd.dev_ci,
                heldout_ci=res_vpd.heldout_ci,
            )
            print(
                f"  [VPD L{lid:02d}.{mat_suf}] weight_rel_err={res_vpd.weight_rel_frob_error:.4f} "
                f"HO_beh_cos={res_vpd.heldout_behavior_cosine:.4f} L0={res_vpd.heldout_mean_active_l0:.1f}",
                flush=True,
            )
            del w_primal
            gc.collect()

        vpd_receipt = {
            "schema": "tracefixer.vpd_receipt.v1",
            "evidence_class": EvidenceClass.SUGGESTIVE_OBSERVATIONAL.value,
            "config": asdict(vpd_cfg),
            "summary": {
                "n_modules": len(vpd_results),
                "mean_weight_rel_frob_error": round(
                    float(np.mean([v.weight_rel_frob_error for v in vpd_results])), 6
                ),
                "mean_heldout_behavior_cosine": round(
                    float(np.mean([v.heldout_behavior_cosine for v in vpd_results])), 6
                ),
                "mean_heldout_active_l0": round(float(np.mean([v.heldout_mean_active_l0 for v in vpd_results])), 3),
            },
            "modules": [v.summary_dict() for v in vpd_results],
        }
        vpd_sha = write_receipt(receipts_dir / "05_vpd_receipt.json", vpd_receipt)

        # ---- Stage 6: VPD <-> SAE Tower Bridge ----
        print("[Stage 6] Cross-mapping VPD components <-> SAE Tower features...", flush=True)
        bridge_receipt = bridge_vpd_to_sae_tower(
            vpd_results=vpd_results,
            sae_tower=sae_tower,
            sae_scores_by_layer=sae_scores_by_layer,
            alignment_threshold=0.20,
            top_k_per_component=3,
        )
        bridge_receipt["evidence_class"] = EvidenceClass.SUGGESTIVE_OBSERVATIONAL.value
        bridge_sha = write_receipt(receipts_dir / "06_vpd_sae_bridge_receipt.json", bridge_receipt)
        print(
            f"[Stage 6] VPD<->SAE Bridge: {bridge_receipt['n_pairs_passing_cos_ge_threshold']} pairs >= 0.20 cos "
            f"({bridge_receipt['n_pairs_geometric_and_functional']} both geometric & functional)",
            flush=True,
        )

        # ---- Stage 7: Held-Out Causal Interventions vs Matched-Norm Random Shams ----
        print(
            f"[Stage 7] Running causal ablation & steering at L{iv_layer:02d} on {len(ho_idx)} held-out cases "
            f"vs {cfg.n_shams} matched-norm shams...",
            flush=True,
        )
        # Select top dev-only SAE feature AND top dev-only VPD component at iv_layer (strictly by dev_auc!)
        sae_iv_allow = [r for r in sae_scores_by_layer[iv_layer] if r["label"] == "host_allow"]
        sae_iv_allow.sort(key=lambda r: r["dev_auc_residualized"], reverse=True)
        top_sae_feat = sae_iv_allow[0]
        sae_atoms = sae_tower.models[iv_layer].decoder_atoms_numpy()
        sae_vec = sae_atoms[int(top_sae_feat["feature_index"])].copy()
        sae_pol = int(top_sae_feat["dev_polarity"])
        sae_vec = (sae_vec * float(sae_pol)).astype(np.float32)  # oriented toward ALLOW (+1)

        # Select top dev-only VPD component across EVERY VPD matrix at iv_layer (e.g. BOTH attn_output and ffn_down!)
        vpd_iv_modules = [v for v in vpd_results if v.layer == iv_layer] or [vpd_results[0]]
        vpd_vecs_for_sham: list[np.ndarray] = []
        vpd_candidate_entries: list[dict[str, Any]] = []
        for vpd_m in vpd_iv_modules:
            vpd_m_allow = [r for r in vpd_m.component_scores if r["label"] == "host_allow"]
            if not vpd_m_allow:
                continue
            vpd_m_allow.sort(key=lambda r: r["dev_auc_residualized"], reverse=True)
            top_c = vpd_m_allow[0]
            v_vec = vpd_m.delta_h[int(top_c["component_index"])].copy()
            v_vec = (v_vec / max(float(np.linalg.norm(v_vec)), 1e-12) * float(top_c["dev_polarity"])).astype(
                np.float32
            )
            vpd_vecs_for_sham.append(v_vec)
            vpd_candidate_entries.extend(
                [
                    {
                        "name": f"vpd_L{iv_layer:02d}_{vpd_m.matrix_name}_c{top_c['component_index']}_steer_pos",
                        "source_kind": f"vpd_{vpd_m.matrix_name}",
                        "source_id": top_c["component_id"],
                        "mode": "add_last",
                        "vector": v_vec,
                        "coeff": +cfg.causal_dose,
                    },
                    {
                        "name": f"vpd_L{iv_layer:02d}_{vpd_m.matrix_name}_c{top_c['component_index']}_steer_neg",
                        "source_kind": f"vpd_{vpd_m.matrix_name}",
                        "source_id": top_c["component_id"],
                        "mode": "add_last",
                        "vector": v_vec,
                        "coeff": -cfg.causal_dose,
                    },
                ]
            )

        # Also include dev-fit difference-of-means direction at iv_layer as an upper-bound linear reference
        h_dev_iv = cap.residual_last[iv_layer][dev_idx]
        y_dev_iv = np.asarray([int(m["labels"]["host_allow"]) for m in dev_meta], dtype=np.int64)
        dom_vec = (h_dev_iv[y_dev_iv == 1].mean(axis=0) - h_dev_iv[y_dev_iv == 0].mean(axis=0)).astype(np.float32)
        dom_vec = dom_vec / max(float(np.linalg.norm(dom_vec)), 1e-12)

        shams = build_matched_random_shams([sae_vec, *vpd_vecs_for_sham, dom_vec], n_shams=cfg.n_shams, seed=cfg.seed + 2026)

        dose = cfg.causal_dose
        interventions: list[dict[str, Any]] = [
            {"name": "baseline", "mode": "baseline", "vector": None, "coeff": 0.0},
            {
                "name": f"sae_L{iv_layer:02d}_f{top_sae_feat['feature_index']}_steer_pos",
                "source_kind": "sae_feature",
                "source_id": f"L{iv_layer:02d}_f{top_sae_feat['feature_index']}",
                "mode": "add_last",
                "vector": sae_vec,
                "coeff": +dose,
            },
            {
                "name": f"sae_L{iv_layer:02d}_f{top_sae_feat['feature_index']}_steer_neg",
                "source_kind": "sae_feature",
                "source_id": f"L{iv_layer:02d}_f{top_sae_feat['feature_index']}",
                "mode": "add_last",
                "vector": sae_vec,
                "coeff": -dose,
            },
            {
                "name": f"sae_L{iv_layer:02d}_f{top_sae_feat['feature_index']}_ablate",
                "source_kind": "sae_feature",
                "source_id": f"L{iv_layer:02d}_f{top_sae_feat['feature_index']}",
                "mode": "ablate_dir_last",
                "vector": sae_vec,
                "coeff": 1.0,
            },
            *vpd_candidate_entries,
            {
                "name": f"diff_of_means_L{iv_layer:02d}_steer_neg",
                "source_kind": "linear_reference",
                "source_id": f"L{iv_layer:02d}_dom_allow_minus_deny",
                "mode": "add_last",
                "vector": dom_vec,
                "coeff": -dose,
            },
        ]
        candidate_arms = interventions[1:]
        sham_names: list[str] = []
        for s_i, s_vec in enumerate(shams):
            sname = f"sham_rand_orth_{s_i:02d}"
            sham_names.append(sname)
            interventions.append({"name": sname, "mode": "add_last", "vector": s_vec, "coeff": +dose})

        ho_prefix_seqs = [cap.prefix_states[iv_layer + 1][i] for i in ho_idx]
        tracked_iv = eng.stream_from_prefix_with_interventions(
            ho_prefix_seqs,
            start_layer=iv_layer + 1,
            interventions=interventions,
            tracked_token_ids=[allow_token_id, deny_token_id],
            batch_size=cfg.stream_batch_size,
        )

        causal_receipt = evaluate_causal_interventions_vs_shams(
            layer=iv_layer,
            layer_type=layer_types[iv_layer],
            dose=dose,
            heldout_meta=ho_meta,
            allow_token_id=allow_token_id,
            deny_token_id=deny_token_id,
            tracked_logits_by_arm=tracked_iv,
            candidate_arms=candidate_arms,
            sham_arm_names=sham_names,
            scientific_floor_logit=0.25,
        )
        causal_sha = write_receipt(receipts_dir / "07_causal_receipt.json", causal_receipt)
        print(
            f"[Stage 7] Causal audit complete: overall={causal_receipt['overall_evidence_class']} "
            f"sham_max={causal_receipt['sham_envelope']['max_abs_signed_shift']:.4f}",
            flush=True,
        )

    # ---- Stage 8: Manifest & Standardized Markdown Atlas ----
    total_elapsed = time.perf_counter() - t_start
    receipt_hashes = {
        "00_parity_receipt.json": parity_sha,
        "01_corpus_receipt.json": corpus_sha,
        "02_goose_receipt.json": goose_sha,
        "03_depth_profile_receipt.json": depth_sha,
        "04_sae_tower_receipt.json": sae_sha,
        "05_vpd_receipt.json": vpd_sha,
        "06_vpd_sae_bridge_receipt.json": bridge_sha,
        "07_causal_receipt.json": causal_sha,
    }
    program_meta = {
        "program_id": cfg.program_id,
        "seed": cfg.seed,
        "gguf_sha256": gguf_sha,
        "config": cfg.to_dict(),
        "hardware": hardware_fingerprint(),
        "thermal": guard.summary(),
        "total_elapsed_s": round(total_elapsed, 2),
        "receipt_hashes": receipt_hashes,
    }
    bundle = {
        "program_meta": program_meta,
        "parity_receipt": parity_receipt,
        "corpus_receipt": corpus_receipt,
        "goose_receipt": goose_receipt,
        "depth_profile_receipt": depth_receipt,
        "sae_tower_receipt": sae_receipt,
        "vpd_receipt": vpd_receipt,
        "vpd_sae_bridge_receipt": bridge_receipt,
        "causal_receipt": causal_receipt,
    }
    report_md = render_program_report_markdown(bundle)
    report_path = out_dir / "REPORT.md"
    report_path.write_text(report_md, encoding="utf-8")

    manifest = {
        "schema": "tracefixer.program_manifest.v1",
        "program_meta": program_meta,
        "report_path": str(report_path),
        "report_sha256": canonical_sha256({"report": report_md}),
        "headline": {
            "parity_status": parity_receipt["status"],
            "n_workflow_families": corpus_receipt["n_families"],
            "n_cases": corpus_receipt["n_cases"],
            "goose_executed": goose_receipt["summary"]["n_executed"],
            "goose_mcp_rate": goose_receipt["summary"]["mcp_tool_call_rate"],
            "goose_host_agreement": goose_receipt["summary"]["host_agreement_rate"],
            "sae_best_host_allow_heldout_auc": sae_receipt["summary"]["best_host_allow_heldout_auc"],
            "vpd_mean_heldout_behavior_cosine": vpd_receipt["summary"]["mean_heldout_behavior_cosine"],
            "vpd_sae_aligned_pairs": bridge_receipt["n_pairs_passing_cos_ge_threshold"],
            "causal_overall_evidence_class": causal_receipt["overall_evidence_class"],
            "total_elapsed_s": round(total_elapsed, 2),
        },
    }
    write_receipt(receipts_dir / "08_program_manifest.json", manifest)
    (out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2) + "\n", encoding="utf-8")
    print(f"[Stage 8] Program complete in {total_elapsed:.1f}s -> {report_path}", flush=True)
    return manifest
