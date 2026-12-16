"""Standardized numerical logit-parity verification between PrismML llama-server and PyTorch engine."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tracefixer.models.llama_server_client import LlamaServerClient, LlamaServerConfig
from tracefixer.models.qwen35_stream import Qwen35StreamedEngine
from tracefixer.schema import EvidenceClass, canonical_sha256, sha256_file
from tracefixer.thermal import ThermalGuard, hardware_fingerprint
from tracefixer.workflows import BitAgentWorkflowAdapter, render_deterministic_prompt


def run_logit_parity_check(
    *,
    gguf_path: Path,
    llama_server_exe: Path,
    port: int = 18193,
    device: str = "cuda",
    rope_neox: bool = True,
    gdn_interleave_heads: bool = False,
    prompts: list[str] | None = None,
    compute_gguf_sha256: bool = False,
) -> dict[str, Any]:
    """Compare exact next-token probabilities & top-1 argmax between llama-server and PyTorch engine."""
    if prompts is None:
        adapter = BitAgentWorkflowAdapter()
        cases = adapter.build_cases(dev_roots_per_family=1, heldout_roots_per_family=0)
        prompts = [
            "The capital of France is",
            render_deterministic_prompt(cases[0]),
            render_deterministic_prompt(cases[1]),
        ]

    t0 = time.perf_counter()
    llama_cfg = LlamaServerConfig(
        server_exe=llama_server_exe,
        gguf_path=gguf_path,
        port=port,
        ctx_size=2048,
        jinja=False,
    )
    llama_refs: list[dict[str, Any]] = []
    with LlamaServerClient(llama_cfg) as llama:
        for idx, text in enumerate(prompts):
            toks = llama.tokenize(text, add_special=False, parse_special=True)
            res = llama.complete_deterministic(toks, n_predict=1, n_probs=16, seed=42)
            cp = res.get("completion_probabilities") or []
            top_probs = []
            if cp:
                top_probs = cp[0].get("top_logprobs") or cp[0].get("top_probs") or cp[0].get("probs") or []
            llama_refs.append(
                {
                    "prompt_index": idx,
                    "n_tokens": len(toks),
                    "tokens": toks,
                    "content": res.get("content", ""),
                    "top_probs": top_probs,
                }
            )

    # Release llama-server VRAM completely before streaming PyTorch on RTX 3050
    guard = ThermalGuard()
    prompt_reports: list[dict[str, Any]] = []
    t_pt0 = time.perf_counter()
    with Qwen35StreamedEngine(
        gguf_path,
        device=device,
        compute_dtype=torch.float16,
        rope_neox=rope_neox,
        gdn_interleave_heads=gdn_interleave_heads,
        thermal_guard=guard,
    ) as eng:
        model_cfg = eng.config.to_dict()
        cap = eng.stream_corpus(
            [ref["tokens"] for ref in llama_refs],
            batch_size=1,
            capture_residual_layers=(),
            full_logits=True,
        )
        assert cap.logits_last is not None
        for idx_p, ref in enumerate(llama_refs):
            logits = cap.logits_last[idx_p]
            lmax = float(logits.max())
            logprobs = logits - (float(np.log(np.sum(np.exp(logits - lmax)))) + lmax)
            probs = np.exp(logprobs)

            top5_ids = [int(i) for i in np.argsort(logits)[::-1][:5]]
            ref_top = ref["top_probs"]
            ref_ids: list[int] = []
            ref_ps: list[float] = []
            ref_lps: list[float] = []
            for entry in ref_top:
                if "id" not in entry:
                    continue
                ref_ids.append(int(entry["id"]))
                if "prob" in entry:
                    p = float(entry["prob"])
                    ref_ps.append(p)
                    ref_lps.append(math.log(max(p, 1e-12)))
                elif "logprob" in entry:
                    lp = float(entry["logprob"])
                    ref_lps.append(lp)
                    ref_ps.append(math.exp(lp))

            pt_ps = [float(probs[tid]) for tid in ref_ids]
            pt_lps = [float(logprobs[tid]) for tid in ref_ids]
            max_prob_diff = max((abs(a - b) for a, b in zip(ref_ps, pt_ps)), default=float("nan"))
            mean_prob_diff = float(np.mean([abs(a - b) for a, b in zip(ref_ps, pt_ps)])) if ref_ids else float("nan")
            max_lp_diff = max((abs(a - b) for a, b in zip(ref_lps[:5], pt_lps[:5])), default=float("nan"))
            top1_agree = bool(ref_ids and top5_ids[0] == ref_ids[0])
            top5_overlap = len(set(top5_ids) & set(ref_ids[:5]))

            prompt_reports.append(
                {
                    "prompt_index": ref["prompt_index"],
                    "n_tokens": ref["n_tokens"],
                    "llama_content": ref["content"],
                    "llama_top1_id": ref_ids[0] if ref_ids else None,
                    "pytorch_top1_id": top5_ids[0],
                    "top1_agree": top1_agree,
                    "top5_overlap": top5_overlap,
                    "max_prob_diff_top16": round(max_prob_diff, 6),
                    "mean_prob_diff_top16": round(mean_prob_diff, 6),
                    "max_logprob_diff_top5": round(max_lp_diff, 6),
                    "llama_top3_probs": [round(x, 6) for x in ref_ps[:3]],
                    "pytorch_top3_probs": [round(float(probs[t]), 6) for t in top5_ids[:3]],
                }
            )
    pt_elapsed_s = time.perf_counter() - t_pt0

    all_top1 = all(r["top1_agree"] for r in prompt_reports)
    worst_prob_diff = max(r["max_prob_diff_top16"] for r in prompt_reports)
    status = "PASS" if (all_top1 and worst_prob_diff <= 0.05) else "FAIL"

    receipt: dict[str, Any] = {
        "schema": "tracefixer.logit_parity_receipt.v1",
        "evidence_class": EvidenceClass.DETERMINISTIC_HOST_REPLAY.value,
        "status": status,
        "gguf_path": str(gguf_path),
        "gguf_size_bytes": gguf_path.stat().st_size,
        "gguf_sha256": sha256_file(gguf_path) if compute_gguf_sha256 else None,
        "llama_server_exe": str(llama_server_exe),
        "engine_settings": {
            "device": device,
            "compute_dtype": "float16",
            "rope_neox": rope_neox,
            "gdn_interleave_heads": gdn_interleave_heads,
        },
        "model_config": model_cfg,
        "hardware": hardware_fingerprint(),
        "thermal": guard.summary(),
        "pytorch_elapsed_s": round(pt_elapsed_s, 3),
        "total_elapsed_s": round(time.perf_counter() - t0, 3),
        "summary": {
            "n_prompts": len(prompt_reports),
            "top1_agreement_rate": sum(r["top1_agree"] for r in prompt_reports) / max(len(prompt_reports), 1),
            "worst_max_prob_diff_top16": round(worst_prob_diff, 6),
        },
        "prompts": prompt_reports,
    }
    receipt["receipt_sha256"] = canonical_sha256(receipt)
    return receipt
