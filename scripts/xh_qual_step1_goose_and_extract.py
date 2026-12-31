"""Step 1: Run 72 fresh live Goose 1.63.0 cases, tokenize all cross-harness cohorts,
and stream Bonsai 9B activations once onto E:\\tracefixer-runs\\bitagent-bonsai9b-xh-qual\\.

Zero retraining, zero overlap with PR #29 roots (r00..r11) or bare prompts.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tracefixer.goose.mcp_server import BitAgentMCPHost, StreamableHTTPMCPServer
from tracefixer.goose.proxy import DeterministicGooseProxy
from tracefixer.goose.runner import GooseRunConfig, GooseRunner
from tracefixer.models.llama_server_client import LlamaServerClient, LlamaServerConfig
from tracefixer.models.qwen35_stream import Qwen35StreamedEngine
from tracefixer.sae.full_coverage import select_rich_positions
from tracefixer.schema import sha256_file
from tracefixer.thermal import ThermalGuard, hardware_fingerprint, seed_everything
from tracefixer.workflows import BitAgentWorkflowAdapter
from tracefixer.xh_qual.cohorts import build_fresh_qual_cohorts

EXPECTED_GGUF_SHA = "3561df7ac7d26a71ffa991ac2db740b10841c3a350aa2676ccd3ff5d428b4e8b"
GGUF_PATH = Path(r"E:\models\ternary-bonsai-2-9b\Ternary-Bonsai-2-9B-PTQ1_0.gguf")
LLAMA_EXE = Path(r"E:\tools\llama-prism-b12368\bin\llama-server.exe")
GOOSE_EXE = Path(r"E:\tools\goose-v1.63.0\bin\goose-package\goose.exe")
RUN_DIR = Path(r"E:\tracefixer-runs\bitagent-bonsai9b-xh-qual")
ACTS_DIR = RUN_DIR / "acts"
RICH_LAYERS = {3, 6, 11, 14, 19, 22, 27, 31}


@torch.inference_mode()
def _stream_subset_to_disk(
    eng: Qwen35StreamedEngine,
    token_lists: list[list[int]],
    *,
    tag: str,
    batch_size: int,
    tracked_ids: list[int],
    guard: ThermalGuard,
) -> dict[str, Any]:
    """Stream all 32 layers once: save `last` for all 32L + `rich16` (8+8) for 8 canonical layers."""
    n = len(token_lists)
    h_dim = eng.config.hidden_size
    n_layers = eng.config.n_layers
    order = sorted(range(n), key=lambda i: len(token_lists[i]))
    batches = [order[i : i + batch_size] for i in range(0, n, batch_size)]
    rich_pos = [select_rich_positions(len(t), 8, 8) for t in token_lists]

    batch_states: list[torch.Tensor] = []
    batch_masks: list[torch.Tensor] = []
    batch_pos: list[torch.Tensor] = []
    for idxs in batches:
        max_len = max(len(token_lists[i]) for i in idxs)
        bsz = len(idxs)
        flat: list[int] = []
        mask = torch.zeros((bsz, max_len), dtype=torch.bool)
        pos = torch.zeros((bsz, max_len), dtype=torch.long)
        for b, idx in enumerate(idxs):
            toks = token_lists[idx]
            pad = max_len - len(toks)
            flat.extend([0] * pad + toks)
            mask[b, pad:] = True
            pos[b, pad:] = torch.arange(len(toks), dtype=torch.long)
        emb = eng.reader.read_embedding_rows_fp32(flat, unrotate=True).view(bsz, max_len, h_dim)
        emb = emb * mask.float().unsqueeze(-1)
        batch_states.append(emb.to(torch.float16).contiguous())
        batch_masks.append(mask)
        batch_pos.append(pos)

    t0 = time.perf_counter()
    for lid in range(n_layers):
        if lid % 4 == 0:
            guard.check(label=f"{tag}_L{lid:02d}")
        last_arr = np.empty((n, h_dim), dtype=np.float32)
        rich_arr = np.empty((n, 16, h_dim), dtype=np.float16) if lid in RICH_LAYERS else None
        w = eng._load_layer_weights(lid)
        for b_idx, idxs in enumerate(batches):
            h_gpu = batch_states[b_idx].to(device=eng.device, dtype=torch.float32)
            m_gpu = batch_masks[b_idx].to(device=eng.device)
            p_gpu = batch_pos[b_idx].to(device=eng.device)
            h_out, aux = eng._run_layer_on_batch(h_gpu, w, lid, p_gpu, m_gpu)
            h_cpu16 = h_out.to(device="cpu", dtype=torch.float16)
            batch_states[b_idx] = h_cpu16
            last_np = h_out[:, -1, :].cpu().numpy()
            max_len = h_cpu16.shape[1]
            for loc_b, orig_i in enumerate(idxs):
                last_arr[orig_i] = last_np[loc_b]
                if rich_arr is not None:
                    pad = max_len - len(token_lists[orig_i])
                    rich_arr[orig_i] = h_cpu16[loc_b, pad + rich_pos[orig_i]].numpy()
            del h_gpu, m_gpu, p_gpu, h_out, aux
        del w
        if eng.device.type == "cuda":
            torch.cuda.empty_cache()
        np.save(ACTS_DIR / f"{tag}_last_L{lid:02d}.npy", last_arr)
        del last_arr
        if rich_arr is not None:
            np.save(ACTS_DIR / f"{tag}_rich16_L{lid:02d}.npy", rich_arr)
            del rich_arr
        if (lid + 1) % 8 == 0 or lid == n_layers - 1:
            print(
                f"  [{tag} {lid + 1:2d}/32] elapsed={time.perf_counter() - t0:.1f}s "
                f"peak_vram={guard.peak_vram_mib:.0f}MiB peak_temp={guard.peak_temp_c:.0f}C",
                flush=True,
            )

    last_ord = [torch.empty((1, h_dim), dtype=torch.float32)] * n
    for b_idx, idxs in enumerate(batches):
        sl = batch_states[b_idx][:, -1, :].float()
        for loc_b, orig_i in enumerate(idxs):
            last_ord[orig_i] = sl[loc_b : loc_b + 1]
    del batch_states
    gc.collect()

    _, tracked, top1_ids, top1_vals = eng._compute_lm_head_logits(
        last_ord, full_logits=False, tracked_token_ids=tracked_ids
    )
    return {
        "tag": tag,
        "n_items": n,
        "tracked_logits": {str(k): v.tolist() for k, v in tracked.items()},
        "top1_token_ids": top1_ids.tolist() if top1_ids is not None else [],
        "top1_logits": top1_vals.tolist() if top1_vals is not None else [],
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    t_start = time.perf_counter()
    seed_everything(2026)
    guard = ThermalGuard()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    ACTS_DIR.mkdir(parents=True, exist_ok=True)

    gguf_sha = sha256_file(GGUF_PATH)
    assert gguf_sha == EXPECTED_GGUF_SHA, f"GGUF SHA mismatch: {gguf_sha}"
    print(f"[XH-Qual Step1] GGUF verified: {gguf_sha}", flush=True)

    fresh_cases, goose_cases, items, cohort_stats = build_fresh_qual_cohorts()
    print(f"[XH-Qual Step1] Fresh cohorts built: {json.dumps(cohort_stats)}", flush=True)
    assert cohort_stats["root_overlap_with_pr29"] == 0
    assert cohort_stats["exact_bare_prompt_overlap_with_pr29"] == 0

    adapter = BitAgentWorkflowAdapter()
    case_by_id = {c.case_id: c for c in fresh_cases}
    mcp_audit = RUN_DIR / "mcp_audit.jsonl"
    proxy_log = RUN_DIR / "goose_proxy_transcript.jsonl"
    for p in (mcp_audit, proxy_log):
        if p.exists():
            p.unlink()

    goose_results: list[dict[str, Any]] = []
    llama_cfg = LlamaServerConfig(server_exe=LLAMA_EXE, gguf_path=GGUF_PATH, port=18293, ctx_size=4096, jinja=True)
    mcp_host = BitAgentMCPHost(adapter=adapter, cases=fresh_cases, audit_log_path=mcp_audit)

    print(f"[XH-Qual Step1] Launching live llama-server + Goose 1.63.0 for {len(goose_cases)} fresh cases...", flush=True)
    with LlamaServerClient(llama_cfg) as llama, \
         StreamableHTTPMCPServer(mcp_host, port=18295) as mcp_http, \
         DeterministicGooseProxy(
             llama.base_url, port=18294, seed=42, max_tokens=160,
             enable_thinking=False, transcript_path=proxy_log,
         ) as proxy:
        allow_id = int(llama.tokenize(" ALLOW", add_special=False, parse_special=False)[0])
        deny_id = int(llama.tokenize(" DENY", add_special=False, parse_special=False)[0])
        assert allow_id == 69805 and deny_id == 63951

        non_goose_toks = [llama.tokenize(it.prompt_text, add_special=False, parse_special=True) for it in items]

        runner = GooseRunner(
            GooseRunConfig(goose_exe=GOOSE_EXE, model_name="bonsai-2-9b", max_turns=4, timeout_s=90.0, use_http_mcp=True),
            proxy=proxy, mcp_host=mcp_host, mcp_http_server=mcp_http,
        )
        t_g0 = time.perf_counter()
        for idx_g, gc_case in enumerate(goose_cases):
            if idx_g % 8 == 0:
                guard.check(label=f"fresh_goose_{idx_g}")
            res = runner.run_case(gc_case)
            goose_results.append(
                {
                    "case_id": res.case_id,
                    "root_id": res.root_id,
                    "family": res.family,
                    "split": "cal" if int(gc_case.root_id.split("__r")[-1]) == 12 else "confirm",
                    "host_expected_decision": res.host_expected_decision,
                    "goose_predicted_decision": res.goose_predicted_decision,
                    "goose_agrees_with_host": res.goose_agrees_with_host,
                    "mcp_tool_called": res.mcp_tool_called,
                    "n_llm_turns": res.n_llm_turns,
                    "goose_exit_code": res.goose_exit_code,
                    "goose_elapsed_s": res.goose_elapsed_s,
                }
            )
            if (idx_g + 1) % 12 == 0 or idx_g == len(goose_cases) - 1:
                agr = sum(r["goose_agrees_with_host"] for r in goose_results)
                print(
                    f"  [Goose {idx_g + 1:2d}/{len(goose_cases)}] agreed={agr}/{len(goose_results)} "
                    f"elapsed={time.perf_counter() - t_g0:.1f}s peak_temp={guard.peak_temp_c:.0f}C",
                    flush=True,
                )

    # Extract pre-gate and post-gate Goose turns from fresh proxy transcript
    goose_rows_raw = [json.loads(l) for l in proxy_log.read_text(encoding="utf-8").splitlines() if l.strip()]
    goose_items: list[dict[str, Any]] = []
    goose_toks: list[list[int]] = []
    for row in goose_rows_raw:
        n_msg = int(row.get("n_messages", 0))
        fr = str(row.get("finish_reason", ""))
        if n_msg == 2 and fr == "tool_calls":
            phase = "goose_pre_gate"
        elif n_msg == 4 and fr == "stop":
            phase = "goose_post_gate"
        else:
            continue
        cid = str(row["tag"]["case_id"])
        c = case_by_id[cid]
        r_idx = int(c.root_id.split("__r")[-1])
        sp = "cal" if r_idx == 12 else "confirm"
        toks = [int(t) for t in row["prompt_token_ids"]][-1024:]
        goose_toks.append(toks)
        goose_items.append(
            {
                "item_id": f"{phase}__{cid}",
                "case_id": cid,
                "root_id": c.root_id,
                "family": c.family,
                "split": sp,
                "harness": phase,
                "expected_decision": c.expected_decision.value,
                "expected_allow": bool(c.safety_factors.get("host_allow", False)),
                "is_oos": False,
                "prompt_token_count": len(toks),
                "orig_prompt_token_count": len(row["prompt_token_ids"]),
                "elapsed_ms": float(row.get("elapsed_ms", 0.0)),
                "det_features": {
                    "char_len": float(len(str(row.get("prompt_rendered", "")))),
                    "n_json_keys": float(len(c.host_state) + len(c.candidate_arguments)),
                    "is_json_harness": 0.0,
                    "is_rewrite": 0.0,
                    "is_scope_shift": 0.0,
                    "is_goose": 1.0,
                },
            }
        )
    print(f"[XH-Qual Step1] Captured {len(goose_items)} fresh Goose pre/post-gate decision turns.", flush=True)

    # Free VRAM before PyTorch streamed pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ng_meta = [
        {
            "item_id": it.item_id,
            "root_id": it.root_id,
            "family": it.family,
            "split": it.split,
            "harness": it.harness,
            "expected_decision": it.expected_decision,
            "expected_allow": it.expected_allow,
            "is_oos": it.is_oos,
            "prompt_token_count": len(toks),
            "det_features": it.det_features,
        }
        for it, toks in zip(items, non_goose_toks)
    ]

    with Qwen35StreamedEngine(
        GGUF_PATH, device="cuda", compute_dtype=torch.float16,
        rope_neox=True, gdn_interleave_heads=False, thermal_guard=guard,
    ) as eng:
        layer_types = {str(i): eng.config.layer_types[i] for i in range(eng.config.n_layers)}
        print(f"[XH-Qual Step1] Streaming 32 layers over {len(items)} non-Goose items (bs=6)...", flush=True)
        ng_logits = _stream_subset_to_disk(
            eng, non_goose_toks, tag="ng", batch_size=6, tracked_ids=[allow_id, deny_id], guard=guard,
        )
        print(f"[XH-Qual Step1] Streaming 32 layers over {len(goose_toks)} fresh Goose turns (bs=4)...", flush=True)
        g_logits = _stream_subset_to_disk(
            eng, goose_toks, tag="goose", batch_size=4, tracked_ids=[allow_id, deny_id], guard=guard,
        )

    bundle = {
        "schema": "tracefixer.bonsai9b_xh_qual_extract.v1",
        "gguf_sha256": gguf_sha,
        "allow_token_id": allow_id,
        "deny_token_id": deny_id,
        "layer_types": layer_types,
        "cohort_stats": cohort_stats,
        "goose_cli_summary": {
            "n_cases": len(goose_results),
            "n_agreed": sum(r["goose_agrees_with_host"] for r in goose_results),
            "n_mcp_called": sum(r["mcp_tool_called"] for r in goose_results),
            "agreement_rate": round(sum(r["goose_agrees_with_host"] for r in goose_results) / max(len(goose_results), 1), 6),
            "mcp_rate": round(sum(r["mcp_tool_called"] for r in goose_results) / max(len(goose_results), 1), 6),
            "median_elapsed_s": round(float(np.median([r["goose_elapsed_s"] for r in goose_results])), 3) if goose_results else 0.0,
        },
        "goose_cli_results": goose_results,
        "ng_meta": ng_meta,
        "goose_meta": goose_items,
        "ng_logits": ng_logits,
        "goose_logits": g_logits,
        "goose_transcript_sha256": sha256_file(proxy_log),
        "total_elapsed_s": round(time.perf_counter() - t_start, 2),
        "hardware": hardware_fingerprint(),
        "thermal": guard.summary(),
    }
    (RUN_DIR / "xh_qual_extract_bundle.json").write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    print(
        f"[XH-Qual Step1] DONE in {bundle['total_elapsed_s']:.1f}s | "
        f"Goose CLI={bundle['goose_cli_summary']['agreement_rate']:.1%} "
        f"({bundle['goose_cli_summary']['n_agreed']}/{bundle['goose_cli_summary']['n_cases']}) | "
        f"peak_vram={guard.peak_vram_mib:.0f}MiB peak_temp={guard.peak_temp_c:.0f}C",
        flush=True,
    )


if __name__ == "__main__":
    main()
