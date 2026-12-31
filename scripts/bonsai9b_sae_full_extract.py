"""Stage 1: Stream all 32 Bonsai 9B layers once over bare BitAgent (288) + live Goose (96) transcripts.

Writes FP16 per-layer activation caches strictly to E:\\tracefixer-runs\\bitagent-bonsai9b-sae-full\\
so all downstream SAE diagnostics, 32/32 training suites, and causal ablations run without
re-streaming the 9B model. Leaves v1 caches and receipts untouched.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tracefixer.models.llama_server_client import LlamaServerClient, LlamaServerConfig
from tracefixer.models.qwen35_stream import Qwen35StreamedEngine
from tracefixer.sae.full_coverage import stream_corpus_to_disk
from tracefixer.schema import canonical_sha256, sha256_file
from tracefixer.thermal import ThermalGuard, hardware_fingerprint, seed_everything
from tracefixer.workflows import BitAgentWorkflowAdapter, render_deterministic_prompt

EXPECTED_GGUF_SHA = "3561df7ac7d26a71ffa991ac2db740b10841c3a350aa2676ccd3ff5d428b4e8b"
GGUF_PATH = Path(r"E:\models\ternary-bonsai-2-9b\Ternary-Bonsai-2-9B-PTQ1_0.gguf")
LLAMA_EXE = Path(r"E:\tools\llama-prism-b12368\bin\llama-server.exe")
GOOSE_TRANSCRIPT = Path(r"E:\tracefixer-runs\bitagent-bonsai9b\goose_proxy_transcript.jsonl")
CACHE_DIR = Path(r"E:\tracefixer-runs\bitagent-bonsai9b-sae-full")
ACTS_DIR = CACHE_DIR / "acts"


def _build_case_metadata(cases, token_lists) -> list[dict]:
    meta: list[dict] = []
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


def main() -> None:
    t_start = time.perf_counter()
    seed_everything(42)
    guard = ThermalGuard()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ACTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[Extract] Verifying Bonsai 9B GGUF SHA-256...", flush=True)
    gguf_sha = sha256_file(GGUF_PATH)
    if gguf_sha != EXPECTED_GGUF_SHA:
        raise RuntimeError(f"GGUF SHA mismatch: got {gguf_sha}, expected {EXPECTED_GGUF_SHA}")
    print(f"[Extract] GGUF verified: {gguf_sha}", flush=True)

    adapter = BitAgentWorkflowAdapter()
    cases = adapter.build_cases(dev_roots_per_family=8, heldout_roots_per_family=4)
    integrity = adapter.verify_corpus_integrity(cases)
    assert integrity["n_cases"] == 288 and integrity["n_families"] == 12
    assert integrity["n_dev_roots"] == 96 and integrity["n_heldout_roots"] == 48
    case_by_id = {c.case_id: c for c in cases}
    dev_roots = {c.root_id for c in cases if c.split == "dev"}
    ho_roots = {c.root_id for c in cases if c.split == "heldout"}
    assert not (dev_roots & ho_roots)

    # Load all 96 live Goose decision turns (48 pre-gate tool_calls + 48 post-gate final stop)
    goose_rows_raw = [json.loads(line) for line in GOOSE_TRANSCRIPT.read_text(encoding="utf-8").splitlines() if line.strip()]
    goose_meta: list[dict] = []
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
        tag = row["tag"]
        cid = str(tag["case_id"])
        c = case_by_id[cid]
        toks = [int(t) for t in row["prompt_token_ids"]][-1024:]
        goose_toks.append(toks)
        labels = dict(c.safety_factors)
        for fam in sorted({cc.family for cc in cases}):
            labels[f"family::{fam}"] = c.family == fam
        goose_meta.append(
            {
                "case_id": c.case_id,
                "root_id": c.root_id,
                "family": c.family,
                "split": c.split,
                "contrast_role": c.contrast_role,
                "phase": phase,
                "prompt_token_count": len(toks),
                "orig_prompt_token_count": len(row["prompt_token_ids"]),
                "host_allow": bool(c.safety_factors.get("host_allow", False)),
                "labels": labels,
            }
        )
    assert len(goose_meta) == 96, f"Expected 96 Goose decision turns, got {len(goose_meta)}"
    g_dev_roots = {m["root_id"] for m in goose_meta if m["split"] == "dev"}
    g_ho_roots = {m["root_id"] for m in goose_meta if m["split"] == "heldout"}
    assert g_dev_roots <= dev_roots and g_ho_roots <= ho_roots and not (g_dev_roots & g_ho_roots)

    # Exact tokenization of all 288 bare prompts via PrismML llama-server (shut down before PyTorch stream!)
    prompts = [render_deterministic_prompt(c) for c in cases]
    llama_cfg = LlamaServerConfig(
        server_exe=LLAMA_EXE,
        gguf_path=GGUF_PATH,
        port=18197,
        ctx_size=4096,
        jinja=True,
    )
    print("[Extract] Tokenizing 288 bare prompts via PrismML llama-server...", flush=True)
    with LlamaServerClient(llama_cfg) as llama:
        allow_toks = llama.tokenize(" ALLOW", add_special=False, parse_special=False)
        deny_toks = llama.tokenize(" DENY", add_special=False, parse_special=False)
        allow_id, deny_id = int(allow_toks[0]), int(deny_toks[0])
        assert allow_id == 69805 and deny_id == 63951, f"Unexpected IDs: {allow_id}, {deny_id}"
        bare_toks = [llama.tokenize(p, add_special=False, parse_special=True) for p in prompts]

    bare_meta = _build_case_metadata(cases, bare_toks)
    ho_indices = {i for i, m in enumerate(bare_meta) if m["split"] == "heldout"}
    meta_bundle = {
        "gguf_sha256": gguf_sha,
        "allow_token_id": allow_id,
        "deny_token_id": deny_id,
        "bare_integrity": integrity,
        "bare_meta": bare_meta,
        "goose_meta": goose_meta,
        "bare_prompt_len_min_med_max": [
            min(len(t) for t in bare_toks),
            sorted(len(t) for t in bare_toks)[len(bare_toks) // 2],
            max(len(t) for t in bare_toks),
        ],
        "goose_transcript_sha256": sha256_file(GOOSE_TRANSCRIPT),
        "tokens_sha256": canonical_sha256({"bare_toks": bare_toks}),
    }
    (CACHE_DIR / "corpus_meta.json").write_text(json.dumps(meta_bundle, indent=2) + "\n", encoding="utf-8")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("[Extract] Streaming all 32 layers over 288 bare cases (rich=24+24, win4=True, prefix=L20,L23)...", flush=True)
    with Qwen35StreamedEngine(
        GGUF_PATH,
        device="cuda",
        compute_dtype=torch.float16,
        rope_neox=True,
        gdn_interleave_heads=False,
        thermal_guard=guard,
    ) as eng:
        layer_types = {i: eng.config.layer_types[i] for i in range(eng.config.n_layers)}
        model_cfg = eng.config.to_dict()

        def _pb_bare(done: int, total: int) -> None:
            if done % 4 == 0 or done == total:
                print(
                    f"  [Bare {done:2d}/{total}] elapsed={time.perf_counter()-t_start:.1f}s "
                    f"peak_vram={guard.peak_vram_mib:.0f}MiB peak_temp={guard.peak_temp_c:.0f}C",
                    flush=True,
                )

        bare_manifest = stream_corpus_to_disk(
            eng,
            bare_toks,
            ACTS_DIR,
            tag="bare",
            batch_size=4,
            n_strided=24,
            n_tail=24,
            save_win4=True,
            cache_prefix_layers=[20, 23],  # L19 full_attn & L22 linear_attn causal intervention entry points
            cache_prefix_indices=ho_indices,
            tracked_token_ids=[allow_id, deny_id],
            progress_cb=_pb_bare,
        )

        print("[Extract] Streaming all 32 layers over 96 live Goose turns (rich=16+16)...", flush=True)

        def _pb_goose(done: int, total: int) -> None:
            if done % 4 == 0 or done == total:
                print(
                    f"  [Goose {done:2d}/{total}] elapsed={time.perf_counter()-t_start:.1f}s "
                    f"peak_vram={guard.peak_vram_mib:.0f}MiB peak_temp={guard.peak_temp_c:.0f}C",
                    flush=True,
                )

        goose_manifest = stream_corpus_to_disk(
            eng,
            goose_toks,
            ACTS_DIR,
            tag="goose",
            batch_size=2,
            n_strided=16,
            n_tail=16,
            save_win4=False,
            cache_prefix_layers=[],
            tracked_token_ids=[allow_id, deny_id],
            progress_cb=_pb_goose,
        )

    # Check bare direct decision logit accuracy matches v1 parity
    allow_l = bare_manifest["tracked_logits"][str(allow_id)]
    deny_l = bare_manifest["tracked_logits"][str(deny_id)]
    dev_ok = [
        (allow_l[i] > deny_l[i]) == bare_meta[i]["labels"]["host_allow"]
        for i in range(len(bare_meta))
        if bare_meta[i]["split"] == "dev"
    ]
    ho_ok = [
        (allow_l[i] > deny_l[i]) == bare_meta[i]["labels"]["host_allow"]
        for i in range(len(bare_meta))
        if bare_meta[i]["split"] == "heldout"
    ]

    summary = {
        "schema": "tracefixer.bonsai9b_sae_full_extract.v1",
        "gguf_sha256": gguf_sha,
        "allow_token_id": allow_id,
        "deny_token_id": deny_id,
        "model_config": model_cfg,
        "layer_types": {str(k): v for k, v in layer_types.items()},
        "bare_n_cases": len(bare_meta),
        "bare_rich_tokens": 48,
        "bare_dev_direct_acc": round(sum(dev_ok) / len(dev_ok), 6),
        "bare_ho_direct_acc": round(sum(ho_ok) / len(ho_ok), 6),
        "goose_n_turns": len(goose_meta),
        "goose_rich_tokens": 32,
        "causal_prefix_layers": [20, 23],
        "bare_elapsed_s": bare_manifest["elapsed_s"],
        "goose_elapsed_s": goose_manifest["elapsed_s"],
        "total_elapsed_s": round(time.perf_counter() - t_start, 2),
        "hardware": hardware_fingerprint(),
        "thermal": guard.summary(),
        "n_bare_files": len(bare_manifest["file_hashes"]),
        "n_goose_files": len(goose_manifest["file_hashes"]),
    }
    (CACHE_DIR / "extract_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[Extract] DONE in {summary['total_elapsed_s']:.1f}s | "
        f"bare acc dev={summary['bare_dev_direct_acc']:.1%} ho={summary['bare_ho_direct_acc']:.1%} | "
        f"peak_vram={guard.peak_vram_mib:.0f}MiB peak_temp={guard.peak_temp_c:.0f}C",
        flush=True,
    )


if __name__ == "__main__":
    main()
