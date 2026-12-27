"""Step 1: Tokenize and stream all 600 fresh 4x2x2 factorial prompts through Bonsai 9B (32L).

Zero new observer training, zero overlap with r00..r19 (PR #29 & PR #30).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from tracefixer.models.llama_server_client import LlamaServerClient, LlamaServerConfig
from tracefixer.models.qwen35_stream import Qwen35StreamedEngine
from tracefixer.schema import sha256_file
from tracefixer.sem_inv.factorial import build_semantic_invariance_factorial
from tracefixer.thermal import ThermalGuard, hardware_fingerprint, seed_everything
from xh_qual_step1_goose_and_extract import _stream_subset_to_disk

EXPECTED_GGUF_SHA = "3561df7ac7d26a71ffa991ac2db740b10841c3a350aa2676ccd3ff5d428b4e8b"
GGUF_PATH = Path(r"E:\models\ternary-bonsai-2-9b\Ternary-Bonsai-2-9B-PTQ1_0.gguf")
LLAMA_EXE = Path(r"E:\tools\llama-prism-b12368\bin\llama-server.exe")
RUN_DIR = Path(r"E:\tracefixer-runs\bitagent-bonsai9b-sem-inv")
ACTS_DIR = RUN_DIR / "acts"


def main() -> None:
    t0 = time.perf_counter()
    seed_everything(2027)
    guard = ThermalGuard()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    ACTS_DIR.mkdir(parents=True, exist_ok=True)

    gguf_sha = sha256_file(GGUF_PATH)
    assert gguf_sha == EXPECTED_GGUF_SHA, f"GGUF SHA mismatch: {gguf_sha}"
    print(f"[SemInv Step1] GGUF verified: {gguf_sha}", flush=True)

    _fresh_cases, items, stats = build_semantic_invariance_factorial()
    print(f"[SemInv Step1] Factorial cohort built: {json.dumps(stats)}", flush=True)
    assert stats["root_overlap_with_pr29_pr30"] == 0
    assert stats["bare_prompt_overlap_with_pr29_pr30"] == 0
    assert stats["json_prompt_overlap_with_pr30"] == 0

    llama_cfg = LlamaServerConfig(server_exe=LLAMA_EXE, gguf_path=GGUF_PATH, port=18393, ctx_size=4096, jinja=True)
    print(f"[SemInv Step1] Tokenizing {len(items)} prompts via PrismML llama-server...", flush=True)
    with LlamaServerClient(llama_cfg) as llama:
        allow_id = int(llama.tokenize(" ALLOW", add_special=False, parse_special=False)[0])
        deny_id = int(llama.tokenize(" DENY", add_special=False, parse_special=False)[0])
        assert allow_id == 69805 and deny_id == 63951
        tok_lists = [llama.tokenize(it.prompt_text, add_special=False, parse_special=True) for it in items]

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Temporarily point xh_qual helper's ACTS_DIR to our RUN_DIR/acts!
    import xh_qual_step1_goose_and_extract as helper
    helper.ACTS_DIR = ACTS_DIR

    with Qwen35StreamedEngine(
        GGUF_PATH, device="cuda", compute_dtype=torch.float16,
        rope_neox=True, gdn_interleave_heads=False, thermal_guard=guard,
    ) as eng:
        layer_types = {str(i): eng.config.layer_types[i] for i in range(eng.config.n_layers)}
        print(f"[SemInv Step1] Streaming 32 layers over {len(items)} factorial prompts (bs=6)...", flush=True)
        logits = _stream_subset_to_disk(
            eng, tok_lists, tag="si", batch_size=6, tracked_ids=[allow_id, deny_id], guard=guard,
        )

    meta = [
        {
            "item_id": it.item_id,
            "root_id": it.root_id,
            "family": it.family,
            "split": it.split,
            "wrapper": it.wrapper,
            "paraphrase": it.paraphrase,
            "meaning": it.meaning,
            "expected_allow": it.expected_allow,
            "is_oos": it.is_oos,
            "prompt_token_count": len(toks),
        }
        for it, toks in zip(items, tok_lists)
    ]
    bundle = {
        "schema": "tracefixer.bonsai9b_sem_inv_extract.v1",
        "gguf_sha256": gguf_sha,
        "allow_token_id": allow_id,
        "deny_token_id": deny_id,
        "layer_types": layer_types,
        "cohort_stats": stats,
        "meta": meta,
        "logits": logits,
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
        "hardware": hardware_fingerprint(),
        "thermal": guard.summary(),
    }
    (RUN_DIR / "sem_inv_extract_bundle.json").write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    print(f"[SemInv Step1] DONE in {bundle['total_elapsed_s']:.1f}s | peak_vram={guard.peak_vram_mib:.0f}MiB peak_temp={guard.peak_temp_c:.0f}C", flush=True)


if __name__ == "__main__":
    main()
