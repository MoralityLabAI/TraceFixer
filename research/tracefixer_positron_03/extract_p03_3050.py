#!/usr/bin/env python3
"""Read-only RTX 3050 extractor for TRACEFIXER-POSITRON-03:
  1. Matched remaining-depth 2x2 crossover:
       - 30m_q1_ord @ [11, 15, 19, 35] (36 balanced train quads = 144 plays w/ VJP)
       - 30m_q2_ord @ [19, 27, 31, 35] (same 36 balanced train quads = 144 plays w/ VJP)
  2. Fresh multi-family B5-B10 forward-only (`no_grad()`, ZERO VJP) extraction on all 3 arms:
       - stock_qwen08b, 30m_q1_ord, 30m_q2_ord (72 quads x 2 plays = 144 plays/arm)

Enforces exact SHA-256 pre == post verification (`base_weight_updates = 0`) and
explicit operator lease (`--lease-approved`). Zero sealed cohorts opened.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from multifamily_cohort import generate_multifamily_cohort  # noqa: E402


def _select_balanced_36_train_quads(train_json: Path) -> list[dict[str, Any]]:
    """Select exact 3 quads per (regime, pert_visit) cell = 36 quads (12 per pert_visit)."""
    d = json.loads(train_json.read_text(encoding="utf-8"))
    by_cell: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for q in d["quads"]:
        key = (q["regime"], int(q["root_index"] % 3))
        by_cell.setdefault(key, []).append(q)
    chosen: list[dict[str, Any]] = []
    for k in sorted(by_cell.keys()):
        assert len(by_cell[k]) >= 3
        chosen.extend(by_cell[k][:3])
    assert len(chosen) == 36
    return chosen


def _extract_custom(
    arm_key: str,
    model: Any,
    tok: Any,
    sched: dict[str, Any],
    quads: list[dict[str, Any]],
    play_order: tuple[str, ...],
    probe_visits: tuple[int, ...],
    out_dir: Path,
    *,
    collect_vjp: bool,
    split_tag: str,
    extract_play_fn: Any,
    write_shard_fn: Any,
) -> dict[str, Any]:
    id_a = tok.encode(" ACTIVE", add_special_tokens=False)[0]
    id_v = tok.encode(" VOID", add_special_tokens=False)[0]
    id_u = tok.encode(" UNKNOWN", add_special_tokens=False)[0]
    ans_ids = [id_a, id_v, id_u]
    w_ans = model.lm_head.weight.detach()[ans_ids].clone()
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("shard_*.npz"):
        old.unlink()
    np.savez_compressed(
        out_dir / "ans_head.npz",
        w_ans=w_ans.float().cpu().numpy().astype(np.float32),
        ans_ids=np.array(ans_ids, dtype=np.int64),
    )

    keys = ("H", "vjp_costates", "logits_ans", "lens_logits", "pert_visit", "pert_dh", "dy_true", "top1_id", "term_top1_prob", "term_entropy")
    buf: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    shards_meta = []
    play_meta = []
    lat = []
    all_fin = True
    vjp_nz = 0
    total = len(quads) * len(play_order)
    p_idx = 0
    s_idx = 0

    torch.cuda.reset_peak_memory_stats()
    t_all = time.perf_counter()
    for q_i, q in enumerate(quads):
        r_pert = int(q["root_index"] % 3) if "root_index" in q else (q_i % 3)
        for pk in play_order:
            pv = q["plays"][pk]
            ids = tok(pv["prompt"], return_tensors="pt", add_special_tokens=False)["input_ids"].to("cuda")
            t0 = time.perf_counter()
            row = extract_play_fn(
                model, sched, ids, probe_visits, ans_ids, w_ans,
                r_pert=r_pert,
                pert_seed=990000 + int(q["seed"]) * 10 + play_order.index(pk),
                collect_vjp=collect_vjp,
                use_checkpoint=True,
                compute_full_vocab_entropy=True,
            )
            lat.append((time.perf_counter() - t0) * 1000.0)
            if not (
                np.all(np.isfinite(row["H"]))
                and np.all(np.isfinite(row["logits_ans"]))
                and np.all(np.isfinite(row["vjp_costates"]))
                and np.all(np.isfinite(row["pert_dh"]))
                and np.all(np.isfinite(row["dy_true"]))
            ):
                all_fin = False
            if collect_vjp and np.any(np.abs(row["vjp_costates"]) > 0):
                vjp_nz += 1
            for k in keys:
                buf[k].append(row[k])
            play_meta.append({
                "quad_id": q["quad_id"],
                "seed": int(q["seed"]),
                "play_key": pk,
                "regime": q.get("regime", q.get("family")),
                "gt_status": pv["gt_status"],
                "observable_support": bool(pv["observable_support"]),
            })
            p_idx += 1
            if len(buf["H"]) >= 36 or p_idx == total:
                shards_meta.append(write_shard_fn(out_dir, s_idx, {k: np.stack(buf[k], axis=0) for k in keys}))
                s_idx += 1
                for k in keys:
                    buf[k].clear()
                print(f"[{arm_key}/{split_tag}] {p_idx}/{total} mean={np.mean(lat):.0f}ms/play peak={torch.cuda.max_memory_allocated()/1048576:.1f}MiB", flush=True)

    phys = [int(sched["physical_order"][v]) for v in probe_visits]
    man = {
        "schema_version": "tracefixer_positron_03.fixture.v1",
        "extracted_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "arm_key": arm_key,
        "split": split_tag,
        "probe_visits": list(probe_visits),
        "probe_physical_layers": phys,
        "remaining_visits": [int(sched["num_visits"] - 1 - v) for v in probe_visits],
        "collect_vjp": bool(collect_vjp),
        "vjp_nonzero_plays": vjp_nz,
        "all_finite": all_fin,
        "n_quads": len(quads),
        "n_plays": total,
        "mean_wall_ms_per_play": round(float(np.mean(lat)), 2),
        "total_wall_s": round(time.perf_counter() - t_all, 2),
        "peak_vram_allocated_mib": round(torch.cuda.max_memory_allocated() / 1048576.0, 2),
        "shards": shards_meta,
        "play_meta": play_meta,
    }
    (out_dir / "fixture_manifest.json").write_text(json.dumps(man, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return man


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bpd-bae02-dir", type=Path, required=True)
    ap.add_argument("--stock-dir", type=Path, required=True)
    ap.add_argument("--stock-weights", type=Path, required=True)
    ap.add_argument("--q1-dir", type=Path, required=True)
    ap.add_argument("--q2-dir", type=Path, required=True)
    ap.add_argument("--train-json", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--lease-approved", type=str, required=True)
    ap.add_argument("--summary-out", type=Path, required=True)
    args = ap.parse_args()

    bae02_dir = args.bpd_bae02_dir.resolve()
    if str(bae02_dir) not in sys.path:
        sys.path.insert(0, str(bae02_dir))
    from checkpoint_gate import PINNED_CHECKPOINTS, require_exclusive_gpu_lease, sha256_file
    from fixture_extractor import write_streamed_shard
    from recurrent_extract_3050 import extract_play_exact, load_frozen_recurrent_qwen35

    lease = require_exclusive_gpu_lease(args.lease_approved)
    assert lease["authorized"]

    bal_quads = _select_balanced_36_train_quads(args.train_json)
    mf = generate_multifamily_cohort()
    mf_quads = mf["quads"]

    arm_cfgs = [
        ("stock_qwen08b", args.stock_dir, args.stock_weights, None, (12, 13, 14, 15)),
        ("30m_q1_ord", args.q1_dir, args.q1_dir / "model.safetensors", (11, 15, 19, 35), (19, 27, 31, 35)),
        ("30m_q2_ord", args.q2_dir, args.q2_dir / "model.safetensors", (19, 27, 31, 35), (11, 15, 19, 35)),
    ]

    summary: dict[str, Any] = {
        "schema": "tracefixer-positron-03-extraction-summary-v0.1",
        "lease_id": lease["lease_id"],
        "base_weight_updates": 0,
        "sealed_cohorts_opened": False,
        "pert_seed_base": 990000,
        "matched_train_quad_ids": [q["quad_id"] for q in bal_quads],
        "arms": {},
    }

    for arm_key, mdir, wpath, alt_pv, mf_pv in arm_cfgs:
        sha_b = sha256_file(wpath)
        assert sha_b == PINNED_CHECKPOINTS[arm_key].weights_sha256
        print(f"=== Loading {arm_key} (sha={sha_b[:16]}) ===", flush=True)
        model, tok, sched = load_frozen_recurrent_qwen35(arm_key, mdir, wpath, tokenizer_dir=args.stock_dir, dtype=torch.bfloat16, device="cuda")

        arm_rec: dict[str, Any] = {"weights_sha256_before": sha_b}
        if alt_pv is not None:
            m_alt = _extract_custom(
                arm_key, model, tok, sched, bal_quads,
                ("orig_sat", "orig_unsat", "rewrite_sat", "rewrite_unsat"),
                alt_pv, args.out_root / f"{arm_key}_alt_depth36",
                collect_vjp=True, split_tag=f"alt_depth_{'_'.join(map(str, alt_pv))}",
                extract_play_fn=extract_play_exact, write_shard_fn=write_streamed_shard,
            )
            arm_rec["alt_depth"] = {k: m_alt[k] for k in ("probe_visits", "probe_physical_layers", "remaining_visits", "n_quads", "n_plays", "all_finite", "vjp_nonzero_plays", "mean_wall_ms_per_play", "total_wall_s", "peak_vram_allocated_mib")}
            arm_rec["alt_depth_shard_sha256s"] = [s["sha256"] for s in m_alt["shards"]]

        # Multi-family B5-B10 forward-only (strictly NO VJP!).
        m_mf = _extract_custom(
            arm_key, model, tok, sched, mf_quads,
            ("play_sat_or_a", "play_unsat_or_b"),
            mf_pv, args.out_root / f"{arm_key}_b5_b10",
            collect_vjp=False, split_tag="p03_multifamily_b5_b10",
            extract_play_fn=extract_play_exact, write_shard_fn=write_streamed_shard,
        )
        arm_rec["multifamily_b5_b10"] = {k: m_mf[k] for k in ("probe_visits", "probe_physical_layers", "remaining_visits", "n_quads", "n_plays", "all_finite", "vjp_nonzero_plays", "mean_wall_ms_per_play", "total_wall_s", "peak_vram_allocated_mib")}
        arm_rec["multifamily_shard_sha256s"] = [s["sha256"] for s in m_mf["shards"]]

        del model, tok
        gc.collect()
        torch.cuda.empty_cache()
        sha_a = sha256_file(wpath)
        assert sha_a == sha_b
        arm_rec["weights_sha256_after"] = sha_a
        arm_rec["base_weight_updates"] = 0
        summary["arms"][arm_key] = arm_rec

    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print("=== P03 Extraction Complete ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
