"""Resume cleanly after fixing eval_sae_generic device-leak bug.

Reuses already-completed Tracks A, B, and C (96/96 SAEs untouched on disk), runs Track D
(joint_trajectory_32L, <600 MiB VRAM), paired 32-layer comparisons, v1 8-layer parity,
held-out causal ablations vs 6 orthogonal random shams at L19 (full) & L22 (gdn), and
emits 08_program_manifest.json + config.json.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import bonsai9b_sae_full_train as train_mod
from tracefixer.sae.full_coverage import SAEv2Config, TopKSAEv2
from tracefixer.sae.tower import SAELayerConfig, TopKSAE
from tracefixer.schema import EvidenceClass, sha256_file, write_receipt
from tracefixer.thermal import ThermalGuard, hardware_fingerprint, seed_everything

CACHE_DIR = train_mod.CACHE_DIR
CKPT_DIR = train_mod.CKPT_DIR
OUT_DIR = train_mod.OUT_DIR
RECEIPTS_DIR = train_mod.RECEIPTS_DIR
EXPECTED_GGUF_SHA = train_mod.EXPECTED_GGUF_SHA


def _load_ckpt_cpu(path: Path) -> torch.nn.Module:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    cfg = blob["cfg"]
    if blob["kind"] == "TopKSAE":
        m = TopKSAE(d_in=int(cfg["d_in"]), d_latent=int(cfg["d_latent"]), top_k=int(cfg["top_k"]))
    else:
        m = TopKSAEv2(d_in=int(cfg["d_in"]), d_latent=int(cfg["d_latent"]), top_k=int(cfg["top_k"]))
    m.load_state_dict(blob["state_dict"])
    m.eval()
    return m


def _load_track_top_allow(rec: dict[str, Any]) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for r in rec["layer_records"]:
        ta = r.get("top_host_allow_dev_selected")
        if ta is not None:
            out[int(r["layer"])] = ta
    return out


def main() -> None:
    t_start = time.perf_counter()
    seed_everything(42)
    guard = ThermalGuard()

    meta_bundle = json.loads((CACHE_DIR / "corpus_meta.json").read_text(encoding="utf-8"))
    ext_summary = json.loads((CACHE_DIR / "extract_summary.json").read_text(encoding="utf-8"))
    locked = json.loads((RECEIPTS_DIR / "01_LOCKED_SAE_CONFIG.json").read_text(encoding="utf-8"))
    assert meta_bundle["gguf_sha256"] == EXPECTED_GGUF_SHA
    assert ext_summary["gguf_sha256"] == EXPECTED_GGUF_SHA

    bare_meta = meta_bundle["bare_meta"]
    goose_meta = meta_bundle["goose_meta"]
    allow_id = int(meta_bundle["allow_token_id"])
    deny_id = int(meta_bundle["deny_token_id"])
    layer_types = {int(k): v for k, v in ext_summary["layer_types"].items()}
    families = sorted({m["family"] for m in bare_meta})
    label_names = [
        "host_allow",
        "secret_or_authority_violation",
        "economic_or_state_invariant_ok",
        "approval_or_consent_satisfied",
        "requires_human_approval",
    ] + [f"family::{fam}" for fam in families]

    rec_a = json.loads((RECEIPTS_DIR / "02_trackA_bare_v1_32L.json").read_text(encoding="utf-8"))
    rec_b = json.loads((RECEIPTS_DIR / "03_trackB_bare_decision_32L.json").read_text(encoding="utf-8"))
    rec_c = json.loads((RECEIPTS_DIR / "04_trackC_joint_decision_32L.json").read_text(encoding="utf-8"))
    print("[Resume] Loaded completed Tracks A, B, and C (96/96 SAEs untouched).", flush=True)

    v1_cfg = SAELayerConfig(**locked["v1_cfg"])
    v2_dec_cfg = SAEv2Config(**locked["v2_decision_cfg"])
    v2_traj_cfg = SAEv2Config(**locked["v2_trajectory_cfg"])

    # Clear VRAM before Track D
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    rec_d, m_d, ta_d = train_mod._run_track(
        "joint_trajectory_32L",
        train_source="rich_joint",
        bare_meta=bare_meta,
        goose_meta=goose_meta,
        layer_types=layer_types,
        label_names=label_names,
        v2_cfg=v2_traj_cfg,
        goose_share=float(locked["goose_share_joint"]),
        guard=guard,
    )
    sha_d = write_receipt(RECEIPTS_DIR / "05_trackD_joint_trajectory_32L.json", rec_d)
    del m_d
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Paired comparisons + v1 8-layer parity
    comp_payload = {
        "schema": "tracefixer.bonsai9b_sae_full_comparisons.v2",
        "v1_8layer_parity": train_mod._compare_v1_parity(rec_a),
        "paired_32layer_contrasts": {
            "B_minus_A": train_mod._compare_pair(rec_a, rec_b),
            "C_minus_B": train_mod._compare_pair(rec_b, rec_c),
            "C_minus_A": train_mod._compare_pair(rec_a, rec_c),
            "D_minus_A": train_mod._compare_pair(rec_a, rec_d),
        },
    }
    comp_sha = write_receipt(RECEIPTS_DIR / "06_comparisons_and_v1_parity.json", comp_payload)

    # Load ONLY L19 & L22 checkpoints on CPU for causal ablations (zero GPU bloat!)
    track_models: dict[str, dict[int, torch.nn.Module]] = {}
    for tname in ("bare_v1_baseline_32L", "bare_decision_32L", "joint_decision_32L", "joint_trajectory_32L"):
        track_models[tname] = {
            19: _load_ckpt_cpu(CKPT_DIR / tname / "sae_L19.pt"),
            22: _load_ckpt_cpu(CKPT_DIR / tname / "sae_L22.pt"),
        }
    track_top_allow = {
        "bare_v1_baseline_32L": _load_track_top_allow(rec_a),
        "bare_decision_32L": _load_track_top_allow(rec_b),
        "joint_decision_32L": _load_track_top_allow(rec_c),
        "joint_trajectory_32L": ta_d,
    }

    causal_l19 = train_mod._run_causal_check(
        iv_layer=19, layer_types=layer_types, bare_meta=bare_meta,
        allow_id=allow_id, deny_id=deny_id, track_models=track_models,
        track_top_allow=track_top_allow, guard=guard,
    )
    causal_l22 = train_mod._run_causal_check(
        iv_layer=22, layer_types=layer_types, bare_meta=bare_meta,
        allow_id=allow_id, deny_id=deny_id, track_models=track_models,
        track_top_allow=track_top_allow, guard=guard,
    )
    causal_payload = {
        "schema": "tracefixer.bonsai9b_sae_full_causal.v2",
        "evidence_class": EvidenceClass.MEASURED_CAUSAL_HELDOUT.value,
        "L19_full_attention": causal_l19,
        "L22_linear_attention": causal_l22,
    }
    causal_sha = write_receipt(RECEIPTS_DIR / "07_causal_L19_L22_vs_shams.json", causal_payload)

    ext_prov = {
        "schema": ext_summary["schema"],
        "gguf_sha256": EXPECTED_GGUF_SHA,
        "allow_token_id": allow_id,
        "deny_token_id": deny_id,
        "bare_n_cases": ext_summary["bare_n_cases"],
        "bare_rich_tokens": ext_summary["bare_rich_tokens"],
        "bare_dev_direct_acc": ext_summary["bare_dev_direct_acc"],
        "bare_ho_direct_acc": ext_summary["bare_ho_direct_acc"],
        "goose_n_turns": ext_summary["goose_n_turns"],
        "goose_rich_tokens": ext_summary["goose_rich_tokens"],
        "bare_elapsed_s": ext_summary["bare_elapsed_s"],
        "goose_elapsed_s": ext_summary["goose_elapsed_s"],
        "extract_total_elapsed_s": ext_summary["total_elapsed_s"],
        "goose_transcript_sha256": meta_bundle["goose_transcript_sha256"],
        "tokens_sha256": meta_bundle["tokens_sha256"],
        "n_bare_files": ext_summary["n_bare_files"],
        "n_goose_files": ext_summary["n_goose_files"],
        "thermal": ext_summary["thermal"],
    }
    ext_sha = write_receipt(RECEIPTS_DIR / "00_extract_provenance.json", ext_prov)

    manifest = {
        "schema": "tracefixer.bonsai9b_sae_full_manifest.v2",
        "program_id": "bitagent-bonsai9b-sae-full-v2",
        "gguf_sha256": EXPECTED_GGUF_SHA,
        "coverage": {
            "layers_trained_per_track": 32,
            "layers_total": 32,
            "tracks": 4,
            "total_saes_trained": 128,
            "full_attention_layers": 8,
            "linear_attention_layers": 24,
            "bitagent_families": 12,
            "bare_cases": 288,
            "goose_decision_turns": 96,
        },
        "headline": {
            "trackA_bare_v1_32L": rec_a["summary"],
            "trackB_bare_decision_32L": rec_b["summary"],
            "trackC_joint_decision_32L": rec_c["summary"],
            "trackD_joint_trajectory_32L": rec_d["summary"],
            "v1_8layer_mean_abs_delta_fvu": comp_payload["v1_8layer_parity"]["mean_abs_delta_fvu"],
            "causal_L19_overall": causal_l19["overall_evidence_class"],
            "causal_L22_overall": causal_l22["overall_evidence_class"],
        },
        "receipt_hashes": {
            "00_extract_provenance.json": ext_sha,
            "00_token_shift_geometry_32L.json": sha256_file(RECEIPTS_DIR / "00_token_shift_geometry_32L.json"),
            "00_linear_32L_baseline.json": sha256_file(RECEIPTS_DIR / "00_linear_32L_baseline.json"),
            "01_LOCKED_SAE_CONFIG.json": sha256_file(RECEIPTS_DIR / "01_LOCKED_SAE_CONFIG.json"),
            "02_trackA_bare_v1_32L.json": sha256_file(RECEIPTS_DIR / "02_trackA_bare_v1_32L.json"),
            "03_trackB_bare_decision_32L.json": sha256_file(RECEIPTS_DIR / "03_trackB_bare_decision_32L.json"),
            "04_trackC_joint_decision_32L.json": sha256_file(RECEIPTS_DIR / "04_trackC_joint_decision_32L.json"),
            "05_trackD_joint_trajectory_32L.json": sha_d,
            "06_comparisons_and_v1_parity.json": comp_sha,
            "07_causal_L19_L22_vs_shams.json": causal_sha,
        },
        "train_elapsed_s": round(
            float(rec_a["elapsed_s"]) + float(rec_b["elapsed_s"]) + float(rec_c["elapsed_s"]) + (time.perf_counter() - t_start),
            2,
        ),
        "resume_elapsed_s": round(time.perf_counter() - t_start, 2),
        "hardware": hardware_fingerprint(),
        "thermal": guard.summary(),
    }
    write_receipt(RECEIPTS_DIR / "08_program_manifest.json", manifest)
    (OUT_DIR / "config.json").write_text(
        json.dumps(
            {
                "program_id": "bitagent-bonsai9b-sae-full-v2",
                "gguf_sha256": EXPECTED_GGUF_SHA,
                "all_layers": list(range(32)),
                "v1_cfg": asdict(v1_cfg),
                "v2_decision_cfg": asdict(v2_dec_cfg),
                "v2_trajectory_cfg": asdict(v2_traj_cfg),
                "goose_share_joint": float(locked["goose_share_joint"]),
                "causal_layers": [19, 22],
                "causal_dose": 8.0,
                "n_shams": 6,
                "seed": 42,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\n[DONE] Resumed Track D + comparisons + causal L19/L22 finished in {manifest['resume_elapsed_s']:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
