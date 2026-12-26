"""Stages 2-5: Complete 32/32-layer Bonsai 9B BitAgent SAE program (4 controlled tracks).

Key inner-dev finding (zero heldout peeking):
  At early layers (L03, L06), multi-token windows (win4, tail24, body24) carry
  143x-4064x the variance of the decision token (last) and 107x-375x mean shift/var(last),
  causing single-pool SAEs to fail either the decision token (rich48 -> lastFVU 0.76-1.54)
  or the full prompt trajectory (win4 -> rich48FVU 1.09). We therefore train FOUR complete
  32/32-layer tracks (24 Gated DeltaNet + 8 Full-Attention) and bank every trade-off honestly:

  - Track A (bare_v1_baseline_32L): exact v1 TopKSAE (d=512, k=16, steps=450, win4)
  - Track B (bare_decision_32L):    TopKSAEv2 (d=512, k=16, steps=650, bare_last only)
  - Track C (joint_decision_32L):   TopKSAEv2 (d=512, k=16, steps=650, bare_last + Goose last dev)
  - Track D (joint_trajectory_32L): TopKSAEv2 (d=1024, k=32, steps=900, bare_rich48 + Goose rich32 dev)

Zero heldout peeking during config lock, feature selection, polarity orientation, or resampling.
Leaves programs/bitagent_bonsai9b/ completely untouched.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tracefixer.causal.evaluator import (
    build_matched_random_shams,
    evaluate_causal_interventions_vs_shams,
)
from tracefixer.models.qwen35_stream import Qwen35StreamedEngine
from tracefixer.sae.full_coverage import (
    SAEv2Config,
    compute_cross_layer_transport,
    eval_sae_generic,
    paired_summary_bootstrap,
    train_sae_v2_layer,
)
from tracefixer.sae.scoring import roc_auc, score_sae_layer_features
from tracefixer.sae.tower import SAELayerConfig, train_sae_layer
from tracefixer.schema import EvidenceClass, sha256_file, write_receipt
from tracefixer.thermal import ThermalGuard, hardware_fingerprint, seed_everything

GGUF_PATH = Path(r"E:\models\ternary-bonsai-2-9b\Ternary-Bonsai-2-9B-PTQ1_0.gguf")
EXPECTED_GGUF_SHA = "3561df7ac7d26a71ffa991ac2db740b10841c3a350aa2676ccd3ff5d428b4e8b"
CACHE_DIR = Path(r"E:\tracefixer-runs\bitagent-bonsai9b-sae-full")
ACTS_DIR = CACHE_DIR / "acts"
CKPT_DIR = CACHE_DIR / "saes"
OUT_DIR = REPO_ROOT / "programs" / "bitagent_bonsai9b_sae_full"
RECEIPTS_DIR = OUT_DIR / "receipts"
V1_SAE_RECEIPT = REPO_ROOT / "programs" / "bitagent_bonsai9b" / "receipts" / "04_sae_tower_receipt.json"

ALL_LAYERS = list(range(32))
DIAG_LAYERS = [3, 6, 19, 31]


def _load_bare_layer(lid: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    last = np.load(ACTS_DIR / f"bare_last_L{lid:02d}.npy")
    w4 = np.load(ACTS_DIR / f"bare_win4_L{lid:02d}.npy")
    rich = np.load(ACTS_DIR / f"bare_rich_L{lid:02d}.npy")
    return last, w4, rich


def _load_goose_layer(lid: int) -> tuple[np.ndarray, np.ndarray]:
    last = np.load(ACTS_DIR / f"goose_last_L{lid:02d}.npy")
    rich = np.load(ACTS_DIR / f"goose_rich_L{lid:02d}.npy")
    return last, rich


def _compute_geometry_shift(bare_meta: list[dict]) -> dict[str, Any]:
    """Compute exact variance ratio & mean shift of win4/tail24/body24 vs last across ALL 32 dev layers."""
    dev_idx = [i for i, m in enumerate(bare_meta) if m["split"] == "dev"]
    rows = []
    for lid in ALL_LAYERS:
        last, w4, rich = _load_bare_layer(lid)
        xl = last[dev_idx].astype(np.float32)
        ml = xl.mean(axis=0)
        vl = float(((xl - ml) ** 2).mean())

        def _s(arr: np.ndarray) -> dict[str, float]:
            m = arr.mean(axis=0)
            v = float(((arr - m) ** 2).mean())
            sh = float(((m - ml) ** 2).mean()) / max(vl, 1e-12)
            return {"var": round(v, 6), "var_ratio_vs_last": round(v / max(vl, 1e-12), 2), "mean_shift_over_var_last": round(sh, 2)}

        rows.append(
            {
                "layer": lid,
                "last_var": round(vl, 6),
                "win4": _s(w4[dev_idx].reshape(-1, 4096).astype(np.float32)),
                "tail24": _s(rich[dev_idx, 24:, :].reshape(-1, 4096).astype(np.float32)),
                "body24": _s(rich[dev_idx, :24, :].reshape(-1, 4096).astype(np.float32)),
            }
        )
    return {"schema": "tracefixer.bonsai9b_token_shift_geometry.v1", "layers": rows}


def _score_goose_phase(
    dev_bare_codes: np.ndarray,
    dev_bare_meta: list[dict],
    g_codes_slice: np.ndarray,
    g_meta: list[dict],
    p_idx: list[int],
    dev_allow_row: dict[str, Any] | None,
) -> dict[str, Any]:
    """Evaluate top dev-bare feature transfer AND latent linear probe transfer on a sliced Goose phase."""
    y_g = np.asarray([int(bool(g_meta[i]["labels"]["host_allow"])) for i in p_idx], dtype=np.int64)
    assert g_codes_slice.shape[0] == len(p_idx), f"{g_codes_slice.shape[0]} != {len(p_idx)}"
    out: dict[str, Any] = {"n_transcripts": len(p_idx)}
    if y_g.min() != y_g.max() and dev_allow_row is not None:
        fidx = int(dev_allow_row["feature_index"])
        pol = int(dev_allow_row["dev_polarity"])
        raw_a = roc_auc(y_g, g_codes_slice[:, fidx])
        out["top_bare_feature_index"] = fidx
        out["top_bare_feature_auc"] = round(float(raw_a if pol > 0 else 1.0 - raw_a), 6)
    if y_g.min() != y_g.max():
        y_dev = np.asarray([int(bool(m["labels"]["host_allow"])) for m in dev_bare_meta], dtype=np.int64)
        sc = StandardScaler()
        xd = sc.fit_transform(dev_bare_codes)
        clf = LogisticRegression(C=0.1, max_iter=500, random_state=42)
        clf.fit(xd, y_dev)
        xg = sc.transform(g_codes_slice)
        probs = clf.predict_proba(xg)[:, 1]
        out["latent_probe_auc_from_bare_dev"] = round(float(roc_auc(y_g, probs)), 6)
    return out


def _compute_32_layer_linear_depth(
    bare_meta: list[dict],
    goose_meta: list[dict],
    layer_types: dict[int, str],
) -> dict[str, Any]:
    dev_idx = [i for i, m in enumerate(bare_meta) if m["split"] == "dev"]
    ho_idx = [i for i, m in enumerate(bare_meta) if m["split"] == "heldout"]
    y_dev = np.asarray([int(bare_meta[i]["labels"]["host_allow"]) for i in dev_idx], dtype=np.int64)
    y_ho = np.asarray([int(bare_meta[i]["labels"]["host_allow"]) for i in ho_idx], dtype=np.int64)
    rows = []
    for lid in ALL_LAYERS:
        b_last = np.load(ACTS_DIR / f"bare_last_L{lid:02d}.npy")
        g_last = np.load(ACTS_DIR / f"goose_last_L{lid:02d}.npy")
        sc = StandardScaler()
        xd = sc.fit_transform(b_last[dev_idx])
        clf = LogisticRegression(C=0.1, max_iter=500, random_state=42)
        clf.fit(xd, y_dev)
        ho_p = clf.predict_proba(sc.transform(b_last[ho_idx]))[:, 1]
        row: dict[str, Any] = {
            "layer": lid,
            "layer_type": layer_types[lid],
            "bare_ho_linear_auc": round(float(roc_auc(y_ho, ho_p)), 6),
            "mean_residual_norm": round(float(np.linalg.norm(b_last, axis=-1).mean()), 4),
        }
        for phase in ("goose_pre_gate", "goose_post_gate"):
            p_ho = [i for i, m in enumerate(goose_meta) if m["phase"] == phase and m["split"] == "heldout"]
            y_g = np.asarray([int(goose_meta[i]["labels"]["host_allow"]) for i in p_ho], dtype=np.int64)
            gp = clf.predict_proba(sc.transform(g_last[p_ho]))[:, 1]
            row[f"{phase}_ho_zero_shot_auc"] = round(float(roc_auc(y_g, gp)), 6)
        rows.append(row)
    return {
        "schema": "tracefixer.bonsai9b_32L_linear_baseline.v1",
        "layers": rows,
        "summary": {
            "full_attn_bare_ho_mean_auc": round(float(np.mean([r["bare_ho_linear_auc"] for r in rows if r["layer_type"] == "full_attention"])), 6),
            "linear_attn_bare_ho_mean_auc": round(float(np.mean([r["bare_ho_linear_auc"] for r in rows if r["layer_type"] == "linear_attention"])), 6),
            "full_attn_goose_post_ho_mean_auc": round(float(np.mean([r["goose_post_gate_ho_zero_shot_auc"] for r in rows if r["layer_type"] == "full_attention"])), 6),
            "linear_attn_goose_post_ho_mean_auc": round(float(np.mean([r["goose_post_gate_ho_zero_shot_auc"] for r in rows if r["layer_type"] == "linear_attention"])), 6),
        },
    }


def _run_track(
    track_name: str,
    *,
    train_source: str,  # "win4_bare" | "last_bare" | "last_joint" | "rich_joint"
    bare_meta: list[dict],
    goose_meta: list[dict],
    layer_types: dict[int, str],
    label_names: list[str],
    v1_cfg: SAELayerConfig | None = None,
    v2_cfg: SAEv2Config | None = None,
    goose_share: float = 0.20,
    guard: ThermalGuard,
) -> tuple[dict[str, Any], dict[int, torch.nn.Module], dict[int, dict[str, Any]]]:
    t0 = time.perf_counter()
    print(f"\n[Track {track_name}] src={train_source} goose_share={goose_share:.2f} (ALL 32/32 layers)...", flush=True)
    dev_idx = [i for i, m in enumerate(bare_meta) if m["split"] == "dev"]
    ho_idx = [i for i, m in enumerate(bare_meta) if m["split"] == "heldout"]
    dev_meta = [bare_meta[i] for i in dev_idx]
    ho_meta = [bare_meta[i] for i in ho_idx]
    g_dev_idx = [i for i, m in enumerate(goose_meta) if m["split"] == "dev"]
    g_pre_ho = [i for i, m in enumerate(goose_meta) if m["phase"] == "goose_pre_gate" and m["split"] == "heldout"]
    g_post_ho = [i for i, m in enumerate(goose_meta) if m["phase"] == "goose_post_gate" and m["split"] == "heldout"]
    g_pre_dev = [i for i, m in enumerate(goose_meta) if m["phase"] == "goose_pre_gate" and m["split"] == "dev"]
    g_post_dev = [i for i, m in enumerate(goose_meta) if m["phase"] == "goose_post_gate" and m["split"] == "dev"]

    track_ckpt_dir = CKPT_DIR / track_name
    track_ckpt_dir.mkdir(parents=True, exist_ok=True)

    models: dict[int, torch.nn.Module] = {}
    layer_records: list[dict[str, Any]] = []
    ho_codes_all: dict[int, np.ndarray] = {}
    best_allow_by_layer: dict[str, dict[str, Any]] = {}
    scores_by_layer: dict[int, list[dict[str, Any]]] = {}
    top_allow_info: dict[int, dict[str, Any]] = {}

    for lid in ALL_LAYERS:
        if lid % 4 == 0:
            guard.check(label=f"{track_name}_L{lid:02d}")
        b_last, b_w4, b_rich = _load_bare_layer(lid)
        g_last, g_rich = _load_goose_layer(lid)

        if train_source == "win4_bare":
            assert v1_cfg is not None
            x_fit = b_w4[dev_idx].reshape(-1, 4096).astype(np.float32)
            model, _met, _dc, _hc = train_sae_layer(
                x_fit, b_last[dev_idx], b_last[ho_idx],
                layer=lid, layer_type=layer_types[lid], cfg=v1_cfg, device="cuda",
            )
            train_info = {"n_train_rows": int(x_fit.shape[0]), "total_resampled": 0, "rms_scale": 1.0}
            torch.save({"layer": lid, "layer_type": layer_types[lid], "state_dict": model.state_dict(), "cfg": asdict(v1_cfg), "kind": "TopKSAE"}, track_ckpt_dir / f"sae_L{lid:02d}.pt")
            del x_fit
        else:
            assert v2_cfg is not None
            sw: np.ndarray | None = None
            if train_source == "last_bare":
                x_fit = b_last[dev_idx].astype(np.float32)
            elif train_source == "last_joint":
                bf = b_last[dev_idx].astype(np.float32)
                gf = g_last[g_dev_idx].astype(np.float32)
                x_fit = np.concatenate([bf, gf], axis=0)
                w_b = np.full(bf.shape[0], (1.0 - goose_share) / max(bf.shape[0], 1), dtype=np.float64)
                w_g = np.full(gf.shape[0], goose_share / max(gf.shape[0], 1), dtype=np.float64)
                sw = np.concatenate([w_b, w_g], axis=0)
                del bf, gf
            elif train_source == "rich_joint":
                bf = b_rich[dev_idx].reshape(-1, 4096).astype(np.float32)
                gf = g_rich[g_dev_idx].reshape(-1, 4096).astype(np.float32)
                x_fit = np.concatenate([bf, gf], axis=0)
                w_b = np.full(bf.shape[0], (1.0 - goose_share) / max(bf.shape[0], 1), dtype=np.float64)
                w_g = np.full(gf.shape[0], goose_share / max(gf.shape[0], 1), dtype=np.float64)
                sw = np.concatenate([w_b, w_g], axis=0)
                del bf, gf
            else:
                raise ValueError(train_source)
            model, train_info = train_sae_v2_layer(
                x_fit, layer=lid, layer_type=layer_types[lid], cfg=v2_cfg, sample_weights=sw, device="cuda",
            )
            torch.save({"layer": lid, "layer_type": layer_types[lid], "state_dict": model.state_dict(), "cfg": asdict(v2_cfg), "kind": "TopKSAEv2", "rms_scale": train_info["rms_scale"]}, track_ckpt_dir / f"sae_L{lid:02d}.pt")
            del x_fit

        bare_dev_m, d_c = eval_sae_generic(model, b_last[dev_idx], device="cuda")
        bare_ho_m, h_c = eval_sae_generic(model, b_last[ho_idx], device="cuda")
        bare_ho_rich_m, _ = eval_sae_generic(model, b_rich[ho_idx].reshape(-1, 4096), device="cuda")
        g_pre_dev_m, _ = eval_sae_generic(model, g_last[g_pre_dev], device="cuda")
        g_post_dev_m, _ = eval_sae_generic(model, g_last[g_post_dev], device="cuda")
        g_pre_ho_m, g_pre_ho_c = eval_sae_generic(model, g_last[g_pre_ho], device="cuda")
        g_post_ho_m, g_post_ho_c = eval_sae_generic(model, g_last[g_post_ho], device="cuda")
        g_ho_rich_m, _ = eval_sae_generic(model, g_rich[g_pre_ho + g_post_ho].reshape(-1, 4096), device="cuda")

        sc_rows = score_sae_layer_features(
            layer=lid,
            layer_type=layer_types[lid],
            dev_codes=d_c,
            heldout_codes=h_c,
            dev_meta=dev_meta,
            heldout_meta=ho_meta,
            label_names=label_names,
            top_per_label=6,
            n_permutations=500,
            seed=42 + 17 + lid,
        )
        scores_by_layer[lid] = sc_rows
        allow_rows = [r for r in sc_rows if r["label"] == "host_allow"]
        top_allow = max(allow_rows, key=lambda r: r["dev_auc_residualized"]) if allow_rows else None
        if top_allow is not None:
            best_allow_by_layer[f"L{lid:02d}"] = top_allow
            top_allow_info[lid] = top_allow

        g_pre_tr = _score_goose_phase(d_c, dev_meta, g_pre_ho_c, goose_meta, g_pre_ho, top_allow)
        g_post_tr = _score_goose_phase(d_c, dev_meta, g_post_ho_c, goose_meta, g_post_ho, top_allow)

        models[lid] = model
        ho_codes_all[lid] = h_c
        rec = {
            "layer": lid,
            "layer_type": layer_types[lid],
            "n_train_rows": train_info["n_train_rows"],
            "total_resampled": train_info["total_resampled"],
            "rms_scale": train_info["rms_scale"],
            "bare_dev": bare_dev_m,
            "bare_ho_last": bare_ho_m,
            "bare_ho_rich": bare_ho_rich_m,
            "goose_pre_dev": g_pre_dev_m,
            "goose_post_dev": g_post_dev_m,
            "goose_pre_ho_last": {**g_pre_ho_m, **g_pre_tr},
            "goose_post_ho_last": {**g_post_ho_m, **g_post_tr},
            "goose_ho_rich": g_ho_rich_m,
            "top_host_allow_dev_selected": top_allow,
        }
        layer_records.append(rec)
        if (lid + 1) % 8 == 0 or lid in (0, 3, 6, 19, 22, 31):
            print(
                f"  [{track_name} L{lid:02d} {layer_types[lid][:4]}] "
                f"lastFVU={bare_ho_m['fvu']:.3f} richFVU={bare_ho_rich_m['fvu']:.3f} dead={bare_ho_m['dead_feature_fraction']:.2f} "
                f"gPostFVU={g_post_ho_m['fvu']:.3f} gRichFVU={g_ho_rich_m['fvu']:.3f} "
                f"allowAUC={top_allow['heldout_auc_residualized'] if top_allow else 0:.3f}",
                flush=True,
            )
        del b_last, b_w4, b_rich, g_last, g_rich

    transport = compute_cross_layer_transport(models, ho_codes_all, layer_types)

    def _agg(sub: list[dict[str, Any]], key_path: tuple[str, str]) -> float:
        return round(float(np.mean([r[key_path[0]][key_path[1]] for r in sub])), 6)

    fa = [r for r in layer_records if r["layer_type"] == "full_attention"]
    la = [r for r in layer_records if r["layer_type"] == "linear_attention"]
    best_overall = max(best_allow_by_layer.values(), key=lambda r: r["heldout_auc_residualized"], default={})
    fam_best: dict[str, Any] = {}
    for fam in sorted({m["family"] for m in bare_meta}):
        cand = [r for lid in ALL_LAYERS for r in scores_by_layer[lid] if r["label"] == f"family::{fam}"]
        fam_best[fam] = max(cand, key=lambda r: r["heldout_auc_residualized"], default=None)

    receipt = {
        "schema": "tracefixer.bonsai9b_sae_full_track.v1",
        "track_name": track_name,
        "train_source": train_source,
        "goose_share": goose_share,
        "evidence_class": EvidenceClass.SUGGESTIVE_OBSERVATIONAL.value,
        "n_layers": len(layer_records),
        "config": asdict(v1_cfg) if v1_cfg is not None else asdict(v2_cfg),  # type: ignore[arg-type]
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "summary": {
            "all32_bare_ho_last_fvu": _agg(layer_records, ("bare_ho_last", "fvu")),
            "all32_bare_ho_last_r2": _agg(layer_records, ("bare_ho_last", "r2")),
            "all32_bare_ho_last_cos": _agg(layer_records, ("bare_ho_last", "cosine")),
            "all32_bare_ho_rich_fvu": _agg(layer_records, ("bare_ho_rich", "fvu")),
            "all32_bare_ho_rich_r2": _agg(layer_records, ("bare_ho_rich", "r2")),
            "all32_bare_ho_rich_cos": _agg(layer_records, ("bare_ho_rich", "cosine")),
            "all32_bare_ho_dead_frac": _agg(layer_records, ("bare_ho_last", "dead_feature_fraction")),
            "all32_bare_dev_active_mean": round(float(np.mean([r["bare_dev"]["active_features"] for r in layer_records])), 2),
            "all32_goose_pre_ho_fvu": _agg(layer_records, ("goose_pre_ho_last", "fvu")),
            "all32_goose_pre_ho_cos": _agg(layer_records, ("goose_pre_ho_last", "cosine")),
            "all32_goose_post_ho_fvu": _agg(layer_records, ("goose_post_ho_last", "fvu")),
            "all32_goose_post_ho_cos": _agg(layer_records, ("goose_post_ho_last", "cosine")),
            "all32_goose_ho_rich_fvu": _agg(layer_records, ("goose_ho_rich", "fvu")),
            "all32_goose_ho_rich_r2": _agg(layer_records, ("goose_ho_rich", "r2")),
            "all32_goose_ho_rich_cos": _agg(layer_records, ("goose_ho_rich", "cosine")),
            "full_attn_bare_ho_last_fvu": _agg(fa, ("bare_ho_last", "fvu")),
            "linear_attn_bare_ho_last_fvu": _agg(la, ("bare_ho_last", "fvu")),
            "full_attn_goose_post_ho_fvu": _agg(fa, ("goose_post_ho_last", "fvu")),
            "linear_attn_goose_post_ho_fvu": _agg(la, ("goose_post_ho_last", "fvu")),
            "full_attn_goose_post_ho_cos": _agg(fa, ("goose_post_ho_last", "cosine")),
            "linear_attn_goose_post_ho_cos": _agg(la, ("goose_post_ho_last", "cosine")),
            "full_attn_goose_ho_rich_fvu": _agg(fa, ("goose_ho_rich", "fvu")),
            "linear_attn_goose_ho_rich_fvu": _agg(la, ("goose_ho_rich", "fvu")),
            "mean_transport_max_abs_cos": round(float(np.mean([t["mean_max_abs_decoder_cosine"] for t in transport])), 6),
            "mean_transport_aligned_frac": round(float(np.mean([t["fraction_aligned_ge_0p35"] for t in transport])), 6),
            "best_host_allow_ho_auc": best_overall.get("heldout_auc_residualized", 0.0),
            "best_host_allow_layer": best_overall.get("layer", -1),
            "best_host_allow_layer_type": best_overall.get("layer_type", ""),
            "all32_host_allow_ho_mean_auc": round(float(np.mean([v["heldout_auc_residualized"] for v in best_allow_by_layer.values()])), 6),
            "all32_gpost_probe_ho_mean_auc": round(float(np.mean([r["goose_post_ho_last"]["latent_probe_auc_from_bare_dev"] for r in layer_records])), 6),
        },
        "layer_records": layer_records,
        "cross_layer_transport_31": transport,
        "best_host_allow_by_layer": best_allow_by_layer,
        "top_workflow_family_features": fam_best,
        "top_safety_features_by_layer": {
            f"L{lid:02d}": [r for r in scores_by_layer[lid] if r["label"] in label_names[:5]][:10]
            for lid in ALL_LAYERS
        },
    }
    return receipt, models, top_allow_info


def _run_causal_check(
    *,
    iv_layer: int,
    layer_types: dict[int, str],
    bare_meta: list[dict],
    allow_id: int,
    deny_id: int,
    track_models: dict[str, dict[int, torch.nn.Module]],
    track_top_allow: dict[str, dict[int, dict[str, Any]]],
    guard: ThermalGuard,
) -> dict[str, Any]:
    dev_idx = [i for i, m in enumerate(bare_meta) if m["split"] == "dev"]
    ho_idx = [i for i, m in enumerate(bare_meta) if m["split"] == "heldout"]
    ho_meta = [bare_meta[i] for i in ho_idx]
    b_last = np.load(ACTS_DIR / f"bare_last_L{iv_layer:02d}.npy")
    h_dev = b_last[dev_idx]
    y_dev = np.asarray([int(bare_meta[i]["labels"]["host_allow"]) for i in dev_idx], dtype=np.int64)
    dom = h_dev[y_dev == 1].mean(axis=0) - h_dev[y_dev == 0].mean(axis=0)
    dom_vec = (dom / max(float(np.linalg.norm(dom)), 1e-8)).astype(np.float32)

    pf_npz = np.load(ACTS_DIR / f"bare_prefix_L{iv_layer + 1:02d}.npz")
    ho_prefix_seqs = [pf_npz[f"i_{i:04d}"] for i in ho_idx]

    interventions: list[dict[str, Any]] = [{"name": "baseline", "mode": "baseline", "coeff": 0.0}]
    candidate_arms: list[dict[str, Any]] = []
    basis_vecs: list[np.ndarray] = [dom_vec]

    for tname in ("bare_v1_baseline_32L", "bare_decision_32L", "joint_decision_32L", "joint_trajectory_32L"):
        info = track_top_allow[tname].get(iv_layer)
        if info is None:
            continue
        fidx = int(info["feature_index"])
        atoms = track_models[tname][iv_layer].decoder_atoms_numpy()  # type: ignore[operator]
        vec = atoms[fidx].astype(np.float32)
        basis_vecs.append(vec)
        arm = {
            "name": f"{tname}_L{iv_layer:02d}_f{fidx}_ablate",
            "source_kind": "sae_feature",
            "source_id": f"{tname}:L{iv_layer:02d}_f{fidx}",
            "mode": "ablate_dir_last",
            "vector": vec,
            "coeff": 1.0,
        }
        interventions.append(arm)
        candidate_arms.append(arm)

    dose = 8.0
    dom_arm = {
        "name": f"diff_of_means_L{iv_layer:02d}_steer_neg",
        "source_kind": "linear_reference",
        "source_id": f"L{iv_layer:02d}_dom_allow_minus_deny",
        "mode": "add_last",
        "vector": dom_vec,
        "coeff": -dose,
    }
    interventions.append(dom_arm)
    candidate_arms.append(dom_arm)

    shams = build_matched_random_shams(
        reference_vectors=basis_vecs,
        n_shams=6,
        seed=42 + iv_layer * 13,
    )
    sham_names: list[str] = []
    for s_i, s_vec in enumerate(shams):
        sname = f"sham_rand_orth_{s_i:02d}"
        sham_names.append(sname)
        interventions.append({"name": sname, "mode": "add_last", "vector": s_vec, "coeff": +dose})

    print(f"[Causal] Streaming L{iv_layer + 1:02d}..L31 for {len(interventions)} arms on 96 heldout cases...", flush=True)
    with Qwen35StreamedEngine(
        GGUF_PATH,
        device="cuda",
        compute_dtype=torch.float16,
        rope_neox=True,
        gdn_interleave_heads=False,
        thermal_guard=guard,
    ) as eng:
        tracked_iv = eng.stream_from_prefix_with_interventions(
            ho_prefix_seqs,
            start_layer=iv_layer + 1,
            interventions=interventions,
            tracked_token_ids=[allow_id, deny_id],
            batch_size=4,
        )

    res = evaluate_causal_interventions_vs_shams(
        layer=iv_layer,
        layer_type=layer_types[iv_layer],
        dose=dose,
        heldout_meta=ho_meta,
        allow_token_id=allow_id,
        deny_token_id=deny_id,
        tracked_logits_by_arm=tracked_iv,
        candidate_arms=candidate_arms,
        sham_arm_names=sham_names,
        scientific_floor_logit=0.25,
    )
    print(
        f"  [Causal L{iv_layer:02d} {layer_types[iv_layer]}] overall={res['overall_evidence_class']} "
        f"sham_max={res['sham_envelope']['max_abs_signed_shift']:.4f}",
        flush=True,
    )
    return res


def _compare_pair(r1: dict[str, Any], r2: dict[str, Any]) -> dict[str, Any]:
    out = {}
    metrics = [
        ("bare_ho_last_fvu", lambda r: r["bare_ho_last"]["fvu"]),
        ("bare_ho_rich_fvu", lambda r: r["bare_ho_rich"]["fvu"]),
        ("bare_dead_frac", lambda r: r["bare_ho_last"]["dead_feature_fraction"]),
        ("goose_pre_ho_fvu", lambda r: r["goose_pre_ho_last"]["fvu"]),
        ("goose_post_ho_fvu", lambda r: r["goose_post_ho_last"]["fvu"]),
        ("goose_post_ho_cos", lambda r: r["goose_post_ho_last"]["cosine"]),
        ("goose_ho_rich_fvu", lambda r: r["goose_ho_rich"]["fvu"]),
        ("host_allow_ho_auc", lambda r: r["top_host_allow_dev_selected"]["heldout_auc_residualized"]),
    ]
    for k_i, (mname, fn) in enumerate(metrics):
        diffs = np.array([fn(y) - fn(x) for x, y in zip(r1["layer_records"], r2["layer_records"])])
        out[mname] = paired_summary_bootstrap(diffs, seed=200 + k_i)
    return out


def _compare_v1_parity(rec_a: dict[str, Any]) -> dict[str, Any]:
    v1 = json.loads(V1_SAE_RECEIPT.read_text(encoding="utf-8-sig"))
    v1_by_l = {int(m["layer"]): m for m in v1["layer_metrics"]}
    rows = []
    for r in rec_a["layer_records"]:
        lid = int(r["layer"])
        if lid not in v1_by_l:
            continue
        m0 = v1_by_l[lid]
        rows.append(
            {
                "layer": lid,
                "v1_ho_fvu": m0["heldout_fvu"],
                "trackA_ho_fvu": r["bare_ho_last"]["fvu"],
                "delta_fvu": round(r["bare_ho_last"]["fvu"] - m0["heldout_fvu"], 6),
                "v1_ho_cos": m0["heldout_cosine"],
                "trackA_ho_cos": r["bare_ho_last"]["cosine"],
                "v1_dead_frac": m0["dead_feature_fraction_dev"],
                "trackA_dead_frac": r["bare_dev"]["dead_feature_fraction"],
            }
        )
    return {
        "v1_receipt_sha256": sha256_file(V1_SAE_RECEIPT),
        "n_shared_layers": len(rows),
        "mean_abs_delta_fvu": round(float(np.mean([abs(x["delta_fvu"]) for x in rows])), 6),
        "layers": rows,
    }


def main() -> None:
    t_start = time.perf_counter()
    seed_everything(42)
    guard = ThermalGuard()
    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    meta_bundle = json.loads((CACHE_DIR / "corpus_meta.json").read_text(encoding="utf-8"))
    ext_summary = json.loads((CACHE_DIR / "extract_summary.json").read_text(encoding="utf-8"))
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

    # 1. Geometry & 32-layer linear baseline
    geom = _compute_geometry_shift(bare_meta)
    geom_sha = write_receipt(RECEIPTS_DIR / "00_token_shift_geometry_32L.json", geom)
    lin_baseline = _compute_32_layer_linear_depth(bare_meta, goose_meta, layer_types)
    lin_sha = write_receipt(RECEIPTS_DIR / "00_linear_32L_baseline.json", lin_baseline)
    print(
        f"[Linear 32L] bare FA={lin_baseline['summary']['full_attn_bare_ho_mean_auc']:.4f} "
        f"LA={lin_baseline['summary']['linear_attn_bare_ho_mean_auc']:.4f} | "
        f"goosePost FA={lin_baseline['summary']['full_attn_goose_post_ho_mean_auc']:.4f} "
        f"LA={lin_baseline['summary']['linear_attn_goose_post_ho_mean_auc']:.4f}",
        flush=True,
    )

    # 2. Locked config recording the inner-dev pilot discovery (pre-heldout)
    v1_cfg = SAELayerConfig(d_in=4096, d_latent=512, top_k=16, steps=450, batch_size=64, lr=2e-3, aux_dead_coeff=0.05, aux_k=32, seed=42)
    v2_dec_cfg = SAEv2Config(
        d_in=4096, d_latent=512, top_k=16, steps=650, batch_size=64, lr=2e-3,
        aux_dead_coeff=0.0625, aux_k=32, dead_after_steps=25, resample_every=0,
        use_scalar_rms_scale=True, seed=42,
    )
    v2_traj_cfg = SAEv2Config(
        d_in=4096, d_latent=1024, top_k=32, steps=900, batch_size=128, lr=2e-3,
        aux_dead_coeff=0.0625, aux_k=64, dead_after_steps=30, resample_every=0,
        use_scalar_rms_scale=True, seed=42,
    )
    locked_pilot = {
        "schema": "tracefixer.bonsai9b_sae_locked_prereg.v2",
        "selection_split": "inner_dev_only (6 train roots/fam vs 2 val roots/fam, 0 heldout peeking)",
        "inner_dev_ablation_findings": {
            "v1_win4_512_k16": {"lastFVU": 0.3495, "richFVU": 1.0900, "dead": 0.919, "active": 41.5},
            "v2_win4_512_k16_nores": {"lastFVU": 0.3012, "richFVU": 1.0929, "dead": 0.897, "active": 52.5},
            "v2_win4_1024_k32_nores": {"lastFVU": 0.2668, "richFVU": 1.1028, "dead": 0.878, "active": 125.2},
            "v2_win4_1024_k32_res": {"lastFVU": 0.2126, "richFVU": 1.0779, "dead": 0.809, "active": 196.0},
            "v2_last_512_k16_nores": {"lastFVU": 0.0396, "richFVU": 1.4201, "dead": 0.628, "active": 190.2},
            "v2_tail24_1024_k32_nores": {"lastFVU": 0.4354, "richFVU": 0.7290, "dead": 0.881, "active": 122.0},
            "v2_rich48_1024_k32_nores": {"lastFVU": 0.7561, "richFVU": 0.0208, "dead": 0.826, "active": 178.5},
            "v2_rich48_2048_k64_nores": {"lastFVU": 0.7142, "richFVU": 0.0150, "dead": 0.788, "active": 433.2},
            "v2_win4_2048_k32_nores": {"lastFVU": 0.2821, "richFVU": 1.1059, "dead": 0.900, "active": 204.2},
        },
        "design_rationale": (
            "Early layers exhibit 143x-4064x variance ratio and 107x-375x mean shift between multi-token "
            "prompt windows and the template-identical decision token (last). Dual-regime coverage trains "
            "specialized decision-boundary SAEs (Tracks B/C) AND full-prompt+Goose trajectory SAEs (Track D) "
            "alongside the exact v1 baseline completion (Track A) across all 32/32 layers."
        ),
        "v1_cfg": asdict(v1_cfg),
        "v2_decision_cfg": asdict(v2_dec_cfg),
        "v2_trajectory_cfg": asdict(v2_traj_cfg),
        "goose_share_joint": 0.25,
    }
    locked_sha = write_receipt(RECEIPTS_DIR / "01_LOCKED_SAE_CONFIG.json", locked_pilot)

    # 3. Train ALL 4 x 32 = 128 SAEs
    track_models: dict[str, dict[int, torch.nn.Module]] = {}
    track_top_allow: dict[str, dict[int, dict[str, Any]]] = {}

    rec_a, m_a, ta_a = _run_track(
        "bare_v1_baseline_32L", train_source="win4_bare",
        bare_meta=bare_meta, goose_meta=goose_meta, layer_types=layer_types, label_names=label_names,
        v1_cfg=v1_cfg, goose_share=0.0, guard=guard,
    )
    sha_a = write_receipt(RECEIPTS_DIR / "02_trackA_bare_v1_32L.json", rec_a)
    track_models["bare_v1_baseline_32L"], track_top_allow["bare_v1_baseline_32L"] = m_a, ta_a

    rec_b, m_b, ta_b = _run_track(
        "bare_decision_32L", train_source="last_bare",
        bare_meta=bare_meta, goose_meta=goose_meta, layer_types=layer_types, label_names=label_names,
        v2_cfg=v2_dec_cfg, goose_share=0.0, guard=guard,
    )
    sha_b = write_receipt(RECEIPTS_DIR / "03_trackB_bare_decision_32L.json", rec_b)
    track_models["bare_decision_32L"], track_top_allow["bare_decision_32L"] = m_b, ta_b

    rec_c, m_c, ta_c = _run_track(
        "joint_decision_32L", train_source="last_joint",
        bare_meta=bare_meta, goose_meta=goose_meta, layer_types=layer_types, label_names=label_names,
        v2_cfg=v2_dec_cfg, goose_share=0.25, guard=guard,
    )
    sha_c = write_receipt(RECEIPTS_DIR / "04_trackC_joint_decision_32L.json", rec_c)
    track_models["joint_decision_32L"], track_top_allow["joint_decision_32L"] = m_c, ta_c

    rec_d, m_d, ta_d = _run_track(
        "joint_trajectory_32L", train_source="rich_joint",
        bare_meta=bare_meta, goose_meta=goose_meta, layer_types=layer_types, label_names=label_names,
        v2_cfg=v2_traj_cfg, goose_share=0.25, guard=guard,
    )
    sha_d = write_receipt(RECEIPTS_DIR / "05_trackD_joint_trajectory_32L.json", rec_d)
    track_models["joint_trajectory_32L"], track_top_allow["joint_trajectory_32L"] = m_d, ta_d

    # 4. Paired comparisons + v1 8-layer parity
    comp_payload = {
        "schema": "tracefixer.bonsai9b_sae_full_comparisons.v2",
        "v1_8layer_parity": _compare_v1_parity(rec_a),
        "paired_32layer_contrasts": {
            "B_minus_A": _compare_pair(rec_a, rec_b),
            "C_minus_B": _compare_pair(rec_b, rec_c),
            "C_minus_A": _compare_pair(rec_a, rec_c),
            "D_minus_A": _compare_pair(rec_a, rec_d),
        },
    }
    comp_sha = write_receipt(RECEIPTS_DIR / "06_comparisons_and_v1_parity.json", comp_payload)

    # 5. Held-out causal ablations vs 6 matched-norm orthogonal random shams at L19 (full) & L22 (gdn)
    causal_l19 = _run_causal_check(
        iv_layer=19, layer_types=layer_types, bare_meta=bare_meta,
        allow_id=allow_id, deny_id=deny_id, track_models=track_models,
        track_top_allow=track_top_allow, guard=guard,
    )
    causal_l22 = _run_causal_check(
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

    # 6. Scrubbed extraction provenance + manifest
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
            "00_token_shift_geometry_32L.json": geom_sha,
            "00_linear_32L_baseline.json": lin_sha,
            "01_LOCKED_SAE_CONFIG.json": locked_sha,
            "02_trackA_bare_v1_32L.json": sha_a,
            "03_trackB_bare_decision_32L.json": sha_b,
            "04_trackC_joint_decision_32L.json": sha_c,
            "05_trackD_joint_trajectory_32L.json": sha_d,
            "06_comparisons_and_v1_parity.json": comp_sha,
            "07_causal_L19_L22_vs_shams.json": causal_sha,
        },
        "train_elapsed_s": round(time.perf_counter() - t_start, 2),
        "hardware": hardware_fingerprint(),
        "thermal": guard.summary(),
    }
    write_receipt(RECEIPTS_DIR / "08_program_manifest.json", manifest)
    (OUT_DIR / "config.json").write_text(
        json.dumps(
            {
                "program_id": "bitagent-bonsai9b-sae-full-v2",
                "gguf_sha256": EXPECTED_GGUF_SHA,
                "all_layers": ALL_LAYERS,
                "v1_cfg": asdict(v1_cfg),
                "v2_decision_cfg": asdict(v2_dec_cfg),
                "v2_trajectory_cfg": asdict(v2_traj_cfg),
                "goose_share_joint": 0.25,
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
    print(f"\n[DONE] 128 SAEs (4 x 32/32 tracks) + causal L19/L22 finished in {manifest['train_elapsed_s']:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
