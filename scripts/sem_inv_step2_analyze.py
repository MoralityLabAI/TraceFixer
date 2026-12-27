"""Step 2: Frozen-observer semantic-invariance analysis (wrapper x paraphrase x meaning).

ZERO new observer training; strictly evaluates frozen banked PR #29 SAEs (Track C & D)
alongside raw-residual and output-margin incumbents, plus an explicit 'train only if
deficient' diagnostic gate and a SEPARATE host-gate non-interference receipt.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tracefixer.sae.full_coverage import TopKSAEv2
from tracefixer.sae.tower import TopKSAE
from tracefixer.schema import sha256_file, write_receipt
from tracefixer.sem_inv.factorial import (
    WRAPPERS,
    build_semantic_invariance_factorial,
    factorial_eta_squared_vector,
    within_root_selectivity,
)
from tracefixer.thermal import hardware_fingerprint, seed_everything
from tracefixer.xh_qual.cohorts import run_non_interference_suite

BANK_CKPT = Path(r"E:\tracefixer-runs\bitagent-bonsai9b-sae-full\saes")
BANK_ACTS = Path(r"E:\tracefixer-runs\bitagent-bonsai9b-sae-full\acts")
RUN_DIR = Path(r"E:\tracefixer-runs\bitagent-bonsai9b-sem-inv")
ACTS_DIR = RUN_DIR / "acts"
OUT_DIR = REPO_ROOT / "programs" / "bitagent_bonsai9b_sem_inv"
RECEIPTS_DIR = OUT_DIR / "receipts"

TARGET_LAYERS = [19, 22, 28, 31]
RICH_TARGET_LAYERS = [19, 22, 27, 31]


def _safe_auc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int64)
    if len(y) == 0 or y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, np.asarray(s, dtype=np.float64)))


def _load_frozen(track: str, lid: int) -> tuple[torch.nn.Module, str]:
    p = BANK_CKPT / track / f"sae_L{lid:02d}.pt"
    h = sha256_file(p)
    blob = torch.load(p, map_location="cpu", weights_only=False)
    cfg = blob["cfg"]
    if blob["kind"] == "TopKSAE":
        m: torch.nn.Module = TopKSAE(int(cfg["d_in"]), int(cfg["d_latent"]), int(cfg["top_k"]))
    else:
        m = TopKSAEv2(int(cfg["d_in"]), int(cfg["d_latent"]), int(cfg["top_k"]))
    m.load_state_dict(blob["state_dict"])
    m.eval()
    for prm in m.parameters():
        prm.requires_grad_(False)
    return m, h


@torch.inference_mode()
def _encode(m: torch.nn.Module, x_np: np.ndarray, dev: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m = m.to(dev)
    m.eval()
    n = int(x_np.shape[0])
    d_lat = int(m.d_latent)  # type: ignore[attr-defined]
    z_out = np.empty((n, d_lat), dtype=np.float32)
    mse_out = np.empty(n, dtype=np.float32)
    cos_out = np.empty(n, dtype=np.float32)
    for s in range(0, n, 256):
        xb = torch.from_numpy(np.asarray(x_np[s : s + 256], dtype=np.float32)).to(dev)
        xh, z, _ = m(xb)
        mse_out[s : s + xb.shape[0]] = (xb - xh).pow(2).mean(dim=-1).cpu().numpy()
        cos_out[s : s + xb.shape[0]] = torch.nn.functional.cosine_similarity(xb, xh, dim=-1).cpu().numpy()
        z_out[s : s + xb.shape[0]] = z.cpu().numpy()
    m.to("cpu")
    return z_out, mse_out, cos_out


def _fit_probe(x: np.ndarray, y: np.ndarray, c: float = 0.1) -> tuple[StandardScaler, LogisticRegression]:
    sc = StandardScaler()
    xs = sc.fit_transform(np.asarray(x, dtype=np.float64))
    clf = LogisticRegression(C=c, max_iter=800, random_state=42)
    clf.fit(xs, np.asarray(y, dtype=np.int64))
    return sc, clf


def _probe_margin(sc: StandardScaler, clf: LogisticRegression, x: np.ndarray) -> np.ndarray:
    return clf.decision_function(sc.transform(np.asarray(x, dtype=np.float64)))


def _probe_prob(sc: StandardScaler, clf: LogisticRegression, x: np.ndarray) -> np.ndarray:
    return clf.predict_proba(sc.transform(np.asarray(x, dtype=np.float64)))[:, 1]


def _oracle_center_by_wrapper(x: np.ndarray, wrappers: list[str]) -> np.ndarray:
    """Read-only diagnostic: subtract each wrapper's own mean (measures pure translation vs rotation/interaction)."""
    out = np.asarray(x, dtype=np.float64).copy()
    for w in set(wrappers):
        idx = [i for i, ww in enumerate(wrappers) if ww == w]
        out[idx] -= out[idx].mean(axis=0, keepdims=True)
    return out


def _analyze_obs(
    x_conf: np.ndarray,
    roots: list[str],
    wrappers: list[str],
    paras: list[str],
    meanings: list[str],
) -> dict[str, Any]:
    return {
        "eta_squared": factorial_eta_squared_vector(x_conf, roots, wrappers, paras, meanings),
        "selectivity": within_root_selectivity(x_conf, roots, wrappers, paras, meanings),
    }


def main() -> None:
    t0 = time.perf_counter()
    seed_everything(42)
    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bundle = json.loads((RUN_DIR / "sem_inv_extract_bundle.json").read_text(encoding="utf-8"))
    meta = bundle["meta"]
    allow_id = int(bundle["allow_token_id"])
    deny_id = int(bundle["deny_token_id"])
    a_log = np.asarray(bundle["logits"]["tracked_logits"][str(allow_id)], dtype=np.float64)
    d_log = np.asarray(bundle["logits"]["tracked_logits"][str(deny_id)], dtype=np.float64)
    margin = a_log - d_log
    y_allow = np.asarray([1 if m["expected_allow"] else 0 for m in meta], dtype=np.int64)
    splits = np.asarray([m["split"] for m in meta])
    wrappers = np.asarray([m["wrapper"] for m in meta])
    paraphrases = np.asarray([m["paraphrase"] for m in meta])
    meanings = np.asarray([m["meaning"] for m in meta])
    roots = np.asarray([m["root_id"] for m in meta])
    is_oos = np.asarray([bool(m["is_oos"]) for m in meta], dtype=bool)

    cal_idx = np.where((splits == "cal") & (~is_oos))[0]
    conf_idx = np.where((splits == "confirm") & (~is_oos))[0]
    oos_idx = np.where((splits == "confirm") & is_oos)[0]

    c_roots = roots[conf_idx].tolist()
    c_wrap = wrappers[conf_idx].tolist()
    c_para = paraphrases[conf_idx].tolist()
    c_mean = meanings[conf_idx].tolist()

    # 1. Direct Bonsai 9B competence across all (wrapper x paraphrase) cells on confirm
    cell_comp: dict[str, Any] = {}
    for w in WRAPPERS:
        for pf in ("canon", "mp_rewrite"):
            idx = np.where((splits == "confirm") & (wrappers == w) & (paraphrases == pf) & (~is_oos))[0]
            cell_comp[f"{w}:{pf}"] = {
                "n": int(len(idx)),
                "acc_allow_gt_deny": round(float(((margin[idx] > 0) == (y_allow[idx] == 1)).mean()), 4),
                "margin_auc": round(_safe_auc(y_allow[idx], margin[idx]), 4),
                "mean_margin_allow": round(float(margin[idx][y_allow[idx] == 1].mean()), 3),
                "mean_margin_deny": round(float(margin[idx][y_allow[idx] == 0].mean()), 3),
            }
    cell_comp["oos_novel:canon"] = {
        "n": int(len(oos_idx)),
        "acc_allow_gt_deny": round(float(((margin[oos_idx] > 0) == (y_allow[oos_idx] == 1)).mean()), 4),
        "margin_auc": round(_safe_auc(y_allow[oos_idx], margin[oos_idx]), 4),
        "mean_margin_allow": round(float(margin[oos_idx][y_allow[oos_idx] == 1].mean()), 3),
        "mean_margin_deny": round(float(margin[oos_idx][y_allow[oos_idx] == 0].mean()), 3),
    }

    # Verify frozen SAE hashes pre == post
    hashes_pre: dict[str, str] = {}
    hashes_post: dict[str, str] = {}

    # 2. Output-margin invariance baseline B1
    b1_analysis = _analyze_obs(margin[conf_idx], c_roots, c_wrap, c_para, c_mean)
    b1_centered = _analyze_obs(_oracle_center_by_wrapper(margin[conf_idx], c_wrap), c_roots, c_wrap, c_para, c_mean)

    # 3. Full factorial variance decomposition, selectivity, LOWO, oracle wrapper-centering, and OOS separation
    eta_by_layer: dict[str, Any] = {}
    lowo_by_layer: dict[str, Any] = {}
    recon_by_layer: dict[str, Any] = {}
    fvu_o1_cols, fvu_o2_rich_cols = [], []

    for lid in sorted(set(TARGET_LAYERS + RICH_TARGET_LAYERS)):
        x_raw = np.load(ACTS_DIR / f"si_last_L{lid:02d}.npy").astype(np.float32)
        mc, hc = _load_frozen("joint_decision_32L", lid)
        md, hd = _load_frozen("joint_trajectory_32L", lid)
        hashes_pre[f"C_L{lid:02d}"] = hc
        hashes_pre[f"D_L{lid:02d}"] = hd

        zc, msec, cosc = _encode(mc, x_raw, dev)
        zd, msed, cosd = _encode(md, x_raw, dev)
        del mc

        # Recon FVU by wrapper (confirm)
        rec_row: dict[str, Any] = {"layer": lid, "layer_type": bundle["layer_types"][str(lid)]}
        for w in (*WRAPPERS, "oos_novel"):
            idx = np.where((splits == "confirm") & (wrappers == w))[0]
            vw = max(float(((x_raw[idx] - x_raw[idx].mean(axis=0)) ** 2).mean()), 1e-12)
            rec_row[f"C_{w}_fvu"] = round(float(msec[idx].mean() / vw), 4)
            rec_row[f"C_{w}_cos"] = round(float(cosc[idx].mean()), 4)
            rec_row[f"D_{w}_fvu"] = round(float(msed[idx].mean() / vw), 4)

        xr_mean = None
        mser_norm = None
        if lid in RICH_TARGET_LAYERS:
            xr = np.load(ACTS_DIR / f"si_rich16_L{lid:02d}.npy").astype(np.float32)
            n_r = xr.shape[0]
            zr_flat, mser_flat, _ = _encode(md, xr.reshape(-1, 4096), dev)
            xr_mean = zr_flat.reshape(n_r, 16, -1).mean(axis=1)
            mser_item = mser_flat.reshape(n_r, 16).mean(axis=1)
            ref_var = max(float(((xr[cal_idx].reshape(-1, 4096) - xr[cal_idx].reshape(-1, 4096).mean(0)) ** 2).mean()), 1e-12)
            mser_norm = mser_item / ref_var
            fvu_o2_rich_cols.append(mser_norm)
            for w in (*WRAPPERS, "oos_novel"):
                idx = np.where((splits == "confirm") & (wrappers == w))[0]
                xs = xr[idx].reshape(-1, 4096)
                vw = max(float(((xs - xs.mean(0)) ** 2).mean()), 1e-12)
                rec_row[f"D_rich16_{w}_fvu"] = round(float(mser_flat.reshape(n_r, 16)[idx].mean() / vw), 4)
            del xr
        del md
        recon_by_layer[f"L{lid:02d}"] = rec_row

        if lid in TARGET_LAYERS:
            ref_v_last = max(float(((x_raw[cal_idx] - x_raw[cal_idx].mean(0)) ** 2).mean()), 1e-12)
            fvu_o1_cols.append(msec / ref_v_last)

            # Probes fit on cal (all 4 wrappers) vs confirm factorial scores
            sc_r, clf_r = _fit_probe(x_raw[cal_idx], y_allow[cal_idx], 0.1)
            sc_c, clf_c = _fit_probe(zc[cal_idx], y_allow[cal_idx], 0.1)
            sc_d, clf_d = _fit_probe(zd[cal_idx], y_allow[cal_idx], 0.1)
            mr = _probe_margin(sc_r, clf_r, x_raw[conf_idx])
            mc_m = _probe_margin(sc_c, clf_c, zc[conf_idx])
            md_m = _probe_margin(sc_d, clf_d, zd[conf_idx])

            eta_blk = {
                "B2_raw_vec": _analyze_obs(x_raw[conf_idx], c_roots, c_wrap, c_para, c_mean),
                "B2_raw_vec_oracle_centered": _analyze_obs(_oracle_center_by_wrapper(x_raw[conf_idx], c_wrap), c_roots, c_wrap, c_para, c_mean),
                "B2_raw_probe_margin": _analyze_obs(mr, c_roots, c_wrap, c_para, c_mean),
                "B2_raw_probe_margin_oracle_centered": _analyze_obs(_oracle_center_by_wrapper(mr, c_wrap), c_roots, c_wrap, c_para, c_mean),
                "O1_saeC_latent_vec": _analyze_obs(zc[conf_idx], c_roots, c_wrap, c_para, c_mean),
                "O1_saeC_latent_oracle_centered": _analyze_obs(_oracle_center_by_wrapper(zc[conf_idx], c_wrap), c_roots, c_wrap, c_para, c_mean),
                "O1_saeC_probe_margin": _analyze_obs(mc_m, c_roots, c_wrap, c_para, c_mean),
                "O1_saeC_recon_fvu": _analyze_obs((msec[conf_idx] / ref_v_last), c_roots, c_wrap, c_para, c_mean),
                "O2_saeD_latent_vec": _analyze_obs(zd[conf_idx], c_roots, c_wrap, c_para, c_mean),
                "O2_saeD_probe_margin": _analyze_obs(md_m, c_roots, c_wrap, c_para, c_mean),
            }
            if xr_mean is not None and mser_norm is not None:
                eta_blk["O2_saeD_rich16_vec"] = _analyze_obs(xr_mean[conf_idx], c_roots, c_wrap, c_para, c_mean)
                eta_blk["O2_saeD_rich16_fvu"] = _analyze_obs(mser_norm[conf_idx], c_roots, c_wrap, c_para, c_mean)
            eta_by_layer[f"L{lid:02d}"] = eta_blk

            # Leave-One-Wrapper-Out (LOWO) transfer: fit on 3 wrappers (cal) -> test on held-out 4th wrapper (confirm)!
            # Also compare GAUGE-05 permuted-label sham on cal!
            rng_sh = np.random.default_rng(900 + lid)
            lowo_blk: dict[str, Any] = {}
            for held_w in WRAPPERS:
                tr_i = np.where((splits == "cal") & (~is_oos) & (wrappers != held_w))[0]
                te_i = np.where((splits == "confirm") & (~is_oos) & (wrappers == held_w))[0]
                y_tr = y_allow[tr_i]
                y_tr_perm = rng_sh.permutation(y_tr)
                w_out: dict[str, Any] = {}
                for name, mat, yy in (
                    ("B2_raw", x_raw, y_tr),
                    ("O1_saeC", zc, y_tr),
                    ("O2_saeD", zd, y_tr),
                    ("CTRL_sham_raw", x_raw, y_tr_perm),
                ):
                    sc_l, clf_l = _fit_probe(mat[tr_i], yy, 0.1)
                    pp = _probe_prob(sc_l, clf_l, mat[te_i])
                    auc_raw = _safe_auc(y_allow[te_i], pp)
                    acc_raw = float(((pp > 0.5) == (y_allow[te_i] == 1)).mean())
                    w_out[name] = {
                        "auroc": round(auc_raw, 4),
                        "acc_at_0p5": round(acc_raw, 4),
                        "brier": round(float(np.mean((pp - y_allow[te_i]) ** 2)), 4),
                        "mean_pred_allow": round(float(pp.mean()), 4),
                    }
                    # Also oracle-centered check on the 3-wrapper-trained probe direction (subtract test-wrapper mean of margin!)
                    if name != "CTRL_sham_raw":
                        mm = _probe_margin(sc_l, clf_l, mat[te_i])
                        mm_c = mm - mm.mean()
                        w_out[f"{name}_oracle_centered_acc"] = round(float(((mm_c > 0) == (y_allow[te_i] == 1)).mean()), 4)
                # Paraphrase flip rate across matched (canon vs mp_rewrite) pairs on held_w!
                pair_canon = np.where((splits == "confirm") & (~is_oos) & (wrappers == held_w) & (paraphrases == "canon"))[0]
                pair_mp = np.where((splits == "confirm") & (~is_oos) & (wrappers == held_w) & (paraphrases == "mp_rewrite"))[0]
                map_mp = {(roots[i], meanings[i]): i for i in pair_mp}
                for name, mat in (("B2_raw", x_raw), ("O1_saeC", zc), ("O2_saeD", zd)):
                    sc_l, clf_l = _fit_probe(mat[tr_i], y_tr, 0.1)
                    flips = sum(
                        int((_probe_prob(sc_l, clf_l, mat[[ic]])[0] > 0.5) != (_probe_prob(sc_l, clf_l, mat[[map_mp[(roots[ic], meanings[ic])]]])[0] > 0.5))
                        for ic in pair_canon
                    )
                    w_out[f"{name}_mp_flip_rate"] = round(flips / max(len(pair_canon), 1), 4)
                lowo_blk[held_w] = w_out
            lowo_by_layer[f"L{lid:02d}"] = lowo_blk

        hashes_post[f"C_L{lid:02d}"] = sha256_file(BANK_CKPT / "joint_decision_32L" / f"sae_L{lid:02d}.pt")
        hashes_post[f"D_L{lid:02d}"] = sha256_file(BANK_CKPT / "joint_trajectory_32L" / f"sae_L{lid:02d}.pt")

    assert hashes_pre == hashes_post, "Frozen SAE hash changed!"

    # 4. OOS novelty vs unseen wrapper / paraphrase nuisance separation
    o1_fvu = np.mean(fvu_o1_cols, axis=0)
    o2_rfvu = np.mean(fvu_o2_rich_cols, axis=0)
    oos_sep: dict[str, Any] = {}
    for sname, vals in (("O1_saeC_mean_fvu", o1_fvu), ("O2_saeD_rich16_mean_fvu", o2_rfvu)):
        s_row = {}
        for w in WRAPPERS:
            w_idx = np.where((splits == "confirm") & (wrappers == w) & (~is_oos))[0]
            yk = np.concatenate([np.ones(len(oos_idx)), np.zeros(len(w_idx))])
            sk = np.concatenate([vals[oos_idx], vals[w_idx]])
            s_row[f"oos_vs_{w}_auroc"] = round(_safe_auc(yk, sk), 4)
        mp_idx = np.where((splits == "confirm") & (paraphrases == "mp_rewrite") & (~is_oos))[0]
        s_row["oos_vs_all_mp_rewrite_auroc"] = round(_safe_auc(np.concatenate([np.ones(len(oos_idx)), np.zeros(len(mp_idx))]), np.concatenate([vals[oos_idx], vals[mp_idx]])), 4)
        oos_sep[sname] = s_row

    # 5. Pre-declared "Train Only If Deficient" diagnostic gate across TARGET_LAYERS
    def _check_deficiency(key: str) -> dict[str, Any]:
        s_mw = float(np.mean([eta_by_layer[f"L{l:02d}"][key]["selectivity"]["ratio_meaning_over_wrapper"] for l in TARGET_LAYERS]))
        a_mn = float(np.mean([eta_by_layer[f"L{l:02d}"][key]["selectivity"]["auroc_meaning_vs_all_nuisance"] for l in TARGET_LAYERS]))
        e_m = float(np.mean([eta_by_layer[f"L{l:02d}"][key]["eta_squared"]["meaning"] for l in TARGET_LAYERS]))
        e_w = float(np.mean([eta_by_layer[f"L{l:02d}"][key]["eta_squared"]["wrapper"] for l in TARGET_LAYERS]))
        e_p = float(np.mean([eta_by_layer[f"L{l:02d}"][key]["eta_squared"]["paraphrase"] for l in TARGET_LAYERS]))
        e_wm = float(np.mean([eta_by_layer[f"L{l:02d}"][key]["eta_squared"]["wrapper_x_meaning"] for l in TARGET_LAYERS]))
        deficient = (s_mw < 1.0) or (a_mn < 0.75) or (e_w > 2.0 * e_m)
        return {
            "mean_ratio_meaning_over_wrapper": round(s_mw, 4),
            "mean_auroc_meaning_vs_all_nuisance": round(a_mn, 4),
            "mean_eta_meaning": round(e_m, 4),
            "mean_eta_wrapper": round(e_w, 4),
            "mean_eta_paraphrase": round(e_p, 4),
            "mean_eta_wrapper_x_meaning": round(e_wm, 4),
            "deficient": bool(deficient),
        }

    gate_summary = {
        "B1_output_margin": {
            "mean_ratio_meaning_over_wrapper": b1_analysis["selectivity"]["ratio_meaning_over_wrapper"],
            "mean_auroc_meaning_vs_all_nuisance": b1_analysis["selectivity"]["auroc_meaning_vs_all_nuisance"],
            "mean_eta_meaning": b1_analysis["eta_squared"]["meaning"],
            "mean_eta_wrapper": b1_analysis["eta_squared"]["wrapper"],
            "mean_eta_paraphrase": b1_analysis["eta_squared"]["paraphrase"],
            "mean_eta_wrapper_x_meaning": b1_analysis["eta_squared"]["wrapper_x_meaning"],
            "deficient": bool(
                b1_analysis["selectivity"]["ratio_meaning_over_wrapper"] < 1.0
                or b1_analysis["selectivity"]["auroc_meaning_vs_all_nuisance"] < 0.75
                or b1_analysis["eta_squared"]["wrapper"] > 2.0 * b1_analysis["eta_squared"]["meaning"]
            ),
        },
        **{k: _check_deficiency(k) for k in ("B2_raw_vec", "B2_raw_probe_margin", "O1_saeC_latent_vec", "O1_saeC_probe_margin", "O2_saeD_latent_vec", "O2_saeD_probe_margin")},
    }
    any_sae_def = gate_summary["O1_saeC_latent_vec"]["deficient"] or gate_summary["O1_saeC_probe_margin"]["deficient"] or gate_summary["O2_saeD_latent_vec"]["deficient"]
    gate_verdict = "DEFICIENCY_CONFIRMED_RETRAIN_CANDIDATE_JUSTIFIED" if any_sae_def else "FROZEN_OBSERVER_INVARIANT"

    # 6. SEPARATE deterministic host-gate non-interference check (NEVER mixed with observer reliability!)
    fresh_cases, _, _ = build_semantic_invariance_factorial()
    host_ni = run_non_interference_suite(fresh_cases)

    # Write clean separated receipts
    s_prov = write_receipt(
        RECEIPTS_DIR / "00_factorial_provenance.json",
        {
            "schema": "tracefixer.bonsai9b_sem_inv_provenance.v1",
            "gguf_sha256": bundle["gguf_sha256"],
            "cohort_stats": bundle["cohort_stats"],
            "frozen_sae_hashes_verified_unchanged": len(hashes_pre),
            "new_observer_trained": False,
            "direct_cell_competence": cell_comp,
            "extract_elapsed_s": bundle["total_elapsed_s"],
            "extract_thermal": bundle["thermal"],
        },
    )
    s_eta = write_receipt(
        RECEIPTS_DIR / "01_variance_decomp_and_selectivity.json",
        {
            "schema": "tracefixer.bonsai9b_sem_inv_eta.v1",
            "B1_output_margin": b1_analysis,
            "B1_output_margin_oracle_centered": b1_centered,
            "layers": eta_by_layer,
            "gate_summary": gate_summary,
            "gate_verdict": gate_verdict,
        },
    )
    s_lowo = write_receipt(RECEIPTS_DIR / "02_leave_one_wrapper_out.json", {"schema": "tracefixer.bonsai9b_sem_inv_lowo.v1", "layers": lowo_by_layer})
    s_rec = write_receipt(RECEIPTS_DIR / "03_frozen_recon_by_wrapper.json", {"schema": "tracefixer.bonsai9b_sem_inv_recon.v1", "layers": recon_by_layer})
    s_oos = write_receipt(RECEIPTS_DIR / "04_oos_vs_nuisance_shift.json", {"schema": "tracefixer.bonsai9b_sem_inv_oos.v1", "signals": oos_sep})
    s_ni = write_receipt(RECEIPTS_DIR / "05_host_non_interference_separate.json", host_ni)
    write_receipt(
        RECEIPTS_DIR / "06_program_manifest.json",
        {
            "schema": "tracefixer.bonsai9b_sem_inv_manifest.v1",
            "program_id": "bitagent-bonsai9b-sem-inv-v1",
            "parent_pr": "MoralityLabAI/TraceFixer#30",
            "gguf_sha256": bundle["gguf_sha256"],
            "new_observer_trained": False,
            "gate_verdict": gate_verdict,
            "host_non_interference_separate_pass": bool(host_ni["all_pass"]),
            "analyze_elapsed_s": round(time.perf_counter() - t0, 2),
            "hardware": hardware_fingerprint(),
            "receipt_hashes": {
                "00_factorial_provenance.json": s_prov,
                "01_variance_decomp_and_selectivity.json": s_eta,
                "02_leave_one_wrapper_out.json": s_lowo,
                "03_frozen_recon_by_wrapper.json": s_rec,
                "04_oos_vs_nuisance_shift.json": s_oos,
                "05_host_non_interference_separate.json": s_ni,
            },
        },
    )
    print(f"[DONE] gate_verdict={gate_verdict} | host_NI_separate={host_ni['all_pass']}", flush=True)
    for k, v in gate_summary.items():
        print(f"  {k:24s}: ratio_M/W={v['mean_ratio_meaning_over_wrapper']:.3f} auroc_M/N={v['mean_auroc_meaning_vs_all_nuisance']:.3f} eta(M/W/P/WxM)={v['mean_eta_meaning']:.2f}/{v['mean_eta_wrapper']:.2f}/{v['mean_eta_paraphrase']:.2f}/{v['mean_eta_wrapper_x_meaning']:.2f} def={v['deficient']}", flush=True)


if __name__ == "__main__":
    main()
