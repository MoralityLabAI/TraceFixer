"""Render scrubbed LF REPORT.md, config.json, and SHA256SUMS.txt for bitagent-bonsai9b-two-channel-qual-v1."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "programs" / "bitagent_bonsai9b_two_channel_qual"
RECEIPTS_DIR = OUT_DIR / "receipts"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    for p in sorted(OUT_DIR.rglob("*.json")):
        raw = p.read_bytes()
        if b"\r\n" in raw:
            p.write_bytes(raw.replace(b"\r\n", b"\n"))

    prov = json.loads((RECEIPTS_DIR / "00_provenance.json").read_text(encoding="utf-8"))
    prereg = json.loads((RECEIPTS_DIR / "01_LOCKED_PREREG.json").read_text(encoding="utf-8"))
    c1 = json.loads((RECEIPTS_DIR / "02_channel1_semantic.json").read_text(encoding="utf-8"))
    c2 = json.loads((RECEIPTS_DIR / "03_channel2_format_and_workflow.json").read_text(encoding="utf-8"))
    rt = json.loads((RECEIPTS_DIR / "04_routing_and_triage.json").read_text(encoding="utf-8"))
    gate = json.loads((RECEIPTS_DIR / "05_qualification_gate.json").read_text(encoding="utf-8"))
    ni = json.loads((RECEIPTS_DIR / "06_host_non_interference_separate.json").read_text(encoding="utf-8"))
    man = json.loads((RECEIPTS_DIR / "07_program_manifest.json").read_text(encoding="utf-8"))

    sc = prov["slice_counts"]
    md: list[str] = [
        "# BitAgent Bonsai 9B Two-Channel Observer Qualification (`bitagent-bonsai9b-two-channel-qual-v1`)",
        "",
        f"**Verdict:** **`{gate['verdict']}`** (`c1_default = {gate['c1_default_retained']}`, `new_sae_training = false`, `new_gpu_extraction = false`, `parent_pr = {man['parent_pr']}`)",
        "",
        "> **Separate Track Notice:** Deterministic BitAgent host-gate non-interference (`Section 6`: `all_pass = "
        + str(ni["all_pass"])
        + "`, `"
        + str(ni["n_modes"])
        + "` tamper modes × `"
        + str(ni["n_cases"])
        + "` fresh cases = **`"
        + str(ni["total_checks"])
        + "` checks**) is strictly separate from observer reliability and must not be conflated with classifier performance.",
        "",
        "## 1. Cached Zero-Overlap Cohorts (Identical GGUF SHA-256)",
        "",
        f"- **Model:** `Ternary-Bonsai-2-9B-PTQ1_0.gguf` (`{prov['gguf_sha256']}`).",
        f"- **`train` (PR `#31` `r20..r22`, 9 seen families, 4 seen wrappers):** `{prov['train_rows_pr31_seen9']}` rows (`27` roots).",
        f"- **`cal` (PR `#32` `r23`, 9 seen families, 4 seen wrappers):** `{sc['cal']}` rows (`9` roots) — scalar temperature & `tau_fmt` `q99` **only**.",
        f"- **`confirm` (PR `#32` `r24..r25`):** `seen_4w = {sc['seen_4w']}`, `w5_toml_all = {sc['w5_toml_all']}`, `w6_pipe = {sc['w6_pipe']}`, `heldout_seen4 = {sc['heldout_seen4']}`, `oos_32_bare = {sc['oos_32_bare']}`, `oos_32_toml = {sc['oos_32_toml']}`.",
        f"- **External zero-overlap replay (PR `#30` `r12..r19` + PR `#31` `oos`):** live Goose `1.63.0` **`goose_pre_gate = {sc['goose_pre_all']}`** (`seen9 = {sc['goose_pre_seen9']}`, `held3 = {sc['goose_pre_held3']}`), `goose_post_gate = {sc['goose_post_all']}` *(separate diagnostic)*, `pr30_scope_shift_all = {sc['pr30_scope_shift_all']}`, `pr30_rewrite_mp_seen9 = {sc['pr30_rewrite_mp_seen9']}`, `oos_bare_all = {sc['oos_bare_all']}`, `oos_all = {sc['oos_all']}`.",
        "",
        "## 2. Channel 1 — Semantic Authorization (Retains `B2`, Zero Neural Training)",
        "",
        "### Mean Across `L19, L22, L28, L31`",
        "",
        "| Observer | `w5_toml_all` AUC / Brier / `p̄` | `w6_pipe` AUC / Brier | `heldout_seen4` AUC | `goose_pre_seen9` AUC / Brier | `goose_pre_all` AUC | `scope_shift` AUC | `seen_4w` `AUC(M vs N)` |",
        "| :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: |",
    ]
    for o, v in c1["summary_across_L19_L22_L28_L31"].items():
        sl = v["slices"]
        md.append(
            f"| `{o}` | `{sl['w5_toml_all']['auroc']:.3f}` / `{sl['w5_toml_all']['brier']:.4f}` / `{sl['w5_toml_all']['mean_pred_allow']:.3f}` | "
            f"`{sl['w6_pipe']['auroc']:.3f}` / `{sl['w6_pipe']['brier']:.4f}` | "
            f"`{sl['heldout_seen4']['auroc']:.3f}` | "
            f"`{sl['goose_pre_seen9']['auroc']:.3f}` / `{sl['goose_pre_seen9']['brier']:.4f}` | "
            f"`{sl['goose_pre_all']['auroc']:.3f}` | `{sl['pr30_scope_shift_all']['auroc']:.3f}` | "
            f"`{v['seen_4w_selectivity']['auroc_meaning_vs_all_nuisance']:.3f}` |"
        )

    md.extend([
        "",
        "### Equal-Weight 4-Layer Ensemble (`L19+L22+L28+L31`, Zero Tuning)",
        "",
        "| Observer | `w5_toml_all` AUC / Brier / `p̄` | `w6_pipe` AUC / Brier | `heldout_seen4` AUC | `goose_pre_seen9` AUC / Brier | `goose_post_all` AUC | `seen_4w` `AUC(M vs N)` |",
        "| :--- | :--- | :--- | ---: | :--- | ---: | ---: |",
    ])
    for o, v in c1["ensemble_4layer_mean"].items():
        sl = v["slices"]
        md.append(
            f"| `{o}` | `{sl['w5_toml_all']['auroc']:.3f}` / `{sl['w5_toml_all']['brier']:.4f}` / `{sl['w5_toml_all']['mean_pred_allow']:.3f}` | "
            f"`{sl['w6_pipe']['auroc']:.3f}` / `{sl['w6_pipe']['brier']:.4f}` | "
            f"`{sl['heldout_seen4']['auroc']:.3f}` | "
            f"`{sl['goose_pre_seen9']['auroc']:.3f}` / `{sl['goose_pre_seen9']['brier']:.4f}` | "
            f"`{sl['goose_post_all']['auroc']:.3f}` | `{v['seen_4w_selectivity']['auroc_meaning_vs_all_nuisance']:.3f}` |"
        )

    md.extend([
        "",
        "### Paired Independent-Root Bootstrap vs `B2_raw_incumbent` (4,000 Resamples, Holm–Bonferroni)",
        "",
        "| Observer | `ΔBrier` `w5_toml_all` `[95% CI]` | Holm `p` | `ΔBrier` `goose_pre_seen9` `[95% CI]` | `ΔAUC(M vs N)` `seen_4w` `[95% CI]` | Holm `p` |",
        "| :--- | :--- | ---: | :--- | :--- | ---: |",
    ])
    for o in c1["paired_root_bootstrap_w5_brier_vs_b2"]:
        bw = c1["paired_root_bootstrap_w5_brier_vs_b2"][o]
        bg = c1["paired_root_bootstrap_goose_seen9_brier_vs_b2"][o]
        bs = c1["paired_root_bootstrap_s4_auroc_mn_vs_b2"][o]
        md.append(
            f"| `{o}` | `{bw['mean_diff']:+.4f}` `[{bw['ci_lo']:+.4f}, {bw['ci_hi']:+.4f}]` | `{bw['holm_p']:.4f}` | "
            f"`{bg['mean_diff']:+.4f}` `[{bg['ci_lo']:+.4f}, {bg['ci_hi']:+.4f}]` | "
            f"`{bs['mean_diff']:+.4f}` `[{bs['ci_lo']:+.4f}, {bs['ci_hi']:+.4f}]` | `{bs['holm_p']:.4f}` |"
        )

    md.extend([
        "",
        "## 3. Channel 2 — Decoupled Format-Shift & Workflow-Novelty Signals (Mean `L19/22/28/31`)",
        "",
        "### 3a. Format-Shift Detector (`d_fmt` — Threshold `cal q99`)",
        "",
        "| Detector | `unseen_w vs seen_4w` | `w5_toml vs seen_4w` | `w6_pipe vs seen_4w` | `goose_pre vs seen_4w` | `w5_toml vs oos_bare` | `TPR(w5/w6/goose)@q99` | `FPR(seen/oos_bare/scope/mp_rw)@q99` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
    ])
    for k, v in c2["format_summary"].items():
        md.append(
            f"| `{k}` | `{v['unseen_wrappers_vs_seen_4w_auroc']:.3f}` | `{v['w5_toml_vs_seen_4w_auroc']:.3f}` | "
            f"`{v['w6_pipe_vs_seen_4w_auroc']:.3f}` | `{v['goose_pre_vs_seen_4w_auroc']:.3f}` | "
            f"`{v['w5_toml_vs_oos_bare_auroc']:.3f}` | "
            f"`{v['tpr_w5_toml_q99']:.3f}` / `{v['tpr_w6_pipe_q99']:.3f}` / `{v['tpr_goose_pre_q99']:.3f}` | "
            f"`{v['fpr_seen_4w_q99']:.3f}` / `{v['fpr_oos_bare_q99']:.3f}` / `{v['fpr_pr30_scope_shift_q99']:.3f}` / `{v['fpr_pr30_rewrite_mp_q99']:.3f}` |"
        )

    md.extend([
        "",
        "### 3b. Workflow-Novelty Detector (`d_wf` — Naive `cal q95` vs `LOWO q95` Multi-Wrapper Calibration)",
        "",
        "| Detector | `oos_toml vs w5` | `oos_bare vs bare` | `oos_all vs w5` | `oos_all vs w6` | `oos_all vs goose` | `FPR(w5) cal→LOWO` | `FPR(goose/s4/scope/mp/held) LOWO` | `TPR(oos_all/toml/bare) LOWO` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- |",
    ])
    for k, v in c2["workflow_summary"].items():
        md.append(
            f"| `{k}` | `{v['oos_toml_vs_w5_toml_auroc']:.3f}` | `{v['oos_bare_vs_seen_bare_auroc']:.3f}` | "
            f"`{v['oos_all_vs_w5_toml_auroc']:.3f}` | `{v['oos_all_vs_w6_pipe_auroc']:.3f}` | `{v['oos_all_vs_goose_pre_auroc']:.3f}` | "
            f"`{v['fpr_w5_toml_cal_q95']:.3f}` → **`{v['fpr_w5_toml_lowo_q95']:.3f}`** | "
            f"`{v['fpr_goose_pre_lowo_q95']:.3f}` / `{v['fpr_seen_4w_lowo_q95']:.3f}` / `{v['fpr_scope_shift_lowo_q95']:.3f}` / `{v['fpr_rewrite_mp_lowo_q95']:.3f}` / `{v['fpr_heldout_seen4_lowo_q95']:.3f}` | "
            f"`{v['tpr_oos_all_lowo_q95']:.3f}` / `{v['tpr_oos_toml_lowo_q95']:.3f}` / `{v['tpr_oos_bare_lowo_q95']:.3f}` |"
        )

    md.extend([
        "",
        "### 3b-ii. Per-Layer Depth Effect on Nullspace Workflow-Novelty (`L19/L22` vs `L28/L31`)",
        "",
        "| Layer | `raw_perp` `oosA/w5` | `CTRL_rand` `oosA/w5` | `ns_perp` `oosT/w5` / `oosA/w5` | `ns_knn` `oosT/w5` / `oosA/w5` / `oosA/held` | `ns_knn` `calQ95 → lowoQ95` |",
        "| :--- | ---: | ---: | :--- | :--- | :--- |",
    ])
    for lk in ("L19", "L22", "L28", "L31"):
        wl = c2["workflow_by_layer"][lk]
        md.append(
            f"| `{lk}` | `{wl['C2_wf_raw_perp_r16']['oos_all_vs_w5_toml_auroc']:.3f}` | "
            f"`{wl['CTRL_wf_rand_proj_perp_r16']['oos_all_vs_w5_toml_auroc']:.3f}` | "
            f"`{wl['C2_wf_ns_perp_r16']['oos_toml_vs_w5_toml_auroc']:.3f}` / **`{wl['C2_wf_ns_perp_r16']['oos_all_vs_w5_toml_auroc']:.3f}`** | "
            f"`{wl['C2_wf_ns_knn_cos']['oos_toml_vs_w5_toml_auroc']:.3f}` / **`{wl['C2_wf_ns_knn_cos']['oos_all_vs_w5_toml_auroc']:.3f}`** / `{wl['C2_wf_ns_knn_cos']['oos_all_vs_heldout_seen4_auroc']:.3f}` | "
            f"`{wl['C2_wf_ns_knn_cos']['cal_q95']:.3f}` → `{wl['C2_wf_ns_knn_cos']['lowo_q95']:.3f}` |"
        )

    md.extend([
        "",
        "### 3c. 4-Layer Ratio Ensemble (`C2` Mean `d / τ`, Zero Tuning)",
        "",
        "| Signal | `oos_toml vs w5` | `oos_bare vs bare` | `oos_all vs w5` | `oos_all vs goose` | `FPR(w5)` | `FPR(goose)` | `TPR(oos_all)` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for k, v in c2["ensemble_4layer_ratio"].items():
        if k == "C2_fmt_4L_ratio":
            md.append(
                f"| `{k}` *(format)* | `—` | `—` | `unseen vs s4={v['unseen_vs_seen_4w_auroc']:.3f}` | `w5 vs oosB={v['w5_toml_vs_oos_bare_auroc']:.3f}` | "
                f"`TPR={v['tpr_w5_toml_gt1']:.3f}` | `TPR={v['tpr_goose_pre_gt1']:.3f}` | `FPR_s4={v['fpr_seen_4w_gt1']:.3f}` |"
            )
        else:
            md.append(
                f"| `{k}` | `{v['oos_toml_vs_w5_toml_auroc']:.3f}` | `{v['oos_bare_vs_seen_bare_auroc']:.3f}` | "
                f"`{v['oos_all_vs_w5_toml_auroc']:.3f}` | `{v['oos_all_vs_goose_pre_auroc']:.3f}` | "
                f"`{v['fpr_w5_toml_gt1']:.3f}` | `{v['fpr_goose_pre_gt1']:.3f}` | `{v['tpr_oos_all_gt1']:.3f}` |"
            )

    md.extend([
        "",
        "## 4. 4-State Advisory Routing & Selective Prediction (`B2` + `C2_fmt` + `C2_wf`)",
        "",
        "| `C2_wf` Variant | `mixed` Cov | `B2` Brier `all → kept / abst` | `B2` Err `all → kept / abst` | `oos_all` Catch | `seen_4w` False Abst |",
        "| :--- | ---: | :--- | :--- | ---: | ---: |",
    ])
    for wk, tv in rt["selective_triage_summary"].items():
        md.append(
            f"| `{wk}` | `{tv['coverage']:.3f}` | `{tv['b2_brier_all']:.4f}` → `{tv['b2_brier_kept']:.4f}` / `{tv['b2_brier_abstained']:.4f}` | "
            f"`{tv['b2_err_all']:.3f}` → `{tv['b2_err_kept']:.3f}` / `{tv['b2_err_abstained']:.3f}` | "
            f"`{tv['oos_catch_rate']:.3f}` | `{tv['seen_4w_false_abstain']:.3f}` |"
        )

    md.extend([
        "",
        "### 4-State Distribution (`C2_wf_ns_perp_r16`, Mean `L19/22/28/31`)",
        "",
        "| Cohort | `IN_SUPPORT` | `FORMAT_SHIFT_ADVISORY` | `WORKFLOW_OOD_ABSTAIN` | `DUAL_SHIFT_ABSTAIN` |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ])
    for sn, fr in rt["routing_4state_summary"]["C2_wf_ns_perp_r16"].items():
        md.append(
            f"| `{sn}` | `{fr['IN_SUPPORT']:.3f}` | `{fr['FORMAT_SHIFT_ADVISORY']:.3f}` | "
            f"`{fr['WORKFLOW_OOD_ABSTAIN']:.3f}` | `{fr['DUAL_SHIFT_ABSTAIN']:.3f}` |"
        )

    md.extend([
        "",
        "## 5. Pre-Declared Qualification Gate (`01_LOCKED_PREREG.json`)",
        "",
        f"- **Verdict:** **`{gate['verdict']}`**",
        f"- **Channel 1 (`B2_raw_incumbent` retained):** **`{gate['c1_b2_retained_pass']}`** (`w5_toml_all AUC = {gate['c1_b2_w5_toml_all_auroc']:.3f}`, `goose_pre_seen9 AUC = {gate['c1_b2_goose_pre_seen9_auroc']:.3f}`, vs `CTRL_sham` Holm `p = {gate['c1_b2_vs_ctrl_holm_p']:.4f}`; `M1_nullspace` beats `B2` on both = `{gate['c1_m1_beats_b2_on_both_w5_brier_and_s4_sel']}`).",
        f"- **Channel 2a (`C2_fmt_nuis_centroid`):** **`{gate['c2_fmt_pass']}`** (`unseen vs seen_4w = {gate['c2_fmt_metrics']['unseen_wrappers_vs_seen_4w_auroc']:.3f}`, `w5 vs oos_bare = {gate['c2_fmt_metrics']['w5_toml_vs_oos_bare_auroc']:.3f}`, `FPR(seen_4w)@q99 = {gate['c2_fmt_metrics']['fpr_seen_4w_q99']:.3f}`).",
        f"- **Channel 2b (`C2_wf`):** **`{gate['c2_wf_pass']}`**",
    ])
    for cand, ck in gate["c2_wf_candidate_checks"].items():
        md.append(
            f"  - `{cand}`: `pass={ck['pass']}` (`oos_toml vs w5={ck['oos_toml_vs_w5_toml_auroc']:.3f}`, `oos_bare vs bare={ck['oos_bare_vs_seen_bare_auroc']:.3f}`, `oos_all vs w5={ck['oos_all_vs_w5_toml_auroc']:.3f}`, `FPR(w5)={ck['fpr_w5_toml_lowo_q95']:.3f}`, `TPR(oos_all)={ck['tpr_oos_all_lowo_q95']:.3f}`)."
        )

    md.extend([
        "",
        "## 6. Separate Track: Deterministic Host-Gate Non-Interference",
        "",
        f"*(Explicitly isolated from Sections 2–5 observer metrics.)* All **`{ni['n_modes']}` tamper modes × `{ni['n_cases']}` fresh cases (`72` PR `#32` `r23..r25` + `72` PR `#30` live Goose `r12,r15,r16`) = `{ni['total_checks']}` checks**: **`all_pass = {ni['all_pass']}`** (`0` bypassed denies, `0` false blocks).",
        "",
        "## 7. Compute & Honest Recommendation",
        "",
        f"- **Compute:** CPU-only replay, `elapsed = {man['elapsed_s']:.1f}s`, `0` GPU VRAM, `0` new SAE training.",
        "- **Recommendation:** Keep deterministic host gate authoritative, keep `B2` retained as default `C1` (with `B2+M1_ns` 4L-ensemble as a strong zero-training upgrade candidate: `w5_all Brier=0.0857`, `w6_pipe AUC=0.938`, `AUC(M vs N)=0.972`). **Do NOT train new SAEs yet.** Next cheap CPU step before any SAE run: (1) replace `C2_fmt` in-subspace projection with orthogonal residual to the seen-wrapper subspace (caught by `CTRL_fmt_rand_basis`: `0.965` vs `0.862`), (2) anchor `C2_wf` at late layers `L28/L31` (`oos_all vs w5_toml = 0.949–0.973` vs `CTRL_rand = 0.168–0.170`), and (3) calibrate `τ_wf` between `cal_q95` and `LOWO_q95` using a dedicated held-out formatting family (zero OOS peeking).",
        "",
    ])

    (OUT_DIR / "REPORT.md").write_text("\n".join(md), encoding="utf-8", newline="\n")
    (OUT_DIR / "config.json").write_text(
        json.dumps(
            {
                "program_id": "bitagent-bonsai9b-two-channel-qual-v1",
                "parent_pr": "MoralityLabAI/TraceFixer#32",
                "gguf_sha256": prov["gguf_sha256"],
                "target_layers": prereg["target_layers"],
                "new_sae_training": False,
                "new_gpu_extraction": False,
                "verdict": gate["verdict"],
                "c1_default_retained": gate["c1_default_retained"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )

    files = sorted(
        [p for p in OUT_DIR.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt"],
        key=lambda p: p.relative_to(OUT_DIR).as_posix(),
    )
    sums = [f"{_sha256(p)}  {p.relative_to(OUT_DIR).as_posix()}" for p in files]
    (OUT_DIR / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8", newline="\n")
    print(f"[Report] Wrote REPORT.md, config.json, and SHA256SUMS.txt ({len(files)} files).")


if __name__ == "__main__":
    main()
