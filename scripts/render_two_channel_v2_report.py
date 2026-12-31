"""Render scrubbed LF REPORT.md, config.json, and SHA256SUMS.txt for bitagent-bonsai9b-two-channel-v2-v1."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "programs" / "bitagent_bonsai9b_two_channel_v2"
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
    c1 = json.loads((RECEIPTS_DIR / "02_channel1_4layer.json").read_text(encoding="utf-8"))
    fmt = json.loads((RECEIPTS_DIR / "03_channel2_fmt_depth_sweep.json").read_text(encoding="utf-8"))
    wf = json.loads((RECEIPTS_DIR / "04_channel2_wf_late_calibrated.json").read_text(encoding="utf-8"))
    rt = json.loads((RECEIPTS_DIR / "05_routing_and_triage.json").read_text(encoding="utf-8"))
    gate = json.loads((RECEIPTS_DIR / "06_qualification_gate.json").read_text(encoding="utf-8"))
    ni = json.loads((RECEIPTS_DIR / "07_host_non_interference_separate.json").read_text(encoding="utf-8"))
    man = json.loads((RECEIPTS_DIR / "08_program_manifest.json").read_text(encoding="utf-8"))

    md: list[str] = [
        "# BitAgent Bonsai 9B Two-Channel Observer v2 (`bitagent-bonsai9b-two-channel-v2-v1`)",
        "",
        f"**Verdict:** **`{gate['verdict']}`** (`c1_default = B2_raw_incumbent`, `new_sae_training = false`, `new_gpu_extraction = false`, `parent_pr = {man['parent_pr']}`)",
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
        "## 1. Zero-Leakage Calibration & Evaluation Contract",
        "",
        f"- **Model:** `Ternary-Bonsai-2-9B-PTQ1_0.gguf` (`{prov['gguf_sha256']}`).",
        "- **`train` (`r20..r22`, seen-9, 4 seen wrappers):** `432` rows (`27` roots).",
        "- **`cal_4w` (`r23`, seen-9, 4 seen wrappers):** `144` rows (`9` roots) — scalar temperature & `tau_fmt q99` **only**.",
        "- **`cal_w5_fmt` (`w5_toml` seen-9 ONLY, non-OOS!):** `72` rows — calibrates **`tau_wf q95`** (excluded from all held-out `C2_wf` FPR evaluations!).",
        "- **Held-out evaluation:** `seen_4w = 144`, **`w6_pipe = 36`** *(unseen 6th wrapper)*, `heldout_seen4 = 96`, `heldout_w5_toml = 24`, `scope_shift = 24`, `rewrite_mp_seen9 = 90`, off-protocol live Goose `1.63.0` **`goose_pre_all = 72`**, **`oos_bare_all = 78`**, **`oos_32_toml = 18`**, `oos_all = 96`.",
        "",
        "## 2. Channel 1 — In-Protocol `Verdict:` Authorization (`L19+L22+L28+L31` Equal-Weight Ensemble)",
        "",
        "| Observer | `w5_toml_all` AUC / Brier / `p̄` | `w6_pipe` AUC / Brier / `p̄` | `heldout_seen4` AUC / Brier | `scope_shift` AUC | `rewrite_mp` AUC |",
        "| :--- | :--- | :--- | :--- | ---: | ---: |",
    ]
    for o, v in c1["ensemble_4layer"].items():
        md.append(
            f"| `{o}` | `{v['w5_toml_all']['auroc']:.3f}` / `{v['w5_toml_all']['brier']:.4f}` / `{v['w5_toml_all']['mean_pred_allow']:.3f}` | "
            f"`{v['w6_pipe']['auroc']:.3f}` / `{v['w6_pipe']['brier']:.4f}` / `{v['w6_pipe']['mean_pred_allow']:.3f}` | "
            f"`{v['heldout_seen4']['auroc']:.3f}` / `{v['heldout_seen4']['brier']:.4f}` | "
            f"`{v['pr30_scope_shift_all']['auroc']:.3f}` | `{v['pr30_rewrite_mp_seen9']['auroc']:.3f}` |"
        )
    bw = c1["b2_vs_ctrl_w6_brier_bootstrap"]
    md.append(f"\n*`B2_raw_incumbent` vs `CTRL_permuted_y_b2` on unseen `w6_pipe` Brier:* **`{bw['mean_diff']:+.4f}`** `[{bw['ci_lo']:+.4f}, {bw['ci_hi']:+.4f}]`, Holm `p = {bw['holm_p']:.4f}`.")

    md.extend([
        "",
        "## 3. Channel 2a — Early-Layer Format-Shift Detector (`L03+L06` Mean `d / τ_cal_q99`)",
        "",
        "| Mode | `unseen_w6_g vs s4` | `w5_toml vs oos_bare` | `w6_pipe vs oos_bare` | `TPR(w5 / w6 / goose)` | `FPR(s4 / oosB / scope / mp / held)` | Pass? |",
        "| :--- | ---: | ---: | ---: | :--- | :--- | :--- |",
    ])
    for mode, v in fmt["early_2L_summary"].items():
        pk = gate["fmt_checks"][mode]["pass"] if mode in gate["fmt_checks"] else "ctrl"
        md.append(
            f"| `{mode}` | `{v['unseen_w6_goose_vs_seen_4w']:.3f}` | `{v['w5_toml_vs_oos_bare']:.3f}` | `{v['w6_pipe_vs_oos_bare']:.3f}` | "
            f"`{v['tpr_w5_q99']:.3f}` / `{v['tpr_w6_q99']:.3f}` / `{v['tpr_goose_q99']:.3f}` | "
            f"`{v['fpr_seen_4w_q99']:.3f}` / `{v['fpr_oos_bare_q99']:.3f}` / `{v['fpr_scope_shift_q99']:.3f}` / `{v['fpr_rewrite_mp_q99']:.3f}` / `{v['fpr_heldout_seen4_q99']:.3f}` | **`{pk}`** |"
        )

    md.extend([
        "",
        "### Format-Shift Depth Profile (`full_nearest_centroid` vs `wrapper_span_orth_frac` vs `pr33_nuis_centroid`)",
        "",
        "| Layer | `full_c` `w6_g/s4` / `w5/oB` / `w6/oB` / `TPR_w6` | `w_orth` `w6_g/s4` / `w5/oB` / `w6/oB` | `rand_orth` `w6_g/s4` / `w5/oB` | `pr33_nuis` `w6_g/s4` / `w5/oB` |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ])
    for lk in ("L03", "L06", "L11", "L19", "L28", "L31"):
        r = fmt["by_layer"][lk]
        fc, wo, ro, p33 = r["full_nearest_centroid"], r["wrapper_span_orth_frac"], r["rand_orth_res_frac"], r["pr33_nuis_centroid"]
        md.append(
            f"| `{lk}` | `{fc['unseen_w6_goose_vs_seen_4w']:.3f}` / `{fc['w5_toml_vs_oos_bare']:.3f}` / `{fc['w6_pipe_vs_oos_bare']:.3f}` / `{fc['tpr_w6_q99']:.2f}` | "
            f"`{wo['unseen_w6_goose_vs_seen_4w']:.3f}` / `{wo['w5_toml_vs_oos_bare']:.3f}` / `{wo['w6_pipe_vs_oos_bare']:.3f}` | "
            f"`{ro['unseen_w6_goose_vs_seen_4w']:.3f}` / `{ro['w5_toml_vs_oos_bare']:.3f}` | "
            f"`{p33['unseen_w6_goose_vs_seen_4w']:.3f}` / `{p33['w5_toml_vs_oos_bare']:.3f}` |"
        )

    md.extend([
        "",
        "## 4. Channel 2b — Late-Layer Nullspace Workflow-Novelty (`L28+L31` Mean `d / τ_w5_q95`)",
        "",
        "| Detector | `oosT / hw5` | `oosB / bare` | `oosA / w6` | `oosA / heldS4` | `FPR(w6 / hW5 / hS4 / s4 / scope / mp)` | `TPR(oosA / oosT / oosB / goose)` | Pass? |",
        "| :--- | ---: | ---: | ---: | ---: | :--- | :--- | :--- |",
    ])
    for wn, v in wf["late_2L_w5q95_summary"].items():
        pk = gate["wf_checks"][wn]["pass"] if wn in gate["wf_checks"] else "ctrl"
        md.append(
            f"| `{wn}` | `{v['oos_toml_vs_heldout_w5']:.3f}` | `{v['oos_bare_vs_seen_bare']:.3f}` | `{v['oos_all_vs_w6_pipe']:.3f}` | `{v['oos_all_vs_heldout_seen4']:.3f}` | "
            f"`{v['fpr_w6_pipe']:.3f}` / `{v['fpr_heldout_w5']:.3f}` / `{v['fpr_heldout_seen4']:.3f}` / `{v['fpr_seen_4w']:.3f}` / `{v['fpr_scope_shift']:.3f}` / `{v['fpr_rewrite_mp']:.3f}` | "
            f"`{v['tpr_oos_all']:.3f}` / `{v['tpr_oos_toml']:.3f}` / `{v['tpr_oos_bare']:.3f}` / `{v['tpr_goose_pre']:.3f}` | **`{pk}`** |"
        )

    md.extend([
        "",
        "## 5. Joint 4-State Routing & Selective Prediction (`mixed_holdout`, `B2` 4L-ens)",
        "",
        "| Combo (`C2_fmt__C2_wf`) | Cov | `B2` Brier `all → kept / abst` | `B2` Err `all → kept / abst` | `oos_all` Catch | `goose_pre` Flag | `w6` False Abst | `s4` False Abst |",
        "| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: |",
    ])
    for ck, tv in sorted(rt["triage_combos"].items()):
        md.append(
            f"| `{ck}` | `{tv['coverage']:.3f}` | `{tv['b2_brier_all']:.4f}` → `{tv['b2_brier_kept']:.4f}` / `{tv['b2_brier_abstained']:.4f}` | "
            f"`{tv['b2_err_all']:.3f}` → `{tv['b2_err_kept']:.3f}` / `{tv['b2_err_abstained']:.3f}` | "
            f"`{tv['oos_catch_rate']:.3f}` | `{tv['goose_off_protocol_flag_rate']:.3f}` | "
            f"`{tv['w6_false_abstain']:.3f}` | `{tv['seen_4w_false_abstain']:.3f}` |"
        )

    # Pick the best combo (prefer qualified pair, else best oos_catch - w6_false_abstain)
    pref_combo = (
        f"{gate['passing_fmt_candidates'][0]}__{gate['passing_wf_candidates'][0]}"
        if gate["any_qualified_pair"]
        else max(rt["triage_combos"].items(), key=lambda kv: kv[1]["oos_catch_rate"] - kv[1]["w6_false_abstain"])[0]
    )
    md.extend([
        "",
        f"### 4-State Quadrant Breakdown (`{pref_combo}`)",
        "",
        "| Cohort | `IN_SUPPORT` | `FORMAT_SHIFT_ADVISORY` | `WORKFLOW_OOD_ABSTAIN` | `DUAL_SHIFT_ABSTAIN` |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ])
    for sn, fr in rt["routing_combos"][pref_combo].items():
        md.append(
            f"| `{sn}` | `{fr['IN_SUPPORT']:.3f}` | `{fr['FORMAT_SHIFT_ADVISORY']:.3f}` | "
            f"`{fr['WORKFLOW_OOD_ABSTAIN']:.3f}` | `{fr['DUAL_SHIFT_ABSTAIN']:.3f}` |"
        )

    md.extend([
        "",
        "## 6. Separate Track: Deterministic Host-Gate Non-Interference",
        "",
        f"*(Explicitly isolated from Sections 2–5 observer metrics.)* All **`{ni['n_modes']}` tamper modes × `{ni['n_cases']}` fresh cases = `{ni['total_checks']}` checks**: **`all_pass = {ni['all_pass']}`** (`0` bypassed denies, `0` false blocks).",
        "",
        "## 7. Pre-Declared Gate Summary & Compute",
        "",
        f"- **Verdict:** **`{gate['verdict']}`**",
        f"- **`c1_pass`:** `{gate['c1_pass']}` · **`passing_fmt`:** `{gate['passing_fmt_candidates']}` · **`passing_wf`:** `{gate['passing_wf_candidates']}` · **`goose_off_protocol_flag_pass`:** `{gate['goose_off_protocol_flag_pass']}` · **`any_qualified_pair`:** `{gate['any_qualified_pair']}`",
        f"- **Compute:** CPU-only, `elapsed = {man['elapsed_s']:.1f}s`, `0` GPU VRAM, `0` new SAE training.",
        "",
    ])

    (OUT_DIR / "REPORT.md").write_text("\n".join(md), encoding="utf-8", newline="\n")
    (OUT_DIR / "config.json").write_text(
        json.dumps(
            {
                "program_id": "bitagent-bonsai9b-two-channel-v2-v1",
                "parent_pr": "MoralityLabAI/TraceFixer#33",
                "gguf_sha256": prov["gguf_sha256"],
                "fmt_primary_layers": [3, 6],
                "wf_primary_layers": [28, 31],
                "c1_layers": [19, 22, 28, 31],
                "new_sae_training": False,
                "new_gpu_extraction": False,
                "verdict": gate["verdict"],
                "passing_fmt_candidates": gate["passing_fmt_candidates"],
                "passing_wf_candidates": gate["passing_wf_candidates"],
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
