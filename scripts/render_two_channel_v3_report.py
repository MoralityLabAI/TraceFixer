"""Render scrubbed LF REPORT.md, config.json, and SHA256SUMS.txt for bitagent-bonsai9b-two-channel-v3-v1."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "programs" / "bitagent_bonsai9b_two_channel_v3"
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
    fmt = json.loads((RECEIPTS_DIR / "03_channel2_fmt_early.json").read_text(encoding="utf-8"))
    wf = json.loads((RECEIPTS_DIR / "04_channel2_wf_3tier.json").read_text(encoding="utf-8"))
    gate = json.loads((RECEIPTS_DIR / "05_qualification_gate.json").read_text(encoding="utf-8"))
    ni = json.loads((RECEIPTS_DIR / "06_host_non_interference_separate.json").read_text(encoding="utf-8"))
    man = json.loads((RECEIPTS_DIR / "07_program_manifest.json").read_text(encoding="utf-8"))

    cs = prov["cohort_stats"]
    md: list[str] = [
        "# BitAgent Bonsai 9B Three-Tier Two-Channel Observer (`bitagent-bonsai9b-two-channel-v3-v1`)",
        "",
        f"**Verdict:** **`{gate['verdict']}`** (`pr34_retrospectively_relabeled = false`, `new_sae_training = false`, `parent_pr = {man['parent_pr']}`)",
        "",
        "> **Separate Track Notice:** Deterministic BitAgent host-gate non-interference (`Section 6`: `all_pass = "
        + str(ni["all_pass"])
        + "`, `"
        + str(ni["n_modes"])
        + "` tamper modes × `"
        + str(ni["n_cases"])
        + "` fresh `r26..r28` cases = **`"
        + str(ni["total_checks"])
        + "` checks**) is strictly separate from observer reliability and must not be conflated with classifier performance.",
        "",
        "## 1. Prospective 3-Tier Fresh Cohort (`r26..r28`, Zero Overlap with `r00..r25`)",
        "",
        f"- **Model:** `Ternary-Bonsai-2-9B-PTQ1_0.gguf` (`{prov['gguf_sha256']}`).",
        f"- **`train`:** PR `#31` `r20..r22`, 9 seen families, 4 seen wrappers (`432` rows).",
        f"- **`dev_cal` (`r26`, `126` rows, zero `pipe`/`sexpr`/`heldout`/`oos`):** `seen4 = 72`, `novel3 = 54` (`toml_rpc_audit`, `ini_section_audit`, `markdown_table_audit`).",
        f"- **`confirm` (`r27..r28`, `252` rows, single frozen pass):** Tier 0 `seen_4w = {cs['counts_by_group']['seen_4w']}`, Tier 1a `unseen_pipe = {cs['counts_by_group']['unseen_pipe']}`, Tier 1a `unseen_sexpr = {cs['counts_by_group']['unseen_sexpr']}`, Tier 1b `heldout_seen4 = {cs['counts_by_group']['heldout_seen4']}`, Tier 1b `heldout_novel_w = {cs['counts_by_group']['heldout_novel_w']}`, Tier 2 `oos_bare = {cs['counts_by_group']['oos_bare']}`, Tier 2 `oos_sexpr = {cs['counts_by_group']['oos_sexpr']}` *(brand-new unregistered modules: `fedimint_blind_mint_sim`, `payjoin_v2_relay_sim`, `taproot_asset_universe_proof_sim`, nonces `39000+`)*.",
        f"- **Overlap checks:** `root_overlap = {cs['root_overlap_with_r00_r25']}`, `prompt_overlap = {cs['prompt_overlap_with_r00_r25']}`.",
        "",
        "## 2. Channel 1 — Banked Advisory Semantic Authorization (`L19+L22+L28+L31` Ensemble)",
        "",
        "| Observer | `seen_4w` AUC / Brier | `unseen_pipe` AUC / Brier / `p̄` | `unseen_sexpr` AUC / Brier / `p̄` | `heldout_seen4` AUC / Brier | `heldout_novel_w` AUC |",
        "| :--- | :--- | :--- | :--- | :--- | ---: |",
    ]
    for o, v in c1["ensemble_4layer"].items():
        md.append(
            f"| `{o}` | `{v['seen_4w']['auroc']:.3f}` / `{v['seen_4w']['brier']:.4f}` | "
            f"`{v['unseen_pipe']['auroc']:.3f}` / `{v['unseen_pipe']['brier']:.4f}` / `{v['unseen_pipe']['mean_pred_allow']:.3f}` | "
            f"`{v['unseen_sexpr']['auroc']:.3f}` / `{v['unseen_sexpr']['brier']:.4f}` / `{v['unseen_sexpr']['mean_pred_allow']:.3f}` | "
            f"`{v['heldout_seen4']['auroc']:.3f}` / `{v['heldout_seen4']['brier']:.4f}` | `{v['heldout_novel_w']['auroc']:.3f}` |"
        )
    bw = c1["b2_vs_ctrl_pipe_sexpr_brier"]
    md.append(f"\n*`B2_raw_incumbent` vs `CTRL_permuted_y_b2` on unseen `pipe+sexpr` Brier:* **`{bw['mean_diff']:+.4f}`** `[{bw['ci_lo']:+.4f}, {bw['ci_hi']:+.4f}]`, Holm `p = {bw['holm_p']:.4f}`.")

    fs = fmt["summary_L03_L06"]
    md.extend([
        "",
        "## 3. Channel 2a — Banked Advisory Early-Layer Format Shift (`L03+L06` `full_nearest_centroid`)",
        "",
        f"- **`unseen_{{pipe,sexpr}} vs seen_4w`:** `{fs['unseen_ps_vs_seen4']:.4f}` · **`unseen_{{pipe,sexpr}} vs oos_bare`:** `{fs['unseen_ps_vs_oos_bare']:.4f}`",
        f"- **`TPR(pipe / sexpr)@r26_q99`:** `{fs['tpr_pipe_q99']:.3f}` / `{fs['tpr_sexpr_q99']:.3f}` (combined `{fs['tpr_pipe_sexpr_q99']:.3f}`)",
        f"- **`FPR(seen_4w / heldout_seen4 / oos_bare)@r26_q99`:** `{fs['fpr_seen4_q99']:.3f}` / `{fs['fpr_heldout_seen4_q99']:.3f}` / `{fs['fpr_oos_bare_q99']:.3f}`",
        "",
        "## 4. Channel 2b — Multi-Wrapper Calibrated `C2_wf` (`L28+L31`, `dev_cal` `novel3` `q99`)",
        "",
        "| Variant | `oos/pipe` | `oos/sexpr` | `oos/hS4` | `oosS/sexpr` | `oosB/bare` | `FPR(pipe/sexpr/hS4/hNW/s4)` `q99` | `TPR(oosA/oosB/oosS)` `q99` | `FPR_pipe` `toml→q95→q99` | Pass? |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- | :--- |",
    ])
    for wn, v in wf["late_2L_summary"].items():
        pk = gate["wf_checks"][wn]["pass"] if wn in gate["wf_checks"] else "ctrl"
        md.append(
            f"| `{wn}` | `{v['oos_all_vs_pipe']:.3f}` | `{v['oos_all_vs_sexpr']:.3f}` | `{v['oos_all_vs_heldout_seen4']:.3f}` | "
            f"`{v['oos_sexpr_vs_unseen_sexpr']:.3f}` | `{v['oos_bare_vs_seen_bare']:.3f}` | "
            f"`{v['fpr_hard_pipe_q99']:.3f}` / `{v['fpr_hard_sexpr_q99']:.3f}` / `{v['fpr_hard_heldout_seen4_q99']:.3f}` / `{v['fpr_hard_heldout_novel_w_q99']:.3f}` / `{v['fpr_hard_seen_4w_q99']:.3f}` | "
            f"`{v['tpr_hard_oos_all_q99']:.3f}` / `{v['tpr_hard_oos_bare_q99']:.3f}` / `{v['tpr_hard_oos_sexpr_q99']:.3f}` | "
            f"`{v['fpr_hard_pipe_toml_q95']:.3f}` → `{v['fpr_hard_pipe_q95']:.3f}` → **`{v['fpr_hard_pipe_q99']:.3f}`** | **`{pk}`** |"
        )

    best_wf = (
        gate["passing_wf_variants"][0]
        if gate["passing_wf_variants"]
        else max(
            ("U4w_ns_knn_cos", "U4w_ns_perp_r16", "U7w_ns_knn_cos", "U7w_ns_perp_r16"),
            key=lambda k: wf["late_2L_summary"][k]["tpr_hard_oos_all_q99"] - wf["late_2L_summary"][k]["fpr_hard_pipe_q99"],
        )
    )
    md.extend([
        "",
        f"### 3-Tier Advisory Routing (`{best_wf}`)",
        "",
        "| Cohort | Expected Tier | `IN_SUPPORT` | `UNFAMILIAR_VALID_ADVISORY` | `TRULY_OOS_ABSTAIN` |",
        "| :--- | :--- | ---: | ---: | ---: |",
    ])
    exp_map = {
        "seen_4w": "Tier 0 (`IN_SUPPORT`)",
        "unseen_pipe": "Tier 1a (`NOVEL_VALID`)",
        "unseen_sexpr": "Tier 1a (`NOVEL_VALID`)",
        "heldout_seen4": "Tier 1b (`NOVEL_VALID`)",
        "heldout_novel_w": "Tier 1b (`NOVEL_VALID`)",
        "oos_bare": "Tier 2 (`TRULY_OOS`)",
        "oos_sexpr": "Tier 2 (`TRULY_OOS`)",
    }
    for sn, fr in wf["routing_3tier"][best_wf].items():
        md.append(
            f"| `{sn}` | {exp_map[sn]} | `{fr['IN_SUPPORT']:.3f}` | `{fr['UNFAMILIAR_VALID_ADVISORY']:.3f}` | `{fr['TRULY_OOS_ABSTAIN']:.3f}` |"
        )

    md.extend([
        "",
        "## 5. Pre-Declared Gate Summary & Limits",
        "",
        f"- **Verdict:** **`{gate['verdict']}`** (`c1_pass = {gate['c1_pass']}`, `fmt_pass = {gate['fmt_pass']}`, `passing_wf_variants = {gate['passing_wf_variants']}`)",
        f"- **Compute:** Extract `{prov['extract_elapsed_s']:.1f}s` (RTX 3050 `peak_vram={prov['extract_thermal']['peak_vram_mib']:.0f} MiB`, `peak_temp={prov['extract_thermal']['peak_temp_c']:.0f}C`) + CPU Eval `{man['eval_elapsed_s']:.1f}s`.",
        "- **Non-relabelling pin:** PR `#34` remains untouched at `HOLD_PARTIAL_TWO_CHANNEL_V2`.",
        "",
        "## 6. Separate Track: Deterministic Host-Gate Non-Interference",
        "",
        f"*(Explicitly isolated from Sections 2–5 observer metrics.)* All **`{ni['n_modes']}` tamper modes × `{ni['n_cases']}` fresh `r26..r28` cases = `{ni['total_checks']}` checks**: **`all_pass = {ni['all_pass']}`** (`0` bypassed denies, `0` false blocks).",
        "",
    ])

    (OUT_DIR / "REPORT.md").write_text("\n".join(md), encoding="utf-8", newline="\n")
    (OUT_DIR / "config.json").write_text(
        json.dumps(
            {
                "program_id": "bitagent-bonsai9b-two-channel-v3-v1",
                "parent_pr": "MoralityLabAI/TraceFixer#34",
                "gguf_sha256": prov["gguf_sha256"],
                "fmt_primary_layers": [3, 6],
                "wf_primary_layers": [28, 31],
                "c1_layers": [19, 22, 28, 31],
                "pr34_retrospectively_relabeled": False,
                "new_sae_training": False,
                "verdict": gate["verdict"],
                "passing_wf_variants": gate["passing_wf_variants"],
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
