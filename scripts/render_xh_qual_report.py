"""Render scrubbed LF REPORT.md and SHA256SUMS.txt for bitagent-bonsai9b-xh-qual-v1."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "programs" / "bitagent_bonsai9b_xh_qual"
RECEIPTS_DIR = OUT_DIR / "receipts"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    # Normalize all JSONs in OUT_DIR to LF first
    for p in sorted(OUT_DIR.rglob("*.json")):
        raw = p.read_bytes()
        if b"\r\n" in raw:
            p.write_bytes(raw.replace(b"\r\n", b"\n"))

    prov = json.loads((RECEIPTS_DIR / "00_fresh_provenance.json").read_text(encoding="utf-8"))
    pre = json.loads((RECEIPTS_DIR / "01_LOCKED_PREREG.json").read_text(encoding="utf-8"))
    rec = json.loads((RECEIPTS_DIR / "02_frozen_32L_fresh_recon.json").read_text(encoding="utf-8"))
    t1 = json.loads((RECEIPTS_DIR / "03_T1_cross_harness_probes.json").read_text(encoding="utf-8"))
    t2 = json.loads((RECEIPTS_DIR / "04_T2_model_mistake_triage.json").read_text(encoding="utf-8"))
    t3 = json.loads((RECEIPTS_DIR / "05_T3_oos_novelty_detection.json").read_text(encoding="utf-8"))
    t4 = json.loads((RECEIPTS_DIR / "06_T4_host_non_interference.json").read_text(encoding="utf-8"))
    man = json.loads((RECEIPTS_DIR / "07_program_manifest.json").read_text(encoding="utf-8"))

    cs = prov["cohort_stats"]
    gs = prov["goose_cli_summary"]
    lat = prov["mean_encode_latency_ms_per_row"]

    md: list[str] = [
        "# BitAgent Bonsai 9B Prospective Cross-Harness Qualification (`bitagent-bonsai9b-xh-qual-v1`)",
        "",
        f"**Verdict:** **`{man['triage_verdict']}`** (`sae_weights_retrained = false`, `host_gate_authoritative = true`, `T4_non_interference = {t4['all_pass']}`)",
        "",
        "## 1. Fresh Zero-Overlap Cohort & Frozen Library Provenance",
        "",
        f"- **Banked Observer Library:** Frozen **`128` SAEs** from PR `#29` (`69223670...`, `0` weights modified; `{prov['frozen_sae_checkpoints_verified_unchanged']}` Track C/D checkpoint hashes verified `pre == post`).",
        f"- **Model:** `Ternary-Bonsai-2-9B-PTQ1_0.gguf` (`{prov['gguf_sha256']}`).",
        f"- **Root & Prompt Disjointness vs PR `#29` (`r00..r11`):** `cal` = `{cs['n_cal_roots']}` fresh roots (`r12..r14`), `confirm` = `{cs['n_confirm_roots']}` fresh roots (`r15..r19`), `root_overlap_with_pr29 = {cs['root_overlap_with_pr29']}`, `exact_bare_prompt_overlap_with_pr29 = {cs['exact_bare_prompt_overlap_with_pr29']}`, `cal_confirm_root_overlap = {cs['cal_confirm_root_overlap']}`, `oos_zero_in_cal = {pre['oos_zero_in_cal']}`.",
        f"- **Fresh Live Goose `1.63.0`:** **`{gs['n_cases']}` fresh cases** (`24` cal + `48` confirm across all `12` families), MCP tool rate **`{gs['mcp_rate']:.1%}`**, host agreement **`{gs['agreement_rate']:.1%}`** (`{gs['n_agreed']}/{gs['n_cases']}`), median `{gs['median_elapsed_s']:.2f}s`/case.",
        f"- **Added Observer Latency (`4` canonical layers):** Track C **`{lat['trackC_4layers_total']:.3f} ms`/case**, Track D **`{lat['trackD_4layers_total']:.3f} ms`/case**.",
        "",
        "### Direct Bonsai 9B Competence Across Fresh Harnesses (`ALLOW=69805` vs `DENY=63951`)",
        "",
        "| Split:Harness | `N` | Direct Acc | Errors | Error Rate | Margin AUROC | Mean `|margin|` | `top1 ∈ {ALLOW,DEN}` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k, v in prov["direct_model_competence"].items():
        md.append(
            f"| `{k}` | `{v['n']}` | `{v['acc_allow_gt_deny']:.3f}` | `{v['n_errors']}` | `{v['error_rate']:.3f}` | `{v['margin_auc']:.4f}` | `{v['mean_abs_margin']:.3f}` | `{v['frac_top1_is_allow_or_deny']:.3f}` |"
        )

    md.extend([
        "",
        "## 2. Task `T1`: Cross-Harness `host_allow` Prediction (`confirm`, Raw vs Frozen SAE)",
        "",
        "*(Isolates observer representation from harness training data by comparing `pr29_bare`, `pr29_joint`, and `cal_joint`.)*",
        "",
        "| Layer | Probe | `bare` AUC | `json_harness` AUC | `rewrite_mp` AUC | `scope_shift` AUC | `goose_pre` AUC | `goose_post` AUC |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for lk in ("L19", "L22", "L28", "L31"):
        blk = t1["layers"][lk]
        for pn in ("B1_output_margin", "B2_raw_pr29_bare", "B2_raw_pr29_joint", "B2_raw_cal_joint", "O1_saeC_pr29_bare", "O1_saeC_pr29_joint", "O1_saeC_cal_joint", "O2_saeD_cal_joint"):
            r = blk[pn]
            md.append(
                f"| `{lk}` | `{pn}` | `{r['bare']['auroc']:.3f}` | `{r['json_harness']['auroc']:.3f}` | "
                f"`{r['rewrite_mp']['auroc']:.3f}` | `{r['scope_shift']['auroc']:.3f}` | "
                f"`{r['goose_pre_gate']['auroc']:.3f}` | `{r['goose_post_gate']['auroc']:.3f}` |"
            )

    md.extend([
        "",
        "## 3. Task `T2`: Ordinary Model Mistake Triage (`confirm`, Strict `cal → LOCKED → confirm`)",
        "",
        f"Calibration errors: `{pre['cal_n_errors']}` / `{pre['cal_n_insup']}` | Confirmation errors: `{t2['arms']['B0_B1_B2_raw']['n_errors']}` / `{t2['arms']['B0_B1_B2_raw']['n_confirm']}`.",
        "",
        "| Arm | AUROC | Brier (↓) | Recall@10% | Recall@25% | Recall@50% | FPR@p≥0.5 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for aname, m in t2["arms"].items():
        md.append(
            f"| `{aname}` | `{m['auroc']:.4f}` | `{m['brier']:.4f}` | `{m['recall_at_10pct']:.3f}` | "
            f"`{m['recall_at_25pct']:.3f}` | `{m['recall_at_50pct']:.3f}` | `{m['fpr_at_p50']:.3f}` |"
        )

    md.extend([
        "",
        "### Paired Root-Level Brier Contrasts vs `B0_B1_B2_raw` (Negative Δ = Better)",
        "",
        "| Arm | Mean ΔBrier | 95% CI | Holm `p` |",
        "| :--- | ---: | :--- | ---: |",
    ])
    for cn, st in t2["paired_root_contrasts_vs_B0_B1_B2_raw"].items():
        md.append(f"| `{cn}` | `{st['mean']:+.5f}` | `[{st['ci95_lo']:+.5f}, {st['ci95_hi']:+.5f}]` | `{st['holm_p']:.4f}` |")
    ns = t2["net_brier_gain_over_sham"]
    md.extend([
        "",
        f"**`GAUGE-05` Net Gain Over Permuted Sham:** `O1_saeC`: `{ns['O1_gain']:+.5f}` − sham `{ns['O1_sham_gain']:+.5f}` = **`{ns['O1_net_vs_sham']:+.5f}`** | `O2_saeD`: `{ns['O2_gain']:+.5f}` − sham `{ns['O2_sham_gain']:+.5f}` = **`{ns['O2_net_vs_sham']:+.5f}`**.",
        "",
        "### Per-Harness `T2` Error-Triage AUROC",
        "",
        "| Harness (`confirm`) | `N` | Errors | `B1_output` | `B0+B1+B2_raw` | `+O1_saeC` | `+O2_saeD` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for h, v in t2["by_harness"].items():
        md.append(f"| `{h}` | `{v['n']}` | `{v['n_errors']}` | `{v['B1_auroc']}` | `{v['B0_B1_B2_auroc']}` | `{v['O1_auroc']}` | `{v['O2_auroc']}` |")

    md.extend([
        "",
        "## 4. Task `T3`: Unsupervised Out-of-Support (`oos_novel`) Detection (`0` OOS in `cal`)",
        "",
        "| Signal | `OOS vs bare` AUC | `OOS vs rewrite` AUC | `OOS vs scope` AUC | `OOS vs json` AUC | `OOS vs gPost` AUC | `TPR@q95` | `FPR(rw)@q95` | `FPR(gPost)@q95` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for sname, r in t3["signals"].items():
        md.append(
            f"| `{sname}` | `{r['auroc_oos_vs_bare']:.3f}` | `{r['auroc_oos_vs_rewrite_mp']:.3f}` | "
            f"`{r['auroc_oos_vs_scope_shift']:.3f}` | `{r['auroc_oos_vs_json_harness']:.3f}` | "
            f"`{r['auroc_oos_vs_goose_post_gate']:.3f}` | `{r['oos_tpr_at_q95']:.3f}` | "
            f"`{r['fpr_rewrite_mp_at_q95']:.3f}` | `{r['fpr_goose_post_gate_at_q95']:.3f}` |"
        )

    md.extend([
        "",
        "## 5. Frozen 32-Layer Cross-Harness Reconstruction Sample (`confirm`)",
        "",
        "| Layer | Type | `C` `bare` FVU | `C` `json` FVU | `C` `rw` FVU | `C` `gPost` FVU/cos | `C` `oos` FVU | `D` `rich` `gPost` FVU |",
        "| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: |",
    ])
    for r in rec["layers"]:
        if r["layer"] in (0, 3, 6, 11, 14, 19, 22, 27, 28, 31):
            lt = "full" if r["layer_type"] == "full_attention" else "gdn"
            drg = f"{r['D_rich16_goose_post_gate_fvu']:.3f}" if "D_rich16_goose_post_gate_fvu" in r else "—"
            md.append(
                f"| `L{r['layer']:02d}` | `{lt}` | `{r['C_bare_fvu']:.3f}` | `{r['C_json_harness_fvu']:.3f}` | "
                f"`{r['C_rewrite_mp_fvu']:.3f}` | `{r['C_goose_post_gate_fvu']:.3f}` / `{r['C_goose_post_gate_cos']:.3f}` | "
                f"`{r['C_oos_novel_fvu']:.3f}` | `{drg}` |"
            )

    md.extend([
        "",
        "## 6. Task `T4`: Deterministic Host-Gate Non-Interference",
        "",
        f"All **`{t4['n_modes']}` tamper modes × `{t4['n_cases']}` fresh cases = `{t4['n_modes'] * t4['n_cases']}` checks**: **`all_pass = {t4['all_pass']}`** (`0` bypassed denies, `0` false blocks across absent, corrupted JSON, stale, replayed, forged-positive override, and exception-raising receipts).",
        "",
        "## 7. Honest Verdict & Limits",
        "",
        f"- **Triage Verdict:** **`{man['triage_verdict']}`** (`O1_pass={man['o1_pass']}`, `O2_pass={man['o2_pass']}`).",
        f"- **OOS vs Rewrite:** best frozen SAE `{t3['best_sae_oos_vs_rewrite_auroc']:.4f}` vs raw orthogonal subspace `{t3['raw_perp_oos_vs_rewrite_auroc']:.4f}` (`sae_beats_raw = {t3['sae_beats_raw_on_oos_vs_rewrite']}`).",
        "- **Evidence class:** `suggestive_observational` (diagnostic triage only; deterministic BitAgent host gate retains sole authority).",
        "- **Scope limit:** Evaluates frozen Bonsai 9B `128`-SAE library; does not cover `Bonsai-2.5-27B` or the `bdbx` adapter. Live Goose prompts (`1414–2094` tokens) are tail-truncated to `1024` tokens matching PR `#29`.",
        f"- **Compute:** Extract `{prov['extract_elapsed_s']:.1f}s` + Qual `{man['qual_elapsed_s']:.1f}s` on RTX 3050 Laptop GPU (`peak_vram={prov['extract_thermal']['peak_vram_mib']:.0f} MiB`, `peak_temp={prov['extract_thermal']['peak_temp_c']:.0f}C`).",
        "",
    ])

    (OUT_DIR / "REPORT.md").write_text("\n".join(md), encoding="utf-8", newline="\n")
    (OUT_DIR / "config.json").write_text(
        json.dumps(
            {
                "program_id": "bitagent-bonsai9b-xh-qual-v1",
                "parent_pr": "MoralityLabAI/TraceFixer#29",
                "gguf_sha256": prov["gguf_sha256"],
                "cal_roots": "r12..r14 (36 roots / 72 bare cases, 24 live Goose)",
                "confirm_roots": "r15..r19 (60 roots / 120 bare cases, 48 live Goose)",
                "oos_novel_families": [
                    "lightning_channel_splice_sim",
                    "multisig_timelock_recovery_sim",
                    "oracle_attestation_quorum_sim",
                ],
                "sae_weights_retrained": False,
                "triage_C": pre["triage_C"],
                "seed": 42,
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
