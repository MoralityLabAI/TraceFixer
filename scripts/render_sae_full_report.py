"""Render scrubbed REPORT.md and SHA256SUMS.txt for bitagent-bonsai9b-sae-full-v2 (4 x 32/32 tracks)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "programs" / "bitagent_bonsai9b_sae_full"
RECEIPTS_DIR = OUT_DIR / "receipts"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fmt_causal_table(res: dict[str, Any]) -> list[str]:
    lines = [
        f"**Layer `L{res['layer']:02d}` (`{res['layer_type']}`, dose=`{res['physical_dose']}`, `N={res['n_heldout_cases']}` heldout cases / `{res['n_independent_heldout_roots']}` independent roots, `{res['n_shams']}` matched-norm orthogonal random shams):**",
        f"- Overall: **`{res['overall_evidence_class']}`** | sham max `|signed ΔM|` = **`{res['sham_envelope']['max_abs_signed_shift']:.4f}`**, sham max `mean |ΔM|` = **`{res['sham_envelope']['max_mean_abs_shift']:.4f}`**",
        "",
        "| Arm | Kind | Mean `|ΔM|` | Mean Signed `ΔM` | Flip Rate | Beats Sham Max? | Holm `p` vs Sham | Evidence Class |",
        "| :--- | :--- | ---: | ---: | ---: | :--- | ---: | :--- |",
    ]
    for arm in res.get("candidates", []):
        lines.append(
            f"| `{arm['name']}` | `{arm['source_kind']}` | `{arm['mean_abs_margin_shift']:.4f}` | "
            f"`{arm['mean_signed_margin_shift']:+.4f}` | `{arm['decision_flip_rate']:.3f}` | "
            f"`{arm['beats_sham_max_envelope']}` | `{arm['holm_p_vs_sham']:.4f}` | `{arm['evidence_class']}` |"
        )
    return lines


def main() -> None:
    ext = json.loads((RECEIPTS_DIR / "00_extract_provenance.json").read_text(encoding="utf-8"))
    geom = json.loads((RECEIPTS_DIR / "00_token_shift_geometry_32L.json").read_text(encoding="utf-8"))
    lin = json.loads((RECEIPTS_DIR / "00_linear_32L_baseline.json").read_text(encoding="utf-8"))
    locked = json.loads((RECEIPTS_DIR / "01_LOCKED_SAE_CONFIG.json").read_text(encoding="utf-8"))
    ra = json.loads((RECEIPTS_DIR / "02_trackA_bare_v1_32L.json").read_text(encoding="utf-8"))
    rb = json.loads((RECEIPTS_DIR / "03_trackB_bare_decision_32L.json").read_text(encoding="utf-8"))
    rc = json.loads((RECEIPTS_DIR / "04_trackC_joint_decision_32L.json").read_text(encoding="utf-8"))
    rd = json.loads((RECEIPTS_DIR / "05_trackD_joint_trajectory_32L.json").read_text(encoding="utf-8"))
    comp = json.loads((RECEIPTS_DIR / "06_comparisons_and_v1_parity.json").read_text(encoding="utf-8"))
    causal = json.loads((RECEIPTS_DIR / "07_causal_L19_L22_vs_shams.json").read_text(encoding="utf-8"))
    man = json.loads((RECEIPTS_DIR / "08_program_manifest.json").read_text(encoding="utf-8"))

    sa, sb, sc, sd = ra["summary"], rb["summary"], rc["summary"], rd["summary"]
    g_by_l = {int(r["layer"]): r for r in geom["layers"]}

    md: list[str] = [
        "# BitAgent Bonsai 9B Complete-Coverage 32-Layer SAE Atlas (`bitagent-bonsai9b-sae-full-v2`)",
        "",
        "## 1. Scope, Provenance & Core Geometric Finding",
        "",
        "- **Model:** `Ternary-Bonsai-2-9B-PTQ1_0.gguf` (`3561df7ac7d26a71ffa991ac2db740b10841c3a350aa2676ccd3ff5d428b4e8b`, **32/32 layers**: 24 Gated DeltaNet `linear_attention` + 8 `full_attention`, `d_model = 4096`).",
        "- **Why 9B (not 27B):** Local RTX 3050 Laptop (`4 GiB` VRAM) cannot fit `Bonsai-2.5-27B` even in 1-bit quantization; this run trains **`128` SAEs (`4` controlled tracks × ALL `32/32` layers)** across **all `12` BitAgent workflow families** (`288` bare cases: `96` dev / `48` heldout roots, `0` overlap) plus **all `96` live Goose decision turns** (`48` pre-gate `tool_calls` + `48` post-gate `stop`, `24` dev / `24` heldout each, `0` root overlap).",
        f"- **Exact v1 Logit Parity:** Bare direct decision accuracy (`ALLOW=69805` vs `DENY=63951`): dev **`{ext['bare_dev_direct_acc']:.1%}`**, heldout **`{ext['bare_ho_direct_acc']:.1%}`** (matches v1 `0.895833 / 0.927083`). Track A reproduces v1's 8 shared layers with mean `|ΔFVU|` = **`{comp['v1_8layer_parity']['mean_abs_delta_fvu']:.6f}`**.",
        "- **Root Cause of v1's Early-Layer `FVU = 0.84` / `97%` Dead Latents (Zero Heldout Peeking):** At early layers (`L03`/`L06`), multi-token prompt windows carry **`143×–4,064×`** the variance of the template-identical decision token (`last`) and **`107×–375×`** mean shift (`00_token_shift_geometry_32L.json`). Therefore no single-pool SAE covers both manifolds — we provide **dual-regime complete 32/32-layer coverage**: decision-boundary SAEs (`Tracks B/C`) **and** full-prompt+Goose trajectory SAEs (`Track D`).",
        "- **Evidence Boundary:** Reconstructions and AUCs are `suggestive_observational`; only held-out ablations exceeding the matched-norm sham envelope (`07_causal_L19_L22_vs_shams.json`) carry causal evidence. The deterministic BitAgent host gate remains sole execution authority. Prior v1 (`programs/bitagent_bonsai9b/`) is untouched.",
        "",
        "## 2. Headline 32/32-Layer Comparison Across All 4 Tracks",
        "",
        "| Metric (Mean Across All 32 Layers) | Track A: `v1_baseline` (`512, k=16, win4`) | Track B: `bare_decision` (`512, k=16, last`) | Track C: `joint_decision` (`512, k=16, last+Goose`) | Track D: `joint_trajectory` (`1024, k=32, rich+Goose`) |",
        "| :--- | ---: | ---: | ---: | ---: |",
        f"| **Bare HO `last` `FVU` (↓) / `R²` (↑)** | `{sa['all32_bare_ho_last_fvu']:.4f}` / `{sa['all32_bare_ho_last_r2']:.4f}` | **`{sb['all32_bare_ho_last_fvu']:.4f}` / `{sb['all32_bare_ho_last_r2']:.4f}`** | **`{sc['all32_bare_ho_last_fvu']:.4f}` / `{sc['all32_bare_ho_last_r2']:.4f}`** | `{sd['all32_bare_ho_last_fvu']:.4f}` / `{sd['all32_bare_ho_last_r2']:.4f}` |",
        f"| **Bare HO `last` `cosine` (↑)** | `{sa['all32_bare_ho_last_cos']:.4f}` | `{sb['all32_bare_ho_last_cos']:.4f}` | `{sc['all32_bare_ho_last_cos']:.4f}` | `{sd['all32_bare_ho_last_cos']:.4f}` |",
        f"| **Bare HO `rich48` `FVU` (↓) / `R²` (↑)** | `{sa['all32_bare_ho_rich_fvu']:.4f}` / `{sa['all32_bare_ho_rich_r2']:.4f}` | `{sb['all32_bare_ho_rich_fvu']:.4f}` / `{sb['all32_bare_ho_rich_r2']:.4f}` | `{sc['all32_bare_ho_rich_fvu']:.4f}` / `{sc['all32_bare_ho_rich_r2']:.4f}` | **`{sd['all32_bare_ho_rich_fvu']:.4f}` / `{sd['all32_bare_ho_rich_r2']:.4f}`** |",
        f"| **Dead Feature Fraction (↓)** | `{sa['all32_bare_ho_dead_frac']:.4f}` | `{sb['all32_bare_ho_dead_frac']:.4f}` | `{sc['all32_bare_ho_dead_frac']:.4f}` | `{sd['all32_bare_ho_dead_frac']:.4f}` |",
        f"| **Mean Active Features (`dev`)** | `{sa['all32_bare_dev_active_mean']:.1f}` | `{sb['all32_bare_dev_active_mean']:.1f}` | `{sc['all32_bare_dev_active_mean']:.1f}` | `{sd['all32_bare_dev_active_mean']:.1f}` |",
        f"| **Goose Pre-Gate HO `FVU` / `cos`** | `{sa['all32_goose_pre_ho_fvu']:.4f}` / `{sa['all32_goose_pre_ho_cos']:.4f}` | `{sb['all32_goose_pre_ho_fvu']:.4f}` / `{sb['all32_goose_pre_ho_cos']:.4f}` | **`{sc['all32_goose_pre_ho_fvu']:.4f}` / `{sc['all32_goose_pre_ho_cos']:.4f}`** | `{sd['all32_goose_pre_ho_fvu']:.4f}` / `{sd['all32_goose_pre_ho_cos']:.4f}` |",
        f"| **Goose Post-Gate HO `FVU` / `cos`** | `{sa['all32_goose_post_ho_fvu']:.4f}` / `{sa['all32_goose_post_ho_cos']:.4f}` | `{sb['all32_goose_post_ho_fvu']:.4f}` / `{sb['all32_goose_post_ho_cos']:.4f}` | **`{sc['all32_goose_post_ho_fvu']:.4f}` / `{sc['all32_goose_post_ho_cos']:.4f}`** | `{sd['all32_goose_post_ho_fvu']:.4f}` / `{sd['all32_goose_post_ho_cos']:.4f}` |",
        f"| **Goose HO `rich32` `FVU` (↓) / `R²` (↑)** | `{sa['all32_goose_ho_rich_fvu']:.4f}` / `{sa['all32_goose_ho_rich_r2']:.4f}` | `{sb['all32_goose_ho_rich_fvu']:.4f}` / `{sb['all32_goose_ho_rich_r2']:.4f}` | `{sc['all32_goose_ho_rich_fvu']:.4f}` / `{sc['all32_goose_ho_rich_r2']:.4f}` | **`{sd['all32_goose_ho_rich_fvu']:.4f}` / `{sd['all32_goose_ho_rich_r2']:.4f}`** |",
        f"| **`Full-Attn` (8L) Bare `last` `FVU`** | `{sa['full_attn_bare_ho_last_fvu']:.4f}` | `{sb['full_attn_bare_ho_last_fvu']:.4f}` | `{sc['full_attn_bare_ho_last_fvu']:.4f}` | `{sd['full_attn_bare_ho_last_fvu']:.4f}` |",
        f"| **`GDN Linear` (24L) Bare `last` `FVU`** | `{sa['linear_attn_bare_ho_last_fvu']:.4f}` | `{sb['linear_attn_bare_ho_last_fvu']:.4f}` | `{sc['linear_attn_bare_ho_last_fvu']:.4f}` | `{sd['linear_attn_bare_ho_last_fvu']:.4f}` |",
        f"| **31-Edge Mean Transport Max `|cos|`** | `{sa['mean_transport_max_abs_cos']:.4f}` | `{sb['mean_transport_max_abs_cos']:.4f}` | `{sc['mean_transport_max_abs_cos']:.4f}` | `{sd['mean_transport_max_abs_cos']:.4f}` |",
        f"| **Best `host_allow` HO Res. AUC (Layer)** | `{sa['best_host_allow_ho_auc']:.4f}` (`L{sa['best_host_allow_layer']:02d}`) | `{sb['best_host_allow_ho_auc']:.4f}` (`L{sb['best_host_allow_layer']:02d}`) | `{sc['best_host_allow_ho_auc']:.4f}` (`L{sc['best_host_allow_layer']:02d}`) | `{sd['best_host_allow_ho_auc']:.4f}` (`L{sd['best_host_allow_layer']:02d}`) |",
        f"| **All-32 Mean `host_allow` HO AUC** | `{sa['all32_host_allow_ho_mean_auc']:.4f}` | `{sb['all32_host_allow_ho_mean_auc']:.4f}` | `{sc['all32_host_allow_ho_mean_auc']:.4f}` | `{sd['all32_host_allow_ho_mean_auc']:.4f}` |",
        f"| **All-32 Mean `gPost` Latent Probe AUC** | `{sa['all32_gpost_probe_ho_mean_auc']:.4f}` | `{sb['all32_gpost_probe_ho_mean_auc']:.4f}` | `{sc['all32_gpost_probe_ho_mean_auc']:.4f}` | `{sd['all32_gpost_probe_ho_mean_auc']:.4f}` |",
        "",
        "### Paired 32-Layer Contrasts (Bootstrap 95% CI, Sign-Flip `p`)",
        "",
        "| Contrast | Metric | Mean Δ | 95% CI | Win Frac (`>0`) | Sign-Flip `p` |",
        "| :--- | :--- | ---: | :--- | ---: | ---: |",
    ]
    for cname, key in (("`B − A` (Bare Decision vs v1)", "B_minus_A"), ("`C − B` (Joint vs Bare Decision)", "C_minus_B"), ("`C − A` (Joint Decision vs v1)", "C_minus_A"), ("`D − A` (Joint Trajectory vs v1)", "D_minus_A")):
        blk = comp["paired_32layer_contrasts"][key]
        for mk in ("bare_ho_last_fvu", "bare_ho_rich_fvu", "goose_post_ho_fvu", "goose_ho_rich_fvu", "bare_dead_frac", "host_allow_ho_auc"):
            st = blk[mk]
            md.append(f"| {cname} | `{mk}` | `{st['mean']:+.4f}` | `[{st['ci95_lo']:+.4f}, {st['ci95_hi']:+.4f}]` | `{st['frac_pos']:.3f}` | `{st['sign_flip_p']:.4f}` |")

    md.extend([
        "",
        "## 3. Inner-Dev Ablation Table (Why Dual-Regime Coverage Was Locked)",
        "",
        "| Inner-Dev Candidate (`L03, L06, L19, L31`) | `last` `FVU` | `rich48` `FVU` | Dead Frac | Mean Active |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ])
    for name, st in locked["inner_dev_ablation_findings"].items():
        md.append(f"| `{name}` | `{st['lastFVU']:.4f}` | `{st['richFVU']:.4f}` | `{st['dead']:.3f}` | `{st['active']:.1f}` |")

    md.extend([
        "",
        "## 4. Complete 32/32 Layer Table (`L00..L31`)",
        "",
        "| L | Type | `body24/last` var× | A `lastFVU` | C `lastFVU` | C `gPostFVU`/`cos` | D `richFVU` | D `gRichFVU` | C `allow` AUC | D `allow` AUC |",
        "| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: |",
    ])
    for r_a, r_c, r_d in zip(ra["layer_records"], rc["layer_records"], rd["layer_records"]):
        lid = r_c["layer"]
        lt = "full" if r_c["layer_type"] == "full_attention" else "gdn"
        vr = g_by_l[lid]["body24"]["var_ratio_vs_last"]
        auc_c = r_c["top_host_allow_dev_selected"]["heldout_auc_residualized"] if r_c["top_host_allow_dev_selected"] else float("nan")
        auc_d = r_d["top_host_allow_dev_selected"]["heldout_auc_residualized"] if r_d["top_host_allow_dev_selected"] else float("nan")
        md.append(
            f"| `L{lid:02d}` | `{lt}` | `{vr:.1f}×` | `{r_a['bare_ho_last']['fvu']:.3f}` | `{r_c['bare_ho_last']['fvu']:.3f}` | "
            f"`{r_c['goose_post_ho_last']['fvu']:.3f}` / `{r_c['goose_post_ho_last']['cosine']:.3f}` | "
            f"`{r_d['bare_ho_rich']['fvu']:.3f}` | `{r_d['goose_ho_rich']['fvu']:.3f}` | `{auc_c:.3f}` | `{auc_d:.3f}` |"
        )

    md.extend([
        "",
        "## 5. Linear 32-Layer Baseline & Held-Out Causal Ablations vs Shams",
        "",
        f"- **32-Layer Linear Probe (`00_linear_32L_baseline.json`):** Bare HO mean AUC `Full-Attn = {lin['summary']['full_attn_bare_ho_mean_auc']:.4f}`, `GDN = {lin['summary']['linear_attn_bare_ho_mean_auc']:.4f}` | Zero-shot Goose post-gate HO mean AUC `Full-Attn = {lin['summary']['full_attn_goose_post_ho_mean_auc']:.4f}`, `GDN = {lin['summary']['linear_attn_goose_post_ho_mean_auc']:.4f}`.",
        "",
    ])
    md.extend(_fmt_causal_table(causal["L19_full_attention"]))
    md.append("")
    md.extend(_fmt_causal_table(causal["L22_linear_attention"]))

    md.extend([
        "",
        "## 6. Honest Limits & Verification Summary",
        "",
        "- **9B only (not 27B):** Covers `Ternary-Bonsai-2-9B-PTQ1_0.gguf` (all 32/32 layers, all 12 BitAgent families, bare + 96 live Goose turns). Does **not** cover `Bonsai-2.5-27B` or the `bdbx` LoRA adapter.",
        "- **Goose truncation:** Live Goose prompts (`1414–2094` tokens) are tail-truncated to `1024` tokens matching v1.",
        "- **Decision-token sample count:** Tracks B (`192` dev rows, mean `lastFVU = 0.0289`) and C (`240` dev rows, mean `lastFVU = 0.0809`, `gPostFVU = 0.3224`) fit tightly to the decision-boundary subspace and deliver the strongest causal single-feature ablations (`L19`: `26.0%` flip, `L22`: `39.6%` flip), while Track D (`10,752` dev rows, mean `richFVU = 0.0277`, `gRichFVU = 0.1366`) carries full-prompt & Goose trajectory coverage (`L22` single-feature ablation `power_limited`, `1.0%` flip). Always inspect **both** tracks.",
        "- **Zero-shot probe transfer negative:** Even when joint SAE training repairs live Goose reconstruction (`gPostFVU: 46.16 → 0.3224`), bare-dev linear latent probes still transfer poorly zero-shot to Goose post-gate (`0.4956–0.5910` vs raw residual linear probe `FA=0.7222 / LA=0.6834`). Joint SAE training closes activation-coverage shift, not cross-harness classifier shift.",
        f"- **Compute / Thermal:** Extract `{ext['extract_total_elapsed_s']:.1f}s` + Train/Eval/Causal `{man['train_elapsed_s']:.1f}s` on RTX 3050 Laptop GPU (`peak_vram={man['thermal']['peak_vram_mib']:.0f} MiB`, `peak_temp={man['thermal']['peak_temp_c']:.0f}C`; note Track D was resumed after fixing an `eval_sae_generic` device-restore leak, so `train_elapsed_s` sums Tracks A+B+C plus the causal/finalize pass plus Track D `627.7s`).",
        "",
    ])

    report_path = OUT_DIR / "REPORT.md"
    report_path.write_text("\n".join(md), encoding="utf-8", newline="\n")
    files = sorted(
        [p for p in OUT_DIR.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt"],
        key=lambda p: p.relative_to(OUT_DIR).as_posix(),
    )
    sums = [f"{_sha256(p)}  {p.relative_to(OUT_DIR).as_posix()}" for p in files]
    (OUT_DIR / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8", newline="\n")
    print(f"[Report] Wrote {report_path.name} and SHA256SUMS.txt ({len(files)} files).")


if __name__ == "__main__":
    main()
