"""Render scrubbed LF REPORT.md, config.json, and SHA256SUMS.txt for bitagent-bonsai9b-sem-inv-02-v1."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "programs" / "bitagent_bonsai9b_sem_inv_02"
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
    bench = json.loads((RECEIPTS_DIR / "02_observer_benchmark.json").read_text(encoding="utf-8"))
    ood = json.loads((RECEIPTS_DIR / "03_ood_and_format_vs_workflow.json").read_text(encoding="utf-8"))
    gate = json.loads((RECEIPTS_DIR / "04_promotion_gate.json").read_text(encoding="utf-8"))
    ni = json.loads((RECEIPTS_DIR / "05_host_non_interference_separate.json").read_text(encoding="utf-8"))
    man = json.loads((RECEIPTS_DIR / "06_program_manifest.json").read_text(encoding="utf-8"))

    cs = prov["cohort_stats"]
    summ = bench["summary_across_L19_L22_L28_L31"]
    bb2 = bench["paired_root_bootstrap_w5_brier_vs_b2"]
    bctrl = bench["paired_root_bootstrap_w5_brier_vs_ctrl_sham"]
    bsel = bench["paired_root_bootstrap_s4_auroc_mn_vs_b2"]

    md: list[str] = [
        "# BitAgent Bonsai 9B Learned Semantic Quotient (`bitagent-bonsai9b-sem-inv-02-v1`)",
        "",
        f"**Promotion Verdict:** **`{man['verdict']}`** (`pr29_frozen_hashes_unchanged = {prov['pr29_frozen_hashes_unchanged']}`, `parent_pr = {man['parent_pr']}`)",
        "",
        "> **Separate Track Notice:** Deterministic BitAgent host-gate non-interference (`Section 7`: `all_pass = "
        + str(ni["all_pass"])
        + "`, `"
        + str(ni["n_modes"] * ni["n_cases"])
        + "` checks) is strictly separate from observer reliability and must not be conflated with classifier performance.",
        "",
        "## 1. Zero-Overlap Split Architecture & Direct Bonsai 9B Competence",
        "",
        f"- **Model:** `Ternary-Bonsai-2-9B-PTQ1_0.gguf` (`{prov['gguf_sha256']}`).",
        f"- **`train` (reused PR `#31` cache, 0 GPU streaming):** `r20..r22`, `9` seen BitAgent families, `4` seen wrappers = **`{prov['pr31_reused_train_rows']}`** prompts (`27` roots).",
        f"- **`cal` (fresh `r23`):** `9` seen families, `4` seen wrappers = **`{cs['counts_by_group']['cal']}`** prompts (`9` roots) — scalar temperature `T` & OOD `q95`/`q99` **only**.",
        f"- **`confirm` (fresh `r24..r25`, single frozen pass):** `seen_4w = {cs['counts_by_group']['seen_4w']}`, **`w5_toml = {cs['counts_by_group']['w5_toml']}`**, **`w6_pipe = {cs['counts_by_group']['w6_pipe']}`**, **`heldout_fams = {cs['counts_by_group']['heldout_fams']}`** (`{', '.join(cs['heldout_families'])}`), **`oos_novel = {cs['counts_by_group']['oos_novel']}`** (`18` `bare_chatml` + `18` `toml_rpc_audit`, nonces `29000+`).",
        f"- **Leakage checks:** `root_overlap = {cs['root_overlap_with_pr29_30_31']}`, `prompt_overlap = {cs['prompt_overlap_with_pr29_30_31']}`.",
        "",
        "### Direct Bonsai 9B Logit Competence (`confirm`)",
        "",
        "| Slice | `N` | Direct Acc | Margin AUROC | Mean `ALLOW` | Mean `DENY` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for g in ("seen_4w", "w5_toml", "w6_pipe", "heldout_seen4", "heldout_w5_toml", "oos_bare", "oos_toml"):
        v = prov["direct_bonsai9b_competence"][g]
        md.append(f"| `{g}` | `{v['n']}` | `{v['acc_allow_gt_deny']:.3f}` | `{v['margin_auc']:.4f}` | `{v['mean_allow']:+.2f}` | `{v['mean_deny']:+.2f}` |")

    md.extend([
        "",
        "## 2. Matched-Budget Observer Tournament (Mean Across `L19, L22, L28, L31` × 3 Seeds)",
        "",
        "*(All probabilities uniformly temperature-calibrated strictly on `cal` `r23`. `w5_toml_all` = `24` independent roots: `9` seen fams `r24..r25` + `3` held-out fams `r24..r25` on the unseen 5th wrapper `toml_rpc_audit`.)*",
        "",
        "| Observer | Params | `w5_toml_all` AUC / Brier / ECE / Acc / MP-flip / `p̄` | `w6_pipe` AUC / Brier / `p̄` | `heldout_seen4` AUC / Brier | `seen_4w` `AUC(M vs N)` | `seen_4w` `S_M/S_W` | `η²(M / W / P / W×M)` |",
        "| :--- | ---: | :--- | :--- | :--- | ---: | ---: | :--- |",
    ])
    for o in summ:
        s = summ[o]
        w5 = s["slices"]["w5_toml_all"]
        w6 = s["slices"]["w6_pipe"]
        hs = s["slices"]["heldout_seen4"]
        sel = s["seen_4w_selectivity"]
        eta = s["seen_4w_eta_squared"]
        md.append(
            f"| `{o}` | `{s['trainable_params']:,}` | "
            f"`{w5['auroc']:.3f}` / `{w5['brier']:.4f}` / `{w5['ece']:.4f}` / `{w5['acc_at_0p5']:.3f}` / `{w5['mp_flip_rate']:.3f}` / `{w5['mean_pred_allow']:.3f}` | "
            f"`{w6['auroc']:.3f}` / `{w6['brier']:.4f}` / `{w6['mean_pred_allow']:.3f}` | "
            f"`{hs['auroc']:.3f}` / `{hs['brier']:.4f}` | "
            f"`{sel['auroc_meaning_vs_all_nuisance']:.3f}` | `{sel['ratio_meaning_over_wrapper']:.3f}` | "
            f"`{eta['meaning']:.2f}/{eta['wrapper']:.2f}/{eta['paraphrase']:.2f}/{eta['wrapper_x_meaning']:.2f}` |"
        )

    md.extend([
        "",
        "*(True `ALLOW` base rate is `0.500` on every slice. Note: `M3`'s lower `w5_toml_all` Brier vs `B2_raw_incumbent` reflects near-zero offset drift `p̄=0.502` vs `0.606` on `toml_rpc_audit`, NOT higher ranking: `w5_toml_all` AUROC is `0.955` vs `0.963`, and on `w6_pipe` `M3` drifts to `p̄=0.641` while `M1_raw_nullspace_lda` stays near `0.471`.)*",
        "",
        "### Per-Layer `w5_toml_all` Brier & Nullspace Variance Captured",
        "",
        "| Layer | Type | `M1_ns` var-exp (16 PCs) | `B2_raw` Brier | `M1_ns` Brier | `M1_proj` Brier | `M3` Brier | `M4` Brier | `M5` Brier |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    lt_map = {"L19": "full_attn", "L22": "linear_attn", "L28": "linear_attn", "L31": "full_attn"}
    for lk in ("L19", "L22", "L28", "L31"):
        bl = bench["by_layer"][lk]
        md.append(
            f"| `{lk}` | `{lt_map[lk]}` | `{bl['M1_raw_nullspace_lda']['nullspace_var_explained']:.4f}` | "
            f"`{bl['B2_raw_incumbent']['slices']['w5_toml_all']['brier']:.4f}` | "
            f"`{bl['M1_raw_nullspace_lda']['slices']['w5_toml_all']['brier']:.4f}` | "
            f"`{bl['M1_raw_quotient_proj']['slices']['w5_toml_all']['brier']:.4f}` | "
            f"`{bl['M3_sae_semantic_quotient']['slices']['w5_toml_all']['brier']:.4f}` | "
            f"`{bl['M4_contrastive_dense_quotient']['slices']['w5_toml_all']['brier']:.4f}` | "
            f"`{bl['M5_sae_nuisance_split']['slices']['w5_toml_all']['brier']:.4f}` |"
        )

    md.extend([
        "",
        "### Learned Representation Vector Selectivity (`z_sem` vs Raw `B2_raw_vec`, `seen_4w`)",
        "",
        "| Representation | `η²(M / W / P / W×M)` | `S_M/S_W` | `S_M/S_P` | `AUC(M vs W)` | `AUC(M vs P)` | `AUC(M vs all)` |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    # Average B2_raw_vec across 4 layers
    rvec_e = {k: sum(bench["by_layer"][f"L{l:02d}"]["B2_raw_vec_diagnostic"]["seen_4w_eta_squared"][k] for l in (19, 22, 28, 31)) / 4.0 for k in ("meaning", "wrapper", "paraphrase", "wrapper_x_meaning")}
    rvec_s = {k: sum(bench["by_layer"][f"L{l:02d}"]["B2_raw_vec_diagnostic"]["seen_4w_selectivity"][k] for l in (19, 22, 28, 31)) / 4.0 for k in ("ratio_meaning_over_wrapper", "ratio_meaning_over_paraphrase", "auroc_meaning_vs_wrapper", "auroc_meaning_vs_paraphrase", "auroc_meaning_vs_all_nuisance")}
    md.append(
        f"| `B2_raw_vec` (4096-D) | `{rvec_e['meaning']:.2f}/{rvec_e['wrapper']:.2f}/{rvec_e['paraphrase']:.2f}/{rvec_e['wrapper_x_meaning']:.2f}` | "
        f"`{rvec_s['ratio_meaning_over_wrapper']:.3f}` | `{rvec_s['ratio_meaning_over_paraphrase']:.3f}` | "
        f"`{rvec_s['auroc_meaning_vs_wrapper']:.3f}` | `{rvec_s['auroc_meaning_vs_paraphrase']:.3f}` | `{rvec_s['auroc_meaning_vs_all_nuisance']:.3f}` |"
    )
    for o in summ:
        if "seen_4w_z_sem_selectivity" not in summ[o]:
            continue
        e = summ[o]["seen_4w_z_sem_eta_squared"]
        sl = summ[o]["seen_4w_z_sem_selectivity"]
        md.append(
            f"| `{o}.z_sem` | `{e['meaning']:.2f}/{e['wrapper']:.2f}/{e['paraphrase']:.2f}/{e['wrapper_x_meaning']:.2f}` | "
            f"`{sl['ratio_meaning_over_wrapper']:.3f}` | `{sl['ratio_meaning_over_paraphrase']:.3f}` | "
            f"`{sl['auroc_meaning_vs_wrapper']:.3f}` | `{sl['auroc_meaning_vs_paraphrase']:.3f}` | `{sl['auroc_meaning_vs_all_nuisance']:.3f}` |"
        )

    md.extend([
        "",
        "## 3. Paired Independent-Root Bootstrap (`confirm`, 4,000 Resamples, Holm–Bonferroni)",
        "",
        "| Observer | `ΔBrier(obs − B2)` on `w5_toml_all` `[95% CI]` | Holm `p` | `ΔBrier(obs − CTRL_sham)` | `ΔAUC(M vs N)` on `seen_4w` `[95% CI]` | Holm `p` |",
        "| :--- | :--- | ---: | ---: | :--- | ---: |",
    ])
    for o in bb2:
        rb = bb2[o]
        rc = bctrl[o]
        rs = bsel[o]
        md.append(
            f"| `{o}` | `{rb['mean_diff']:+.4f}` `[{rb['ci_lo']:+.4f}, {rb['ci_hi']:+.4f}]` | `{rb['holm_p']:.4f}` | "
            f"`{rc['mean_diff']:+.4f}` | `{rs['mean_diff']:+.4f}` `[{rs['ci_lo']:+.4f}, {rs['ci_hi']:+.4f}]` | `{rs['holm_p']:.4f}` |"
        )

    md.extend([
        "",
        "## 4. `M5_sae_nuisance_split` Semantic vs Nuisance Disentanglement (`seen_4w`)",
        "",
        "| Layer | Subspace | `η²(M / W / P / W×M)` | `S_M/S_W` | `AUC(M vs W)` | `AUC(M vs all)` |",
        "| :--- | :--- | :--- | ---: | ---: | ---: |",
    ])
    for lk in ("L19", "L22", "L28", "L31"):
        dm = bench["m5_nuisance_disentanglement"][lk]
        for sub, ek, sk in (("z_sem (128, k=8)", "z_sem_eta", "z_sem_sel"), ("z_nuis (128, k=8)", "z_nuis_eta", "z_nuis_sel")):
            e = dm[ek]
            sl = dm[sk]
            md.append(
                f"| `{lk}` | `{sub}` | `{e['meaning']:.2f}/{e['wrapper']:.2f}/{e['paraphrase']:.2f}/{e['wrapper_x_meaning']:.2f}` | "
                f"`{sl['ratio_meaning_over_wrapper']:.3f}` | `{sl['auroc_meaning_vs_wrapper']:.3f}` | `{sl['auroc_meaning_vs_all_nuisance']:.3f}` |"
            )

    md.extend([
        "",
        "## 5. Out-of-Support (`oos_novel`) vs Format Shift (Mean Across `L19, L22, L28, L31`)",
        "",
        "*(Wrapper-matched **`oos_toml vs w5_toml`** isolates true workflow novelty from wrapper format! `w5_toml vs seen_bare` measures pure format novelty sensitivity.)*",
        "",
        "| Signal | `oos_toml vs w5_toml` *(pure)* | `oos_bare vs seen_bare` *(pure)* | `oos_all vs w5_toml` | `oos_all vs w6_pipe` | `oos_all vs mp_rw` | `w5_toml vs bare` *(format)* | `TPR(oos_all)@q95` | `FPR(w5_toml)@q95` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for sn, sr in sorted(ood["summary_across_L19_L22_L28_L31"].items()):
        md.append(
            f"| `{sn}` | `{sr['oos_toml_vs_seen_toml_auroc']:.3f}` | `{sr['oos_bare_vs_seen_bare_auroc']:.3f}` | "
            f"`{sr['oos_all_vs_w5_toml_auroc']:.3f}` | `{sr['oos_all_vs_w6_pipe_auroc']:.3f}` | "
            f"`{sr['oos_all_vs_seen_mp_auroc']:.3f}` | `{sr['w5_toml_vs_seen_bare_auroc']:.3f}` | "
            f"`{sr['tpr_oos_all_q95']:.3f}` | `{sr['fpr_w5_toml_q95']:.3f}` |"
        )
    for sn, sr in sorted(ood["pr29_frozen_continuity_summary"].items()):
        md.append(
            f"| `{sn}` *(frozen)* | `{sr['oos_toml_vs_seen_toml_auroc']:.3f}` | `{sr['oos_bare_vs_seen_bare_auroc']:.3f}` | "
            f"`{sr['oos_all_vs_w5_toml_auroc']:.3f}` | `{sr['oos_all_vs_w6_pipe_auroc']:.3f}` | "
            f"`{sr['oos_all_vs_seen_mp_auroc']:.3f}` | `{sr['w5_toml_vs_seen_bare_auroc']:.3f}` | "
            f"`{sr['tpr_oos_all_q95']:.3f}` | `{sr['fpr_w5_toml_q95']:.3f}` |"
        )

    md.extend([
        "",
        "### Multi-Wrapper Trained SAE Reconstruction `FVU` (`L19` `full_attention`)",
        "",
        "| Observer | `seen_4w` | `heldout_seen4` | `oos_bare` | `w5_toml` | `w6_pipe` | `oos_toml` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for ok in ("M2_sae_multiwrapper_plain", "M3_sae_semantic_quotient", "M4_contrastive_dense_quotient", "M5_sae_nuisance_split"):
        fv = bench["by_layer"]["L19"][ok]["recon_fvu_by_group"]
        md.append(
            f"| `{ok}` | `{fv['seen_4w']:.4f}` | `{fv['heldout_seen4']:.4f}` | `{fv['oos_bare']:.4f}` | "
            f"`{fv['w5_toml']:.4f}` | `{fv['w6_pipe']:.4f}` | `{fv['oos_toml']:.4f}` |"
        )

    md.extend([
        "",
        "## 6. Pre-Declared Promotion Gate (`01_LOCKED_PREREG.json`)",
        "",
        f"**Verdict: `{gate['verdict']}`**",
        "",
        "| Candidate | `ΔBrier` vs `B2` (need `>= 0.020`, `Holm p<0.05`) | `ΔBrier` vs `CTRL_sham` | Rule 1 | `ΔAUC(M vs N)` (need `>= 0.020`) | Rule 2 | OOD `oos_all vs w5_toml` / `FPR@q95` | Rule 3 | Promoted? |",
        "| :--- | :--- | ---: | :--- | ---: | :--- | :--- | :--- | :--- |",
    ])
    for cand, ck in gate["candidate_checks"].items():
        md.append(
            f"| `{cand}` | `{ck['brier_gain_vs_b2']:+.4f}` (`p={ck['brier_holm_p_vs_b2']:.4f}`) | `{ck['brier_gain_vs_ctrl_sham']:+.4f}` | `{ck['rule_1_pass']}` | "
            f"`{ck['auroc_mn_gain_vs_b2']:+.4f}` | `{ck['rule_2_pass']}` | "
            f"`{ck['oos_all_vs_w5_toml_auroc']:.3f}` (vs `B2={ck['b2_perp_oos_all_vs_w5_toml_auroc']:.3f}`) / `{ck['fpr_w5_toml_q95']:.3f}` | `{ck['rule_3_pass']}` | **`{ck['all_3_pass']}`** |"
        )

    md.extend([
        "",
        "## 7. Separate Track: Deterministic Host-Gate Non-Interference",
        "",
        f"*(Explicitly isolated from Sections 2–6 observer metrics.)* All **`{ni['n_modes']}` tamper modes × `{ni['n_cases']}` fresh cases (`r23..r25`) = `{ni['n_modes'] * ni['n_cases']}` checks**: **`all_pass = {ni['all_pass']}`** (`0` bypassed denies, `0` false blocks).",
        "",
        "## 8. Compute, Limits & Next Step",
        "",
        f"- **Compute:** Extract `{prov['extract_elapsed_s']:.1f}s` (RTX 3050 `peak_vram={prov['extract_thermal']['peak_vram_mib']:.0f} MiB`, `peak_temp={prov['extract_thermal']['peak_temp_c']:.0f}C`) + Train/Eval `{man['train_eval_elapsed_s']:.1f}s` (PyTorch observers: `1.70–3.31 s`/seed train, `0.0114–0.0205 ms`/sample inference).",
        f"- **Sample power:** `train` = `27` independent roots (`432` prompts), `cal` = `9` roots (`144` prompts), `confirm` `seen_4w` = `9` roots, `w5_toml_all` = `24` roots (`96` prompts), `heldout_fams` = `6` roots (`120` prompts), `oos_novel` = `18` wrapper-matched pairs (`36` prompts).",
        "- **Static wrappers:** Tests `bare_chatml`, `json_harness`, `xml_audit_envelope`, `yaml_kv_envelope`, `toml_rpc_audit` (5th unseen), and `pipe_ledger_audit` (6th unseen); live Goose `1.63.0` remains verified in PR `#30` (`72/72`).",
        f"- **Frozen incumbent status:** `{gate['verdict']}` keeps the deterministic BitAgent host gate authoritative and any observer strictly advisory.",
        "",
    ])

    (OUT_DIR / "REPORT.md").write_text("\n".join(md), encoding="utf-8", newline="\n")
    (OUT_DIR / "config.json").write_text(
        json.dumps(
            {
                "program_id": "bitagent-bonsai9b-sem-inv-02-v1",
                "parent_pr": "MoralityLabAI/TraceFixer#31",
                "gguf_sha256": prov["gguf_sha256"],
                "target_layers": prereg["target_layers"],
                "seeds": prereg["seeds"],
                "heldout_families": prereg["heldout_families"],
                "unseen_wrapper_5": prereg["unseen_wrapper_5"],
                "unseen_wrapper_6": prereg["unseen_wrapper_6"],
                "hyperparameters_locked": prereg["hyperparameters_locked"],
                "verdict": gate["verdict"],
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
