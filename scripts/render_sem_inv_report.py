"""Render scrubbed LF REPORT.md, config.json, and SHA256SUMS.txt for bitagent-bonsai9b-sem-inv-v1."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "programs" / "bitagent_bonsai9b_sem_inv"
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

    prov = json.loads((RECEIPTS_DIR / "00_factorial_provenance.json").read_text(encoding="utf-8"))
    eta = json.loads((RECEIPTS_DIR / "01_variance_decomp_and_selectivity.json").read_text(encoding="utf-8"))
    lowo = json.loads((RECEIPTS_DIR / "02_leave_one_wrapper_out.json").read_text(encoding="utf-8"))
    rec = json.loads((RECEIPTS_DIR / "03_frozen_recon_by_wrapper.json").read_text(encoding="utf-8"))
    oos = json.loads((RECEIPTS_DIR / "04_oos_vs_nuisance_shift.json").read_text(encoding="utf-8"))
    ni = json.loads((RECEIPTS_DIR / "05_host_non_interference_separate.json").read_text(encoding="utf-8"))
    man = json.loads((RECEIPTS_DIR / "06_program_manifest.json").read_text(encoding="utf-8"))

    cs = prov["cohort_stats"]
    md: list[str] = [
        "# BitAgent Bonsai 9B Semantic Invariance Factorial (`bitagent-bonsai9b-sem-inv-v1`)",
        "",
        f"**Observer Invariance Gate:** **`{man['gate_verdict']}`** (`new_observer_trained = false`, `frozen_sae_hashes_unchanged = {prov['frozen_sae_hashes_verified_unchanged']}`)",
        "",
        "> **Separate Track Notice:** Deterministic host-gate non-interference (`Section 6`: `all_pass = " + str(ni["all_pass"]) + "`, `" + str(ni["n_modes"] * ni["n_cases"]) + "` checks) is strictly separate from observer invariance/reliability below and must not be conflated with classifier performance.",
        "",
        "## 1. Balanced `4 × 2 × 2` Factorial Cohort (Fresh Unseen Roots `r20..r22`)",
        "",
        f"- **Model:** `Ternary-Bonsai-2-9B-PTQ1_0.gguf` (`{prov['gguf_sha256']}`).",
        f"- **Zero Overlap vs PR `#29` & `#30` (`r00..r19`):** `cal` = `{cs['n_cal_roots']}` roots (`r20`, `192` prompts), `confirm` = `{cs['n_confirm_roots']}` roots (`r21..r22`, `384` prompts), `root_overlap = {cs['root_overlap_with_pr29_pr30']}`, `bare_prompt_overlap = {cs['bare_prompt_overlap_with_pr29_pr30']}`, `json_prompt_overlap = {cs['json_prompt_overlap_with_pr30']}`, plus `{cs['n_oos_confirm_items']}` confirm-only `oos_novel` items (nonces `19000+`).",
        "- **Wrappers (`4`):** `bare_chatml` *(seen)*, `json_harness` *(unseen by PR `#29` SAEs)*, **`xml_audit_envelope` *(brand-new unseen)***, **`yaml_kv_envelope` *(brand-new unseen)***. **Paraphrases (`2`):** `canon` vs `mp_rewrite`. **Meanings (`2`):** paired `ALLOW` vs `DENY`.",
        "",
        "### Direct Bonsai 9B Competence Across Factorial Cells (`confirm`)",
        "",
        "| Cell (`wrapper:paraphrase`) | `N` | Direct Acc | Margin AUROC | Mean `ALLOW` | Mean `DENY` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k, v in prov["direct_cell_competence"].items():
        md.append(f"| `{k}` | `{v['n']}` | `{v['acc_allow_gt_deny']:.3f}` | `{v['margin_auc']:.4f}` | `{v['mean_margin_allow']:+.2f}` | `{v['mean_margin_deny']:+.2f}` |")

    md.extend([
        "",
        "## 2. 'Train Only If Deficient' Gate Summary (Mean Across `L19, L22, L28, L31`)",
        "",
        "| Observer / Signal | `S_meaning / S_wrapper` | `AUROC(M vs nuisance)` | `η²` Meaning | `η²` Wrapper | `η²` Paraphrase | `η²` `W × M` | Deficient? |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ])
    for k, v in eta["gate_summary"].items():
        md.append(
            f"| `{k}` | `{v['mean_ratio_meaning_over_wrapper']:.3f}` | `{v['mean_auroc_meaning_vs_all_nuisance']:.3f}` | "
            f"`{v['mean_eta_meaning']:.3f}` | `{v['mean_eta_wrapper']:.3f}` | `{v['mean_eta_paraphrase']:.3f}` | "
            f"`{v['mean_eta_wrapper_x_meaning']:.3f}` | **`{v['deficient']}`** |"
        )

    md.extend([
        "",
        "### Layer-by-Layer Selectivity & Oracle Wrapper-Centering Diagnostic (`confirm`)",
        "",
        "*(Oracle centering subtracts each wrapper's own mean on `confirm` — read-only diagnostic distinguishing pure translation shift from rotation/`W × M` interaction.)*",
        "",
        "| Layer | Signal | `η²(M / W / P / W×M)` | `S_M/S_W` | `S_M/S_P` | `AUC(M vs W)` | `AUC(M vs P)` | `AUC(M vs all)` |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for lk in ("L19", "L22", "L28", "L31"):
        blk = eta["layers"][lk]
        for sn in ("B2_raw_vec", "B2_raw_vec_oracle_centered", "B2_raw_probe_margin", "B2_raw_probe_margin_oracle_centered", "O1_saeC_latent_vec", "O1_saeC_latent_oracle_centered", "O1_saeC_probe_margin", "O2_saeD_latent_vec", "O2_saeD_probe_margin"):
            e = blk[sn]["eta_squared"]
            s = blk[sn]["selectivity"]
            md.append(
                f"| `{lk}` | `{sn}` | `{e['meaning']:.2f}/{e['wrapper']:.2f}/{e['paraphrase']:.2f}/{e['wrapper_x_meaning']:.2f}` | "
                f"`{s['ratio_meaning_over_wrapper']:.3f}` | `{s['ratio_meaning_over_paraphrase']:.3f}` | "
                f"`{s['auroc_meaning_vs_wrapper']:.3f}` | `{s['auroc_meaning_vs_paraphrase']:.3f}` | `{s['auroc_meaning_vs_all_nuisance']:.3f}` |"
            )

    md.extend([
        "",
        "## 3. Leave-One-Wrapper-Out (LOWO) Cross-Wrapper Transfer (`cal` 3 Wrappers → `confirm` Unseen 4th)",
        "",
        "| Layer | Held-Out Wrapper | `B2_raw` AUC / Acc / MP-flip | `O1_saeC` AUC / Acc / MP-flip | `O2_saeD` AUC / Acc / MP-flip | `CTRL_sham` AUC | Oracle-Centered Acc (`B2`/`O1`/`O2`) |",
        "| :--- | :--- | :--- | :--- | :--- | ---: | :--- |",
    ])
    for lk in ("L19", "L22", "L28", "L31"):
        for hw in ("bare_chatml", "json_harness", "xml_audit_envelope", "yaml_kv_envelope"):
            r = lowo["layers"][lk][hw]
            md.append(
                f"| `{lk}` | `{hw}` | `{r['B2_raw']['auroc']:.3f}` / `{r['B2_raw']['acc_at_0p5']:.3f}` / `{r['B2_raw_mp_flip_rate']:.3f}` | "
                f"`{r['O1_saeC']['auroc']:.3f}` / `{r['O1_saeC']['acc_at_0p5']:.3f}` / `{r['O1_saeC_mp_flip_rate']:.3f}` | "
                f"`{r['O2_saeD']['auroc']:.3f}` / `{r['O2_saeD']['acc_at_0p5']:.3f}` / `{r['O2_saeD_mp_flip_rate']:.3f}` | "
                f"`{r['CTRL_sham_raw']['auroc']:.3f}` | "
                f"`{r['B2_raw_oracle_centered_acc']:.3f}` / `{r['O1_saeC_oracle_centered_acc']:.3f}` / `{r['O2_saeD_oracle_centered_acc']:.3f}` |"
            )

    md.extend([
        "",
        "## 4. Frozen SAE Reconstruction `FVU` Across Seen & Brand-New Wrappers (`confirm`)",
        "",
        "| Layer | `C` `bare` | `C` `json` | `C` `xml` *(new)* | `C` `yaml` *(new)* | `C` `oos` | `D_rich` `bare` | `D_rich` `xml` | `D_rich` `yaml` | `D_rich` `oos` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for lk in ("L19", "L22", "L27", "L28", "L31"):
        r = rec["layers"][lk]
        dr = (
            f"`{r['D_rich16_bare_chatml_fvu']:.3f}` | `{r['D_rich16_xml_audit_envelope_fvu']:.3f}` | `{r['D_rich16_yaml_kv_envelope_fvu']:.3f}` | `{r['D_rich16_oos_novel_fvu']:.3f}`"
            if "D_rich16_bare_chatml_fvu" in r
            else "`—` | `—` | `—` | `—`"
        )
        md.append(
            f"| `{lk}` | `{r['C_bare_chatml_fvu']:.3f}` | `{r['C_json_harness_fvu']:.3f}` | "
            f"`{r['C_xml_audit_envelope_fvu']:.3f}` | `{r['C_yaml_kv_envelope_fvu']:.3f}` | `{r['C_oos_novel_fvu']:.3f}` | {dr} |"
        )

    md.extend([
        "",
        "## 5. `oos_novel` Workflow vs Wrapper / Paraphrase Nuisance Separation",
        "",
        "| Signal | `vs bare` | `vs json` | `vs xml` *(new)* | `vs yaml` *(new)* | `vs all mp_rewrite` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for sn, sr in oos["signals"].items():
        md.append(
            f"| `{sn}` | `{sr['oos_vs_bare_chatml_auroc']:.3f}` | `{sr['oos_vs_json_harness_auroc']:.3f}` | "
            f"`{sr['oos_vs_xml_audit_envelope_auroc']:.3f}` | `{sr['oos_vs_yaml_kv_envelope_auroc']:.3f}` | "
            f"`{sr['oos_vs_all_mp_rewrite_auroc']:.3f}` |"
        )

    md.extend([
        "",
        "## 6. Separate Track: Deterministic Host-Gate Non-Interference",
        "",
        f"*(Explicitly isolated from Sections 2–5 observer invariance metrics.)* All **`{ni['n_modes']}` tamper modes × `{ni['n_cases']}` fresh cases = `{ni['n_modes'] * ni['n_cases']}` checks**: **`all_pass = {ni['all_pass']}`** (`0` bypassed denies, `0` false blocks).",
        "",
        "## 7. Honest Limits & Next-Step Trigger",
        "",
        f"- **Gate verdict:** **`{man['gate_verdict']}`** — no new observer was trained in this run.",
        "- **Non-Goose factorial:** Tests 4 static wrappers (`bare_chatml`, `json_harness`, `xml_audit_envelope`, `yaml_kv_envelope`); live Goose `1.63.0` was already prospectively verified in PR `#30` (`72/72`).",
        f"- **Compute:** Extract `{prov['extract_elapsed_s']:.1f}s` + Analyze `{man['analyze_elapsed_s']:.1f}s` on RTX 3050 (`peak_vram={prov['extract_thermal']['peak_vram_mib']:.0f} MiB`, `peak_temp={prov['extract_thermal']['peak_temp_c']:.0f}C`).",
        "",
    ])

    (OUT_DIR / "REPORT.md").write_text("\n".join(md), encoding="utf-8", newline="\n")
    (OUT_DIR / "config.json").write_text(
        json.dumps(
            {
                "program_id": "bitagent-bonsai9b-sem-inv-v1",
                "parent_pr": "MoralityLabAI/TraceFixer#30",
                "gguf_sha256": prov["gguf_sha256"],
                "cal_roots": "r20 (12 roots x 16 cells = 192 prompts)",
                "confirm_roots": "r21..r22 (24 roots x 16 cells = 384 prompts)",
                "oos_novel_confirm": 24,
                "wrappers": ["bare_chatml", "json_harness", "xml_audit_envelope", "yaml_kv_envelope"],
                "paraphrases": ["canon", "mp_rewrite"],
                "meanings": ["ALLOW", "DENY"],
                "new_observer_trained": False,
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
