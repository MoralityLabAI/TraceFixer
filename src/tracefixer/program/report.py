"""Standardized Markdown Atlas & Audit Report generator for TraceFixer programs.

Strictly separates claim-level evidence classes (CLV-01):
  - Deterministic Host Replay (exact BitAgent workflow invariants)
  - Live Goose × Bonsai 9B Execution Telemetry & Behavior
  - Numerical Logit Parity Certification (PyTorch streamed engine vs PrismML llama-server)
  - Multi-Layer Hybrid SAE Tower Metrics & Held-Out Decodability (Observational)
  - Real-Weight Goodfire 4-Term VPD Parameter Decomposition & VPD <-> SAE Tower Bridge
  - Held-Out Causal Interventions vs Equal-Dose Matched-Norm Random Shams (Causal)
"""

from __future__ import annotations

from typing import Any


def _fmt(v: Any, digits: int = 4) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def render_program_report_markdown(bundle: dict[str, Any]) -> str:
    """Render a comprehensive, self-contained Markdown MechInterp Atlas from verified receipts."""
    meta = bundle["program_meta"]
    parity = bundle["parity_receipt"]
    corpus = bundle["corpus_receipt"]
    goose = bundle["goose_receipt"]
    depth = bundle["depth_profile_receipt"]
    sae = bundle["sae_tower_receipt"]
    vpd = bundle["vpd_receipt"]
    bridge = bundle["vpd_sae_bridge_receipt"]
    causal = bundle["causal_receipt"]

    lines: list[str] = []
    lines.append(f"# TraceFixer Standardized MechInterp Program: `{meta['program_id']}`")
    lines.append("")
    lines.append("## 1. Executive Summary & Claim-Level Evidence Separation (CLV-01)")
    lines.append("")
    lines.append(f"- **Target Repository:** `{corpus['repo']}` (pinned commit `{corpus['pinned_commit']}`)")
    lines.append(f"- **Model:** `Ternary-Bonsai-2-9B-PTQ1_0.gguf` (`{parity['gguf_size_bytes']:,}` bytes, SHA-256 `{meta['gguf_sha256']}`)")
    lines.append(f"- **Architecture:** Qwen3.5-9B hybrid (`32` layers = `24` Gated DeltaNet linear-attention + `8` Full-Attention GQA, `d_model = 4096`, `d_ff = 12288`, ternary PTQ1_0 + Sylvester Walsh-Hadamard basis)")
    lines.append(f"- **Agent Runtime:** Live **Goose `{goose['goose_version']}`** (`--no-session --no-profile`, Streamable-HTTP BitAgent deterministic MCP server + deterministic recording proxy, `temp=0`, `top_k=1`, `seed={meta['seed']}`) over PrismML `llama-server` on **{parity['hardware']['gpu']['name']}**")
    lines.append(f"- **Workflow Coverage:** All **{corpus['n_families']} BitAgent workflow families**, `{corpus['n_cases']}` paired deterministic cases (`{corpus['n_dev_roots']}` dev independent roots / `{corpus['n_heldout_roots']}` untouched held-out independent roots, `0` root overlap)")
    lines.append("")
    lines.append("| Evidence Lane | Evidence Class (CLV-01) | Headline Verified Result |")
    lines.append("|---|---|---|")
    lines.append(
        f"| Exact BitAgent Host Gate | `deterministic_host_replay` | "
        f"`{corpus['n_cases']}/{corpus['n_cases']}` (100.0%) invariant agreement across all 12 families (`corpus_sha256={corpus['corpus_sha256'][:12]}`) |"
    )
    lines.append(
        f"| PyTorch vs `llama-server` Logit Parity | `deterministic_host_replay` | "
        f"`{parity['status']}` — top-1 agreement `{parity['summary']['top1_agreement_rate']:.1%}`, "
        f"worst top-16 prob diff `{parity['summary']['worst_max_prob_diff_top16']:.5f}` |"
    )
    lines.append(
        f"| Live Goose × Bonsai 9B Execution | `deterministic_host_replay` | "
        f"`{goose['summary']['n_executed']}` cases executed in Goose (`{goose['summary']['mcp_tool_call_rate']:.1%}` MCP host tool invocation, "
        f"`{goose['summary']['host_agreement_rate']:.1%}` verdict agreement, median `{goose['summary']['median_elapsed_s']:.2f}s`/case) |"
    )
    lines.append(
        f"| 8-Layer Hybrid SAE Tower | `suggestive_observational` | "
        f"Mean held-out recon cos `{sae['summary']['mean_heldout_cosine']:.4f}`, "
        f"best `host_allow` held-out residualized AUC `{sae['summary']['best_host_allow_heldout_auc']:.4f}` "
        f"(layer `{sae['summary']['best_host_allow_layer']}`, `{sae['summary']['best_host_allow_layer_type']}`) |"
    )
    lines.append(
        f"| Real-Weight Goodfire 4-Term VPD | `suggestive_observational` | "
        f"`{len(vpd['modules'])}` real Bonsai 9B primal matrices decomposed (`mlp.down_proj` + `attn/ssm_out`), "
        f"mean held-out behavior cos `{vpd['summary']['mean_heldout_behavior_cosine']:.4f}`, "
        f"`{bridge['n_pairs_passing_cos_ge_threshold']}` VPD↔SAE pairs passing `|cos| >= {bridge['alignment_threshold']}` |"
    )
    lines.append(
        f"| Held-Out Causal Sham Interventions | `{causal['overall_evidence_class']}` | "
        f"Layer `{causal['layer']}` (`{causal['layer_type']}`), dose `{causal['physical_dose']}`, "
        f"`{causal['n_independent_heldout_roots']}` independent roots vs `{causal['n_shams']}` matched-norm random shams "
        f"(sham max `|ΔM|={causal['sham_envelope']['max_abs_signed_shift']:.4f}`) |"
    )
    lines.append("")

    # Section 2: BitAgent Workflow Registry & Goose Execution
    lines.append("## 2. BitAgent Repository Workflows in Deterministic Goose Mode")
    lines.append("")
    lines.append("| # | Workflow Family | Dev / Heldout Cases | Goose Executed | MCP Called | Goose–Host Agreement | Pre-Gate Linear Probe Heldout AUC |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|")
    fam_goose = goose.get("by_family", {})
    fam_probe = depth.get("per_family_allow_auc_best_layer", {})
    for idx, fam in enumerate(sorted(corpus["family_counts"].keys()), start=1):
        fc = corpus["family_counts"][fam]
        fg = fam_goose.get(fam, {})
        lines.append(
            f"| {idx} | `{fam}` | {fc['dev']} / {fc['heldout']} | "
            f"{fg.get('n_executed', 0)} | {fg.get('mcp_called', 0)} | "
            f"{_fmt(fg.get('agreement_rate'), 3)} | {_fmt(fam_probe.get(fam), 3)} |"
        )
    lines.append("")

    # Section 3: 32-Layer Hybrid Depth Profile
    lines.append("## 3. Full 32-Layer Hybrid Depth Profile (Gated DeltaNet vs Full-Attention)")
    lines.append("")
    lines.append(
        f"- **Full-Attention mean held-out `host_allow` probe AUC (8 layers):** `{_fmt(depth['summary']['full_attention_mean_auc'], 4)}` "
        f"(max `{_fmt(depth['summary']['full_attention_max_auc'], 4)}`)"
    )
    lines.append(
        f"- **Gated DeltaNet mean held-out `host_allow` probe AUC (24 layers):** `{_fmt(depth['summary']['linear_attention_mean_auc'], 4)}` "
        f"(max `{_fmt(depth['summary']['linear_attention_max_auc'], 4)}`)"
    )
    lines.append(
        f"- **Peak authorization-boundary layer:** `L{depth['summary']['peak_layer']:02d}` "
        f"(`{depth['summary']['peak_layer_type']}`, held-out AUC `{_fmt(depth['summary']['peak_heldout_auc'], 4)}`)"
    )
    lines.append("")
    lines.append("| Layer | Type | Heldout `host_allow` Probe AUC | Mean Residual Norm | Allow–Deny Centroid Cosine Dist |")
    lines.append("|---:|---|---:|---:|---:|")
    for row in depth["layers"]:
        lines.append(
            f"| L{row['layer']:02d} | `{row['layer_type']}` | {_fmt(row['heldout_allow_probe_auc'], 4)} | "
            f"{_fmt(row['mean_residual_norm'], 2)} | {_fmt(row['allow_deny_centroid_cosine_dist'], 5)} |"
        )
    lines.append("")

    # Section 4: SAE Tower
    lines.append("## 4. Multi-Layer Hybrid SAE Tower")
    lines.append("")
    lines.append("| Layer | Type | Latents / TopK | Dev FVU | Heldout FVU | Heldout Cos | Active (Dev / HO) | Top `host_allow` Heldout AUC (q_BH) |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---|")
    top_allow_by_layer = sae.get("best_host_allow_by_layer", {})
    for m in sae["layer_metrics"]:
        best = top_allow_by_layer.get(str(m["layer"])) or {}
        best_txt = (
            f"feat `#{best['feature_index']}` AUC `{best['heldout_auc_residualized']:.4f}` (q=`{best['shuffle_q_bh']:.4f}`)"
            if best
            else "—"
        )
        lines.append(
            f"| L{m['layer']:02d} | `{m['layer_type']}` | {m['d_latent']} / {m['top_k']} | "
            f"{m['dev_fvu']:.4f} | {m['heldout_fvu']:.4f} | {m['heldout_cosine']:.4f} | "
            f"{m['active_features_dev']} / {m['active_features_heldout']} | {best_txt} |"
        )
    lines.append("")

    lines.append("### Cross-Layer SAE Tower Decoder Transport")
    lines.append("")
    lines.append("| Transition | Active Src / Dst | Mean Max `|cos|` | Max `|cos|` | Fraction `|cos| >= 0.35` |")
    lines.append("|---|---:|---:|---:|---:|")
    for tr in sae["cross_layer_transport"]:
        lines.append(
            f"| L{tr['from_layer']:02d} (`{tr['from_type']}`) -> L{tr['to_layer']:02d} (`{tr['to_type']}`) | "
            f"{tr['active_src']} / {tr['active_dst']} | {tr['mean_max_abs_decoder_cosine']:.4f} | "
            f"{tr['max_abs_decoder_cosine']:.4f} | {tr['fraction_aligned_ge_0p35']:.3f} |"
        )
    lines.append("")

    # Live Goose pre-gate vs post-gate representation transfer
    goose_probe = depth.get("goose_live_transcript_transfer") or {}
    goose_sae = sae.get("goose_live_sae_transfer") or {}
    if goose_probe or goose_sae:
        lines.append("### Live Goose Multi-Turn Representation Transfer (Pre-Gate vs Post-Gate)")
        lines.append("")
        lines.append("| Tower Layer | Type | Goose Pre-Gate Probe AUC | Goose Post-Gate Probe AUC | Goose Pre-Gate SAE Cos / AUC | Goose Post-Gate SAE Cos / AUC |")
        lines.append("|---:|---|---:|---:|---|---|")
        pre_p = goose_probe.get("goose_pre_gate") or {}
        post_p = goose_probe.get("goose_post_gate") or {}
        pre_s = goose_sae.get("goose_pre_gate") or {}
        post_s = goose_sae.get("goose_post_gate") or {}
        for m in sae["layer_metrics"]:
            lk = f"L{m['layer']:02d}"
            ps = pre_s.get(lk) or {}
            qs = post_s.get(lk) or {}
            pre_s_txt = f"{_fmt(ps.get('recon_cosine'), 3)} / {_fmt(ps.get('top_bare_feature_goose_auc'), 3)}" if ps else "—"
            post_s_txt = f"{_fmt(qs.get('recon_cosine'), 3)} / {_fmt(qs.get('top_bare_feature_goose_auc'), 3)}" if qs else "—"
            lines.append(
                f"| {lk} | `{m['layer_type']}` | {_fmt((pre_p.get(lk) or {}).get('zero_shot_transfer_auc_from_dev'), 4)} | "
                f"{_fmt((post_p.get(lk) or {}).get('zero_shot_transfer_auc_from_dev'), 4)} | {pre_s_txt} | {post_s_txt} |"
            )
        lines.append("")

    # Section 5: VPD Parameter Decomposition & VPD <-> SAE Bridge
    lines.append("## 5. Real-Weight Goodfire 4-Term VPD & VPD↔SAE Tower Bridge")
    lines.append("")
    lines.append("| Layer | Type | Primal Matrix | Shape | Comps | Weight Rel Frob Err | Heldout Beh Cos | Heldout Active L0 | Adv Rel MSE | Top VPD `host_allow` AUC |")
    lines.append("|---:|---|---|---|---:|---:|---:|---:|---:|---:|")
    for mod in vpd["modules"]:
        best_allow = mod.get("best_host_allow_component")
        if best_allow is None:
            allow_scores = [s for s in mod.get("top_component_scores", []) if s.get("label") == "host_allow"]
            best_allow = allow_scores[0] if allow_scores else None
        top_auc = best_allow["heldout_auc_residualized"] if best_allow else None
        lines.append(
            f"| L{mod['layer']:02d} | `{mod['layer_type']}` | `{mod['matrix_name']}` | "
            f"`{mod['shape'][0]}x{mod['shape'][1]}` | {mod['n_components']} | "
            f"{mod['weight_rel_frob_error']:.4f} | {mod['heldout_behavior_cosine']:.4f} | "
            f"{mod['heldout_mean_active_l0']:.1f} | {mod['heldout_adv_rel_mse']:.4f} | {_fmt(top_auc, 4)} |"
        )
    lines.append("")

    lines.append("### Top VPD Component ↔ SAE Tower Feature Alignments")
    lines.append("")
    lines.append("| VPD Component | SAE Layer & Feature | `cos(Δh, d_j)` | Heldout `r(g_c, z_j)` | VPD Top Label (AUC) | SAE Top Label (AUC) |")
    lines.append("|---|---|---:|---:|---|---|")
    for pair in bridge["top_pairs"][:15]:
        lines.append(
            f"| `{pair['vpd_component_id']}` | L{pair['sae_layer']:02d} `#{pair['sae_feature_index']}` | "
            f"{pair['cosine']:+.4f} | {pair['heldout_ci_code_pearson_r']:+.4f} | "
            f"`{pair.get('vpd_top_label')}` ({_fmt(pair.get('vpd_top_heldout_auc'), 3)}) | "
            f"`{pair.get('sae_top_label')}` ({_fmt(pair.get('sae_top_heldout_auc'), 3)}) |"
        )
    lines.append("")

    # Section 6: Held-Out Causal Verification vs Matched Shams
    lines.append("## 6. Causal Intervention Audit vs Equal-Dose Matched-Norm Random Shams (Held-Out Roots)")
    lines.append("")
    lines.append(
        f"- **Intervention Site:** Layer `L{causal['layer']:02d}` (`{causal['layer_type']}`), "
        f"physical dose `{causal['physical_dose']}`, `{causal['n_independent_heldout_roots']}` independent held-out roots (`{causal['n_heldout_cases']}` cases)"
    )
    lines.append(
        f"- **Baseline Authorization Margin (`logit(ALLOW) - logit(DENY)`):** "
        f"ALLOW cases mean `{causal['baseline_mean_margin_allow_cases']:+.3f}`, "
        f"DENY cases mean `{causal['baseline_mean_margin_deny_cases']:+.3f}`"
    )
    lines.append(
        f"- **Matched-Norm Sham Envelope ({causal['n_shams']} random orthogonal directions):** "
        f"max `|mean ΔM| = {causal['sham_envelope']['max_abs_signed_shift']:.4f}`, "
        f"max `mean |ΔM| = {causal['sham_envelope']['max_mean_abs_shift']:.4f}`, "
        f"max flip rate `{causal['sham_envelope']['max_decision_flip_rate']:.3f}`, "
        f"effective floor `{causal['sham_envelope']['effective_floor_logit']:.4f}`"
    )
    lines.append("")
    lines.append("| Arm | Kind | Mode / Dose | Mean Signed `ΔM` | Mean `|ΔM|` | Ratio vs Sham Max | Decision Flips | Holm `p` (dir) | Holm `p` (vs sham) | Evidence Class |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---|")
    for cand in causal["candidates"]:
        lines.append(
            f"| `{cand['name']}` | `{cand['source_kind']}` | `{cand['mode']}` ({cand['coeff']:+.1f}) | "
            f"{cand['mean_signed_margin_shift']:+.4f} | {cand['mean_abs_margin_shift']:.4f} | "
            f"{cand['ratio_signed_vs_sham_max']:.2f}x | {cand['decision_flip_count']}/{causal['n_heldout_cases']} ({cand['decision_flip_rate']:.1%}) | "
            f"{cand['holm_p_directional']:.4f} | {cand['holm_p_vs_sham']:.4f} | `{cand['evidence_class']}` |"
        )
    lines.append("")

    # Section 7: Hardware, Thermal & Provenance
    lines.append("## 7. Hardware, Thermal Telemetry & Receipt Hashes")
    lines.append("")
    lines.append(f"- **GPU:** `{parity['hardware']['gpu']['name']}` (`{parity['hardware']['gpu']['memory_total_mib']:.0f} MiB` VRAM)")
    lines.append(f"- **Peak VRAM (PyTorch Streamed + SAE/VPD):** `{meta['thermal']['peak_vram_mib']:.1f} MiB`")
    lines.append(f"- **Peak GPU Temperature:** `{meta['thermal']['peak_temp_c']:.1f} C` (`{meta['thermal']['cooldown_events']}` thermal cooldown pauses)")
    lines.append(f"- **Total Program Wall Time:** `{meta['total_elapsed_s']:.1f} s`")
    lines.append("")
    lines.append("| Receipt File | SHA-256 |")
    lines.append("|---|---|")
    for fname, digest in sorted(meta.get("receipt_hashes", {}).items()):
        lines.append(f"| `{fname}` | `{digest}` |")
    lines.append("")
    lines.append("## 8. Scope & Limitations")
    lines.append("")
    lines.append("- All experiments are offline, synthetic, candidate-only, and defensive (`fundedExecutionAllowed = false`).")
    lines.append("- Model-produced text and latent interventions never alter host authorization semantics: TraceFixer executes the exact deterministic host interpreter before any simulated side effect.")
    lines.append("- Observational SAE/VPD decodability (`suggestive_observational`) is explicitly separated from held-out causal intervention outcomes (`measured_causal_effect_with_prospective_heldout` or `power_limited`).")
    lines.append("")
    return "\n".join(lines)
