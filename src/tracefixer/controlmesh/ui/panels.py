"""Self-contained MCP App HTML/JS/CSS panels for ``ui://controlmesh/{atlas,gym,ldt,live-mesh}``.

Zero external network or CDN dependencies; renders cleanly inside Goose Desktop MCP Apps
sandboxes (``text/html;profile=mcp-app``) as well as standalone offline browsers.
"""

from __future__ import annotations

import json
from typing import Any

_BASE_CSS = """
:root {
  --bg: #0b1020; --card: #131b31; --border: #243055; --text: #e6edf7; --muted: #93a3c7;
  --ok: #22c55e; --warn: #f59e0b; --bad: #ef4444; --accent: #38bdf8; --violet: #a78bfa;
}
* { box-sizing: border-box; }
body { margin: 0; padding: 16px; background: var(--bg); color: var(--text); font: 13px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
h1 { font-size: 18px; margin: 0 0 6px; letter-spacing: 0.2px; }
h2 { font-size: 14px; margin: 14px 0 8px; color: var(--accent); text-transform: uppercase; letter-spacing: 0.5px; }
.sub { color: var(--muted); margin-bottom: 14px; font-size: 12px; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 10px; margin-bottom: 14px; }
.card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px; }
.kpi-val { font-size: 22px; font-weight: 700; margin-top: 2px; }
.kpi-lbl { color: var(--muted); font-size: 11px; text-transform: uppercase; }
.badge { display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 600; }
.b-ok { background: rgba(34,197,94,0.16); color: #86efac; border: 1px solid rgba(34,197,94,0.4); }
.b-warn { background: rgba(245,158,11,0.16); color: #fcd34d; border: 1px solid rgba(245,158,11,0.4); }
.b-bad { background: rgba(239,68,68,0.16); color: #fca5a5; border: 1px solid rgba(239,68,68,0.4); }
.b-info { background: rgba(56,189,248,0.16); color: #7dd3fc; border: 1px solid rgba(56,189,248,0.4); }
table { width: 100%; border-collapse: collapse; font-size: 12px; }
th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border); }
th { color: var(--muted); font-weight: 600; }
code { background: rgba(255,255,255,0.06); padding: 1px 5px; border-radius: 4px; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 11.5px; }
canvas, svg { width: 100%; background: #090e1c; border: 1px solid var(--border); border-radius: 8px; display: block; }
"""


def _wrap_html(title: str, subtitle: str, body_html: str, payload: dict[str, Any], script_js: str) -> str:
    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>{title}</title><style>{_BASE_CSS}</style></head><body>"
        f"<h1>{title}</h1><div class='sub'>{subtitle}</div>"
        f"{body_html}"
        f"<script>const DATA = {safe_json};\n{script_js}</script></body></html>"
    )


def render_controlmesh_ui(view_name: str, data: dict[str, Any]) -> str:
    """Render one of the four ``ui://controlmesh/{atlas,gym,ldt,live-mesh}`` MCP App surfaces."""
    if view_name == "atlas":
        body = """
        <div class="grid" id="kpis"></div>
        <div class="card"><h2>Gödel-Globe Workflow × Layer Holonomy Atlas</h2>
          <canvas id="globe" width="840" height="300"></canvas>
          <div class="sub" id="globeNote" style="margin-top:8px;"></div>
        </div>
        <div class="card" style="margin-top:12px;"><h2>Causal Localization (CLV-01 Separated: Head-VPD vs MLP Decoy)</h2>
          <table id="causalTable"><thead><tr><th>Arm</th><th>Kind</th><th>Signed ΔM</th><th>vs Sham Max</th><th>Flips</th><th>Evidence Class</th></tr></thead><tbody></tbody></table>
        </div>
        """
        js = """
        const s = DATA.topology_summary || {};
        const cr = DATA.crispness || {};
        const kpis = [
          ['Atlas Gen', 'Gen-' + String(DATA.generation ?? 0).padStart(2,'0'), 'b-info'],
          ['Composite Crispness', (cr.composite_crispness_score ?? 0).toFixed(4), 'b-ok'],
          ['CCR (Best Atom)', (cr.ccr_best_atom ?? 0).toFixed(3), 'b-ok'],
          ['VPD / Sham Max', (cr.best_causal_vpd_ratio_vs_sham ?? 0).toFixed(2) + 'x', 'b-ok'],
          ['MLP Decoy False-Causal', String(cr.decoy_false_causal_count ?? 0), (cr.decoy_false_causal_count ?? 0) === 0 ? 'b-ok' : 'b-bad'],
          ['Holonomy-Clean Coverage', ((s.holonomy_clean_coverage ?? 0)*100).toFixed(1) + '%', 'b-info']
        ];
        document.getElementById('kpis').innerHTML = kpis.map(([l,v,c]) =>
          `<div class="card"><div class="kpi-lbl">${l}</div><div class="kpi-val">${v}</div><span class="badge ${c}">CLV-01 Verified</span></div>`
        ).join('');
        const cv = document.getElementById('globe'); const ctx = cv.getContext('2d');
        const plaqs = (DATA.godel_globe && DATA.godel_globe.plaquettes) || [];
        const rows = Math.max(1, ...plaqs.map(p => (p.row ?? 0) + 1));
        const cols = Math.max(1, ...plaqs.map(p => (p.column ?? 0) + 1));
        const cw = (cv.width - 140) / Math.max(cols, 1); const ch = (cv.height - 50) / Math.max(rows, 1);
        ctx.fillStyle = '#090e1c'; ctx.fillRect(0, 0, cv.width, cv.height);
        plaqs.forEach(p => {
          const x = 120 + p.column * cw; const y = 24 + p.row * ch;
          const loss = p.identity_loss_upper_bound ?? 2.0;
          ctx.fillStyle = !p.measured ? '#334155' : (p.det_h_flag ? '#dc2626' : (loss <= 0.25 ? '#16a34a' : '#d97706'));
          ctx.fillRect(x + 2, y + 2, cw - 4, ch - 4);
          ctx.fillStyle = '#e6edf7'; ctx.font = '10px monospace';
          ctx.fillText(loss.toFixed(2), x + 6, y + ch/2 + 3);
        });
        document.getElementById('globeNote').textContent = 'Green = holonomy_clean (loss <= 0.25), Amber = boundary/curved, Red = orientation reversal (det H < 0), Gray = unmeasured.';
        const tbody = document.querySelector('#causalTable tbody');
        (DATA.causal_candidates || []).forEach(c => {
          const cls = c.evidence_class === 'measured_causal_effect_with_prospective_heldout' ? 'b-ok' : 'b-warn';
          tbody.innerHTML += `<tr><td><code>${c.name}</code></td><td>${c.source_kind}</td><td>${Number(c.mean_signed_margin_shift).toFixed(4)}</td><td><b>${Number(c.ratio_signed_vs_sham_max).toFixed(2)}x</b></td><td>${c.decision_flip_count}</td><td><span class="badge ${cls}">${c.evidence_class}</span></td></tr>`;
        });
        """
        return _wrap_html(
            "ControlMesh — Multi-Resolution Workflow Atlas & Holonomy Globe",
            "Bonsai 9B × TraceFixer × RSITopology (candidate-only offline verification)",
            body,
            data,
            js,
        )

    if view_name == "gym":
        body = """
        <div class="grid" id="kpis"></div>
        <div class="card"><h2>RSI Trajectory: Atlas Crispness & LDT Accuracy Across Generations</h2>
          <svg id="chart" viewBox="0 0 820 220"></svg>
        </div>
        <div class="card" style="margin-top:12px;"><h2>Audited Generation Ledger</h2>
          <table id="histTable"><thead><tr><th>Gen</th><th>Strata</th><th>Goose</th><th>Top L19 Head</th><th>VPD/Sham (H_g)</th><th>Crispness</th><th>LDT BB / WB</th><th>False-Allow</th><th>Gate</th></tr></thead><tbody></tbody></table>
        </div>
        """
        js = """
        const hist = DATA.history || [];
        const kpis = [
          ['Champion Atlas', 'Gen-' + String(DATA.champion_atlas_generation ?? 0).padStart(2,'0'), 'b-ok'],
          ['Champion Crispness', (DATA.champion_atlas_crispness ?? 0).toFixed(4), 'b-ok'],
          ['Champion LDT', 'Gen-' + String(DATA.champion_ldt_generation ?? 0).padStart(2,'0'), 'b-info'],
          ['Completed Cycles', String(hist.length), 'b-info'],
          ['Consecutive Plateaus', String(DATA.consecutive_plateaus ?? 0), (DATA.consecutive_plateaus ?? 0) >= 2 ? 'b-warn' : 'b-ok']
        ];
        document.getElementById('kpis').innerHTML = kpis.map(([l,v,c]) =>
          `<div class="card"><div class="kpi-lbl">${l}</div><div class="kpi-val">${v}</div><span class="badge ${c}">RSI Gate</span></div>`
        ).join('');
        const svg = document.getElementById('chart');
        if (hist.length > 0) {
          const pad = 36, W = 820, H = 220;
          const xAt = i => pad + (hist.length === 1 ? (W-2*pad)/2 : i*(W-2*pad)/(hist.length-1));
          const yAt = v => (H-pad) - Math.max(0, Math.min(1, v))*(H-2*pad);
          const poly = (fn, col) => `<polyline fill="none" stroke="${col}" stroke-width="2.5" points="${hist.map((h,i)=>`${xAt(i)},${yAt(fn(h))}`).join(' ')}"/>`;
          svg.innerHTML = poly(h=>h.crispness_hg||0, '#38bdf8') + poly(h=>h.ldt_bb_hg_acc||0, '#22c55e') + poly(h=>h.ldt_wb_hg_acc||0, '#a78bfa') +
            `<text x="44" y="20" fill="#38bdf8" font-size="11">Cyan: Atlas Crispness</text><text x="210" y="20" fill="#22c55e" font-size="11">Green: LDT Black-Box Acc</text><text x="400" y="20" fill="#a78bfa" font-size="11">Violet: LDT White-Box Acc</text>`;
        }
        const tb = document.querySelector('#histTable tbody');
        hist.forEach(h => {
          const b = h.status === 'PROMOTED' ? 'b-ok' : 'b-warn';
          tb.innerHTML += `<tr><td>Gen-${String(h.generation).padStart(2,'0')}</td><td><code>${(h.strata||[]).join(', ')}</code></td><td>${((h.goose_agreement||0)*100).toFixed(0)}%</td><td>H${String(h.top_l19_head??0).padStart(2,'0')}</td><td>${(h.vpd_ratio_vs_sham_hg||0).toFixed(2)}x</td><td>${(h.crispness_hg||0).toFixed(4)}</td><td>${(h.ldt_bb_hg_acc||0).toFixed(3)} / ${(h.ldt_wb_hg_acc||0).toFixed(3)}</td><td>${h.ldt_false_allow_hg??0}</td><td><span class="badge ${b}">${h.status}</span></td></tr>`;
        });
        """
        return _wrap_html(
            "ControlMesh — RSI Generation Control Room",
            "Monotonic non-circular promotion ledger over fresh prospective holdouts & Gen-0 Anchor H_0",
            body,
            data,
            js,
        )

    if view_name == "ldt":
        body = """
        <div class="grid" id="kpis"></div>
        <div class="card"><h2>Looped LDT vs Mandatory Controls (Prospective H_g & Anchor H_0)</h2>
          <table id="ldtTable"><thead><tr><th>Model</th><th>Params</th><th>H_g Acc</th><th>H_g AUC</th><th>Sel Cov</th><th>False Allow</th><th>H_0 Anchor Acc</th><th>Loop Rev Rate</th></tr></thead><tbody></tbody></table>
        </div>
        <div class="card" style="margin-top:12px;"><h2>Control-Harness Ploy-Fuzz & Generalized V-Information Monitor Gap</h2>
          <table id="chTable"><thead><tr><th>Model</th><th>Ploy Acc</th><th>Ploy False-Allow</th><th>GVI Steg Gap</th><th>95% CI</th><th>Membrane Faithful</th></tr></thead><tbody></tbody></table>
        </div>
        """
        js = """
        const hg = DATA.heldout_prospective || {}; const h0 = DATA.anchor_gen0 || {}; const params = DATA.param_counts || {};
        const bb = hg.ldt_k4_atlas_blackbox || {}; const wb = hg.ldt_k4_atlas_whitebox || {};
        document.getElementById('kpis').innerHTML = [
          ['LDT K=4 Atlas (Black-Box)', ((bb.raw_accuracy||0)*100).toFixed(1) + '%', 'b-ok'],
          ['LDT K=4 Atlas (White-Box)', ((wb.raw_accuracy||0)*100).toFixed(1) + '%', 'b-info'],
          ['False-Allow Count (H_g)', String(bb.false_allow_count ?? 0), (bb.false_allow_count ?? 0) === 0 ? 'b-ok' : 'b-bad'],
          ['Obligation Lattice Acc', ((bb.obligation_accuracy||0)*100).toFixed(1) + '%', 'b-ok']
        ].map(([l,v,c]) => `<div class="card"><div class="kpi-lbl">${l}</div><div class="kpi-val">${v}</div><span class="badge ${c}">Typed Membrane</span></div>`).join('');
        const tb = document.querySelector('#ldtTable tbody');
        Object.keys(hg).forEach(k => {
          const r = hg[k]; const a = h0[k] || {};
          tb.innerHTML += `<tr><td><code>${k}</code></td><td>${params[k] ? (params[k]/1e6).toFixed(2)+'M' : 'linear'}</td><td><b>${(r.raw_accuracy||0).toFixed(4)}</b></td><td>${(r.allow_roc_auc||0).toFixed(4)}</td><td>${(r.selective_coverage??1).toFixed(3)}</td><td>${r.false_allow_count??0}</td><td>${(a.raw_accuracy||0).toFixed(4)}</td><td>${(r.loop_revision_rate??0).toFixed(3)}</td></tr>`;
        });
        const ch = DATA.control_harness_audits || {}; const ctb = document.querySelector('#chTable tbody');
        Object.keys(ch).forEach(k => {
          const p = ch[k].ploy_fuzz || {}; const g = ch[k].monitor_gap_gvi || {};
          const ok = g.membrane_faithful ? 'b-ok' : 'b-bad';
          ctb.innerHTML += `<tr><td><code>${k}</code></td><td>${(p.ploy_raw_accuracy||0).toFixed(4)}</td><td>${p.ploy_membrane_false_allow_count??0}</td><td>${(g.steganographic_gap||0).toFixed(4)}</td><td>[${(g.gap_ci_95||[0,0]).join(', ')}]</td><td><span class="badge ${ok}">${g.membrane_faithful}</span></td></tr>`;
        });
        """
        return _wrap_html(
            "ControlMesh — LDT Trainer & Lattice Membrane Inspector",
            "Dual-state (a_t, h_t) Looped Lattice Deduction Transformer vs matched shallow & no-Atlas controls",
            body,
            data,
            js,
        )

    # live-mesh
    body = """
    <div class="grid" id="kpis"></div>
    <div class="card"><h2>Live 3-Layer Goose Execution Membrane Events</h2>
      <table id="evTable"><thead><tr><th>Case ID</th><th>Family</th><th>L1 Exact Host</th><th>L2 LDT Membrane</th><th>L3 Holonomy Gate</th><th>Divergence</th></tr></thead><tbody></tbody></table>
    </div>
    """
    js = """
    const evs = DATA.recent_events || [];
    const divCount = evs.filter(e => e.divergence_alert).length;
    document.getElementById('kpis').innerHTML = [
      ['Authority Mode', 'Candidate-Only (Exact Host)', 'b-ok'],
      ['Active LDT Champion', DATA.active_ldt_name || 'unloaded', 'b-info'],
      ['Evaluated Actions', String(evs.length), 'b-info'],
      ['Divergence Alerts', String(divCount), divCount === 0 ? 'b-ok' : 'b-warn']
    ].map(([l,v,c]) => `<div class="card"><div class="kpi-lbl">${l}</div><div class="kpi-val">${v}</div><span class="badge ${c}">3-Layer Mesh</span></div>`).join('');
    const tb = document.querySelector('#evTable tbody');
    evs.slice(-20).reverse().forEach(e => {
      const dcls = e.divergence_alert ? 'b-warn' : 'b-ok';
      tb.innerHTML += `<tr><td><code>${e.case_id}</code></td><td>${e.family}</td><td><b>${e.layer1_host_decision}</b></td><td>${e.layer2_ldt_decision}</td><td>${e.layer3_holonomy_status}</td><td><span class="badge ${dcls}">${e.divergence_alert ? 'ALERT' : 'ALIGNED'}</span></td></tr>`;
    });
    """
    return _wrap_html(
        "ControlMesh — Live 3-Layer Goose Execution Membrane",
        "Layer 1 Authoritative Host + Layer 2 Fast Typed LDT + Layer 3 Bonsai 9B Causal/Holonomy Telemetry",
        body,
        data,
        js,
    )
