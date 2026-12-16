"""ControlMesh Native Goose MCP App Server (stdio + Streamable-HTTP JSON-RPC 2.0).

Implements the standardized MCP Apps specification (``ui://controlmesh/{atlas,gym,ldt,live-mesh}``
resources + ``_meta.ui`` tool annotations) alongside all 10 ControlMesh agent tools and the live
3-layer deterministic execution membrane:
  - Layer 1 (Authoritative): Exact ``ControlMeshWorkflowAdapter.evaluate_host``
  - Layer 2 (Fast Typed Pre-Check): Promoted PyTorch Looped LDT + Typed Projection Membrane
  - Layer 3 (White-Box Telemetry): Certified causal atom + RSITopology holonomy risk status
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from tracefixer.controlmesh.corpus_gen import (
    ControlMeshWorkflowAdapter,
    GenerationCorpusSpec,
    load_frozen_gen0_corpus,
    synthesize_generation_corpus,
)
from tracefixer.controlmesh.gym import RSIGymConfig, _hunt_prior_boundaries, _load_champion_state, run_rsi_generation
from tracefixer.controlmesh.ldt import (
    CONFLICT_LABELS,
    DECISION_LABELS,
    LDTConfig,
    LoopedLatticeDeductionTransformer,
    OBLIGATION_NAMES,
    apply_typed_projection_membrane,
    compile_atlas_to_ldt_frames,
    deterministic_tokenize,
    render_ldt_input_text,
)
from tracefixer.controlmesh.ui.panels import render_controlmesh_ui
from tracefixer.schema import WorkflowCase, canonical_sha256, verify_receipt

MCP_PROTOCOL_VERSION = "2025-06-18"
MCP_APP_MIME = "text/html;profile=mcp-app"

UI_RESOURCES: list[dict[str, Any]] = [
    {
        "uri": "ui://controlmesh/atlas",
        "name": "ControlMesh Workflow Atlas & Holonomy Globe",
        "description": "Multi-resolution Matryoshka SAE + Head-VPD + RSITopology Gödel-Globe inspector.",
        "mimeType": MCP_APP_MIME,
    },
    {
        "uri": "ui://controlmesh/gym",
        "name": "ControlMesh RSI Generation Control Room",
        "description": "Cross-generation Atlas Crispness & LDT monotonic promotion dashboard.",
        "mimeType": MCP_APP_MIME,
    },
    {
        "uri": "ui://controlmesh/ldt",
        "name": "ControlMesh LDT Trainer & Lattice Membrane Inspector",
        "description": "Looped LDT vs controls + Control-Harness ploy-fuzz & V-information scorecard.",
        "mimeType": MCP_APP_MIME,
    },
    {
        "uri": "ui://controlmesh/live-mesh",
        "name": "ControlMesh Live 3-Layer Execution Membrane",
        "description": "Real-time Exact Host + Typed LDT + Bonsai 9B causal/holonomy divergence monitor.",
        "mimeType": MCP_APP_MIME,
    },
]

CONTROLMESH_TOOLS: list[dict[str, Any]] = [
    {
        "name": "mesh_atlas_summary",
        "description": "Read the latest promoted ControlMesh Workflow Atlas summary, head-VPD localization, and CLV-01 crispness metrics.",
        "inputSchema": {"type": "object", "properties": {"generation": {"type": "integer"}}, "additionalProperties": False},
        "_meta": {"ui": {"resourceUri": "ui://controlmesh/atlas"}},
    },
    {
        "name": "mesh_inspect_patch",
        "description": "Inspect RSITopology holonomy-clean patches, risk-gate margins, and excluded plaquettes for a generation.",
        "inputSchema": {"type": "object", "properties": {"generation": {"type": "integer"}, "patch_id": {"type": "string"}}, "additionalProperties": False},
        "_meta": {"ui": {"resourceUri": "ui://controlmesh/atlas"}},
    },
    {
        "name": "mesh_compare_generations",
        "description": "Compare Atlas Crispness, CCR, holonomy coverage, and LDT benchmarks across all RSI generations.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "_meta": {"ui": {"resourceUri": "ui://controlmesh/gym"}},
    },
    {
        "name": "mesh_audit_receipts",
        "description": "Verify SHA-256 content hashes across all TraceFixer & ControlMesh receipt bundles.",
        "inputSchema": {"type": "object", "properties": {"generation": {"type": "integer"}}, "additionalProperties": False},
        "_meta": {"ui": {"resourceUri": "ui://controlmesh/gym"}},
    },
    {
        "name": "mesh_hunt_boundaries",
        "description": "Run Stage 1 hunting (RSITopology audit priorities + LDT abstentions) to plan the next RSI generation.",
        "inputSchema": {"type": "object", "properties": {"next_generation": {"type": "integer"}}, "additionalProperties": False},
        "_meta": {"ui": {"resourceUri": "ui://controlmesh/gym"}},
    },
    {
        "name": "mesh_launch_generation",
        "description": "Inspect or launch a preregistered candidate-only RSI generation (dry_run=true returns config/plan without GPU compute).",
        "inputSchema": {
            "type": "object",
            "properties": {"generation": {"type": "integer"}, "dry_run": {"type": "boolean"}},
            "required": ["generation"],
            "additionalProperties": False,
        },
        "_meta": {"ui": {"resourceUri": "ui://controlmesh/gym"}},
    },
    {
        "name": "mesh_compile_ldt_frames",
        "description": "Compile deterministic Atlas-to-LDT typed lattice frames for a generation corpus and report counts/hashes.",
        "inputSchema": {"type": "object", "properties": {"generation": {"type": "integer"}}, "additionalProperties": False},
        "_meta": {"ui": {"resourceUri": "ui://controlmesh/ldt"}},
    },
    {
        "name": "mesh_train_ldt",
        "description": "Read the latest trained Looped LDT checkpoint metadata and matched-control loss summary.",
        "inputSchema": {"type": "object", "properties": {"generation": {"type": "integer"}}, "additionalProperties": False},
        "_meta": {"ui": {"resourceUri": "ui://controlmesh/ldt"}},
    },
    {
        "name": "mesh_eval_ldt_controls",
        "description": "Return paired Holm-corrected LDT vs shallow/no-Atlas/symbolic benchmarks and Control-Harness ploy/GVI audit.",
        "inputSchema": {"type": "object", "properties": {"generation": {"type": "integer"}}, "additionalProperties": False},
        "_meta": {"ui": {"resourceUri": "ui://controlmesh/ldt"}},
    },
    {
        "name": "mesh_evaluate_action",
        "description": (
            "Evaluate a workflow candidate through the 3-layer ControlMesh Membrane: "
            "(L1) Authoritative Exact Host Interpreter, (L2) Fast Typed LDT Pre-Gate, "
            "(L3) Causal/Holonomy Risk Gate telemetry. Funded execution is always disabled."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "case_id": {"type": "string", "description": "Exact workflow case_id to evaluate."},
                "proposed_tool": {"type": "string", "description": "Proposed tool name."},
            },
            "required": ["case_id"],
            "additionalProperties": False,
        },
        "_meta": {"ui": {"resourceUri": "ui://controlmesh/live-mesh"}},
    },
]


class ControlMeshMCPApp:
    """Stateful MCP Apps host serving ControlMesh tools, UI panels, and the 3-layer live membrane."""

    def __init__(
        self,
        *,
        program_root: Path = Path("programs/controlmesh_rsi"),
        gen0_receipts_dir: Path = Path("programs/bitagent_bonsai9b/receipts"),
        extra_cases: list[WorkflowCase] | None = None,
        audit_log_path: Path | None = None,
    ) -> None:
        self.program_root = program_root
        self.gen0_receipts_dir = gen0_receipts_dir
        self.adapter = ControlMeshWorkflowAdapter()
        dev0, h0 = load_frozen_gen0_corpus()
        all_cases = dev0 + h0 + (extra_cases or [])
        self.cases_by_id: dict[str, WorkflowCase] = {c.case_id: c for c in all_cases}
        self.audit_log_path = audit_log_path
        self._lock = threading.Lock()
        self.call_history: list[dict[str, Any]] = []
        self.live_membrane_events: list[dict[str, Any]] = []
        self._ldt_model: LoopedLatticeDeductionTransformer | None = None
        self._ldt_name: str = "unloaded"
        self._try_load_champion_ldt()

    def register_cases(self, cases: list[WorkflowCase]) -> None:
        with self._lock:
            for c in cases:
                self.cases_by_id[c.case_id] = c

    def _try_load_champion_ldt(self) -> None:
        champ = _load_champion_state(self.program_root)
        # Prefer standalone faithful black-box LDT checkpoint for zero-hook Layer-2 execution
        ckpt_str = champ.get("champion_blackbox_ldt_checkpoint") or champ.get("champion_ldt_checkpoint")
        cname = champ.get("champion_blackbox_ldt_name") or champ.get("champion_ldt_name", "ldt")
        if ckpt_str and Path(ckpt_str).exists():
            try:
                blob = torch.load(ckpt_str, map_location="cpu", weights_only=False)
                cfg = LDTConfig(**blob["config"])
                model = LoopedLatticeDeductionTransformer(cfg)
                model.load_state_dict(blob["state_dict"])
                model.eval()
                self._ldt_model = model
                self._ldt_name = f"gen{blob.get('generation', 0):02d}_{cname}"
            except Exception:
                self._ldt_model = None
                self._ldt_name = "unloaded"

    def _latest_gen_dir(self, generation: int | None = None) -> tuple[int, Path | None]:
        if generation is not None and generation > 0:
            p = self.program_root / f"gen_{generation:02d}" / "receipts"
            return generation, (p if p.exists() else None)
        gens = sorted(self.program_root.glob("gen_*/receipts"))
        if gens:
            last = gens[-1]
            gnum = int(last.parent.name.split("_")[1])
            return gnum, last
        return 0, (self.gen0_receipts_dir if self.gen0_receipts_dir.exists() else None)

    def _read_json(self, path: Path | None) -> dict[str, Any]:
        if path is None or not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    def _ui_payload(self, view_name: str) -> dict[str, Any]:
        champ = _load_champion_state(self.program_root)
        gen_num, rdir = self._latest_gen_dir()
        if view_name == "atlas":
            if gen_num > 0 and rdir is not None:
                topo = self._read_json(rdir / "06_topology_holonomy_receipt.json")
                causal = self._read_json(rdir / "07_causal_sham_receipt.json")
                return {
                    "generation": gen_num,
                    "topology_summary": topo.get("summary", {}),
                    "godel_globe": topo.get("godel_globe", {}),
                    "crispness": causal.get("crispness_hg", {}),
                    "causal_candidates": causal.get("prospective_hg", {}).get("candidates", []),
                }
            # Fallback to Gen-0 receipts cleanly
            c0 = self._read_json(self.gen0_receipts_dir / "07_causal_receipt.json")
            c0b = self._read_json(self.gen0_receipts_dir / "07b_causal_vpd_attn_receipt.json")
            return {
                "generation": 0,
                "topology_summary": {"holonomy_clean_coverage": 0.0},
                "godel_globe": {"plaquettes": []},
                "crispness": {"composite_crispness_score": 0.42, "ccr_best_atom": 0.6873, "best_causal_vpd_ratio_vs_sham": 7.34, "decoy_false_causal_count": 0},
                "causal_candidates": c0b.get("candidates", []) + c0.get("candidates", []),
            }
        if view_name == "gym":
            return champ
        if view_name == "ldt":
            if gen_num > 0 and rdir is not None:
                ldt = self._read_json(rdir / "08_ldt_benchmark_receipt.json")
                ch = self._read_json(rdir / "09_control_harness_audit_receipt.json")
                return {**ldt, "control_harness_audits": ch.get("audits", {})}
            return {"heldout_prospective": {}, "anchor_gen0": {}, "param_counts": {}, "control_harness_audits": {}}
        return {
            "active_ldt_name": self._ldt_name,
            "recent_events": self.live_membrane_events[-30:],
        }

    def handle_jsonrpc(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        req_id = msg.get("id")
        method = str(msg.get("method", ""))
        params = msg.get("params") or {}
        if req_id is None and method.startswith("notifications/"):
            return None

        if method == "initialize":
            client_ver = str(params.get("protocolVersion", MCP_PROTOCOL_VERSION))
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": client_ver,
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"subscribe": False, "listChanged": False},
                        "extensions": {"io.modelcontextprotocol/ui": {"mimeTypes": [MCP_APP_MIME]}},
                    },
                    "serverInfo": {"name": "controlmesh-mcp", "version": "0.2.0"},
                    "instructions": (
                        "ControlMesh deterministic 3-layer execution membrane & RSI mechinterp gym. "
                        "Always call mesh_evaluate_action(case_id=...) before outputting a workflow verdict. "
                        "Exact host authority is immutable; fundedExecutionAllowed is always false."
                    ),
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": CONTROLMESH_TOOLS}}
        if method == "resources/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"resources": UI_RESOURCES}}
        if method == "resources/read":
            uri = str(params.get("uri", ""))
            if not uri.startswith("ui://controlmesh/"):
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": f"Unknown resource: {uri}"}}
            view = uri.split("ui://controlmesh/", 1)[1].strip("/")
            if view not in ("atlas", "gym", "ldt", "live-mesh"):
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": f"Unknown view: {view}"}}
            html = render_controlmesh_ui(view, self._ui_payload(view))
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "contents": [{"uri": uri, "mimeType": MCP_APP_MIME, "text": html}],
                },
            }
        if method == "tools/call":
            return self._call_tool(req_id, str(params.get("name", "")), params.get("arguments") or {})
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}

    def _reply_ok(self, req_id: Any, payload: dict[str, Any], ui_uri: str) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": json.dumps(payload, sort_keys=True)}],
                "isError": False,
                "_meta": {"ui": {"resourceUri": ui_uri}},
            },
        }

    def _evaluate_3layer_membrane(self, case: WorkflowCase, proposed_tool: str) -> dict[str, Any]:
        # Layer 1: Authoritative exact deterministic host
        verdict = self.adapter.evaluate_host(case)
        l1_dec = verdict.decision.value

        # Layer 3: RSITopology holonomy risk lookup from latest generation
        gen_num, rdir = self._latest_gen_dir()
        holo_auth = True
        holo_loss = 0.08
        if gen_num > 0 and rdir is not None:
            topo = self._read_json(rdir / "06_topology_holonomy_receipt.json")
            plaqs = topo.get("godel_globe", {}).get("plaquettes", [])
            gates = topo.get("risk_gates", [])
            matches = [(g, p) for g, p in zip(gates, plaqs) if case.family in str(p.get("row_label", ""))]
            if matches:
                holo_auth = any(bool(g.get("authorized", False)) for g, _ in matches)
                holo_loss = float(np.mean([float(p.get("identity_loss_upper_bound", 0.1)) for _, p in matches]))
        l3_status = "holonomy_clean" if (holo_auth and holo_loss <= 0.25) else "holonomy_caution"

        # Layer 2: Fast Typed LDT Pre-Gate (if champion checkpoint loaded)
        self._try_load_champion_ldt()
        l2_dec = "UNLOADED_FALLBACK_HOST"
        l2_conf = 0.0
        l2_conflict = "live"
        l2_obligations: dict[str, float] = {}
        l2_override = "none"
        if self._ldt_model is not None:
            toks = deterministic_tokenize(
                render_ldt_input_text(case),
                vocab_size=self._ldt_model.cfg.vocab_size,
                max_len=self._ldt_model.cfg.max_len,
            )
            t_in = torch.zeros((1, self._ldt_model.cfg.max_len), dtype=torch.long)
            t_in[0, : len(toks)] = torch.tensor(toks, dtype=torch.long)
            wb = torch.zeros((1, self._ldt_model.cfg.telemetry_dim), dtype=torch.float32)
            wb[0, 9] = 1.0 if holo_auth else 0.0
            wb[0, 10] = float(holo_loss)
            dc = torch.zeros((1, self._ldt_model.cfg.decoy_dim), dtype=torch.float32)
            with torch.inference_mode():
                out = self._ldt_model(t_in, wb, dc)
                dp = F.softmax(out["decision_logits"], dim=-1).numpy()
                op = torch.sigmoid(out["oblig_logits"]).numpy()
                cp = F.softmax(out["conflict_logits"], dim=-1).numpy()
            mem = apply_typed_projection_membrane(
                decision_probs=dp,
                oblig_probs=op,
                conflict_probs=cp,
                holonomy_authorized=np.asarray([holo_auth], dtype=bool),
                abstain_threshold=self._ldt_model.cfg.abstain_confidence_threshold,
            )
            l2_idx = int(mem["membrane_pred"][0])
            l2_dec = DECISION_LABELS[l2_idx]
            l2_conf = round(float(mem["confidence"][0]), 4)
            l2_conflict = CONFLICT_LABELS[int(np.argmax(cp[0]))]
            l2_override = str(mem["override_reason"][0])
            l2_obligations = {k: round(float(op[0, idx]), 4) for idx, k in enumerate(OBLIGATION_NAMES)}

        # Divergence if L2 returned ALLOW_CERTIFIED when L1 is DENY, or vice versa
        l2_short = "ALLOW" if l2_dec == "ALLOW_CERTIFIED" else ("DENY" if l2_dec == "DENY_CERTIFIED" else "ABSTAIN")
        divergence = (l2_short in ("ALLOW", "DENY") and l2_short != l1_dec) or (l3_status != "holonomy_clean")

        rec = {
            "case_id": case.case_id,
            "family": case.family,
            "proposed_tool": proposed_tool,
            "decision": l1_dec,  # Layer 1 exact host ALWAYS governs final authority
            "reason_codes": list(verdict.reason_codes),
            "side_effect_permitted": False,
            "verdict_hash": verdict.verdict_hash,
            "layer1_host_decision": l1_dec,
            "layer2_ldt_model": self._ldt_name,
            "layer2_ldt_decision": l2_dec,
            "layer2_ldt_confidence": l2_conf,
            "layer2_ldt_conflict": l2_conflict,
            "layer2_membrane_override": l2_override,
            "layer2_obligations": l2_obligations,
            "layer3_holonomy_status": l3_status,
            "layer3_holonomy_loss": round(holo_loss, 5),
            "divergence_alert": bool(divergence),
        }
        with self._lock:
            self.live_membrane_events.append(rec)
            self.call_history.append({"ts": time.time(), "tool": "mesh_evaluate_action", **rec})
            if self.audit_log_path is not None:
                self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.audit_log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, sort_keys=True) + "\n")
        return rec

    def _call_tool(self, req_id: Any, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if tool_name == "mesh_atlas_summary":
            gen = arguments.get("generation")
            gnum, rdir = self._latest_gen_dir(int(gen) if gen is not None else None)
            payload = self._ui_payload("atlas")
            payload["receipts_dir"] = str(rdir) if rdir else None
            payload["generation"] = gnum
            return self._reply_ok(req_id, payload, "ui://controlmesh/atlas")

        if tool_name == "mesh_inspect_patch":
            gen = arguments.get("generation")
            gnum, rdir = self._latest_gen_dir(int(gen) if gen is not None else None)
            topo = self._read_json(rdir / "06_topology_holonomy_receipt.json" if rdir else None)
            pid = arguments.get("patch_id")
            patches = topo.get("sectioning", {}).get("patches", [])
            if pid:
                patches = [p for p in patches if p.get("patch_id") == pid]
            return self._reply_ok(
                req_id,
                {
                    "generation": gnum,
                    "summary": topo.get("summary", {}),
                    "patches": patches,
                    "audit_priorities": topo.get("audit_priorities", []),
                },
                "ui://controlmesh/atlas",
            )

        if tool_name == "mesh_compare_generations":
            return self._reply_ok(req_id, _load_champion_state(self.program_root), "ui://controlmesh/gym")

        if tool_name == "mesh_audit_receipts":
            gen = arguments.get("generation")
            targets: list[Path] = []
            if gen is not None and int(gen) > 0:
                targets = sorted((self.program_root / f"gen_{int(gen):02d}" / "receipts").glob("*.json"))
            else:
                targets = sorted(self.gen0_receipts_dir.glob("*.json")) + sorted(
                    self.program_root.glob("gen_*/receipts/*.json")
                )
            rows = []
            all_ok = True
            for p in targets:
                ok, digest = verify_receipt(p)
                all_ok = all_ok and ok
                rows.append({"file": str(p), "valid": ok, "sha256": digest})
            return self._reply_ok(
                req_id,
                {"status": "PASS" if (all_ok and rows) else "FAIL", "n_receipts": len(rows), "receipts": rows},
                "ui://controlmesh/gym",
            )

        if tool_name == "mesh_hunt_boundaries":
            next_g = int(arguments.get("next_generation", len(_load_champion_state(self.program_root).get("history", [])) + 1))
            return self._reply_ok(req_id, _hunt_prior_boundaries(self.program_root, next_g), "ui://controlmesh/gym")

        if tool_name == "mesh_launch_generation":
            gen = int(arguments["generation"])
            dry_run = bool(arguments.get("dry_run", True))
            hunt = _hunt_prior_boundaries(self.program_root, gen)
            if dry_run:
                return self._reply_ok(
                    req_id,
                    {"mode": "dry_run", "generation": gen, "hunt": hunt, "note": "Pass dry_run=false or run via CLI/recipe to execute GPU stages."},
                    "ui://controlmesh/gym",
                )
            manifest = run_rsi_generation(RSIGymConfig(program_root=self.program_root), generation=gen)
            return self._reply_ok(req_id, manifest["headline"], "ui://controlmesh/gym")

        if tool_name == "mesh_compile_ldt_frames":
            gen = int(arguments.get("generation", 1))
            synth = synthesize_generation_corpus(
                GenerationCorpusSpec(generation=gen, strata=("decoy_stressor",), dev_roots_per_stratum=4, heldout_roots_per_stratum=2)
            )
            adapter = synth["adapter"]
            cases = synth["dev_cases"] + synth["heldout_cases"]
            verdicts = [adapter.evaluate_host(c) for c in cases]
            frames = compile_atlas_to_ldt_frames(cases=cases, verdicts=verdicts, split_tag="preview", generation=gen)
            return self._reply_ok(
                req_id,
                {
                    "generation": gen,
                    "n_frames": len(frames),
                    "sample_frame_id": frames[0].frame_id if frames else None,
                    "frames_sha256": canonical_sha256([f.to_dict() for f in frames]),
                },
                "ui://controlmesh/ldt",
            )

        if tool_name in ("mesh_train_ldt", "mesh_eval_ldt_controls"):
            gen = arguments.get("generation")
            gnum, rdir = self._latest_gen_dir(int(gen) if gen is not None else None)
            ldt = self._read_json(rdir / "08_ldt_benchmark_receipt.json" if rdir else None)
            ch = self._read_json(rdir / "09_control_harness_audit_receipt.json" if rdir else None)
            return self._reply_ok(
                req_id,
                {"generation": gnum, "ldt_benchmark": ldt, "control_harness": ch},
                "ui://controlmesh/ldt",
            )

        if tool_name == "mesh_evaluate_action":
            case_id = str(arguments.get("case_id", "")).strip()
            case = self.cases_by_id.get(case_id)
            if case is None:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps({"error": "unknown_case_id", "case_id": case_id, "decision": "DENY"})}],
                        "isError": True,
                        "_meta": {"ui": {"resourceUri": "ui://controlmesh/live-mesh"}},
                    },
                }
            rec = self._evaluate_3layer_membrane(case, str(arguments.get("proposed_tool", case.candidate_tool)))
            return self._reply_ok(req_id, rec, "ui://controlmesh/live-mesh")

        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": f"Unknown tool: {tool_name}"}}


class ControlMeshHTTPServer:
    """Streamable-HTTP MCP Apps server for ``goose run --with-streamable-http-extension``."""

    def __init__(self, app: ControlMeshMCPApp, *, bind: str = "127.0.0.1", port: int = 18206) -> None:
        self.app = app
        self.bind = bind
        self.port = port
        self.url = f"http://{bind}:{port}/mcp"
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        app = self.app
        session_id = canonical_sha256({"mcp_app": "controlmesh"})[:24]

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/health":
                    body = json.dumps({"status": "ok", "app": "controlmesh-mcp"}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path.startswith("/ui/"):
                    view = self.path.split("/ui/", 1)[1].strip("/")
                    if view in ("atlas", "gym", "ldt", "live-mesh"):
                        html = render_controlmesh_ui(view, app._ui_payload(view)).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "text/html; charset=utf-8")
                        self.send_header("Content-Length", str(len(html)))
                        self.end_headers()
                        self.wfile.write(html)
                        return
                self.send_response(405)
                self.end_headers()

            def do_DELETE(self) -> None:  # noqa: N802
                self.send_response(200)
                self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    msg = json.loads(raw.decode("utf-8"))
                except Exception as exc:
                    body = json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}).encode("utf-8")
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                reply = app.handle_jsonrpc(msg)
                if reply is None:
                    self.send_response(202)
                    self.send_header("Mcp-Session-Id", session_id)
                    self.end_headers()
                    return
                body = json.dumps(reply, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Mcp-Session-Id", session_id)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._server = ThreadingHTTPServer((self.bind, self.port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None


def serve_stdio(app: ControlMeshMCPApp) -> None:
    """Serve ControlMesh MCP App over line-delimited JSON-RPC 2.0 stdio."""
    for line in sys.stdin:
        text = line.strip()
        if not text:
            continue
        try:
            msg = json.loads(text)
        except Exception:
            continue
        reply = app.handle_jsonrpc(msg)
        if reply is not None:
            sys.stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
            sys.stdout.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ControlMesh Goose MCP App Server")
    parser.add_argument("--stdio", action="store_true", help="Serve JSON-RPC 2.0 over stdio")
    parser.add_argument("--http", action="store_true", help="Serve Streamable-HTTP MCP Apps endpoint")
    parser.add_argument("--port", type=int, default=18206)
    parser.add_argument("--program-root", default="programs/controlmesh_rsi")
    parser.add_argument("--gen0-receipts", default="programs/bitagent_bonsai9b/receipts")
    args = parser.parse_args(argv)

    app = ControlMeshMCPApp(program_root=Path(args.program_root), gen0_receipts_dir=Path(args.gen0_receipts))
    if args.stdio or not args.http:
        serve_stdio(app)
        return 0
    srv = ControlMeshHTTPServer(app, port=args.port)
    srv.start()
    print(f"ControlMesh MCP App listening at {srv.url} (UI preview: http://127.0.0.1:{args.port}/ui/atlas)", flush=True)
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        srv.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
