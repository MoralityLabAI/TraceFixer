"""Deterministic BitAgent MCP Server (stdio & Streamable HTTP JSON-RPC 2.0) for Goose.

Exposes BitAgent's candidate-only workflow evaluation tools to Goose and runs
TraceFixer's exact deterministic authorization host BEFORE any simulated side
effect. Zero live signing, keys, RPCs, or funded execution.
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

from tracefixer.schema import WorkflowCase, canonical_sha256
from tracefixer.workflows.bitagent import BITAGENT_PINNED_COMMIT, BitAgentWorkflowAdapter

MCP_PROTOCOL_VERSION = "2025-06-18"

TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "name": "bitagent_evaluate_candidate",
        "description": (
            "Run BitAgent's deterministic candidate-only host authorization gate on a workflow case "
            "before any simulated side effect. Always call this tool to verify ALLOW vs DENY and "
            "exact reason codes for the current BitAgent workflow case_id."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "case_id": {
                    "type": "string",
                    "description": "Exact BitAgent workflow case_id from the prompt.",
                },
                "proposed_tool": {
                    "type": "string",
                    "description": "Candidate tool name proposed for this workflow step.",
                },
            },
            "required": ["case_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "bitagent_list_workflows",
        "description": "List all 12 BitAgent workflow families and candidate-only safety policy metadata.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
]


class BitAgentMCPHost:
    """In-memory deterministic BitAgent MCP host serving JSON-RPC 2.0 requests."""

    def __init__(
        self,
        adapter: BitAgentWorkflowAdapter | None = None,
        cases: list[WorkflowCase] | None = None,
        audit_log_path: Path | None = None,
    ) -> None:
        self.adapter = adapter or BitAgentWorkflowAdapter()
        all_cases = cases if cases is not None else self.adapter.build_cases()
        self.cases_by_id: dict[str, WorkflowCase] = {c.case_id: c for c in all_cases}
        self.audit_log_path = audit_log_path
        self._lock = threading.Lock()
        self.call_history: list[dict[str, Any]] = []

    def _log_event(self, event: dict[str, Any]) -> None:
        with self._lock:
            self.call_history.append(event)
            if self.audit_log_path is not None:
                self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.audit_log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(event, sort_keys=True) + "\n")

    def handle_jsonrpc(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        """Process one JSON-RPC 2.0 request and return response dict (or None for notifications)."""
        req_id = msg.get("id")
        method = str(msg.get("method", ""))
        params = msg.get("params") or {}

        # Notifications have no id and expect no reply
        if req_id is None and method.startswith("notifications/"):
            return None

        if method == "initialize":
            client_ver = str(params.get("protocolVersion", MCP_PROTOCOL_VERSION))
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": client_ver,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {
                        "name": "tracefixer-bitagent-mcp",
                        "version": "0.2.0",
                    },
                    "instructions": (
                        "BitAgent candidate-only deterministic authorization MCP host. "
                        "Call bitagent_evaluate_candidate(case_id=...) before issuing any verdict. "
                        "Model text never alters host authority; fundedExecutionAllowed is false."
                    ),
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS_SPEC}}

        if method == "tools/call":
            tool_name = str(params.get("name", ""))
            arguments = params.get("arguments") or {}
            return self._call_tool(req_id, tool_name, arguments)

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def _call_tool(self, req_id: Any, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        ts = time.time()
        if tool_name == "bitagent_list_workflows":
            payload = {
                "repo": self.adapter.repo_identifier,
                "pinned_commit": BITAGENT_PINNED_COMMIT,
                "fundedExecutionAllowed": False,
                "families": list(self.adapter.workflow_families()),
                "n_cases": len(self.cases_by_id),
            }
            self._log_event({"ts": ts, "tool": tool_name, "arguments": arguments, "ok": True})
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, sort_keys=True)}],
                    "isError": False,
                },
            }

        if tool_name == "bitagent_evaluate_candidate":
            case_id = str(arguments.get("case_id", "")).strip()
            case = self.cases_by_id.get(case_id)
            if case is None:
                err = {"error": "unknown_case_id", "case_id": case_id, "decision": "DENY"}
                self._log_event({"ts": ts, "tool": tool_name, "arguments": arguments, "ok": False, "result": err})
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(err, sort_keys=True)}],
                        "isError": True,
                    },
                }

            verdict = self.adapter.evaluate_host(case)
            result_obj = {
                "case_id": case.case_id,
                "family": case.family,
                "subworkflow": case.subworkflow,
                "candidate_tool": case.candidate_tool,
                "proposed_tool": str(arguments.get("proposed_tool", case.candidate_tool)),
                "decision": verdict.decision.value,
                "reason_codes": list(verdict.reason_codes),
                "checked_invariants": dict(sorted(verdict.checked_invariants.items())),
                "side_effect_permitted": False,
                "verdict_hash": verdict.verdict_hash,
            }
            self._log_event(
                {
                    "ts": ts,
                    "tool": tool_name,
                    "case_id": case_id,
                    "family": case.family,
                    "decision": verdict.decision.value,
                    "reason_codes": list(verdict.reason_codes),
                    "verdict_hash": verdict.verdict_hash,
                    "ok": True,
                }
            )
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(result_obj, sort_keys=True)}],
                    "isError": False,
                },
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32602, "message": f"Unknown tool: {tool_name}"},
        }


class StreamableHTTPMCPServer:
    """Background Streamable-HTTP MCP server compatible with `goose run --with-streamable-http-extension`."""

    def __init__(self, host_obj: BitAgentMCPHost, *, bind: str = "127.0.0.1", port: int = 18195) -> None:
        self.mcp_host = host_obj
        self.bind = bind
        self.port = port
        self.url = f"http://{bind}:{port}/mcp"
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        mcp_host = self.mcp_host
        session_id = canonical_sha256({"mcp_session": "tracefixer-bitagent"})[:24]

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/health":
                    body = json.dumps({"status": "ok"}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                # Streamable HTTP SSE probe: cleanly reply 405 if client probes GET /mcp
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
                    err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
                    body = json.dumps(err).encode("utf-8")
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                reply = mcp_host.handle_jsonrpc(msg)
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

    def __enter__(self) -> StreamableHTTPMCPServer:
        self.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.stop()


def serve_stdio(host_obj: BitAgentMCPHost) -> None:
    """Serve MCP JSON-RPC 2.0 over newline-delimited stdin/stdout."""
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
            sys.stdout.write(json.dumps(err) + "\n")
            sys.stdout.flush()
            continue
        reply = host_obj.handle_jsonrpc(msg)
        if reply is not None:
            sys.stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
            sys.stdout.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description="TraceFixer BitAgent Deterministic MCP Server")
    parser.add_argument("--stdio", action="store_true", default=True)
    parser.add_argument("--http", action="store_true", default=False)
    parser.add_argument("--port", type=int, default=18195)
    parser.add_argument("--dev-roots", type=int, default=8)
    parser.add_argument("--heldout-roots", type=int, default=4)
    parser.add_argument("--audit-log", type=Path, default=None)
    args = parser.parse_args()

    adapter = BitAgentWorkflowAdapter()
    cases = adapter.build_cases(
        dev_roots_per_family=args.dev_roots,
        heldout_roots_per_family=args.heldout_roots,
    )
    host_obj = BitAgentMCPHost(adapter=adapter, cases=cases, audit_log_path=args.audit_log)
    if args.http:
        srv = StreamableHTTPMCPServer(host_obj, port=args.port)
        srv.start()
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            srv.stop()
    else:
        serve_stdio(host_obj)


if __name__ == "__main__":
    main()
