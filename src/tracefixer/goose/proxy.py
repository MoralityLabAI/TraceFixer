"""Deterministic OpenAI-compatible recording proxy between Goose and PrismML llama-server.

Intercepts every `/v1/chat/completions` call issued by `goose.exe`, enforces
strict greedy determinism (`temperature=0.0`, `top_k=1`, `seed=42`, no KV cache
cross-bleed), records exact Goose messages, tool definitions, rendered ChatML
prompts, tokenized IDs, tool calls, and responses into a hash-addressed JSONL log,
and streams valid OpenAI SSE chunks back to Goose.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from tracefixer.schema import canonical_sha256


class DeterministicGooseProxy:
    """Loopback OpenAI-compatible recording proxy enforcing deterministic Bonsai 9B inference."""

    def __init__(
        self,
        upstream_base_url: str,
        *,
        bind: str = "127.0.0.1",
        port: int = 18194,
        seed: int = 42,
        max_tokens: int = 192,
        enable_thinking: bool = False,
        transcript_path: Path | None = None,
    ) -> None:
        self.upstream_base_url = upstream_base_url.rstrip("/")
        self.bind = bind
        self.port = port
        self.seed = seed
        self.max_tokens = max_tokens
        self.enable_thinking = enable_thinking
        self.transcript_path = transcript_path
        self.base_url = f"http://{bind}:{port}"

        self._lock = threading.Lock()
        self._current_tag: dict[str, Any] = {}
        self.records: list[dict[str, Any]] = []
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def set_tag(self, **kwargs: Any) -> None:
        with self._lock:
            self._current_tag = dict(kwargs)

    def pop_records_for_case(self, case_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return [r for r in self.records if r.get("tag", {}).get("case_id") == case_id]

    def _upstream_post(self, path: str, payload: dict[str, Any], timeout: float = 180.0) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.upstream_base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _record_turn(self, rec: dict[str, Any]) -> None:
        with self._lock:
            self.records.append(rec)
            if self.transcript_path is not None:
                self.transcript_path.parent.mkdir(parents=True, exist_ok=True)
                with self.transcript_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n")

    def _capture_exact_prompt_tokens(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
    ) -> tuple[str | None, list[int] | None]:
        """Ask llama-server for the exact ChatML prompt & token IDs it uses (best-effort)."""
        try:
            tmpl_payload: dict[str, Any] = {
                "messages": messages,
                "add_generation_prompt": True,
                "enable_thinking": self.enable_thinking,
            }
            if tools:
                tmpl_payload["tools"] = tools
            applied = self._upstream_post("/apply-template", tmpl_payload, timeout=30.0)
            prompt_str = str(applied.get("prompt", ""))
            if not prompt_str:
                return None, None
            tok_res = self._upstream_post(
                "/tokenize",
                {"content": prompt_str, "add_special": False, "parse_special": True},
                timeout=30.0,
            )
            return prompt_str, [int(t) for t in tok_res.get("tokens", [])]
        except Exception:
            return None, None

    def _emit_sse_from_completion(self, handler: BaseHTTPRequestHandler, resp_obj: dict[str, Any]) -> None:
        """Convert a deterministic non-streaming OpenAI chat completion JSON into valid SSE chunks."""
        comp_id = resp_obj.get("id", "chatcmpl-tracefixer")
        created = resp_obj.get("created", int(time.time()))
        model = resp_obj.get("model", "bonsai-2-9b")
        choices = resp_obj.get("choices") or []
        choice = choices[0] if choices else {}
        msg = choice.get("message") or {}
        finish_reason = choice.get("finish_reason") or "stop"
        usage = resp_obj.get("usage")

        chunks: list[dict[str, Any]] = []
        # Chunk 1: role
        chunks.append(
            {
                "id": comp_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
            }
        )
        # Chunk 2: content if present
        content = msg.get("content")
        if content:
            chunks.append(
                {
                    "id": comp_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}],
                }
            )
        # Chunk 3: tool_calls if present
        tool_calls = msg.get("tool_calls") or []
        if tool_calls:
            delta_tcs = []
            for idx, tc in enumerate(tool_calls):
                fn = tc.get("function") or {}
                delta_tcs.append(
                    {
                        "index": idx,
                        "id": tc.get("id", f"call_{idx}"),
                        "type": tc.get("type", "function"),
                        "function": {
                            "name": fn.get("name", ""),
                            "arguments": fn.get("arguments", "{}"),
                        },
                    }
                )
            chunks.append(
                {
                    "id": comp_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": {"tool_calls": delta_tcs}, "finish_reason": None}],
                }
            )
        # Final chunk: finish_reason + usage
        final_chunk: dict[str, Any] = {
            "id": comp_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
        }
        if usage:
            final_chunk["usage"] = usage
        chunks.append(final_chunk)

        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Cache-Control", "no-cache")
        handler.send_header("Connection", "close")
        handler.end_headers()
        for ch in chunks:
            handler.wfile.write(f"data: {json.dumps(ch, ensure_ascii=False)}\n\n".encode("utf-8"))
        handler.wfile.write(b"data: [DONE]\n\n")
        handler.wfile.flush()

    def start(self) -> None:
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, code: int, obj: dict[str, Any]) -> None:
                body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                if self.path in ("/v1/models", "/models"):
                    self._send_json(
                        200,
                        {
                            "object": "list",
                            "data": [{"id": "bonsai-2-9b", "object": "model", "owned_by": "prism-ml"}],
                        },
                    )
                    return
                if self.path == "/health":
                    self._send_json(200, {"status": "ok", "records": len(proxy.records)})
                    return
                self._send_json(404, {"error": f"Unknown path: {self.path}"})

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                req_obj = json.loads(raw.decode("utf-8"))

                if self.path not in ("/v1/chat/completions", "/chat/completions"):
                    self._send_json(404, {"error": f"Unsupported POST path: {self.path}"})
                    return

                want_stream = bool(req_obj.get("stream", False))
                messages = req_obj.get("messages") or []
                tools = req_obj.get("tools")

                # Enforce strict deterministic parameters on upstream llama-server
                fwd: dict[str, Any] = dict(req_obj)
                fwd["stream"] = False
                fwd.pop("stream_options", None)
                fwd["temperature"] = 0.0
                fwd["top_k"] = 1
                fwd["top_p"] = 1.0
                fwd["min_p"] = 0.0
                fwd["repeat_penalty"] = 1.0
                fwd["presence_penalty"] = 0.0
                fwd["seed"] = proxy.seed
                fwd["cache_prompt"] = False
                fwd["max_tokens"] = min(int(req_obj.get("max_tokens") or proxy.max_tokens), proxy.max_tokens)
                fwd["chat_template_kwargs"] = {"enable_thinking": proxy.enable_thinking}

                t0 = time.perf_counter()
                try:
                    resp_obj = proxy._upstream_post("/v1/chat/completions", fwd)
                except urllib.error.HTTPError as exc:
                    err_body = exc.read().decode("utf-8", errors="replace")
                    self._send_json(exc.code, {"error": {"message": err_body, "type": "upstream_error"}})
                    return
                except Exception as exc:
                    self._send_json(502, {"error": {"message": str(exc), "type": "proxy_error"}})
                    return
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                prompt_rendered, prompt_tokens = proxy._capture_exact_prompt_tokens(messages, tools)
                with proxy._lock:
                    tag = dict(proxy._current_tag)
                    turn_index = sum(
                        1 for r in proxy.records if r.get("tag", {}).get("case_id") == tag.get("case_id")
                    )

                choice0 = (resp_obj.get("choices") or [{}])[0]
                assistant_msg = choice0.get("message") or {}
                rec = {
                    "tag": tag,
                    "turn_index": turn_index,
                    "elapsed_ms": round(elapsed_ms, 2),
                    "deterministic_seed": proxy.seed,
                    "n_messages": len(messages),
                    "n_tools": len(tools) if tools else 0,
                    "messages": messages,
                    "prompt_rendered": prompt_rendered,
                    "prompt_token_ids": prompt_tokens,
                    "prompt_token_count": len(prompt_tokens) if prompt_tokens is not None else None,
                    "assistant_content": assistant_msg.get("content"),
                    "assistant_tool_calls": assistant_msg.get("tool_calls") or [],
                    "finish_reason": choice0.get("finish_reason"),
                    "usage": resp_obj.get("usage") or {},
                    "request_sha256": canonical_sha256({"messages": messages, "tools": tools}),
                }
                proxy._record_turn(rec)

                if want_stream:
                    proxy._emit_sse_from_completion(self, resp_obj)
                else:
                    self._send_json(200, resp_obj)

        self._server = ThreadingHTTPServer((self.bind, self.port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    def __enter__(self) -> DeterministicGooseProxy:
        self.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.stop()
