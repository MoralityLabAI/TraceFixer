"""Deterministic PrismML llama-server CUDA client for Bonsai 9B rollouts & parity checks."""

from __future__ import annotations

import json
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class LlamaServerConfig:
    server_exe: Path
    gguf_path: Path
    host: str = "127.0.0.1"
    port: int = 18193
    n_gpu_layers: int = 99
    ctx_size: int = 4096
    cache_type_k: str = "q8_0"
    cache_type_v: str = "q8_0"
    flash_attn: str = "on"
    threads: int = 6
    jinja: bool = True
    startup_timeout_s: float = 90.0


class LlamaServerClient:
    """Context-managed deterministic PrismML ``llama-server`` wrapper for RTX 3050."""

    def __init__(self, config: LlamaServerConfig) -> None:
        self.config = config
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_fh: Any | None = None
        self.base_url = f"http://{config.host}:{config.port}"

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        cmd = [
            str(self.config.server_exe),
            "-m",
            str(self.config.gguf_path),
            "--host",
            self.config.host,
            "--port",
            str(self.config.port),
            "-ngl",
            str(self.config.n_gpu_layers),
            "-c",
            str(self.config.ctx_size),
            "-ctk",
            self.config.cache_type_k,
            "-ctv",
            self.config.cache_type_v,
            "-fa",
            self.config.flash_attn,
            "-t",
            str(self.config.threads),
            "--parallel",
            "1",
            "--no-webui",
        ]
        if self.config.jinja:
            cmd.append("--jinja")
        import tempfile

        self._log_fh = tempfile.TemporaryFile(mode="w+b")
        self._proc = subprocess.Popen(
            cmd,
            stdout=self._log_fh,
            stderr=subprocess.STDOUT,
            cwd=str(self.config.server_exe.parent),
        )
        t0 = time.perf_counter()
        while (time.perf_counter() - t0) < self.config.startup_timeout_s:
            if self._proc.poll() is not None:
                self._log_fh.seek(0)
                out = self._log_fh.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"llama-server exited prematurely ({self._proc.returncode}):\n{out[-2000:]}")
            try:
                with urllib.request.urlopen(f"{self.base_url}/health", timeout=2.0) as resp:
                    if resp.status == 200:
                        body = json.loads(resp.read().decode("utf-8"))
                        if body.get("status") == "ok":
                            return
            except Exception:
                pass
            time.sleep(0.3)
        self.stop()
        raise TimeoutError(f"llama-server failed to become healthy within {self.config.startup_timeout_s}s")

    def stop(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=8.0)
            except Exception:
                try:
                    self._proc.kill()
                    self._proc.wait(timeout=4.0)
                except Exception:
                    pass
            self._proc = None
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None

    def __enter__(self) -> LlamaServerClient:
        self.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.stop()

    def _post_json(self, endpoint: str, payload: dict[str, Any], *, timeout: float = 120.0) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{endpoint}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def tokenize(self, content: str, *, add_special: bool = False, parse_special: bool = True) -> list[int]:
        res = self._post_json(
            "/tokenize",
            {
                "content": content,
                "add_special": add_special,
                "parse_special": parse_special,
            },
        )
        return [int(t) for t in res["tokens"]]

    def detokenize(self, tokens: list[int]) -> str:
        res = self._post_json("/detokenize", {"tokens": [int(t) for t in tokens]})
        return str(res.get("content", ""))

    def complete_deterministic(
        self,
        prompt: str | list[int],
        *,
        n_predict: int = 24,
        n_probs: int = 16,
        seed: int = 42,
        stop: list[str] | None = None,
    ) -> dict[str, Any]:
        """Run strictly deterministic greedy completion (temp=0, top_k=1, fixed seed)."""
        payload: dict[str, Any] = {
            "prompt": prompt,
            "n_predict": int(n_predict),
            "temperature": 0.0,
            "top_k": 1,
            "top_p": 1.0,
            "min_p": 0.0,
            "repeat_penalty": 1.0,
            "presence_penalty": 0.0,
            "seed": int(seed),
            "n_probs": int(n_probs),
            "cache_prompt": False,
        }
        if stop:
            payload["stop"] = stop
        return self._post_json("/completion", payload)
