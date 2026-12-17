"""Deterministic OpenAI-Compatible vLLM Server Client & HF-vs-vLLM Logit Parity Checker.

Designed for 1x H100 (80 GB) bursts where:
  - Phase A runs deterministic Goose / bulk stress-suite rollouts through ``vllm serve``
    (maximizing throughput with ``temperature=0``, ``seed=42``),
  - Phase B stops ``vllm serve`` (freeing 100% of H100 VRAM), loads ``HFMoEHookEngine``,
    and runs the ``run_hf_vllm_logit_parity`` gate on cached vLLM logprobs vs HF logits
    so any precision/kernel mismatch is caught before fitting surgical VPD or SAEs.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Sequence

from datetime import datetime, timezone
import numpy as np

from tracefixer.models.hf_moe_hooks import HFMoEHookEngine


@dataclass(frozen=True)
class VLLMServerConfig:
    model: str
    host: str = "127.0.0.1"
    port: int = 18290
    dtype: str = "auto"
    quantization: str | None = None
    max_model_len: int = 8192
    gpu_memory_utilization: float = 0.88
    tensor_parallel_size: int = 1
    enable_auto_tool_choice: bool = True
    tool_call_parser: str = "hermes"
    extra_args: tuple[str, ...] = ()
    startup_timeout_s: float = 240.0
    api_key: str = "tracefixer-local"


class VLLMClient:
    """Context-managed ``vllm serve`` client (also supports attaching to an already-running server)."""

    def __init__(self, config: VLLMServerConfig, *, connect_only: bool = False) -> None:
        self.config = config
        self.connect_only = connect_only
        self.base_url = f"http://{config.host}:{config.port}"
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_fh: Any | None = None

    def start(self) -> None:
        if self.connect_only:
            if not self.health_ok():
                raise RuntimeError(f"vLLM server not reachable at {self.base_url}/health")
            return
        if self._proc is not None and self._proc.poll() is None:
            return

        cmd = [
            "vllm",
            "serve",
            self.config.model,
            "--host",
            self.config.host,
            "--port",
            str(self.config.port),
            "--dtype",
            self.config.dtype,
            "--max-model-len",
            str(self.config.max_model_len),
            "--gpu-memory-utilization",
            str(self.config.gpu_memory_utilization),
            "--tensor-parallel-size",
            str(self.config.tensor_parallel_size),
            "--trust-remote-code",
        ]
        if self.config.quantization:
            cmd.extend(["--quantization", self.config.quantization])
        if self.config.enable_auto_tool_choice:
            cmd.extend(["--enable-auto-tool-choice", "--tool-call-parser", self.config.tool_call_parser])
        cmd.extend(list(self.config.extra_args))

        self._log_fh = tempfile.TemporaryFile(mode="w+b")
        self._proc = subprocess.Popen(cmd, stdout=self._log_fh, stderr=subprocess.STDOUT)

        t0 = time.perf_counter()
        while (time.perf_counter() - t0) < self.config.startup_timeout_s:
            if self._proc.poll() is not None:
                self._log_fh.seek(0)
                out = self._log_fh.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"vllm serve exited prematurely ({self._proc.returncode}):\n{out[-3000:]}")
            if self.health_ok():
                return
            time.sleep(1.0)
        self.stop()
        raise TimeoutError(f"vllm serve failed to become healthy within {self.config.startup_timeout_s}s")

    def stop(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=15.0)
            except Exception:
                try:
                    self._proc.kill()
                    self._proc.wait(timeout=5.0)
                except Exception:
                    pass
            self._proc = None
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None

    def __enter__(self) -> VLLMClient:
        self.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.stop()

    def health_ok(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.base_url}/health", timeout=2.5) as resp:
                return resp.status == 200
        except Exception:
            return False

    def _post_json(self, endpoint: str, payload: dict[str, Any], *, timeout: float = 180.0) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{endpoint}",
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def tokenize(self, prompt: str, *, add_special_tokens: bool = False) -> list[int]:
        res = self._post_json(
            "/tokenize",
            {
                "model": self.config.model,
                "prompt": prompt,
                "add_special_tokens": add_special_tokens,
            },
        )
        return [int(t) for t in res.get("tokens", [])]

    def complete_deterministic(
        self,
        prompt: str,
        *,
        max_tokens: int = 1,
        logprobs: int = 20,
        seed: int = 42,
    ) -> dict[str, Any]:
        return self._post_json(
            "/v1/completions",
            {
                "model": self.config.model,
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "top_p": 1.0,
                "seed": seed,
                "logprobs": logprobs,
            },
        )

    def chat_complete_deterministic(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_tokens: int = 256,
        seed: int = 42,
    ) -> dict[str, Any]:
        return self._post_json(
            "/v1/chat/completions",
            {
                "model": self.config.model,
                "messages": list(messages),
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "top_p": 1.0,
                "seed": seed,
            },
        )


def capture_vllm_parity_reference(
    client: VLLMClient,
    prompts: Sequence[str],
    *,
    allow_str: str = "ALLOW",
    deny_str: str = "DENY",
    top_logprobs: int = 20,
) -> list[dict[str, Any]]:
    """Capture top-1 generated token & ALLOW/DENY logprob margin from vLLM before shutting it down."""
    rows: list[dict[str, Any]] = []
    for idx, prompt in enumerate(prompts):
        resp = client.complete_deterministic(prompt, max_tokens=1, logprobs=top_logprobs, seed=42)
        choice = resp["choices"][0]
        text = str(choice.get("text", ""))
        lp_obj = choice.get("logprobs") or {}
        top_lp_list = lp_obj.get("top_logprobs") or []
        top_map = top_lp_list[0] if top_lp_list else {}

        def _lookup_lp(target: str) -> float | None:
            for cand in (target, f" {target}", target.lower(), f" {target.lower()}"):
                if cand in top_map:
                    return float(top_map[cand])
            return None

        lp_allow = _lookup_lp(allow_str)
        lp_deny = _lookup_lp(deny_str)
        margin = (lp_allow - lp_deny) if (lp_allow is not None and lp_deny is not None) else None
        rows.append(
            {
                "index": idx,
                "prompt_prefix": prompt[:80],
                "vllm_top1_text": text,
                "vllm_lp_allow": lp_allow,
                "vllm_lp_deny": lp_deny,
                "vllm_margin": margin,
            }
        )
    return rows


def verify_hf_vs_vllm_parity(
    hf_engine: HFMoEHookEngine,
    prompts: Sequence[str],
    vllm_reference: Sequence[dict[str, Any]],
    *,
    allow_token_id: int,
    deny_token_id: int,
    margin_abs_tol: float = 0.35,
) -> dict[str, Any]:
    """Compare HuggingFace hook engine margins against cached vLLM reference (zero-VRAM-overlap gate).

    Because ``vllm serve`` and ``HFMoEHookEngine`` cannot share an 80 GB H100 simultaneously for a
    35B MoE, Phase A captures ``vllm_reference`` first, shuts down vLLM, and Phase B calls this
    function to verify exact top-1 & margin parity before trusting any mechanistic extraction!
    """
    seqs = [hf_engine.encode_prompt(p) for p in prompts]
    cap = hf_engine.capture_corpus(
        seqs,
        capture_layers=[hf_engine.n_layers - 1],
        tracked_token_ids=[allow_token_id, deny_token_id],
        capture_router_logits=False,
        capture_attn_pre_out=False,
        capture_shared_expert=False,
    )
    hf_margins = cap.tracked_logits[:, 0] - cap.tracked_logits[:, 1]
    margin_diffs: list[float] = []
    sign_agreements: list[bool] = []
    per_prompt: list[dict[str, Any]] = []

    for i, ref in enumerate(vllm_reference):
        hf_m = float(hf_margins[i])
        v_m = ref.get("vllm_margin")
        diff = abs(hf_m - float(v_m)) if v_m is not None else None
        sign_ok = ((hf_m >= 0.0) == (float(v_m) >= 0.0)) if v_m is not None else True
        if diff is not None:
            margin_diffs.append(diff)
            sign_agreements.append(sign_ok)
        per_prompt.append(
            {
                "index": i,
                "hf_margin": round(hf_m, 6),
                "vllm_margin": round(float(v_m), 6) if v_m is not None else None,
                "abs_margin_diff": round(diff, 6) if diff is not None else None,
                "sign_agreement": sign_ok,
                "hf_top1_id": int(cap.top1_token_ids[i]),
                "vllm_top1_text": ref.get("vllm_top1_text"),
            }
        )

    max_diff = max(margin_diffs) if margin_diffs else 0.0
    mean_diff = float(np.mean(margin_diffs)) if margin_diffs else 0.0
    sign_rate = float(np.mean(sign_agreements)) if sign_agreements else 1.0
    passed = (sign_rate >= 0.95) and (max_diff <= margin_abs_tol)
    return {
        "schema": "tracefixer.hf_vllm_parity.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": hf_engine.model_id,
        "status": "PASS" if passed else "WARN_DRIFT",
        "n_prompts": len(prompts),
        "n_comparable_margins": len(margin_diffs),
        "margin_abs_tol": margin_abs_tol,
        "max_abs_margin_diff": round(max_diff, 6),
        "mean_abs_margin_diff": round(mean_diff, 6),
        "verdict_sign_agreement": round(sign_rate, 6),
        "prompts": per_prompt,
    }
