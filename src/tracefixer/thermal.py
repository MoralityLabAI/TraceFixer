"""Hardware telemetry, determinism seeding, and RTX 3050 thermal/VRAM guardrails."""

from __future__ import annotations

import os
import platform
import random
import subprocess
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class GpuSnapshot:
    available: bool
    name: str
    memory_total_mib: float
    memory_used_mib: float
    memory_free_mib: float
    temperature_c: float | None
    power_draw_w: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "name": self.name,
            "memory_total_mib": round(self.memory_total_mib, 2),
            "memory_used_mib": round(self.memory_used_mib, 2),
            "memory_free_mib": round(self.memory_free_mib, 2),
            "temperature_c": self.temperature_c,
            "power_draw_w": self.power_draw_w,
        }


def query_gpu_snapshot() -> GpuSnapshot:
    """Query live NVIDIA GPU VRAM, temperature, and power draw via nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).strip()
        if not out:
            raise RuntimeError("empty nvidia-smi output")
        line = out.splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        temp = float(parts[4]) if parts[4] not in ("", "N/A", "[N/A]") else None
        pwr = float(parts[5]) if parts[5] not in ("", "N/A", "[N/A]") else None
        return GpuSnapshot(
            available=True,
            name=parts[0],
            memory_total_mib=float(parts[1]),
            memory_used_mib=float(parts[2]),
            memory_free_mib=float(parts[3]),
            temperature_c=temp,
            power_draw_w=pwr,
        )
    except Exception:
        return GpuSnapshot(
            available=bool(torch.cuda.is_available()),
            name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            memory_total_mib=(
                torch.cuda.get_device_properties(0).total_memory / (1024.0 * 1024.0)
                if torch.cuda.is_available()
                else 0.0
            ),
            memory_used_mib=0.0,
            memory_free_mib=0.0,
            temperature_c=None,
            power_draw_w=None,
        )


class ThermalGuard:
    """Thermal guardrail for RTX 3050 Laptop GPUs during sustained mechinterp runs.

    Respects BitAgent's 3050 policy: tracks peak temperature and pauses briefly
    for cooldown whenever the GPU reaches ``pause_temp_c`` (default 82 C on
    laptop heatsinks that idle ~72-74 C, configurable down to 75/79 C).
    """

    def __init__(
        self,
        *,
        pause_temp_c: float = 84.0,
        resume_temp_c: float = 79.0,
        hard_limit_c: float = 90.0,
        max_wait_s: float = 15.0,
    ) -> None:
        self.pause_temp_c = pause_temp_c
        self.resume_temp_c = resume_temp_c
        self.hard_limit_c = hard_limit_c
        self.max_wait_s = max_wait_s
        self.peak_temp_c: float = 0.0
        self.peak_vram_mib: float = 0.0
        self.cooldown_events: int = 0
        self.total_cooldown_s: float = 0.0

    def check(self, label: str = "") -> GpuSnapshot:
        snap = query_gpu_snapshot()
        if snap.temperature_c is not None:
            self.peak_temp_c = max(self.peak_temp_c, snap.temperature_c)
        self.peak_vram_mib = max(self.peak_vram_mib, snap.memory_used_mib)
        if torch.cuda.is_available():
            alloc_mib = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            self.peak_vram_mib = max(self.peak_vram_mib, alloc_mib)

        if snap.temperature_c is not None and snap.temperature_c >= self.pause_temp_c:
            t0 = time.perf_counter()
            self.cooldown_events += 1
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            while (time.perf_counter() - t0) < self.max_wait_s:
                time.sleep(2.0)
                snap = query_gpu_snapshot()
                if snap.temperature_c is not None:
                    self.peak_temp_c = max(self.peak_temp_c, snap.temperature_c)
                    if snap.temperature_c <= self.resume_temp_c:
                        break
            self.total_cooldown_s += time.perf_counter() - t0
            if snap.temperature_c is not None and snap.temperature_c >= self.hard_limit_c:
                raise RuntimeError(
                    f"ThermalGuard hard limit exceeded at {label or 'checkpoint'}: "
                    f"{snap.temperature_c:.1f}C >= {self.hard_limit_c:.1f}C"
                )
        return snap

    def summary(self) -> dict[str, Any]:
        snap = query_gpu_snapshot()
        return {
            "pause_temp_c": self.pause_temp_c,
            "resume_temp_c": self.resume_temp_c,
            "hard_limit_c": self.hard_limit_c,
            "peak_temp_c": round(self.peak_temp_c, 2),
            "peak_vram_mib": round(self.peak_vram_mib, 2),
            "cooldown_events": self.cooldown_events,
            "total_cooldown_s": round(self.total_cooldown_s, 2),
            "current_snapshot": snap.to_dict(),
        }


def seed_everything(seed: int = 42, *, deterministic_cuda: bool = True) -> None:
    """Lock Python, NumPy, and PyTorch RNGs for reproducible deterministic execution."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        if deterministic_cuda:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def hardware_fingerprint() -> dict[str, Any]:
    """Capture a compact hardware/runtime provenance dictionary."""
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "processor": platform.processor(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "numpy": np.__version__,
        "gpu": query_gpu_snapshot().to_dict(),
    }
