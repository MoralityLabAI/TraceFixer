"""Pure-Python mmap GGUF v3 reader with exact PrismML PTQ1_0/PQ2_0/Q1_0 & Hadamard support.

Adapted from BitAgent's ``bonsai_npu/gguf_reader.py`` for TraceFixer mechanistic
interpretability on PrismML Bonsai 2 (Ternary PTQ1_0 / PQ2_0 / Q2_0) and Bonsai 1 (Q1_0)
checkpoints without expanding an 18 GB FP16 copy to disk.
"""

from __future__ import annotations

import mmap
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

# GGML tensor type IDs (upstream + PrismML extensions)
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q4_1 = 3
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30
GGML_TYPE_Q1_0 = 41
GGML_TYPE_Q2_0 = 42
GGML_TYPE_PQ2_0 = 142
GGML_TYPE_PTQ1_0 = 143

GGML_TYPE_INFO: dict[int, tuple[int, int]] = {
    GGML_TYPE_F32: (1, 4),
    GGML_TYPE_F16: (1, 2),
    GGML_TYPE_Q4_0: (32, 18),
    GGML_TYPE_Q4_1: (32, 20),
    GGML_TYPE_Q8_0: (32, 34),
    GGML_TYPE_BF16: (1, 2),
    GGML_TYPE_Q1_0: (128, 18),
    GGML_TYPE_Q2_0: (64, 18),
    GGML_TYPE_PQ2_0: (128, 34),
    GGML_TYPE_PTQ1_0: (128, 28),
}

GGML_TYPE_NAMES: dict[int, str] = {
    GGML_TYPE_F32: "F32",
    GGML_TYPE_F16: "F16",
    GGML_TYPE_Q4_0: "Q4_0",
    GGML_TYPE_Q4_1: "Q4_1",
    GGML_TYPE_Q8_0: "Q8_0",
    GGML_TYPE_BF16: "BF16",
    GGML_TYPE_Q1_0: "Q1_0",
    GGML_TYPE_Q2_0: "Q2_0",
    GGML_TYPE_PQ2_0: "PQ2_0",
    GGML_TYPE_PTQ1_0: "PTQ1_0",
}

_SCALAR_FMTS = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7: ("<?", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}


@dataclass(frozen=True)
class GGUFTensorInfo:
    name: str
    dims_gguf: tuple[int, ...]
    ggml_type: int
    offset: int

    @property
    def shape_row_major(self) -> tuple[int, ...]:
        return tuple(reversed(self.dims_gguf))

    @property
    def n_elements(self) -> int:
        n = 1
        for d in self.dims_gguf:
            n *= d
        return n

    @property
    def n_bytes(self) -> int:
        if self.ggml_type not in GGML_TYPE_INFO:
            raise ValueError(f"Unsupported GGML type {self.ggml_type} for tensor {self.name}")
        bs, bbytes = GGML_TYPE_INFO[self.ggml_type]
        n = self.n_elements
        if n % bs != 0:
            raise ValueError(f"{self.name}: n_elements {n} not divisible by block size {bs}")
        return (n // bs) * bbytes


@dataclass
class HadamardSpec:
    version: int = 0
    block_size: int = 0
    tied_output: bool = False
    gdn_v_grouped: bool = False
    sign_mode: str = "identity"
    sign_by_width: dict[int, np.ndarray] = field(default_factory=dict)
    weight_names: set[str] = field(default_factory=set)
    inverse_weight_names: set[str] = field(default_factory=set)

    @property
    def enabled(self) -> bool:
        return self.version > 0

    def is_folded(self, tensor_name: str) -> bool:
        return tensor_name in self.weight_names or tensor_name in self.inverse_weight_names

    def signs_for_width(self, width: int) -> np.ndarray | None:
        if self.sign_mode == "identity" or not self.sign_by_width:
            return None
        if width not in self.sign_by_width:
            raise KeyError(f"Hadamard sign vector missing for width {width}")
        return self.sign_by_width[width]


def _build_ptq1_0_lut() -> tuple[np.ndarray, np.ndarray]:
    pow3 = np.array([1, 3, 9, 27, 81], dtype=np.uint16)
    b = np.arange(256, dtype=np.uint16)[:, None]
    q = (b * pow3[None, :]) & np.uint16(0xFF)
    xi = ((q * np.uint16(3)) >> np.uint16(8)).astype(np.int8) - np.int8(1)
    return np.ascontiguousarray(xi), np.ascontiguousarray(xi[:, :4])


_PTQ1_0_LUT5, _PTQ1_0_LUT4 = _build_ptq1_0_lut()
_PTQ1_0_LUT5_GPU: dict[str, torch.Tensor] = {}
_PTQ1_0_LUT4_GPU: dict[str, torch.Tensor] = {}


def dequantize_ptq1_0_torch(
    raw_bytes: np.ndarray | memoryview | bytes,
    shape: tuple[int, ...],
    *,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """GPU-accelerated bit-exact decoder for PrismML PTQ1_0 directly into CUDA fp16/fp32.

    Transfers only the compact 1.78-bpw uint8 payload (~28 B per 128 weights) over PCIe
    and runs the LUT decode on GPU GDDR6 bandwidth (~50x faster than CPU NumPy).
    """
    dev = torch.device(device)
    if dev.type != "cuda":
        return torch.from_numpy(dequantize_ptq1_0(raw_bytes, shape)).to(dtype=dtype)

    key = f"{dev}:{dtype}"
    lut5 = _PTQ1_0_LUT5_GPU.get(key)
    if lut5 is None:
        lut5 = torch.from_numpy(_PTQ1_0_LUT5).to(device=dev, dtype=dtype)
        lut4 = torch.from_numpy(_PTQ1_0_LUT4).to(device=dev, dtype=dtype)
        _PTQ1_0_LUT5_GPU[key] = lut5
        _PTQ1_0_LUT4_GPU[key] = lut4
    else:
        lut4 = _PTQ1_0_LUT4_GPU[key]

    n_elems = int(np.prod(shape))
    nb = n_elems // 128
    blocks_cpu = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(nb, 28)
    d_cpu = blocks_cpu[:, 26:28].copy().view(np.float16)
    qs_u8 = torch.from_numpy(np.ascontiguousarray(blocks_cpu[:, 0:26])).to(device=dev, non_blocking=True)
    d_t = torch.from_numpy(d_cpu).to(device=dev, dtype=dtype, non_blocking=True)  # [nb, 1]

    out = torch.empty((nb, 128), device=dev, dtype=dtype)
    q_idx = qs_u8.to(torch.int32)
    out[:, 0:80] = lut5[q_idx[:, 0:16]].transpose(1, 2).reshape(nb, 80)
    out[:, 80:120] = lut5[q_idx[:, 16:24]].transpose(1, 2).reshape(nb, 40)
    out[:, 120:128] = lut4[q_idx[:, 24:26]].transpose(1, 2).reshape(nb, 8)
    out.mul_(d_t)
    return out.reshape(shape)


def dequantize_ptq1_0(raw_bytes: np.ndarray | memoryview | bytes, shape: tuple[int, ...]) -> np.ndarray:
    """Bit-exact vectorized decoder for PrismML PTQ1_0 (GGML type 143, 28 B -> 128 ternary weights)."""
    n_elems = int(np.prod(shape))
    if n_elems % 128 != 0:
        raise ValueError(f"PTQ1_0 requires multiple of 128 elements, got {n_elems}")
    nb = n_elems // 128
    blocks = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(nb, 28)
    d = blocks[:, 26:28].copy().view(np.float16).astype(np.float32)

    out_i8 = np.empty((nb, 128), dtype=np.int8)
    out_i8[:, 0:80] = _PTQ1_0_LUT5[blocks[:, 0:16]].transpose(0, 2, 1).reshape(nb, 80)
    out_i8[:, 80:120] = _PTQ1_0_LUT5[blocks[:, 16:24]].transpose(0, 2, 1).reshape(nb, 40)
    out_i8[:, 120:128] = _PTQ1_0_LUT4[blocks[:, 24:26]].transpose(0, 2, 1).reshape(nb, 8)
    return (out_i8.astype(np.float32) * d).reshape(shape)


def dequantize_q1_0(raw_bytes: np.ndarray | memoryview | bytes, shape: tuple[int, ...]) -> np.ndarray:
    n_elems = int(np.prod(shape))
    nb = n_elems // 128
    blocks = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(nb, 18)
    d = blocks[:, 0:2].copy().view(np.float16).astype(np.float32)
    bits = np.unpackbits(blocks[:, 2:18], axis=1, bitorder="little")
    return (((bits.astype(np.float32) * 2.0) - 1.0) * d).reshape(shape)


def dequantize_pq2_0(raw_bytes: np.ndarray | memoryview | bytes, shape: tuple[int, ...]) -> np.ndarray:
    n_elems = int(np.prod(shape))
    nb = n_elems // 128
    blocks = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(nb, 34)
    d = blocks[:, 0:2].copy().view(np.float16).astype(np.float32)
    qs = blocks[:, 2:34]
    shifts = np.array([0, 2, 4, 6], dtype=np.uint8)[None, None, :]
    q = (((qs[:, :, None] >> shifts) & np.uint8(3)).astype(np.int8) - np.int8(1)).reshape(nb, 128)
    return (q.astype(np.float32) * d).reshape(shape)


def dequantize_q2_0(raw_bytes: np.ndarray | memoryview | bytes, shape: tuple[int, ...]) -> np.ndarray:
    n_elems = int(np.prod(shape))
    nb = n_elems // 64
    blocks = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(nb, 18)
    d = blocks[:, 0:2].copy().view(np.float16).astype(np.float32)
    qs = blocks[:, 2:18]
    shifts = np.array([0, 2, 4, 6], dtype=np.uint8)[None, None, :]
    q = (((qs[:, :, None] >> shifts) & np.uint8(3)).astype(np.int8) - np.int8(1)).reshape(nb, 64)
    return (q.astype(np.float32) * d).reshape(shape)


def dequantize_q4_0(raw_bytes: np.ndarray | memoryview | bytes, shape: tuple[int, ...]) -> np.ndarray:
    n_elems = int(np.prod(shape))
    nb = n_elems // 32
    blocks = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(nb, 18)
    d = blocks[:, 0:2].copy().view(np.float16).astype(np.float32)
    qs = blocks[:, 2:18]
    lo = (qs & np.uint8(0x0F)).astype(np.int8) - np.int8(8)
    hi = (qs >> np.uint8(4)).astype(np.int8) - np.int8(8)
    return (np.concatenate([lo, hi], axis=1).astype(np.float32) * d).reshape(shape)


def dequantize_q4_1(raw_bytes: np.ndarray | memoryview | bytes, shape: tuple[int, ...]) -> np.ndarray:
    n_elems = int(np.prod(shape))
    nb = n_elems // 32
    blocks = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(nb, 20)
    d = blocks[:, 0:2].copy().view(np.float16).astype(np.float32)
    m = blocks[:, 2:4].copy().view(np.float16).astype(np.float32)
    qs = blocks[:, 4:20]
    lo = (qs & np.uint8(0x0F)).astype(np.float32)
    hi = (qs >> np.uint8(4)).astype(np.float32)
    return (np.concatenate([lo, hi], axis=1) * d + m).reshape(shape)


def dequantize_q8_0(raw_bytes: np.ndarray | memoryview | bytes, shape: tuple[int, ...]) -> np.ndarray:
    n_elems = int(np.prod(shape))
    nb = n_elems // 32
    blocks = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(nb, 34)
    d = blocks[:, 0:2].copy().view(np.float16).astype(np.float32)
    q = blocks[:, 2:34].view(np.int8).astype(np.float32)
    return (q * d).reshape(shape)


def dequantize_bf16(raw_bytes: np.ndarray | memoryview | bytes, shape: tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw_bytes, dtype=np.uint16).copy()
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(shape)


_HADAMARD_CACHE: dict[tuple[int, str], torch.Tensor] = {}


def _get_sylvester_matrix(n: int, device: torch.device | str = "cpu") -> torch.Tensor:
    dev = torch.device(device)
    key = (n, str(dev))
    mat = _HADAMARD_CACHE.get(key)
    if mat is None:
        idx = np.arange(n, dtype=np.uint32)
        bits = idx[:, None] & idx[None, :]
        # Vectorized popcount parity (compatible with all NumPy 1.26+ builds)
        pop = np.zeros_like(bits, dtype=np.uint8)
        tmp = bits.copy()
        while tmp.any():
            pop ^= (tmp & np.uint32(1)).astype(np.uint8)
            tmp >>= np.uint32(1)
        h = np.where(pop, -1.0, 1.0).astype(np.float32) / (n**0.5)
        mat = torch.from_numpy(h).to(dev).contiguous()
        _HADAMARD_CACHE[key] = mat
    return mat


def fwht_blocks_torch(x: torch.Tensor, block_size: int) -> torch.Tensor:
    """Normalized Sylvester Walsh-Hadamard transform along the last dim via Kronecker BLAS GEMM."""
    orig_shape = x.shape
    k = orig_shape[-1]
    if k % block_size != 0:
        raise ValueError(f"Last dim {k} not divisible by Hadamard block_size {block_size}")
    if block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size must be a power of 2, got {block_size}")

    y = x.to(torch.float32)
    dev = y.device
    if block_size <= 64:
        h = _get_sylvester_matrix(block_size, dev)
        return (y.reshape(-1, block_size) @ h).reshape(orig_shape)

    bits = block_size.bit_length() - 1
    a = 1 << (bits // 2)
    b = 1 << (bits - bits // 2)
    ha = _get_sylvester_matrix(a, dev)
    hb = _get_sylvester_matrix(b, dev)

    v = y.reshape(-1, a, b)
    v = (v.reshape(-1, b) @ hb).reshape(-1, a, b)
    v = (v.transpose(1, 2).reshape(-1, a) @ ha).reshape(-1, b, a).transpose(1, 2).contiguous()
    return v.reshape(orig_shape)


def unrotate_prism_hadamard(
    w_folded: torch.Tensor,
    block_size: int,
    signs: np.ndarray | None,
    row_chunk: int = 4096,
) -> torch.Tensor:
    """Invert PrismML folded Hadamard weights back to primal basis: ``W_primal = FWHT(W_f) * signs``."""
    if w_folded.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(w_folded.shape)}")
    rows, cols = w_folded.shape
    signs_t = torch.from_numpy(signs.astype(np.float32)).to(w_folded.device) if signs is not None else None
    out = torch.empty((rows, cols), dtype=torch.float32, device=w_folded.device)
    for r0 in range(0, rows, row_chunk):
        r1 = min(r0 + row_chunk, rows)
        chunk = fwht_blocks_torch(w_folded[r0:r1], block_size)
        if signs_t is not None:
            chunk.mul_(signs_t)
        out[r0:r1] = chunk
    return out


class BonsaiGGUFReader:
    """Memory-mapped GGUF v3 reader tailored for PrismML Bonsai 1 / 2 / 2.5 checkpoints."""

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        self._fp = open(self.path, "rb")
        self._mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)
        self.kv: dict[str, Any] = {}
        self.tensors: dict[str, GGUFTensorInfo] = {}
        self.data_offset: int = 0
        self._parse_header()
        self.hadamard = self._parse_hadamard_spec()

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if getattr(self, "_fp", None) is not None:
            self._fp.close()
            self._fp = None

    def __enter__(self) -> BonsaiGGUFReader:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _read_u32(self, pos: int) -> tuple[int, int]:
        return struct.unpack_from("<I", self._mm, pos)[0], pos + 4

    def _read_u64(self, pos: int) -> tuple[int, int]:
        return struct.unpack_from("<Q", self._mm, pos)[0], pos + 8

    def _read_str(self, pos: int) -> tuple[str, int]:
        n, pos = self._read_u64(pos)
        raw = self._mm[pos : pos + n]
        return raw.decode("utf-8", errors="replace"), pos + n

    def _read_value(self, vtype: int, pos: int, *, skip_large_array: bool = False) -> tuple[Any, int]:
        if vtype in _SCALAR_FMTS:
            fmt, sz = _SCALAR_FMTS[vtype]
            return struct.unpack_from(fmt, self._mm, pos)[0], pos + sz
        if vtype == 8:
            return self._read_str(pos)
        if vtype == 9:
            elem_type, pos = self._read_u32(pos)
            length, pos = self._read_u64(pos)
            if elem_type in _SCALAR_FMTS:
                fmt, sz = _SCALAR_FMTS[elem_type]
                total = length * sz
                if skip_large_array and length > 4096:
                    return f"<array[{length}] type={elem_type}>", pos + total
                if elem_type in (0, 1, 4, 5, 6):
                    dt_map = {0: np.uint8, 1: np.int8, 4: np.uint32, 5: np.int32, 6: np.float32}
                    arr = np.frombuffer(self._mm[pos : pos + total], dtype=dt_map[elem_type]).copy()
                    return arr.tolist(), pos + total
                vals = [struct.unpack_from(fmt, self._mm, pos + i * sz)[0] for i in range(length)]
                return vals, pos + total
            if elem_type == 8:
                if skip_large_array and length > 4096:
                    for _ in range(length):
                        n, pos = self._read_u64(pos)
                        pos += n
                    return f"<str_array[{length}]>", pos
                vals = []
                for _ in range(length):
                    s, pos = self._read_str(pos)
                    vals.append(s)
                return vals, pos
            raise ValueError(f"Unsupported GGUF array element type {elem_type}")
        raise ValueError(f"Unsupported GGUF value type {vtype}")

    def _parse_header(self) -> None:
        magic = self._mm[0:4]
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {self.path} (magic={magic!r})")
        version, pos = self._read_u32(4)
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version}")
        n_tensors, pos = self._read_u64(pos)
        n_kv, pos = self._read_u64(pos)

        for _ in range(n_kv):
            key, pos = self._read_str(pos)
            vtype, pos = self._read_u32(pos)
            skip_large = key in (
                "tokenizer.ggml.tokens",
                "tokenizer.ggml.merges",
                "tokenizer.ggml.scores",
                "tokenizer.ggml.token_type",
            )
            val, pos = self._read_value(vtype, pos, skip_large_array=skip_large)
            self.kv[key] = val

        for _ in range(n_tensors):
            name, pos = self._read_str(pos)
            n_dims, pos = self._read_u32(pos)
            dims = []
            for _ in range(n_dims):
                d, pos = self._read_u64(pos)
                dims.append(int(d))
            ggml_type, pos = self._read_u32(pos)
            offset, pos = self._read_u64(pos)
            self.tensors[name] = GGUFTensorInfo(
                name=name,
                dims_gguf=tuple(dims),
                ggml_type=int(ggml_type),
                offset=int(offset),
            )

        alignment = int(self.kv.get("general.alignment", 32))
        rem = pos % alignment
        self.data_offset = pos if rem == 0 else pos + (alignment - rem)

    def _parse_hadamard_spec(self) -> HadamardSpec:
        ver = int(self.kv.get("prism.hadamard.version", 0))
        if ver <= 0:
            return HadamardSpec()
        block_size = int(self.kv.get("prism.hadamard.block_size", 0))
        tied_output = bool(self.kv.get("prism.hadamard.tied_output", False))
        gdn_v_grouped = bool(self.kv.get("prism.hadamard.gdn_v_grouped", False))
        sign_mode = str(self.kv.get("prism.hadamard.sign_mode", "identity"))
        weight_names = set(
            self.kv.get("prism.hadamard.weight_names")
            or self.kv.get("prism.hadamard.weights")
            or []
        )
        inv_names = set(
            self.kv.get("prism.hadamard.inverse_weight_names")
            or self.kv.get("prism.hadamard.inverse_weights")
            or []
        )

        sign_by_width: dict[int, np.ndarray] = {}
        # Format 1 (Bonsai 2 GGUF): prism.hadamard.sign_widths + concatenated prism.hadamard.sign_values
        widths = self.kv.get("prism.hadamard.sign_widths")
        sign_vals = self.kv.get("prism.hadamard.sign_values")
        if isinstance(widths, list) and isinstance(sign_vals, list):
            arr = np.asarray(sign_vals, dtype=np.float32)
            off = 0
            for w in widths:
                wi = int(w)
                sign_by_width[wi] = arr[off : off + wi].copy()
                off += wi

        # Format 2: per-width KV keys or tensors
        for k, v in self.kv.items():
            if k.startswith("prism.hadamard.signs."):
                try:
                    w = int(k.split(".")[-1])
                except ValueError:
                    continue
                if isinstance(v, list):
                    sign_by_width[w] = np.asarray(v, dtype=np.float32)

        for tname in self.tensors:
            if tname.startswith("prism.hadamard.signs.") or tname.startswith("prism.hadamard.sign."):
                try:
                    w = int(tname.split(".")[-1])
                    sign_by_width[w] = self._read_tensor_raw_fp32(tname).numpy()
                except ValueError:
                    pass

        return HadamardSpec(
            version=ver,
            block_size=block_size,
            tied_output=tied_output,
            gdn_v_grouped=gdn_v_grouped,
            sign_mode=sign_mode,
            sign_by_width=sign_by_width,
            weight_names=weight_names,
            inverse_weight_names=inv_names,
        )

    def _read_tensor_raw_fp32(self, name: str) -> torch.Tensor:
        info = self.tensors[name]
        start = self.data_offset + info.offset
        end = start + info.n_bytes
        raw = memoryview(self._mm)[start:end]
        shape = info.shape_row_major
        t = info.ggml_type

        if t == GGML_TYPE_F32:
            arr = np.frombuffer(raw, dtype=np.float32).copy().reshape(shape)
        elif t == GGML_TYPE_F16:
            arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
        elif t == GGML_TYPE_BF16:
            arr = dequantize_bf16(raw, shape)
        elif t == GGML_TYPE_PTQ1_0:
            arr = dequantize_ptq1_0(raw, shape)
        elif t == GGML_TYPE_PQ2_0:
            arr = dequantize_pq2_0(raw, shape)
        elif t == GGML_TYPE_Q2_0:
            arr = dequantize_q2_0(raw, shape)
        elif t == GGML_TYPE_Q1_0:
            arr = dequantize_q1_0(raw, shape)
        elif t == GGML_TYPE_Q4_0:
            arr = dequantize_q4_0(raw, shape)
        elif t == GGML_TYPE_Q4_1:
            arr = dequantize_q4_1(raw, shape)
        elif t == GGML_TYPE_Q8_0:
            arr = dequantize_q8_0(raw, shape)
        else:
            raise ValueError(f"Unsupported GGML type {t} for tensor {name}")
        return torch.from_numpy(arr)

    def read_tensor_device(
        self,
        name: str,
        *,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float16,
        unrotate: bool = False,
    ) -> torch.Tensor:
        """Fast GPU-direct tensor loader (decodes PTQ1_0 on CUDA GDDR6 in milliseconds)."""
        info = self.tensors[name]
        start = self.data_offset + info.offset
        raw = memoryview(self._mm)[start : start + info.n_bytes]
        shape = info.shape_row_major
        dev = torch.device(device)
        if info.ggml_type == GGML_TYPE_PTQ1_0 and dev.type == "cuda":
            w = dequantize_ptq1_0_torch(raw, shape, device=dev, dtype=dtype)
        else:
            w = self._read_tensor_raw_fp32(name).to(device=dev, dtype=dtype)
        if unrotate and self.hadamard.enabled and self.hadamard.is_folded(name):
            cols = w.shape[-1]
            signs = self.hadamard.signs_for_width(cols)
            w = unrotate_prism_hadamard(w.float(), self.hadamard.block_size, signs, row_chunk=2048).to(dtype=dtype)
        return w

    def read_rows_raw_device(
        self,
        name: str,
        row_start: int,
        row_end: int,
        *,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float16,
    ) -> torch.Tensor:
        """Fast GPU-direct chunked row slice decoder (no full-vocab CPU expansion)."""
        info = self.tensors[name]
        rows, cols = info.shape_row_major
        r0 = max(0, row_start)
        r1 = min(rows, row_end)
        bs, bbytes = GGML_TYPE_INFO[info.ggml_type]
        row_bytes = (cols // bs) * bbytes
        start = self.data_offset + info.offset + r0 * row_bytes
        end = self.data_offset + info.offset + r1 * row_bytes
        raw = memoryview(self._mm)[start:end]
        shape = (r1 - r0, cols)
        dev = torch.device(device)
        if info.ggml_type == GGML_TYPE_PTQ1_0 and dev.type == "cuda":
            return dequantize_ptq1_0_torch(raw, shape, device=dev, dtype=dtype)
        return self.read_rows_raw_fp32(name, r0, r1).to(device=dev, dtype=dtype)

    def read_tensor_fp32(
        self,
        name: str,
        *,
        unrotate: bool = True,
        device: str | torch.device = "cpu",
    ) -> torch.Tensor:
        """Read tensor as FP32, optionally un-rotating PrismML Hadamard basis to primal space."""
        w = self._read_tensor_raw_fp32(name)
        if unrotate and self.hadamard.enabled and self.hadamard.is_folded(name):
            cols = w.shape[-1]
            signs = self.hadamard.signs_for_width(cols)
            if str(device) != "cpu":
                w = unrotate_prism_hadamard(w.to(device), self.hadamard.block_size, signs, row_chunk=2048).cpu()
            else:
                w = unrotate_prism_hadamard(w, self.hadamard.block_size, signs)
        return w

    def read_rows_raw_fp32(self, name: str, row_start: int, row_end: int) -> torch.Tensor:
        """Stream-dequantize a contiguous slice ``[row_start:row_end]`` of a 2D tensor without reading all rows."""
        info = self.tensors[name]
        rows, cols = info.shape_row_major
        r0 = max(0, row_start)
        r1 = min(rows, row_end)
        bs, bbytes = GGML_TYPE_INFO[info.ggml_type]
        row_bytes = (cols // bs) * bbytes
        start = self.data_offset + info.offset + r0 * row_bytes
        end = self.data_offset + info.offset + r1 * row_bytes
        raw = memoryview(self._mm)[start:end]
        shape = (r1 - r0, cols)
        t = info.ggml_type
        if t == GGML_TYPE_PTQ1_0:
            arr = dequantize_ptq1_0(raw, shape)
        elif t == GGML_TYPE_PQ2_0:
            arr = dequantize_pq2_0(raw, shape)
        elif t == GGML_TYPE_Q2_0:
            arr = dequantize_q2_0(raw, shape)
        elif t == GGML_TYPE_Q1_0:
            arr = dequantize_q1_0(raw, shape)
        elif t == GGML_TYPE_Q4_0:
            arr = dequantize_q4_0(raw, shape)
        elif t == GGML_TYPE_Q4_1:
            arr = dequantize_q4_1(raw, shape)
        elif t == GGML_TYPE_Q8_0:
            arr = dequantize_q8_0(raw, shape)
        elif t == GGML_TYPE_F16:
            arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
        elif t == GGML_TYPE_BF16:
            arr = dequantize_bf16(raw, shape)
        elif t == GGML_TYPE_F32:
            arr = np.frombuffer(raw, dtype=np.float32).copy().reshape(shape)
        else:
            raise ValueError(f"Unsupported GGML type {t} for chunked row read on {name}")
        return torch.from_numpy(arr)

    def read_embedding_rows_fp32(self, token_ids: list[int] | np.ndarray, *, unrotate: bool = True) -> torch.Tensor:
        """Fast row-indexed lookup from ``token_embd.weight`` without dequantizing all 248K rows."""
        name = "token_embd.weight"
        info = self.tensors[name]
        vocab_size, dim = info.shape_row_major
        bs, bbytes = GGML_TYPE_INFO[info.ggml_type]
        row_bytes = (dim // bs) * bbytes
        ids = np.asarray(token_ids, dtype=np.int64)
        uniq_ids, inv = np.unique(ids, return_inverse=True)

        buf = bytearray(len(uniq_ids) * row_bytes)
        base = self.data_offset + info.offset
        for i, tid in enumerate(uniq_ids.tolist()):
            if tid < 0 or tid >= vocab_size:
                raise IndexError(f"Token id {tid} out of range [0, {vocab_size})")
            off = base + tid * row_bytes
            buf[i * row_bytes : (i + 1) * row_bytes] = self._mm[off : off + row_bytes]

        shape = (len(uniq_ids), dim)
        raw = memoryview(buf)
        t = info.ggml_type
        if t == GGML_TYPE_PTQ1_0:
            arr = dequantize_ptq1_0(raw, shape)
        elif t == GGML_TYPE_PQ2_0:
            arr = dequantize_pq2_0(raw, shape)
        elif t == GGML_TYPE_Q1_0:
            arr = dequantize_q1_0(raw, shape)
        elif t == GGML_TYPE_Q8_0:
            arr = dequantize_q8_0(raw, shape)
        elif t == GGML_TYPE_F16:
            arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
        elif t == GGML_TYPE_BF16:
            arr = dequantize_bf16(raw, shape)
        elif t == GGML_TYPE_F32:
            arr = np.frombuffer(raw, dtype=np.float32).copy().reshape(shape)
        else:
            raise ValueError(f"Unsupported embedding type {t}")

        w_uniq = torch.from_numpy(arr)
        if unrotate and self.hadamard.enabled and self.hadamard.is_folded(name):
            signs = self.hadamard.signs_for_width(dim)
            w_uniq = unrotate_prism_hadamard(w_uniq, self.hadamard.block_size, signs)
        return w_uniq[torch.from_numpy(inv)]

    def metadata_summary(self) -> dict[str, Any]:
        arch = str(self.kv.get("general.architecture", "unknown"))
        keys = [k for k in sorted(self.kv) if k.startswith((arch + ".", "prism.", "general."))]
        out: dict[str, Any] = {
            "path": os.path.abspath(self.path),
            "architecture": arch,
            "n_tensors": len(self.tensors),
            "hadamard": {
                "version": self.hadamard.version,
                "block_size": self.hadamard.block_size,
                "tied_output": self.hadamard.tied_output,
                "gdn_v_grouped": self.hadamard.gdn_v_grouped,
                "sign_mode": self.hadamard.sign_mode,
                "sign_widths": sorted(self.hadamard.sign_by_width.keys()),
                "n_folded_weights": len(self.hadamard.weight_names),
                "n_inverse_weights": len(self.hadamard.inverse_weight_names),
            },
            "kv": {},
        }
        for k in keys:
            v = self.kv[k]
            if isinstance(v, list) and len(v) > 16:
                out["kv"][k] = f"<list[{len(v)}]>"
            else:
                out["kv"][k] = v
        return out
