"""Bonsai 9B model instrumentation, GGUF PTQ1_0 decoding, and deterministic runtime bridges."""

from tracefixer.models.gguf_bonsai import (
    BonsaiGGUFReader,
    GGUFTensorInfo,
    HadamardSpec,
    dequantize_ptq1_0,
    fwht_blocks_torch,
    unrotate_prism_hadamard,
)
from tracefixer.models.hf_moe_hooks import (
    HFMoEHookEngine,
    MoECaptureResult,
    MoEIntervention,
    MoELayerSpec,
    SimpleWordTokenizer,
    SyntheticHybridMiniMoE,
    build_calibrated_mini_moe_engine,
)
from tracefixer.models.llama_server_client import LlamaServerClient, LlamaServerConfig
from tracefixer.models.vllm_client import (
    VLLMClient,
    VLLMServerConfig,
    capture_vllm_parity_reference,
    verify_hf_vs_vllm_parity,
)

__all__ = [
    "BonsaiGGUFReader",
    "GGUFTensorInfo",
    "HFMoEHookEngine",
    "HadamardSpec",
    "LlamaServerClient",
    "LlamaServerConfig",
    "MoECaptureResult",
    "MoEIntervention",
    "MoELayerSpec",
    "SimpleWordTokenizer",
    "SyntheticHybridMiniMoE",
    "VLLMClient",
    "VLLMServerConfig",
    "build_calibrated_mini_moe_engine",
    "capture_vllm_parity_reference",
    "dequantize_ptq1_0",
    "fwht_blocks_torch",
    "unrotate_prism_hadamard",
    "verify_hf_vs_vllm_parity",
]
