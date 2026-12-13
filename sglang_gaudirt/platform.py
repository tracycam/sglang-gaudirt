# SPDX-License-Identifier: Apache-2.0
"""`GaudiSRTPlatform` — official upstream SGLang 1.0.0 `SRTPlatform` implementation."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Optional, Tuple, Union

import torch

from sglang.srt.platforms.interface import (
    PlatformCapabilities,
    PlatformEnum,
    SRTPlatform,
)

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)


def _to_device_idx(device: Optional[Union[int, str, torch.device]] = None) -> int:
    if device is None:
        return int(torch.gaudi.current_device())
    if isinstance(device, int):
        return int(device)
    if isinstance(device, torch.device):
        return (
            int(device.index)
            if device.index is not None
            else int(torch.gaudi.current_device())
        )
    if isinstance(device, str):
        d = torch.device(device)
        return (
            int(d.index)
            if d.index is not None
            else int(torch.gaudi.current_device())
        )
    raise TypeError(f"Unsupported Gaudi device specifier: {device!r}")


class GaudiSRTPlatform(SRTPlatform):
    """Out-of-tree SGLang platform backed by `torch-gaudirt` (PrivateUse1 `gaudi`)."""

    _enum = PlatformEnum.OOT
    device_name: str = "gaudi"
    device_type: str = "gaudi"
    device_control_env_var: str = "GAUDI_VISIBLE_DEVICES"
    capabilities: PlatformCapabilities = PlatformCapabilities(graph_capture=True)

    _backend_initialized: bool = False

    # ── Device & Memory Queries ───────────────────────────────────────────────

    def is_available(self) -> bool:
        return hasattr(torch, "gaudi") and bool(torch.gaudi.is_available())

    def get_device(self, device_id: Optional[int] = None) -> str:
        if device_id is None:
            return "gaudi"
        return f"gaudi:{device_id}"

    def get_device_count(self) -> int:
        return int(torch.gaudi.device_count())

    def device_count(self) -> int:
        return int(torch.gaudi.device_count())

    def get_device_name(self, device_id: int = 0) -> str:
        return str(torch.gaudi.get_device_name(device_id))

    def get_device_capability(self, device_id: int = 0) -> Tuple[int, int]:
        return tuple(torch.gaudi.get_device_capability(device_id))

    def get_device_properties(self, device_id: int = 0) -> Any:
        return torch.gaudi.get_device_properties(device_id)

    def get_device_total_memory(self, device_id: int = 0) -> int:
        # Never open an exclusive `/dev/accel/accel*` compute fd from a non-owning
        # launcher process; use live `mem_get_info` once the worker owns `device_id`.
        if torch.gaudi.is_initialized(device_id):
            _, total_bytes = torch.gaudi.mem_get_info(device_id)
            return int(total_bytes)
        return int(torch.gaudi.get_device_properties(device_id).total_memory)

    def get_available_memory(self, device_id: int = 0) -> int:
        if torch.gaudi.is_initialized(device_id):
            free_bytes, _ = torch.gaudi.mem_get_info(device_id)
            return int(free_bytes)
        return int(torch.gaudi.get_device_properties(device_id).total_memory)

    def get_current_memory_usage(
        self, device: Optional[Union[int, str, torch.device]] = None
    ) -> float:
        idx = _to_device_idx(device)
        if not torch.gaudi.is_initialized(idx):
            return 0.0
        free_bytes, total_bytes = torch.gaudi.mem_get_info(idx)
        return float(max(0, int(total_bytes) - int(free_bytes)))

    def get_device_uuid(self, device_id: int = 0) -> str:
        return str(torch.gaudi.get_device_properties(device_id).uuid)

    def current_device(self) -> int:
        return int(torch.gaudi.current_device())

    def set_device(self, device: Union[int, str, torch.device]) -> None:
        torch.gaudi.set_device(_to_device_idx(device))

    def synchronize(
        self, device: Optional[Union[int, str, torch.device]] = None
    ) -> None:
        torch.gaudi.synchronize(_to_device_idx(device))

    def empty_cache(self) -> None:
        torch.gaudi.empty_cache()

    def manual_seed(self, seed: int) -> None:
        torch.manual_seed(seed)
        torch.gaudi.manual_seed(seed)

    def manual_seed_all(self, seed: int) -> None:
        torch.manual_seed(seed)
        torch.gaudi.manual_seed_all(seed)

    def mem_get_info(
        self, device: Optional[Union[int, str, torch.device]] = None
    ) -> Tuple[int, int]:
        return torch.gaudi.mem_get_info(_to_device_idx(device))

    # ── SGLang OOT Platform Capabilities & Extension Classes ──────────────────

    def get_dispatch_key_name(self) -> str:
        return "gaudi"

    def get_torch_distributed_backend_str(self) -> str:
        return "gaudi"

    def get_default_attention_backend(self) -> str:
        return "gaudi"

    def support_mamba_cache_extra_buffer(self) -> bool:
        return True

    def support_cuda_graph(self) -> bool:
        return True

    def support_piecewise_cuda_graph(self) -> bool:
        return False

    def get_quantization_config(self, quantization: str):
        if quantization in ("fp8", "w8a8_fp8"):
            from sglang_gaudirt.quantization import GaudiFp8Config

            return GaudiFp8Config
        return None

    def supports_speculative_algorithm(self, algorithm: str) -> bool:
        return algorithm == "NGRAM"

    def get_speculative_tree_reconstruction_fn(self):
        from sglang_gaudirt.speculative import gaudi_reconstruct_indices_from_tree_mask

        return gaudi_reconstruct_indices_from_tree_mask

    def get_speculative_cache_locs_fn(self):
        from sglang_gaudirt.speculative import gaudi_assign_extend_cache_locs

        return gaudi_assign_extend_cache_locs

    def get_speculative_graph_runner_cls(self, algorithm: str, phase: str):
        from sglang_gaudirt.graph_runner import _make_gaudi_draft_graph_runners

        decode, extend = _make_gaudi_draft_graph_runners()
        return {"draft_decode": decode, "draft_extend": extend}[phase]

    def get_graph_runner_cls(self) -> type:
        from sglang_gaudirt.graph_runner import GaudiGraphRunner

        return GaudiGraphRunner

    def get_full_graph_backend_cls(self) -> type:
        from sglang_gaudirt.graph_runner import GaudiFullGraphBackend

        return GaudiFullGraphBackend

    def get_kv_pool_cls(self, *, kind: str) -> Optional[type]:
        if kind == "mha":
            from sglang_gaudirt.kv_pool import GaudiMHATokenToKVPool

            return GaudiMHATokenToKVPool
        return None

    def get_paged_allocator_cls(self) -> type:
        from sglang_gaudirt.kv_pool import GaudiPagedTokenToKVPoolAllocator

        return GaudiPagedTokenToKVPoolAllocator

    def get_mhc_ops(self):
        from sglang_gaudirt.ops import get_gaudi_mhc_ops

        return get_gaudi_mhc_ops()

    def apply_silu_and_mul_clamp(self, gate_up: torch.Tensor, limit: float):
        from sglang_gaudirt.ops import gaudi_apply_silu_and_mul_clamp

        return gaudi_apply_silu_and_mul_clamp(gate_up, limit)

    def apply_dsv4_wo_a(self, o: torch.Tensor, wo_a: torch.Tensor):
        from sglang_gaudirt.ops import gaudi_apply_dsv4_wo_a

        return gaudi_apply_dsv4_wo_a(o, wo_a)

    def get_dsv4_kv_pool_cls(self):
        from sglang_gaudirt.compressed_attention import GaudiCompressedKVPool

        return GaudiCompressedKVPool

    def get_dsv4_kv_token_bytes(
        self,
        head_dim: int,
        index_head_dim: int,
        compress_ratio: int = 0,
    ) -> tuple[int, int]:
        # Matches GaudiSingleBF16KVPool (head_dim * 2B) & GaudiIndexerBF16Pool (index_head_dim * 2B).
        return (int(head_dim) * 2, int(index_head_dim) * 2)

    def get_dsv4_attn_backend_cls(self):
        from sglang_gaudirt.compressed_attention import GaudiCompressedAttnBackend

        return GaudiCompressedAttnBackend

    def has_dsv4_rope_tail(self) -> bool:
        return True

    def apply_dsv4_rope_tail(
        self,
        x: torch.Tensor,
        layer,
        positions: torch.Tensor,
        *,
        inverse: bool = False,
        quant_fp8_g32: bool = False,
    ) -> torch.Tensor:
        from sglang_gaudirt.ops import gaudi_apply_dsv4_rope_tail

        return gaudi_apply_dsv4_rope_tail(
            x,
            layer,
            positions,
            inverse=inverse,
            quant_fp8_g32=quant_fp8_g32,
        )

    def apply_engram_gate(
        self,
        x: torch.Tensor,
        kv: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        eps: float,
        clamp_value: float,
        input_ids: Optional[torch.Tensor] = None,
        image_token_id: Optional[int] = None,
    ):
        from sglang_gaudirt.ops import gaudi_apply_engram_gate

        return gaudi_apply_engram_gate(
            x, kv, q_weight, k_weight, eps, clamp_value, input_ids, image_token_id
        )

    def register_host_memory(self, tensor_or_ptr, nbytes: int) -> int:
        if isinstance(tensor_or_ptr, torch.Tensor):
            return int(torch.gaudi.host_register(tensor_or_ptr))
        return int(torch.gaudi.host_register(int(tensor_or_ptr), int(nbytes)))

    def apply_engram_gather(
        self,
        weight: Optional[torch.Tensor],
        scale: Optional[torch.Tensor],
        indices: torch.Tensor,
        out: torch.Tensor,
        num_rows: int,
        dim: int,
        row_lo: int = 0,
        block_size: int = 32,
        weight_dev_addr: Optional[int] = None,
        scale_dev_addr: Optional[int] = None,
    ):
        from sglang_gaudirt.ops import gaudi_apply_engram_gather

        return gaudi_apply_engram_gather(
            weight,
            scale,
            indices,
            out,
            num_rows,
            dim,
            row_lo=row_lo,
            block_size=block_size,
            weight_dev_addr=weight_dev_addr,
            scale_dev_addr=scale_dev_addr,
        )

    @contextmanager
    def rope_cache_initialization_context(self):
        # Gaudi2 executes pow/cos/sin/polar natively in FP32 with full accuracy on device.
        yield

    def prepare_rope_cache(self, cache: torch.Tensor) -> torch.Tensor:
        out = cache.contiguous() if cache.is_complex() else cache.to(torch.bfloat16).contiguous()
        if hasattr(torch, "gaudi") and torch.gaudi.is_available():
            idx = int(torch.gaudi.current_device())
            if torch.gaudi.is_initialized(idx):
                out = out.to(device=torch.device("gaudi", idx))
        return out

    # ── ServerArgs Defaults & Backend Initialization ──────────────────────────

    def apply_server_args_defaults(self, server_args: "ServerArgs") -> None:
        from sglang.srt.arg_groups.model_override_base import model_config_of
        from sglang.srt.model_executor.cuda_graph_config import Backend

        server_args.device = "gaudi"
        # Use the same resolved text config as pool and model construction.
        text = model_config_of(server_args).hf_text_config
        compressed = server_args.attention_backend == "dsv4" or bool(
            getattr(text, "compress_ratios", None) or getattr(text, "kv_source_layer_ids", None)
        )
        if server_args.page_size in (None, 1):
            server_args.page_size = 256 if compressed else 16
        if server_args.attention_backend is None:
            server_args.attention_backend = "dsv4" if compressed else "gaudi"
        if compressed:
            from sglang.srt.environ import envs

            # PagedIndexerMetadata would otherwise build a DeepGEMM schedule
            # before any device-specific scoring method is called.
            envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.set(True)
            if server_args.page_size != 256:
                raise ValueError("Compressed KV requires a page size of 256")
            if server_args.kv_cache_dtype in (None, "auto"):
                server_args.kv_cache_dtype = "bfloat16"
            if getattr(text, "engram_layer_ids", None) and server_args.engram_config is None:
                server_args.engram_config = {"placement": "cpu", "replication": "none"}

        default_attn = server_args.attention_backend or "gaudi"
        if server_args.prefill_attention_backend is None:
            server_args.prefill_attention_backend = default_attn
        if server_args.decode_attention_backend is None:
            server_args.decode_attention_backend = default_attn

        if server_args.sampling_backend is None:
            server_args.sampling_backend = "gaudi"

        # Use native ProcessGroupGaudi collectives (no CUDA pynccl/custom AR/p2p check).
        server_args.disable_custom_all_reduce = True
        server_args.enable_p2p_check = False
        # Tokenizer/HTTP parent process must preprocess images on CPU (never CUDA or
        # an exclusive Gaudi2 compute context).
        server_args.disable_fast_image_processor = True

        # Prefill runs directly in Eager (zero Dynamo/FX piecewise compilation);
        # Decode runs in single-graph `torch.gaudi.graph` unless disabled.
        if getattr(server_args, "cuda_graph_config", None) is not None:
            server_args.cuda_graph_config.prefill.backend = Backend.DISABLED
            if server_args.cuda_graph_config.decode.backend != Backend.DISABLED:
                server_args.cuda_graph_config.decode.backend = Backend.FULL
                # Keep default capture grid tight so startup capture completes in seconds
                # while covering single-request and batched serving cleanly.
                if (
                    server_args.cuda_graph_config.decode.max_bs is None
                    and server_args.cuda_graph_config.decode.bs is None
                ):
                    server_args.cuda_graph_config.decode.max_bs = 32

        # Ensure Gaudi attention/sampler/hooks are registered even in fresh worker procs.
        # Default paged speculative decoding to linear chain (topk=1) when unset.
        spec_algo = (
            server_args.speculative_algorithm.upper()
            if server_args.speculative_algorithm is not None
            else None
        )
        if spec_algo in ("EAGLE", "EAGLE3", "NEXTN", "STANDALONE"):
            if server_args.speculative_eagle_topk is None and int(server_args.page_size or 16) > 1:
                server_args.speculative_eagle_topk = 1
                if server_args.speculative_num_steps is None:
                    server_args.speculative_num_steps = 3
                if server_args.speculative_num_draft_tokens is None:
                    server_args.speculative_num_draft_tokens = (
                        int(server_args.speculative_num_steps) + 1
                    )

        from sglang_gaudirt import register_plugins

        register_plugins()
        from sglang.srt.plugins.hook_registry import HookRegistry

        HookRegistry.apply_hooks()

    def init_backend(self) -> None:
        if self._backend_initialized:
            return
        import torch_gaudirt  # noqa: F401
        from sglang_gaudirt import register_plugins
        import sglang_gaudirt.attention  # noqa: F401  (registers @register_attention_backend("gaudi"))
        from sglang_gaudirt.ops import register_gaudi_ops

        register_plugins()
        register_gaudi_ops()
        # GaudiRT executes native VLIW/MME ops and single-graph `torch.gaudi.graph`
        # directly without TorchInductor; force eager compiler stance in Gaudi
        # workers so decorated upstream helpers (e.g. vision RoPE) run natively.
        if hasattr(torch, "compiler") and hasattr(torch.compiler, "set_stance"):
            torch.compiler.set_stance("force_eager")
        # Apply HookRegistry entries in worker processes spawned directly without CLI boot.
        from sglang.srt.plugins.hook_registry import HookRegistry

        HookRegistry.apply_hooks()
        self._backend_initialized = True
