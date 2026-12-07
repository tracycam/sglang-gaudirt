"""Pure out-of-tree SRTPlatform implementation for GaudiRT on upstream SGLang 1.0+.

Strict architectural boundary:
- Implements ONLY SGLang's official ``SRTPlatform`` / ``DeviceMixin`` contract.
- Contains ZERO model-specific logic, hooks, or symbol references.
- Delegates operator registration, attention, hybrid linear attention, MoE/quant,
  allocation, and HiCache to dedicated, single-responsibility modules.
"""

from __future__ import annotations

import logging
import os
from typing import Literal

import gaudirt
import torch

from sglang.srt.platforms.interface import (
    PlatformCapabilities,
    PlatformEnum,
    SRTPlatform,
)

logger = logging.getLogger(__name__)


def _wrap_compiled_model_forward(model: torch.nn.Module) -> None:
    """Compile ``model.forward`` via ``gaudirt.compiler.compile`` with dynamic capture hooks."""
    from gaudirt.compiler import compile as gaudirt_compile
    from sglang.srt.model_executor.forward_context import get_attn_backend

    from .host_table import prepare_model_extra_static_bindings
    from .hybrid_attn import prepare_model_hybrid_static_bindings
    from .moe import prepare_model_moe_static_bindings

    if getattr(model, "_gaudirt_compiled_wrapped", False):
        return

    prepare_model_hybrid_static_bindings(model)
    dp_moe_state = prepare_model_moe_static_bindings(model)
    host_table_stager = prepare_model_extra_static_bindings(model)

    for p in model.parameters():
        if p.device.type == "gaudirt":
            gaudirt.mark_static(p)
    for b in model.buffers():
        if b.device.type == "gaudirt":
            gaudirt.mark_static(b)

    if hasattr(torch._dynamo.config, "specialize_float"):
        torch._dynamo.config.specialize_float = True

    orig_forward = model.forward

    def _prepare_capture():
        be = get_attn_backend()
        for sub in (getattr(be, "attn_backend_list", None) or (be,)):
            mark_fn = getattr(sub, "mark_capture_inputs", None)
            if mark_fn is not None:
                mark_fn()
        if dp_moe_state is not None and dp_moe_state.valid_mask is not None:
            torch._dynamo.mark_dynamic(dp_moe_state.valid_mask, 0)
        if host_table_stager is not None:
            host_table_stager.mark_capture_inputs()

    compiled_forward = gaudirt_compile(
        orig_forward,
        dynamic_arg_indices=(0, 1),
        prepare_capture=_prepare_capture,
    )

    def _active_linear_backend():
        attn = get_attn_backend()
        if attn is None:
            return None
        return getattr(attn, "linear_attn_backend", attn)

    has_vision_encoder = any(
        getattr(model, attr, None) is not None
        for attr in ("vision", "visual", "vision_model", "vision_tower")
    )

    def _gaudirt_forward(input_ids, positions, forward_batch, *args, **kwargs):
        if dp_moe_state is not None and forward_batch is not None:
            dp_moe_state.stage_for_batch(input_ids, forward_batch)
        if host_table_stager is not None and forward_batch is not None:
            host_table_stager.stage_for_batch(input_ids, forward_batch)

        linear_backend = _active_linear_backend()
        post_track = getattr(linear_backend, "post_forward_mamba_track", None)
        has_unaligned_track = getattr(linear_backend, "has_unaligned_extend_track", None)

        mm_inputs = getattr(forward_batch, "mm_inputs", None)
        has_mm_inputs = (
            has_vision_encoder
            and mm_inputs is not None
            and any(item is not None and getattr(item, "mm_items", None) for item in mm_inputs)
        )
        if has_mm_inputs or (callable(has_unaligned_track) and has_unaligned_track()):
            out = orig_forward(input_ids, positions, forward_batch, *args, **kwargs)
            if callable(post_track):
                post_track(forward_batch)
            return out

        # Mask dead batch-size-length Python lists so Dynamo does not install len==B guards.
        saved = []
        if mm_inputs is not None:
            saved.append(("mm_inputs", mm_inputs))
            forward_batch.mm_inputs = None
        for list_attr in ("mamba_track_seqlens_cpu", "mamba_prefill_track_mask_cpu"):
            val = getattr(forward_batch, list_attr, None)
            if val is not None:
                saved.append((list_attr, val))
                setattr(forward_batch, list_attr, None)
        orig_mode = getattr(forward_batch, "_original_forward_mode", None)
        if orig_mode is not None and not orig_mode.is_idle():
            saved.append(("_original_forward_mode", orig_mode))
            forward_batch._original_forward_mode = None
        if not getattr(forward_batch, "return_logprob", False):
            for attr in (
                "extend_seq_lens_cpu",
                "extend_logprob_start_lens_cpu",
                "top_logprobs_nums",
                "token_ids_logprobs",
            ):
                val = getattr(forward_batch, attr, None)
                if val is not None:
                    saved.append((attr, val))
                    setattr(forward_batch, attr, None)

        if not saved:
            out = compiled_forward(input_ids, positions, forward_batch, *args, **kwargs)
        else:
            try:
                out = compiled_forward(input_ids, positions, forward_batch, *args, **kwargs)
            finally:
                for attr, val in saved:
                    setattr(forward_batch, attr, val)

        if callable(post_track):
            post_track(forward_batch)
        return out

    model.forward = _gaudirt_forward
    model._gaudirt_orig_forward = orig_forward
    model._gaudirt_compiled_wrapped = True


_DEFAULT_HBM_BYTES = 88 * (1 << 30)


def _hbm_budget_bytes() -> int:
    raw = os.environ.get("GAUDIRT_HBM_BYTES", "").strip()
    if raw:
        val = int(raw)
        if val <= 0:
            raise ValueError("GAUDIRT_HBM_BYTES must be positive")
        return val
    return _DEFAULT_HBM_BYTES


class GaudiRTSRTPlatform(SRTPlatform):
    """Official SGLang 1.0+ out-of-tree platform for Intel Gaudi2 via GaudiRT."""

    _enum = PlatformEnum.OOT
    device_name: str = "gaudirt"
    device_type: str = "gaudirt"
    supported_quantization: list[str] = [
        "fp8",
        "mxfp8",
        "mxfp4",
        "quark",
        "quark_mxfp4",
        "compressed-tensors",
        "w8a8_fp8",
    ]
    capabilities: PlatformCapabilities = PlatformCapabilities(
        supports_triton=False,
        graph_capture=False,
        piecewise_graph=False,
        hicache_device_kernels=False,
        supports_pynccl=False,
    )

    # ------------------------------------------------------------------
    # Device identity & memory (DeviceMixin)
    # ------------------------------------------------------------------

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        del device_id
        return "GaudiRT"

    @classmethod
    def get_device(cls, local_rank: int | None = None) -> torch.device:
        if local_rank is None:
            return torch.device("gaudirt")
        return torch.device("gaudirt", gaudirt._resolve_device_index(local_rank))

    @classmethod
    def set_device(cls, device: torch.device | int) -> None:
        gaudirt.set_device(device)

    @classmethod
    def empty_cache(cls) -> None:
        if gaudirt.is_initialized():
            gaudirt.empty_cache()

    @classmethod
    def synchronize(cls) -> None:
        if gaudirt.is_initialized():
            gaudirt.synchronize()

    @classmethod
    def is_pin_memory_available(cls, device=None) -> bool:
        del device
        return False

    @classmethod
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        idx = gaudirt._resolve_device_index(device_id)
        if gaudirt.is_initialized() and idx == gaudirt.current_device():
            return int(gaudirt.mem_get_info(idx)[1])
        return _hbm_budget_bytes()

    @classmethod
    def get_current_memory_usage(cls, device: torch.device | int | None = None) -> float:
        idx = gaudirt._resolve_device_index(device)
        if gaudirt.is_initialized() and idx == gaudirt.current_device():
            allocated = gaudirt.memory_allocated(idx)
            if hasattr(gaudirt._C, "largest_free_block"):
                total = gaudirt.mem_get_info(idx)[1]
                contiguous_free = gaudirt._C.largest_free_block()
                return float(max(allocated, total - contiguous_free))
            return float(allocated)
        return 0.0

    @classmethod
    def get_available_memory(cls, device_id: int = 0) -> tuple[int, int]:
        idx = gaudirt._resolve_device_index(device_id)
        if gaudirt.is_initialized() and idx == gaudirt.current_device():
            return gaudirt.mem_get_info(idx)
        budget = _hbm_budget_bytes()
        return (budget, budget)

    @classmethod
    def get_device_capability(cls, device_id: int = 0):
        del device_id
        return None

    # ------------------------------------------------------------------
    # Configuration lifecycle
    # ------------------------------------------------------------------

    def apply_server_args_defaults(self, server_args) -> None:
        """Apply GaudiRT-safe defaults to ServerArgs without overriding explicit choices."""
        if getattr(server_args, "device", None) in (None, "cuda", "auto"):
            server_args.device = "gaudirt"
        if getattr(server_args, "attention_backend", None) is None:
            server_args.attention_backend = "gaudirt"
        if getattr(server_args, "prefill_attention_backend", None) is None:
            server_args.prefill_attention_backend = "gaudirt"
        if getattr(server_args, "decode_attention_backend", None) is None:
            server_args.decode_attention_backend = "gaudirt"
        if getattr(server_args, "sampling_backend", None) is None:
            server_args.sampling_backend = "pytorch"

        # Graph capture / CUDA-specific paths are unsupported on GaudiRT;
        # compilation runs via torch.compile(backend="gaudirt") in post_load_model.
        server_args.disable_cuda_graph = True
        if hasattr(server_args, "disable_piecewise_cuda_graph"):
            server_args.disable_piecewise_cuda_graph = True
        if hasattr(server_args, "enable_torch_compile"):
            server_args.enable_torch_compile = False
        if hasattr(server_args, "disable_custom_all_reduce"):
            server_args.disable_custom_all_reduce = True
        if hasattr(server_args, "enable_p2p_check"):
            server_args.enable_p2p_check = False
        if hasattr(server_args, "disable_shared_experts_fusion"):
            server_args.disable_shared_experts_fusion = True
        os.environ.setdefault("SGLANG_DP_USE_REDUCE_SCATTER", "1")
        attn_dp_size = int(getattr(server_args, "attn_dp_size", 1) or 1)
        tp_size = int(getattr(server_args, "tp_size", 1) or 1)
        if attn_dp_size > 1 and attn_dp_size == tp_size and hasattr(server_args, "enable_dp_lm_head"):
            server_args.enable_dp_lm_head = True

        # Generic hybrid linear-attention + L2 HiCache defaults (zero model-name checks).
        model_path = getattr(server_args, "model_path", None)
        if isinstance(model_path, str):
            cfg_path = os.path.join(model_path, "config.json")
            if os.path.isfile(cfg_path):
                import json

                with open(cfg_path, encoding="utf-8") as cfg_file:
                    cfg = json.load(cfg_file)
                text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
                is_hybrid_linear = (
                    "linear_conv_kernel_dim" in cfg
                    or "linear_conv_kernel_dim" in text_cfg
                    or "linear_attn_config" in cfg
                    or "linear_attn_config" in text_cfg
                    or "linear_attention" in (cfg.get("layer_types") or ())
                    or "linear_attention" in (text_cfg.get("layer_types") or ())
                )
                if is_hybrid_linear and not getattr(server_args, "disable_radix_cache", False):
                    if getattr(server_args, "mamba_radix_cache_strategy", "auto") == "auto":
                        server_args.mamba_radix_cache_strategy = "extra_buffer"
                    if getattr(server_args, "mamba_full_memory_ratio", None) in (None, 0.9):
                        server_args.mamba_full_memory_ratio = 0.25

        if getattr(server_args, "enable_hierarchical_cache", False):
            server_args.hicache_io_backend = "direct"
            if getattr(server_args, "hicache_mem_layout", None) in (None, "layer_first", "page_first"):
                server_args.hicache_mem_layout = "page_first_direct"

    # ------------------------------------------------------------------
    # Subsystem factory hooks
    # ------------------------------------------------------------------

    def get_default_attention_backend(self) -> str:
        return "gaudirt"

    def get_dispatch_key_name(self) -> str:
        return "gaudirt"

    def get_compile_backend(self, mode: str | None = None) -> str:
        del mode
        return "gaudirt"

    def get_kv_pool_cls(self, kind: Literal["mha", "mla", "dsa"] = "mha"):
        from .kv_pool import (
            GaudiRTDSAMHATokenToKVPool,
            GaudiRTMHATokenToKVPool,
            GaudiRTMLAMHATokenToKVPool,
        )

        if kind == "mha":
            return GaudiRTMHATokenToKVPool
        if kind == "mla":
            return GaudiRTMLAMHATokenToKVPool
        if kind == "dsa":
            return GaudiRTDSAMHATokenToKVPool
        raise ValueError(f"GaudiRT does not support KV pool kind={kind!r}")

    def get_paged_allocator_cls(self):
        from .allocator import GaudiRTTokenToKVPoolAllocator

        return GaudiRTTokenToKVPoolAllocator

    def get_quantization_config(self, quantization: str):
        from .moe import get_quantization_config

        return get_quantization_config(quantization)

    def support_mamba_cache_extra_buffer(self) -> bool:
        return True

    # ------------------------------------------------------------------
    # Distributed
    # ------------------------------------------------------------------

    def get_torch_distributed_backend_str(self) -> str:
        return "gaudirt"

    def get_group_coordinator_device(self, local_rank: int) -> torch.device:
        idx = int(local_rank)
        if not gaudirt.is_initialized():
            budget = _hbm_budget_bytes()
            pinned = 32 * 1024 * 1024
            gaudirt.configure_default_runtime(hbm_bytes=budget, pinned_bytes=pinned)
            gaudirt.set_device(idx)
            gaudirt.initialize_current_device(hbm_bytes=budget, pinned_bytes=pinned)
        return torch.device("gaudirt", idx)

    # ------------------------------------------------------------------
    # Worker initialization & post-load compilation
    # ------------------------------------------------------------------

    def init_backend(self) -> None:
        """One-time per-worker backend registration."""
        from . import register_plugins
        from .allocator import register_decode_allocator
        from .attention import register_attention
        from .hicache import register_hicache
        from .hybrid_attn import register_hybrid_attn
        from .moe import register_moe_and_quant
        from .ops import register_ops

        # Ensure plugin hooks and CLI choices are active even when invoked directly
        # via Python API without going through sglang.launch_server.
        register_plugins()
        register_ops()
        register_attention()
        register_hybrid_attn()
        register_moe_and_quant()
        register_decode_allocator()
        register_hicache()

    def post_load_model(self, model: torch.nn.Module) -> None:
        """Stage optional online FP8, static bindings, and compile model.forward."""
        if os.environ.get("GAUDIRT_ONLINE_FP8", "").strip().lower() in ("1", "true", "yes"):
            from .fp8 import quantize_model_online_fp8

            converted, saved_bytes = quantize_model_online_fp8(model)
            logger.info(
                "GaudiRT online FP8 converted %d linear layers (saved %.2f GiB)",
                converted,
                saved_bytes / (1 << 30),
            )

        if os.environ.get("GAUDIRT_DISABLE_COMPILE", "").strip().lower() not in ("1", "true", "yes"):
            _wrap_compiled_model_forward(model)
