"""Multi-device SGLang platform backed by GaudiRT."""

import json
import os
from contextlib import contextmanager

import torch
import gaudirt

from sglang.srt.platforms.interface import (
    PlatformCapabilities,
    PlatformEnum,
    SRTPlatform,
)


def _hbm_budget():
    value = int(os.environ.get("GAUDIRT_HBM_BYTES", str(88 * 1024**3)))
    if value <= 0:
        raise ValueError("GAUDIRT_HBM_BYTES must be positive")
    return value


class GaudiRTSRTPlatform(SRTPlatform):
    _enum = PlatformEnum.OOT
    device_name = "gaudirt"
    device_type = "gaudirt"
    capabilities = PlatformCapabilities(
        supports_triton=False,
        graph_capture=False,
        piecewise_graph=False,
        hicache_device_kernels=False,
        supports_pynccl=False,
    )

    def __init__(self):
        self._registered = False
        os.environ.setdefault("SGLANG_DP_USE_REDUCE_SCATTER", "1")
        os.environ.setdefault("SGLANG_DP_SHARED_EXPERT_LOCAL", "1")
        os.environ.setdefault("SGLANG_SHARED_EXPERT_TP1", "1")
        os.environ.setdefault("SGLANG_EAGER_INPUT_NO_COPY", "1")
        try:
            from sglang.srt.environ import envs as _sglang_envs

            if hasattr(_sglang_envs, "SGLANG_EAGER_INPUT_NO_COPY"):
                _sglang_envs.SGLANG_EAGER_INPUT_NO_COPY.set(True)
        except Exception:
            pass
        if not torch.cuda.is_available():
            torch.cuda.synchronize = lambda *args, **kwargs: None
            torch.cuda.empty_cache = lambda *args, **kwargs: None

    def get_dispatch_key_name(self):
        return "gaudirt"

    def get_torch_distributed_backend_str(self) -> str:
        return "gaudirt"

    def get_group_coordinator_device(self, local_rank: int) -> torch.device:
        idx = int(local_rank)
        if not gaudirt.is_initialized():
            budget = _hbm_budget()
            pinned = 32 * 1024 * 1024
            gaudirt.configure_default_runtime(hbm_bytes=budget, pinned_bytes=pinned)
            gaudirt.set_device(idx)
            gaudirt.initialize_current_device(hbm_bytes=budget, pinned_bytes=pinned)
        return torch.device(f"gaudirt:{idx}")

    def supports_fp8(self):
        return True

    def supports_compressed_w8a8_fp8(self, weight_quant, input_quant):
        from compressed_tensors.quantization import QuantizationStrategy, QuantizationType

        common = bool(
            weight_quant is not None and input_quant is not None and
            weight_quant.type == input_quant.type == QuantizationType.FLOAT and
            weight_quant.num_bits == input_quant.num_bits == 8 and
            weight_quant.symmetric and not weight_quant.dynamic and
            input_quant.dynamic and input_quant.symmetric
        )
        if not common:
            return False
        if weight_quant.strategy == QuantizationStrategy.BLOCK:
            return (tuple(weight_quant.block_structure or ()) == (128, 128) and
                    input_quant.strategy == QuantizationStrategy.GROUP and input_quant.group_size == 128)
        return (weight_quant.strategy in (QuantizationStrategy.CHANNEL, QuantizationStrategy.TENSOR) and
                input_quant.strategy == QuantizationStrategy.TOKEN)

    def prepare_w8a8_fp8_weight(self, layer, strategy, scale_name):
        from compressed_tensors.quantization import QuantizationStrategy

        from .fp8 import prepare_block_weight, prepare_channel_weight

        if strategy in (QuantizationStrategy.BLOCK, "block"):
            prepare_block_weight(layer, scale_name)
        elif strategy in (QuantizationStrategy.CHANNEL, QuantizationStrategy.TENSOR, "channel_or_tensor"):
            prepare_channel_weight(layer, scale_name)
        else:
            raise NotImplementedError("GaudiRT FP8: weight strategy is not implemented")
        return True

    def get_w8a8_block_fp8_linear(self):
        from .fp8 import block_fp8_linear

        return block_fp8_linear

    def get_w8a8_fp8_linear(self):
        from .fp8 import fp8_linear

        return fp8_linear

    def get_quantization_config(self, quantization: str):
        from .moe import get_quantization_config

        return get_quantization_config(quantization)

    def get_default_attention_backend(self):
        return "gaudirt"

    def get_dsv4_attn_backend_cls(self):
        from .dsv4_attn import GaudiRTDSV4AttnBackend

        return GaudiRTDSV4AttnBackend

    def get_dsv4_kv_pool_cls(self):
        from .dsv4_attn import GaudiRTDSV4TokenToKVPool

        return GaudiRTDSV4TokenToKVPool

    def get_mhc_ops(self):
        from .dsv4_ops import get_mhc_ops

        return get_mhc_ops()

    def has_dsv4_rope_tail(self) -> bool:
        return True

    def apply_dsv4_rope_tail(
        self, x, layer, positions, *, inverse: bool = False, quant_fp8_g32: bool = False
    ):
        from .dsv4_ops import apply_dsv4_rope_tail

        return apply_dsv4_rope_tail(
            x, layer, positions, inverse=inverse, quant_fp8_g32=quant_fp8_g32
        )

    def apply_dsv4_wo_a(self, o, wo_a):
        from .dsv4_ops import apply_dsv4_wo_a

        return apply_dsv4_wo_a(o, wo_a)

    def apply_silu_and_mul_clamp(self, gate_up, limit: float):
        from .dsv4_ops import apply_silu_and_mul_clamp

        return apply_silu_and_mul_clamp(gate_up, limit)

    def apply_engram_gate(
        self,
        x,
        kv,
        q_weight,
        k_weight,
        eps: float,
        clamp_value: float,
        input_ids=None,
        image_token_id=None,
    ):
        from .dsv4_ops import apply_engram_gate

        return apply_engram_gate(
            x, kv, q_weight, k_weight, eps, clamp_value, input_ids, image_token_id
        )

    def validate_input_token_ids(self, input_ids, vocabulary_size):
        if vocabulary_size <= 0 or any(sequence is None for sequence in input_ids) or any(
            token < 0 or token >= vocabulary_size
            for sequence in input_ids for token in sequence
        ):
            raise ValueError("GaudiRT input token ID is outside the model vocabulary")

    def attention_accepts_flat_kv(self):
        return True

    def get_last_token_indices(self):
        from sglang.srt.model_executor.forward_context import get_attn_backend

        backend = get_attn_backend()
        backend = getattr(backend, "full_attn_backend", backend)
        if backend.last_token_indices is None:
            raise RuntimeError("GaudiRT attention metadata has no last-token indices")
        return backend.last_token_indices

    def apply_server_args_defaults(self, server_args):
        from .hicache import register_hicache
        from .hybrid_attn import register_hybrid_attn
        from .moe import register_early_quant, register_moe_and_quant

        register_early_quant()
        register_moe_and_quant()
        register_hybrid_attn()
        register_hicache()
        if server_args.tp_size not in (1, 2, 4, 8):
            raise ValueError("GaudiRT supports tensor parallel sizes 1, 2, 4, and 8")
        if server_args.tp_size > gaudirt.device_count():
            raise ValueError(
                f"GaudiRT tp_size={server_args.tp_size} exceeds visible devices ({gaudirt.device_count()})"
            )
        ep_size = getattr(server_args, "ep_size", 1)
        if ep_size not in (1, 2, 4, 8) or ep_size > server_args.tp_size or server_args.tp_size % ep_size != 0:
            raise ValueError(
                f"GaudiRT requires ep_size in {{1,2,4,8}} dividing tp_size ({server_args.tp_size}), got {ep_size}"
            )
        dp_size = getattr(server_args, "dp_size", 1)
        enable_dp_attn = bool(getattr(server_args, "enable_dp_attention", False))
        dp_ok = (dp_size == 1) or (
            enable_dp_attn and dp_size == server_args.tp_size and ep_size == server_args.tp_size
        )
        if not dp_ok or any(getattr(server_args, name) != 1 for name in (
            "pp_size", "nnodes",
            "tokenizer_worker_num", "detokenizer_worker_num",
        )):
            raise ValueError(
                "GaudiRT requires pp=nnodes=1, one tokenizer/detokenizer worker, and either dp=1 "
                "or DP-attention with dp_size==ep_size==tp_size"
            )
        if server_args.page_size is not None and (not isinstance(server_args.page_size, int) or server_args.page_size < 1):
            raise ValueError("GaudiRT supports positive integer KV page sizes")
        if server_args.page_size is None:
            server_args.page_size = 1
        max_kv_slots = int(getattr(gaudirt._C, "_max_paged_kv_slots", 1048576))
        if getattr(server_args, "max_total_tokens", None) is None:
            server_args.max_total_tokens = max_kv_slots
        elif server_args.max_total_tokens > max_kv_slots:
            raise ValueError(
                f"GaudiRT paged KV supports at most {max_kv_slots} tokens (page_size={server_args.page_size}), "
                f"got max_total_tokens={server_args.max_total_tokens}"
            )
        max_bucket = int(gaudirt.MAX_BUCKET_ROWS)
        chunked_prefill = getattr(server_args, "chunked_prefill_size", None)
        if chunked_prefill is None:
            server_args.chunked_prefill_size = min(4096, max_bucket)
        elif chunked_prefill < 0:
            server_args.chunked_prefill_size = min(4096, max_bucket)
        elif chunked_prefill > max_bucket:
            raise ValueError(
                f"GaudiRT supports chunked_prefill_size <= {max_bucket} (MAX_BUCKET_ROWS), "
                f"got {chunked_prefill}"
            )
        if getattr(server_args, "attention_backend", None) is None:
            server_args.attention_backend = "gaudirt"
        if getattr(server_args, "sampling_backend", None) is None:
            server_args.sampling_backend = "gaudirt"
        server_args.disable_cuda_graph = True
        server_args.disable_custom_all_reduce = True
        if hasattr(server_args, "pre_warm_nccl"):
            server_args.pre_warm_nccl = False
        if hasattr(server_args, "cuda_graph_config"):
            from sglang.srt.model_executor.cuda_graph_config import (
                Backend,
                Phase,
                default_cuda_graph_config,
                with_phase,
            )

            graph_config = default_cuda_graph_config()
            for phase in Phase.ALL:
                graph_config = with_phase(
                    graph_config, phase, backend=Backend.DISABLED, max_bs=None, bs=None
                )
            server_args.cuda_graph_config = graph_config
        model_path = getattr(server_args, "model_path", None)
        if isinstance(model_path, str):
            cfg_path = os.path.join(model_path, "config.json")
            if os.path.isfile(cfg_path):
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
                    # SGLang's 0.9 default splits HBM nearly 50/50 between Mamba slots
                    # and Full-Attention KV, starving 256K KV capacity on 1-card models.
                    # 0.25 reserves 20% for Mamba slots (~90+ slots in HBM + L2 RAM)
                    # and 80% for Full-Attention KV (~365K+ tokens in HBM).
                    if getattr(server_args, "mamba_full_memory_ratio", None) in (None, 0.9):
                        server_args.mamba_full_memory_ratio = 0.25
                model_type = str(cfg.get("model_type") or text_cfg.get("model_type") or "")
                if model_type.startswith("deepseek_v4") or "compress_ratios" in text_cfg:
                    server_args.disable_radix_cache = True
                    server_args.chunked_prefill_size = -1
                    if getattr(server_args, "max_running_requests", None) is None:
                        server_args.max_running_requests = 64 * max(1, int(getattr(server_args, "dp_size", 1)))
                    if getattr(server_args, "attention_backend", None) in (None, "gaudirt"):
                        server_args.attention_backend = "dsv4"
                    os.environ.setdefault("SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE", "1")
                    engram_layout = (
                        "shared"
                        if getattr(server_args, "load_format", "auto") == "dummy"
                        else "mmap"
                    )
                    os.environ.setdefault("SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT", engram_layout)
        if getattr(server_args, "enable_hierarchical_cache", False):
            server_args.hicache_io_backend = "direct"
            if getattr(server_args, "hicache_mem_layout", None) in (None, "layer_first", "page_first"):
                server_args.hicache_mem_layout = "page_first_direct"
        if getattr(server_args, "enable_dp_attention", False):
            server_args.enable_dp_lm_head = True
            os.environ.setdefault("SGLANG_DP_USE_REDUCE_SCATTER", "1")
            os.environ.setdefault("SGLANG_DP_SHARED_EXPERT_LOCAL", "1")

    def support_mamba_cache_extra_buffer(self) -> bool:
        return True

    def is_pin_memory_available(self, device=None) -> bool:
        if device is not None and str(device) == "cpu":
            return False
        return True

    def prefers_dp_max_len_padding(self) -> bool:
        return True

    @contextmanager
    def rope_cache_initialization_context(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with torch.device("cpu"):
                yield
        finally:
            torch.set_num_threads(threads)

    def prepare_rope_cache(self, cache):
        return gaudirt._reserve_rotary_cache(cache)

    def rope_cache_computation_device(self, cache_device):
        return torch.device("cpu")

    def get_compile_backend(self, mode=None):
        if mode is not None:
            raise ValueError("GaudiRT does not support compilation modes")
        return "gaudirt"

    def prepare_model_forward(self, forward):
        if not self._registered:
            self.init_backend()
        from gaudirt.compiler import compile
        from sglang.srt.model_executor.forward_context import get_attn_backend
        from .dsv4_ops import prepare_model_dsv4_static_bindings
        from .hybrid_attn import prepare_model_hybrid_static_bindings
        from .moe import prepare_model_moe_static_bindings
        from .ple import prepare_model_ple_static_bindings, run_ple_pre_forward

        bound_model = getattr(forward, "__self__", None)
        ple_layers = []
        dsv4_engram_state = None
        dp_moe_state = None
        if isinstance(bound_model, torch.nn.Module):
            dp_moe_state = prepare_model_moe_static_bindings(bound_model)
            prepare_model_hybrid_static_bindings(bound_model)
            ple_layers = prepare_model_ple_static_bindings(bound_model)
            dsv4_engram_state = prepare_model_dsv4_static_bindings(bound_model)

        active_engram_rows = [None]

        def _prepare_capture():
            be = get_attn_backend()
            for sub in (getattr(be, "attn_backend_list", None) or (be,)):
                mark_fn = getattr(sub, "mark_capture_inputs", None)
                if mark_fn is not None:
                    mark_fn()
            if dp_moe_state is not None and dp_moe_state.valid_mask is not None:
                torch._dynamo.mark_dynamic(dp_moe_state.valid_mask, 0)
            if active_engram_rows[0] is not None:
                for t in active_engram_rows[0]:
                    if isinstance(t, torch.Tensor):
                        torch._dynamo.mark_dynamic(t, 0)
            if ple_layers:
                from sglang.srt.model_executor.forward_context import get_req_to_token_pool

                pool = get_req_to_token_pool()
                for ple in ple_layers:
                    if ple._oot_precomputed_embeddings is not None:
                        torch._dynamo.mark_dynamic(ple._oot_precomputed_embeddings, 0)
                    if ple._gaudirt_dec_cidx is not None:
                        torch._dynamo.mark_dynamic(ple._gaudirt_dec_cidx, 0)
                    gaudirt.mark_static(ple._gaudirt_conv_weight_t)
                    gaudirt.mark_static(pool.short_conv_layer_cache(ple.layer_id))

        compiled = compile(forward, dynamic_arg_indices=(0, 1), prepare_capture=_prepare_capture)

        def _active_linear_backend():
            attn = get_attn_backend()
            if attn is None:
                return None
            return getattr(attn, "linear_attn_backend", attn)

        def _wrapped_forward(input_ids, positions, forward_batch, *args, **kwargs):
            if ple_layers:
                run_ple_pre_forward(ple_layers, input_ids, forward_batch)
            if dp_moe_state is not None:
                dp_moe_state.stage_for_batch(input_ids, forward_batch)
            if dsv4_engram_state is not None:
                staged = dsv4_engram_state.stage_for_batch(input_ids, forward_batch)
                forward_batch.engram_staged_rows = staged
                active_engram_rows[0] = staged
            linear_backend = _active_linear_backend()
            post_track = getattr(linear_backend, "post_forward_mamba_track", None)
            has_unaligned_track = getattr(linear_backend, "has_unaligned_extend_track", None)
            # Mask batch-size-length Python lists that are dead inside compiled forward so
            # Dynamo does not install len(list) == B guards and recompile for every batch size.
            saved = []
            mm_inputs = getattr(forward_batch, "mm_inputs", None)
            has_mm_inputs = mm_inputs is not None and any(
                item is not None and getattr(item, "mm_items", None) for item in mm_inputs
            )
            if has_mm_inputs or (callable(has_unaligned_track) and has_unaligned_track()):
                # Multimodal prefill (dynamic-resolution encoders) and unaligned mid-extend
                # Mamba checkpoints execute eager while keeping all aligned extend and decode
                # steps on the compiled fullgraph.
                out = forward(input_ids, positions, forward_batch, *args, **kwargs)
                if callable(post_track):
                    post_track(forward_batch)
                return out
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
                # Inside compiled forward, logits_processor only tests
                # `_original_forward_mode == ForwardMode.IDLE`; any non-IDLE
                # value is semantically identical to None, so normalize to avoid
                # a spurious DP-padded DECODE/EXTEND recompile.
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
                out = compiled(input_ids, positions, forward_batch, *args, **kwargs)
                if callable(post_track):
                    post_track(forward_batch)
                return out
            try:
                out = compiled(input_ids, positions, forward_batch, *args, **kwargs)
            finally:
                for attr, val in saved:
                    setattr(forward_batch, attr, val)
            if callable(post_track):
                post_track(forward_batch)
            return out

        return _wrapped_forward

    def post_load_model(self, model: torch.nn.Module) -> None:
        if not self._registered:
            self.init_backend()
        if os.environ.get("GAUDIRT_ONLINE_FP8", "").strip().lower() in ("1", "true", "yes"):
            from .fp8 import quantize_model_online_fp8

            converted, saved_bytes = quantize_model_online_fp8(model)
            if converted > 0:
                if hasattr(gaudirt, "empty_cache"):
                    gaudirt.empty_cache()
                print(
                    f"[gaudirt] online FP8 quantized {converted} linear layers "
                    f"(saved {saved_bytes / (1024**3):.2f} GiB)",
                    flush=True,
                )
        from sglang.kernels.fused_op import BaseFusedOp, get_fused_op_backend
        from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
        try:
            from sglang.srt.utils.common import LazyValue
        except ImportError:
            LazyValue = None

        # Resolve module-global sentinels before Dynamo traces.
        get_fused_op_backend()
        try:
            from sglang.srt.layers.cp.cp_decode_attn_tp import get_cp_decode_attn_tp_ctx

            get_cp_decode_attn_tp_ctx()
        except Exception:
            pass

        for mod in model.modules():
            attn_mha = getattr(mod, "attn_mha", None)
            kv_b_proj = getattr(mod, "kv_b_proj", None)
            if (
                attn_mha is not None
                and kv_b_proj is not None
                and getattr(attn_mha, "kv_b_proj", None) is None
            ):
                attn_mha.kv_b_proj = kv_b_proj
            moe_quant_once_fn = getattr(mod, "_moe_quant_once_enabled", None)
            if callable(moe_quant_once_fn):
                moe_quant_once_fn()
            if hasattr(mod, "_use_min_latency_fused_a_gemm") and mod._use_min_latency_fused_a_gemm is None:
                mod._use_min_latency_fused_a_gemm = False
            if LazyValue is not None:
                for val in vars(mod).values():
                    if isinstance(val, LazyValue):
                        _ = val.value
            for b_attr in ("attn_boundary", "ffn_boundary"):
                boundary = getattr(mod, b_attr, None)
                plan = getattr(boundary, "plan", None) if boundary is not None else None
                if plan is not None and hasattr(plan, "output"):
                    _ = plan.output
            if isinstance(mod, BaseFusedOp) and getattr(mod, "_forward_method", None) is None:
                mod._forward_method = mod._resolve_forward_method()
            if isinstance(mod, RotaryEmbedding):
                cache = getattr(mod, "cos_sin_cache", None)
                if (
                    isinstance(cache, torch.Tensor)
                    and cache.device.type == "gaudirt"
                    and cache.dtype == torch.bfloat16
                    and cache.ndim == 2
                ):
                    mod.register_buffer(
                        "cos_sin_cache",
                        gaudirt._reserve_rotary_cache(cache.contiguous()),
                        persistent=False,
                    )
        if os.environ.get("GAUDIRT_SGLANG_EAGER", "0") == "1":
            from .hybrid_attn import prepare_model_hybrid_static_bindings
            from .moe import prepare_model_moe_static_bindings
            from .ple import prepare_model_ple_static_bindings, run_ple_pre_forward

            prepare_model_moe_static_bindings(model)
            prepare_model_hybrid_static_bindings(model)
            ple_layers = prepare_model_ple_static_bindings(model)
            if ple_layers:
                orig_forward = model.forward

                def _eager_ple_forward(input_ids, positions, forward_batch, *args, **kwargs):
                    run_ple_pre_forward(ple_layers, input_ids, forward_batch)
                    return orig_forward(input_ids, positions, forward_batch, *args, **kwargs)

                model.forward = _eager_ple_forward
            return
        if not getattr(model.forward, "_gaudirt_compiled", False):
            compiled = self.prepare_model_forward(model.forward)
            compiled._gaudirt_compiled = True
            model.forward = compiled

    def requires_graceful_worker_shutdown(self):
        return True

    def uses_precomputed_ple(self) -> bool:
        return True

    def ple_short_conv(self, ple, x: torch.Tensor, forward_batch) -> torch.Tensor:
        from .ple import gaudirt_ple_short_conv

        return gaudirt_ple_short_conv(ple, x, forward_batch)

    def write_req_to_token_pool(
        self, pool, request_indices, prefix_lengths, extend_lengths, prefixes, locations,
        *, is_encoder_decoder=False,
    ):
        if is_encoder_decoder:
            raise ValueError("GaudiRT supports decoder-only request mappings")
        from .req_to_token import write_req_to_token_pool

        write_req_to_token_pool(pool, request_indices, prefix_lengths, extend_lengths, prefixes, locations)
        return True

    def paged_decode_last_locations(self, pool, request_indices, sequence_lengths):
        from .req_to_token import read_decode_last_locations

        return read_decode_last_locations(pool, request_indices, sequence_lengths)

    def prepare_decode_positions(self, seq_lens_cpu, device):
        from .positions import decode_positions

        return decode_positions(seq_lens_cpu, device)

    def gather_scheduler_values(self, buffer, indices):
        return torch.ops.gaudirt._index_select_validated(buffer, 0, indices)

    def store_scheduler_values(self, buffer, indices, values):
        torch.ops.gaudirt._index_put_validated_(buffer, indices, values.to(buffer.dtype))

    def advance_decode_lengths(self, seq_lens, orig_seq_lens):
        return torch.ops.gaudirt._advance_decode_lengths(seq_lens, orig_seq_lens)

    def defer_eager_decode_positions(self) -> bool:
        return True

    def copy_eager_inputs(self) -> bool:
        return False

    def prepare_extend_positions(self, prefix_lens_cpu, seq_lens_cpu, total, device):
        from .positions import extend_positions

        return extend_positions(prefix_lens_cpu, seq_lens_cpu, total, device)

    def get_device_total_memory(self, device_id=0):
        idx = gaudirt._resolve_device_index(device_id)
        if gaudirt.is_initialized() and idx == gaudirt.current_device():
            return gaudirt.mem_get_info(idx)[1]
        return _hbm_budget()

    def get_current_memory_usage(self, device=None):
        idx = gaudirt._resolve_device_index(device)
        if gaudirt.is_initialized() and idx == gaudirt.current_device():
            allocated = gaudirt.memory_allocated(idx)
            if hasattr(gaudirt._C, "largest_free_block"):
                total = gaudirt.mem_get_info(idx)[1]
                contiguous_free = gaudirt.largest_free_block(idx)
                return float(max(allocated, total - contiguous_free))
            return float(allocated)
        return 0.0

    def get_available_memory(self, device_id=0):
        idx = gaudirt._resolve_device_index(device_id)
        if gaudirt.is_initialized() and idx == gaudirt.current_device():
            return gaudirt.mem_get_info(idx)
        return (_hbm_budget(), _hbm_budget())

    def get_device(self, device_id=None):
        if device_id is None:
            return "gaudirt"
        idx = gaudirt._resolve_device_index(device_id)
        return f"gaudirt:{idx}"

    def set_device(self, device):
        gaudirt.set_device(device)

    def empty_cache(self):
        if gaudirt.is_initialized():
            gaudirt.empty_cache()

    def synchronize(self):
        if gaudirt.is_initialized():
            gaudirt.synchronize()

    def get_kv_pool_cls(self, *, kind):
        if kind == "mha":
            from .kv_pool import GaudiRTMHATokenToKVPool

            return GaudiRTMHATokenToKVPool
        if kind == "mla":
            from .kv_pool import GaudiRTMLAMHATokenToKVPool

            return GaudiRTMLAMHATokenToKVPool
        if kind == "dsa":
            from .kv_pool import GaudiRTDSAMHATokenToKVPool

            return GaudiRTDSAMHATokenToKVPool
        return None

    def mla_uses_mha_kv_cache(self) -> bool:
        return True

    def get_mha_kv_pool_cls(self):
        from .kv_pool import GaudiRTMHATokenToKVPool

        return GaudiRTMHATokenToKVPool

    def get_paged_allocator_cls(self):
        from .allocator import GaudiRTTokenToKVPoolAllocator

        return GaudiRTTokenToKVPoolAllocator

    def get_qsa_attn_backend_cls(self):
        from .attention import GaudiRTQSAAttnBackend

        return GaudiRTQSAAttnBackend

    def get_kda_attn_backend_cls(self):
        from .hybrid_attn import get_kda_backend_cls

        return get_kda_backend_cls()

    def init_backend(self):
        if self._registered:
            return
        gaudirt.configure_default_runtime(hbm_bytes=_hbm_budget(), pinned_bytes=32 * 1024 * 1024)

        from sglang.srt.arg_groups.choices import ATTENTION_BACKEND_CHOICES
        from sglang.srt.layers.attention.attention_registry import register_attention_backend
        from sglang.srt.layers.sampler import register_sampler_backend
        from .attention import (
            GaudiRTMLAAttnBackend,
            GaudiRTPagedAttnBackend,
            register_dsa_indexer_oot,
            register_mla_backend_handler,
            register_qsa_indexer_oot,
        )
        from .hicache import register_hicache
        from .hybrid_attn import install_gdn_backend, register_hybrid_attn
        from .moe import register_moe_and_quant
        from .ops import register_ops
        from .req_to_token import register_decode_allocator
        from .sampler import GaudiRTSampler, install_sampling_batch_hooks

        @register_attention_backend("gaudirt")
        def _create_gaudirt_attn_backend(runner):
            install_gdn_backend()
            if getattr(runner, "use_mla_backend", False):
                return GaudiRTMLAAttnBackend(runner)
            return GaudiRTPagedAttnBackend(runner)

        if "gaudirt" not in ATTENTION_BACKEND_CHOICES:
            ATTENTION_BACKEND_CHOICES.append("gaudirt")
        register_sampler_backend("gaudirt", GaudiRTSampler)
        install_sampling_batch_hooks()
        register_ops()
        register_moe_and_quant()
        register_hybrid_attn()
        register_hicache()
        register_qsa_indexer_oot()
        register_dsa_indexer_oot()
        register_mla_backend_handler()
        register_decode_allocator()
        self._registered = True
