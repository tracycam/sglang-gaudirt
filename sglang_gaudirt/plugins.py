"""Centralized, auditable SGLang 1.0+ HookRegistry registrations for GaudiRT.

Zero upstream patches: every remaining SGLang 1.0.0 OOT gap is registered here via
``sglang.srt.plugins.hook_registry.HookRegistry`` using ``HookType.AROUND`` /
``HookType.AFTER`` so non-GaudiRT devices remain completely untouched.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch

logger = logging.getLogger(__name__)

_HOOKS_REGISTERED = False


@dataclass(frozen=True, slots=True)
class _DynamoUnreducedOutput:
    """Pure-Python Dynamo-traceable replacement for msgspec.Struct UnreducedOutput."""

    partial: object
    group: object = None
    reduce_to_dp_local: object = None
    complete_sum: object = None

    def __post_init__(self):
        if self.complete_sum is not None and self.reduce_to_dp_local is not None:
            raise ValueError("choose a custom sum or a DP redistribution")

    def complete(self):
        if self.complete_sum is not None:
            return self.complete_sum(self.partial)
        if self.reduce_to_dp_local is not None:
            return self.reduce_to_dp_local(self.partial)
        return self.group.all_reduce(self.partial)


@dataclass(frozen=True, slots=True)
class _DynamoExitDecision:
    """Pure-Python Dynamo-traceable replacement for msgspec.Struct ExitDecision."""

    defer_moe_finalize: bool
    sum_in_reduce_scatter: bool
    complete: object


@dataclass(frozen=True, slots=True)
class _DynamoDeclaredSum:
    """Pure-Python Dynamo-traceable replacement for msgspec.Struct DeclaredSum."""

    group: object
    complete_sum: object = None

    def complete(self, value):
        from sglang.srt.layers.layer_boundary.layout import _sum_group

        if self.complete_sum is not None:
            return self.complete_sum(value)
        return _sum_group(self.group).all_reduce(value)


@dataclass(slots=True)
class _DynamoContribution:
    """Pure-Python Dynamo-traceable replacement for msgspec.Struct Contribution."""

    value: object
    update: object
    owed: object = None

    def for_boundary(self):
        from sglang.srt.layers.layer_boundary.output import DeferredFinalize, UnreducedOutput

        if isinstance(self.owed, (_DynamoUnreducedOutput, UnreducedOutput, DeferredFinalize)):
            return self.owed
        return self.value

    def complete(self):
        if isinstance(self.owed, _DynamoDeclaredSum):
            value = self.owed.complete(self.value)
        elif self.owed is not None:
            value = self.owed.complete()
        else:
            return self.value
        self.value, self.owed = value, None
        return value

    def release(self):
        self.value = None
        self.owed = None
        self.update = None


@dataclass(frozen=True, slots=True)
class _DynamoOwedOutput:
    """Pure-Python Dynamo-traceable replacement for msgspec.Struct OwedOutput."""

    contribution: _DynamoContribution


@dataclass(slots=True)
class _DynamoHcState:
    """Pure-Python Dynamo-traceable replacement for msgspec.Struct HcState."""

    streams: object
    pre: object = None
    input: object = None
    stats: object = None

    def release(self) -> None:
        self.streams = None
        self.pre = None
        self.input = None
        self.stats = None

    @property
    def residual(self):
        return self.streams

    def materialized(self, cfg):
        from sglang.srt.models.deepseek_v4_mhc import HcPending, post

        if not isinstance(self.streams, HcPending):
            return self
        p = self.streams
        return _DynamoHcState(post(cfg, p.rows, p.residual, p.post, p.comb), self.pre)

    def with_residual(self, residual):
        return _DynamoHcState(residual, self.pre)

    def take_rows(self, rows):
        from sglang.srt.models.deepseek_v4_mhc import HcNormed, HcPending

        pre = None if self.pre is None else rows(self.pre)
        if isinstance(self.streams, HcPending):
            return _DynamoHcState(HcPending(*(rows(t) for t in self.streams)), pre)
        inp = HcNormed(rows(self.input.rows)) if isinstance(self.input, HcNormed) else None
        stats = None if self.stats is None else tuple(rows(t) for t in self.stats)
        return _DynamoHcState(rows(self.streams), pre, inp, stats)


def _around_get_last_loc(original_fn, req_to_token, req_pool_indices_tensor, prefix_lens_tensor):
    """Avoid Triton get_last_loc_triton when running on GaudiRT."""
    if req_to_token.device.type == "gaudirt":
        from sglang.srt.mem_cache.allocation import get_last_loc_torch

        return get_last_loc_torch(req_to_token, req_pool_indices_tensor, prefix_lens_tensor)
    return original_fn(req_to_token, req_pool_indices_tensor, prefix_lens_tensor)


def _around_sampler_forward(
    original_fn,
    self,
    logits_output,
    sampling_info,
    return_logprob,
    top_logprobs_nums,
    token_ids_logprobs,
    positions,
    *args,
    **kwargs,
):
    """Dispatch GaudiRT sampling to GaudiRT's zero-Triton sampler."""
    logits = getattr(logits_output, "next_token_logits", None)
    if logits is not None and logits.device.type == "gaudirt":
        from .sampler import sample_next_tokens

        return sample_next_tokens(
            self,
            logits_output,
            sampling_info,
            return_logprob,
            top_logprobs_nums,
            token_ids_logprobs,
            positions,
            **kwargs,
        )
    return original_fn(
        self,
        logits_output,
        sampling_info,
        return_logprob,
        top_logprobs_nums,
        token_ids_logprobs,
        positions,
        *args,
        **kwargs,
    )


def _around_logits_metadata_from_forward_batch(original_fn, cls, forward_batch):
    """Dynamo-safe LogitsMetadata.from_forward_batch preserving sourced ForwardMode."""
    if not _is_gaudirt_platform():
        return original_fn(cls, forward_batch)

    from sglang.srt.layers.dp_attention import DpPaddingMode
    from sglang.srt.layers.logits_processor import extend_reads_input_logprobs
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    orig_mode = getattr(forward_batch, "_original_forward_mode", None)
    is_idle = orig_mode is not None and int(orig_mode) == int(ForwardMode.IDLE)
    forward_mode = orig_mode if is_idle else forward_batch.forward_mode
    if (
        not is_idle
        and forward_mode.is_extend()
        and forward_batch.return_logprob
        and not forward_mode.is_target_verify()
    ):
        extend_return_top_logprob = any(x > 0 for x in forward_batch.top_logprobs_nums)
        extend_token_ids_logprob = any(x is not None for x in forward_batch.token_ids_logprobs)
        extend_return_logprob = extend_reads_input_logprobs(forward_batch)
        extend_logprob_pruned_lens_cpu = [
            extend_len - start_len
            for extend_len, start_len in zip(
                forward_batch.extend_seq_lens_cpu,
                forward_batch.extend_logprob_start_lens_cpu,
            )
        ]
    else:
        extend_return_logprob = extend_return_top_logprob = extend_token_ids_logprob = (
            extend_logprob_pruned_lens_cpu
        ) = False

    if forward_batch.forward_mode.is_draft_extend_v2():
        draft_extend_select_index = forward_batch.spec_info.select_index
    else:
        draft_extend_select_index = None

    return cls(
        forward_mode=forward_mode,
        capture_hidden_mode=forward_batch.capture_hidden_mode,
        next_token_logits_buffer=forward_batch.next_token_logits_buffer,
        extend_return_logprob=extend_return_logprob,
        extend_return_top_logprob=extend_return_top_logprob,
        extend_token_ids_logprob=extend_token_ids_logprob,
        extend_seq_lens=forward_batch.extend_seq_lens,
        extend_seq_lens_cpu=forward_batch.extend_seq_lens_cpu,
        extend_logprob_start_lens_cpu=forward_batch.extend_logprob_start_lens_cpu,
        extend_logprob_pruned_lens_cpu=extend_logprob_pruned_lens_cpu,
        top_logprobs_nums=forward_batch.top_logprobs_nums,
        token_ids_logprobs=forward_batch.token_ids_logprobs,
        extend_input_logprob_token_ids_gpu=forward_batch.extend_input_logprob_token_ids_gpu,
        is_prefill_only=forward_batch.is_prefill_only,
        attn_tp_sequence_sharded=forward_batch.attn_tp_sequence_sharded,
        beam_trie_levels=None if forward_batch.beam is None else forward_batch.beam.trie_levels,
        global_num_tokens_gpu=forward_batch.global_num_tokens_gpu,
        dp_local_start_pos=forward_batch.dp_local_start_pos,
        dp_local_num_tokens=forward_batch.dp_local_num_tokens,
        global_dp_buffer_len=forward_batch.global_dp_buffer_len,
        global_num_tokens_for_logprob_cpu=forward_batch.global_num_tokens_for_logprob_cpu,
        global_num_tokens_for_logprob_gpu=forward_batch.global_num_tokens_for_logprob_gpu,
        dp_padding_mode=DpPaddingMode.SUM_LEN,
        mm_input_embeds=forward_batch.mm_input_embeds,
        draft_extend_select_index=draft_extend_select_index,
    )


def _around_logits_get_pruned_states(
    original_fn,
    self,
    hidden_states,
    hidden_states_before_norm,
    aux_hidden_states,
    logits_metadata,
):
    """Use PagedMetadata.last_token_indices on GaudiRT EXTEND/IDLE to avoid dynamic cumsum indexing."""
    if (
        hidden_states.device.type == "gaudirt"
        and (logits_metadata.forward_mode.is_extend() or logits_metadata.forward_mode.is_idle())
        and not logits_metadata.extend_return_logprob
    ):
        from sglang.srt.model_executor.forward_context import get_attn_backend

        attn_be = get_attn_backend()
        full_be = getattr(attn_be, "full_attn_backend", attn_be)
        last_idx = getattr(full_be, "last_token_indices", None)
        if last_idx is not None and last_idx.device == hidden_states.device:
            pruned_states = hidden_states[last_idx]
            pruned_before = (
                hidden_states_before_norm[last_idx]
                if hidden_states_before_norm is not None
                else None
            )
            aux_pruned = None
            if aux_hidden_states is not None:
                if isinstance(aux_hidden_states, torch.Tensor):
                    aux_pruned = aux_hidden_states[last_idx]
                else:
                    aux_pruned = [h[last_idx] for h in aux_hidden_states]
            return pruned_states, pruned_before, aux_pruned, None, None, []
    return original_fn(
        self,
        hidden_states,
        hidden_states_before_norm,
        aux_hidden_states,
        logits_metadata,
    )


def _after_standard_dispatcher_init(result, self, moe_runner_config):
    """Keep global expert IDs on GaudiRT so _fused_moe_validated matches moe_ep_rank/size."""
    del moe_runner_config
    from sglang.srt.platforms import current_platform

    if current_platform.device_type == "gaudirt":
        self.skip_local_expert_mapping = True
    return result


def _around_fused_qkvzba_split(
    original_fn,
    mixed_qkvz,
    mixed_ba,
    num_heads_qk,
    num_heads_v,
    head_qk,
    head_v,
):
    """Pure PyTorch QKVZ/BA split on GaudiRT (compiles cleanly into BucketProgram)."""
    if isinstance(mixed_qkvz, torch.Tensor) and mixed_qkvz.device.type == "gaudirt":
        from .hybrid_attn import gaudirt_fused_qkvzba_split_reshape_cat

        return gaudirt_fused_qkvzba_split_reshape_cat(
            mixed_qkvz, mixed_ba, num_heads_qk, num_heads_v, head_qk, head_v
        )
    return original_fn(mixed_qkvz, mixed_ba, num_heads_qk, num_heads_v, head_qk, head_v)


def _around_fused_sigmoid_mul(
    original_fn,
    attn_output,
    gate,
    inplace: bool = False,
    quant: bool = False,
    round_sigmoid: bool = False,
):
    """Pure PyTorch sigmoid-gated attention output multiply on GaudiRT (compiles cleanly)."""
    if isinstance(attn_output, torch.Tensor) and attn_output.device.type == "gaudirt":
        if quant:
            raise ValueError("GaudiRT fused_sigmoid_mul does not support fused FP8 quantization")
        del inplace, round_sigmoid
        g = gate.reshape(attn_output.shape) if gate.shape != attn_output.shape else gate
        return attn_output * torch.sigmoid(g)
    return original_fn(
        attn_output, gate, inplace=inplace, quant=quant, round_sigmoid=round_sigmoid
    )


def _around_sigmoid_gate_mul_broadcast(original_fn, x, gate):
    """Pure PyTorch broadcast sigmoid gate multiply on GaudiRT."""
    if isinstance(x, torch.Tensor) and x.device.type == "gaudirt":
        return x * torch.sigmoid(gate)
    return original_fn(x, gate)


def _around_fused_gate_sigmoid_mul_add(
    original_fn,
    hidden_states,
    gate_weight,
    shared_output,
    final_hidden_states,
):
    """Pure PyTorch shared-expert gate sigmoid mul-add on GaudiRT."""
    if isinstance(hidden_states, torch.Tensor) and hidden_states.device.type == "gaudirt":
        from .moe import gaudirt_fused_gate_sigmoid_mul_add

        return gaudirt_fused_gate_sigmoid_mul_add(
            hidden_states, gate_weight, shared_output, final_hidden_states
        )
    return original_fn(hidden_states, gate_weight, shared_output, final_hidden_states)


def _around_ct_w8a8_fp8_process_weights(original_fn, self, layer):
    """Prepare compressed-tensors W8A8 FP8 weights for GaudiRT."""
    w = getattr(layer, "weight", None)
    if isinstance(w, torch.Tensor) and w.device.type == "gaudirt":
        from .fp8 import prepare_channel_weight

        prepare_channel_weight(layer, "weight_scale")
        return None
    return original_fn(self, layer)


def _around_ct_w8a8_fp8_apply_weights(original_fn, layer_self, layer, x, bias=None):
    """Execute compressed-tensors W8A8 FP8 linear via GaudiRT fp8_linear."""
    if isinstance(x, torch.Tensor) and x.device.type == "gaudirt":
        from .fp8 import fp8_linear

        return fp8_linear(x, layer.weight, layer.weight_scale, bias=bias)
    return original_fn(layer_self, layer, x, bias=bias)


def _is_gaudirt_platform() -> bool:
    from sglang.srt.platforms import current_platform

    return getattr(current_platform, "device_type", None) == "gaudirt"


def _around_reject_oot_kv(original_fn, platform, *, subsystem: str):
    """Allow GaudiRT's native compressed-KV pool through SGLang 1.0's OOT guard."""
    if (
        getattr(platform, "device_type", None) == "gaudirt"
        and "DeepSeek-V4 KV pool" in subsystem
    ):
        return None
    return original_fn(platform, subsystem=subsystem)


def _around_build_dsv4_kv_pool(original_fn, self, **kwargs):
    """Build GaudiRTCompressedKVPool when running compressed-KV models on GaudiRT."""
    if self.device != "gaudirt":
        return original_fn(self, **kwargs)
    from .compressed_attn import GaudiRTCompressedKVPool

    hf_cfg = self.model_config.hf_config
    req_to_token_pool = kwargs["req_to_token_pool"]
    return GaudiRTCompressedKVPool(
        max_num_reqs=int(kwargs["max_running_requests"]),
        num_req_slots=int(req_to_token_pool.req_to_token.shape[0]),
        page_size=int(self.pool_page_size),
        sliding_window=int(getattr(self.model_config, "window_size", 128) or 128),
        dtype=self.kv_cache_dtype,
        head_dim=int(self.model_config.qk_nope_head_dim) + int(self.model_config.qk_rope_head_dim),
        indexer_head_dim=int(self.model_config.index_head_dim),
        layer_num=int(self.layer_info.num_effective_layers),
        device=self.device,
        compression_ratios=list(self.model_config.compress_ratios),
        kv_source_layers=list(getattr(hf_cfg, "kv_source_layer_ids", ())),
        start_layer=int(self.layer_info.start_layer),
        end_layer=int(self.layer_info.end_layer),
        max_context_len=int(getattr(self.model_config, "context_len", 16384) or 16384),
        requested_max_tokens=kwargs.get("full_max_total_num_tokens"),
    )


def _around_build_kv_allocator(original_fn, self, **kwargs):
    """Use GaudiRTTokenToKVPoolAllocator for compressed-KV models on GaudiRT."""
    if (
        self.device == "gaudirt"
        and kwargs.get("is_compressed_kv_model", False)
        and kwargs.get("token_to_kv_pool_allocator") is None
    ):
        from sglang.srt.runtime_context import get_schedule

        from .allocator import GaudiRTTokenToKVPoolAllocator

        pool = kwargs["token_to_kv_pool"]
        sizes = kwargs["sizes"]
        page_size = int(get_schedule().page_size)
        logical_size = int(sizes.full_max_total_num_tokens)
        pool.size = logical_size
        return GaudiRTTokenToKVPoolAllocator(
            size=logical_size,
            page_size=page_size,
            dtype=self.kv_cache_dtype,
            device=self.device,
            kvcache=pool,
            need_sort=False,
        )
    return original_fn(self, **kwargs)


def _around_create_dsv4_backend(original_fn, runner):
    """Return GaudiRTCompressedAttnBackend when runner targets GaudiRT."""
    if getattr(runner, "device", None) == "gaudirt":
        from .compressed_attn import GaudiRTCompressedAttnBackend

        return GaudiRTCompressedAttnBackend(runner)
    return original_fn(runner)


def _around_dsv4_causal_lm_init(original_fn, self, config, quant_config=None, prefix=""):
    """Keep text-only path on GaudiRT so CUDA-only ViT A2A does not block model construction."""
    if _is_gaudirt_platform():
        setattr(config, "language_model_only", True)
    return original_fn(self, config, quant_config, prefix)


def _around_dsv4_prewarm_mhc(original_fn, self):
    """Skip CUDA/TileLang mHC JIT prewarm on GaudiRT."""
    if _is_gaudirt_platform():
        self._mhc_prewarmed_at_load = True
        return None
    return original_fn(self)


def _around_precompute_freqs_cis(original_fn, dim, seqlen, original_seq_len, base, factor, beta_fast, beta_slow):
    """Compute complex64 RoPE freqs_cis on CPU (capped to 65536) when default device is GaudiRT."""
    if torch.get_default_device().type == "gaudirt" or _is_gaudirt_platform():
        capped = min(int(seqlen), 65536)
        with torch.device("cpu"):
            return original_fn(dim, capped, original_seq_len, base, factor, beta_fast, beta_slow)
    return original_fn(dim, seqlen, original_seq_len, base, factor, beta_fast, beta_slow)


def _around_mqa_layer_forward(
    original_fn,
    self,
    x,
    positions,
    forward_batch,
    x_quant=None,
    defer_all_reduce: bool = False,
):
    """Clean, Dynamo-friendly GaudiRT forward for compressed/window MQA attention layers."""
    if not (isinstance(x, torch.Tensor) and x.device.type == "gaudirt"):
        return original_fn(
            self,
            x,
            positions,
            forward_batch,
            x_quant=x_quant,
            defer_all_reduce=defer_all_reduce,
        )
    del x_quant
    from sglang.srt.model_executor.forward_context import get_attn_backend

    attn_backend = get_attn_backend()
    if self.fuse_wqa_wkv:
        qkv_a, _ = self.wqkv_a(x)
        q_lora = qkv_a[..., : self.q_lora_rank]
        kv = qkv_a[..., self.q_lora_rank :]
    else:
        q_lora, _ = self.wq_a(x)
        kv, _ = self.wkv(x)
    q_lora = self.q_norm(q_lora)
    kv = self.kv_norm(kv)

    q, _ = self.wq_b(q_lora)
    q = q.view(q.shape[0], self.n_local_heads, self.head_dim)
    rope_table = self._gaudirt_rope_table
    pos = getattr(attn_backend, "_positions", None)
    if pos is None:
        pos = positions
    q = torch.ops.gaudirt.rope_tail(q, rope_table, pos, int(self.qk_rope_head_dim), False)
    kv = torch.ops.gaudirt.rope_tail(kv, rope_table, pos, int(self.qk_rope_head_dim), False)

    if self.compress_ratio in (1, 2) and (self.compressor is not None or self.indexer is not None):
        attn_backend.forward_low_ratio_sources(
            layer=self,
            x=x,
            q_lora=q_lora,
            positions=pos,
            forward_batch=forward_batch,
        )

    o = attn_backend.forward(
        q=q,
        k=kv,
        v=kv,
        layer=self.attn_mqa,
        forward_batch=forward_batch,
        compress_ratio=self.compress_ratio,
        attn_sink=self._gaudirt_attn_sink_local,
    )
    o = torch.ops.gaudirt.rope_tail(o, rope_table, pos, int(self.qk_rope_head_dim), True)
    o = torch.ops.gaudirt.grouped_linear(
        o.view(o.shape[0], self.n_local_groups, -1), self._gaudirt_wo_a
    )
    return self._project_wo_b(o, defer_all_reduce)


def _around_mhc_use_stats_stream(original_fn, cfg, forward_batch, x):
    """Keep stream-mix statistics on the main GaudiRT BucketProgram stream."""
    if isinstance(x, torch.Tensor) and x.device.type == "gaudirt":
        return False
    return original_fn(cfg, forward_batch, x)


def _around_mhc_mix_stats(original_fn, hc, x):
    """Dispatch Sinkhorn stream-mix statistics to gaudirt.sinkhorn_stream_stats."""
    if isinstance(x, torch.Tensor) and x.device.type == "gaudirt":
        fn = getattr(hc.fn, "_gaudirt_bf16_pair", hc.fn)
        pre, post_mix, comb = torch.ops.gaudirt.sinkhorn_stream_stats(
            x.flatten(1),
            fn,
            hc.scale,
            hc.base,
            float(hc.cfg.rms_eps),
            float(hc.cfg.eps),
            float(hc.cfg.eps),
            2.0,
            int(hc.cfg.sinkhorn_iters),
        )
        return pre, post_mix, comb.view(x.shape[0], hc.cfg.mult, hc.cfg.mult)
    return original_fn(hc, x)


def _around_mhc_combine(original_fn, hc, state, quantized):
    """Dispatch stream combine + RMSNorm to gaudirt.stream_combine."""
    x = state.residual
    if isinstance(x, torch.Tensor) and x.device.type == "gaudirt":
        if state.pre is None:
            return hc.norm(x[:, 0, :])
        combined = torch.ops.gaudirt.stream_combine(x.flatten(1), state.pre)
        return hc.norm(combined)
    return original_fn(hc, state, quantized)


def _around_mhc_post(original_fn, cfg, x, residual, post_mix, comb):
    """Dispatch stream post-update to gaudirt.stream_post."""
    if isinstance(x, torch.Tensor) and x.device.type == "gaudirt":
        out = torch.ops.gaudirt.stream_post(
            x, residual.flatten(1), post_mix, comb.flatten(1)
        )
        return out.view(residual.shape)
    return original_fn(cfg, x, residual, post_mix, comb)


def _around_hc_broadcast(original_fn, x, hc_mult):
    """Pure PyTorch stream broadcast for GaudiRT."""
    if isinstance(x, torch.Tensor) and x.device.type == "gaudirt":
        return x.unsqueeze(1).expand(-1, int(hc_mult), -1).contiguous()
    return original_fn(x, hc_mult)


def _around_kernel_mhc_combine(original_fn, x_flat, pre, hc_mult, out_dtype):
    """Dispatch final-layer mhc_combine kernel call to gaudirt.stream_combine."""
    if isinstance(x_flat, torch.Tensor) and x_flat.device.type == "gaudirt":
        del hc_mult, out_dtype
        return torch.ops.gaudirt.stream_combine(x_flat, pre)
    return original_fn(x_flat, pre, hc_mult, out_dtype)


def _around_engram_embed_init(
    original_fn,
    self,
    num_embeddings,
    dim,
    layer_id,
    column_bounds,
    *,
    mxfp4: bool = False,
):
    """Avoid allocating 188.8 GiB device/anonymous RAM for host-mmap FP8 tables on GaudiRT."""
    if not _is_gaudirt_platform():
        return original_fn(self, num_embeddings, dim, layer_id, column_bounds, mxfp4=mxfp4)
    torch.nn.Module.__init__(self)
    self.dim = int(dim)
    self.mxfp4 = bool(mxfp4)
    self.row_bytes = self.dim // 2 if self.mxfp4 else self.dim
    self.tp_size = 1
    self.row_start = 0
    self.rows = int(num_embeddings)
    self.host_table = None
    self._sort_host_reads = False
    self.staged_by_scheduler = False
    self.peer = None
    self._gaudirt_layer_id = int(layer_id)
    self._gaudirt_mmap_table = None
    # Zero-byte placeholder parameters so checkpoint weight loaders invoke _load_rows cleanly.
    self.weight = torch.nn.Parameter(torch.empty((0, self.row_bytes), dtype=torch.uint8, device="cpu"), requires_grad=False)
    self.scale = torch.nn.Parameter(torch.empty((0, self.dim // 32), dtype=torch.uint8, device="cpu"), requires_grad=False)
    self.weight.weight_loader = self._load_rows
    self.scale.weight_loader = self._load_rows
    return None


def _around_engram_embed_load_rows(original_fn, self, param, loaded_weight):
    """Skip copying 188.8 GiB checkpoint table on GaudiRT; finish_load mmaps it zero-copy."""
    if hasattr(self, "_gaudirt_layer_id"):
        return None
    return original_fn(self, param, loaded_weight)


def _around_engram_embed_finish_load(original_fn, self, label: str):
    """Zero-copy mmap the safetensors FP8/E8M0 host table on GaudiRT."""
    if hasattr(self, "_gaudirt_layer_id"):
        from sglang.srt.runtime_context import get_model

        from .host_table import HostMmapFp8Table

        model_dir = get_model().model_path
        self._gaudirt_mmap_table = HostMmapFp8Table.open_for_layer(model_dir, self._gaudirt_layer_id)
        logger.info(
            "GaudiRT HostMmapFp8Table mapped %s (rows=%d, dim=%d)",
            label,
            self._gaudirt_mmap_table.rows,
            self._gaudirt_mmap_table.dim,
        )
        return None
    return original_fn(self, label)


def _around_engram_embed_rows(original_fn, self, hash_ids, forward_batch, cp_all_tokens):
    """Return pre-staged device BF16 rows directly inside compiled BucketProgram."""
    staged = None if forward_batch is None else getattr(forward_batch, "engram_staged_rows", None)
    if staged is not None and isinstance(staged[self.layer_hash_index], torch.Tensor):
        return staged[self.layer_hash_index]
    return original_fn(self, hash_ids, forward_batch, cp_all_tokens)


def _around_engram_gate(
    original_fn,
    x,
    kv,
    q_weight,
    k_weight,
    eps,
    clamp_value,
    input_ids=None,
    image_token_id=None,
):
    """Dispatch gated RMS residual to gaudirt.gated_rms_residual."""
    if isinstance(x, torch.Tensor) and x.device.type == "gaudirt":
        gp = getattr(q_weight, "_gaudirt_gate_product", None)
        if gp is None:
            gp = (q_weight.float() * k_weight.float()).contiguous()
        out = torch.ops.gaudirt.gated_rms_residual(x, kv, gp, float(eps), float(clamp_value))
        if input_ids is not None and image_token_id is not None:
            out = torch.where((input_ids == image_token_id)[:, None, None], x, out)
        return out
    return original_fn(
        x,
        kv,
        q_weight,
        k_weight,
        eps,
        clamp_value,
        input_ids=input_ids,
        image_token_id=image_token_id,
    )


def _around_engram_hasher_init(original_fn, self, *args, **kwargs):
    """Keep EngramHasher integer lookup tables on CPU on GaudiRT."""
    if torch.get_default_device().type == "gaudirt" or _is_gaudirt_platform():
        with torch.device("cpu"):
            return original_fn(self, *args, **kwargs)
    return original_fn(self, *args, **kwargs)


def _around_engram_hasher_init_history(original_fn, self, num_req_slots: int, device):
    """Keep EngramHasher rolling history on CPU on GaudiRT for zero-sync host staging."""
    if str(device).startswith("gaudirt") or _is_gaudirt_platform():
        return original_fn(self, num_req_slots, "cpu")
    return original_fn(self, num_req_slots, device)


def _around_engram_hasher_forward(original_fn, self, input_ids, forward_batch):
    """Skip inside-graph hashing when HostTableStager has already staged BF16 device rows."""
    staged = None if forward_batch is None else getattr(forward_batch, "engram_staged_rows", None)
    if staged is not None and len(staged) > 0 and isinstance(staged[0], torch.Tensor):
        return input_ids.unsqueeze(-1).expand(-1, int(self.primes.shape[0]))
    return original_fn(self, input_ids, forward_batch)


def _around_env_resolve_default(original_fn, self):
    """Dynamo-safe EnvField._resolve_default (avoids builtin callable() on bound wrappers)."""
    del original_fn
    d = self.default
    if isinstance(d, (bool, int, float, str, bytes, tuple, list, dict, set, type(None))):
        return d
    return d()


def _around_dp_padding_mode(original_fn, cls, is_extend_in_batch, global_num_tokens):
    """Use symmetric MAX_LEN DP padding on GaudiRT for pure all_gather/reduce_scatter."""
    if _is_gaudirt_platform():
        return cls.MAX_LEN
    return original_fn(cls, is_extend_in_batch, global_num_tokens)


def _around_get_local_dp_buffer_len(original_fn, cls):
    """Return symbolic local_ref.shape[0] under MAX_LEN on GaudiRT to prevent Dynamo shape guards."""
    if _is_gaudirt_platform() and cls._dp_max_padding:
        from .moe import get_active_dp_state

        state = get_active_dp_state()
        if state is not None and state.local_ref is not None and state.local_ref.ndim >= 1:
            return state.local_ref.shape[0]
    return original_fn(cls)


def _around_get_global_dp_buffer_len(original_fn, cls):
    """Return symbolic local_ref.shape[0] * world_size under MAX_LEN on GaudiRT."""
    if _is_gaudirt_platform() and cls._dp_max_padding:
        from .moe import get_active_dp_state

        state = get_active_dp_state()
        if (
            state is not None
            and state.local_ref is not None
            and state.local_ref.ndim >= 1
            and state._world_size > 0
        ):
            return state.local_ref.shape[0] * state._world_size
    return original_fn(cls)


def _around_get_global_dp_buffer(original_fn, cls, group):
    """Allocate DP global gather buffer with symbolic row count under MAX_LEN on GaudiRT."""
    if _is_gaudirt_platform() and cls._dp_max_padding:
        from sglang.srt.runtime_context import get_flags

        dp = get_flags().dp
        return torch.empty(
            (cls.get_global_dp_buffer_len(), dp.buffer_hidden_size),
            dtype=dp.buffer_dtype,
            device=dp.buffer_device,
        )
    return original_fn(cls, group)


def _around_get_local_dp_buffer(original_fn, cls, group, hidden_size=None):
    """Allocate DP local scatter buffer with symbolic row count under MAX_LEN on GaudiRT."""
    if _is_gaudirt_platform() and cls._dp_max_padding:
        from sglang.srt.runtime_context import get_flags

        dp = get_flags().dp
        return torch.empty(
            (cls.get_local_dp_buffer_len(), hidden_size or dp.buffer_hidden_size),
            dtype=dp.buffer_dtype,
            device=dp.buffer_device,
        )
    return original_fn(cls, group, hidden_size)


def _around_dp_memcpy(original_fn, dst, src, dim, offset, sz, offset_src):
    """Avoid Triton memcpy_triton on GaudiRT when SUM_LEN fallback paths execute."""
    if isinstance(dst, torch.Tensor) and dst.device.type == "gaudirt":
        from sglang.srt.layers.dp_attention import memcpy_cpu

        return memcpy_cpu(dst, src, dim, offset, sz, offset_src)
    return original_fn(dst, src, dim, offset, sz, offset_src)


def _around_multimem_ag_call(original_fn, self, x):
    """Use standard TP all-gather on GaudiRT instead of CUDA/Triton multimem symmetric all-gather."""
    if isinstance(x, torch.Tensor) and x.device.type == "gaudirt":
        from sglang.srt.distributed.communication_op import tensor_model_parallel_all_gather

        return tensor_model_parallel_all_gather(x)
    return original_fn(self, x)


def _around_should_use_dp_reduce_scatterv(original_fn):
    """Disable PyNccl-only reduce_scatterv on GaudiRT; MAX_LEN uses equal-chunk reduce_scatter_tensor."""
    if _is_gaudirt_platform():
        return False
    return original_fn()


def _around_mask_dp_pad_moe_topk_ids(original_fn, topk_ids):
    """Skip Triton DP topk masking on GaudiRT; DpMoeValidMaskState masks padded rows."""
    if isinstance(topk_ids, torch.Tensor) and topk_ids.device.type == "gaudirt":
        return None
    return original_fn(topk_ids)


def _around_dsv2_mlp_forward(original_fn, self, x, *args, **kwargs):
    """Pure functional clamped SwiGLU on GaudiRT via gaudirt.silu_and_mul(gate_up, limit)."""
    if (
        isinstance(x, torch.Tensor)
        and x.device.type == "gaudirt"
        and getattr(self, "swiglu_limit", None) is not None
    ):
        gate_up, _ = self.gate_up_proj(x)
        limit = float(self.swiglu_limit)
        if (gate_up.shape[-1] // 2) % 128 == 0:
            act = torch.ops.gaudirt.silu_and_mul.default(gate_up, limit)
        else:
            gate, up = gate_up.chunk(2, dim=-1)
            act = torch.nn.functional.silu(gate.clamp(max=limit)) * up.clamp(
                min=-limit, max=limit
            )
        out, _ = self.down_proj(act)
        return out
    return original_fn(self, x, *args, **kwargs)


def register_hooks() -> None:
    """Register all GaudiRT HookRegistry hooks (idempotent)."""
    global _HOOKS_REGISTERED
    if _HOOKS_REGISTERED:
        return

    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    from .hicache import (
        around_mamba_host_backup,
        around_mamba_host_dummy_page,
        around_mamba_host_load,
        around_mha_host_backup,
        around_mha_host_dummy_page,
        around_mha_host_load,
    )
    from .hybrid_attn import (
        around_mamba_pool_clear_slots,
        around_mamba_pool_copy_from,
        around_mamba_pool_init,
    )
    from .ops import (
        around_apply_vocab_mask,
        around_compute_cos_sin_cache,
        around_ensure_cos_sin_cache_length,
        around_fused_softcap,
    )
    from .sampler import (
        after_sampling_batch_from_schedule,
        after_sampling_batch_merge,
    )

    hooks = [
        # 0. Dynamo-traceable pure-Python replacements for hot-path layer_boundary msgspec.Struct
        (
            "sglang.srt.layers.layer_boundary.output.UnreducedOutput",
            _DynamoUnreducedOutput,
            HookType.REPLACE,
        ),
        (
            "sglang.srt.layers.layer_boundary.exit.ExitDecision",
            _DynamoExitDecision,
            HookType.REPLACE,
        ),
        (
            "sglang.srt.layers.layer_boundary.residual.stream.DeclaredSum",
            _DynamoDeclaredSum,
            HookType.REPLACE,
        ),
        (
            "sglang.srt.layers.layer_boundary.residual.stream.Contribution",
            _DynamoContribution,
            HookType.REPLACE,
        ),
        (
            "sglang.srt.layers.layer_boundary.residual.stream.OwedOutput",
            _DynamoOwedOutput,
            HookType.REPLACE,
        ),
        # 1. Zero-Triton allocation helper
        ("sglang.srt.mem_cache.allocation.get_last_loc", _around_get_last_loc, HookType.AROUND),
        # 2. Zero-Triton sampler, per-request seeds & static EXTEND logits pruning
        ("sglang.srt.layers.sampler.Sampler.forward", _around_sampler_forward, HookType.AROUND),
        (
            "sglang.srt.sampling.sampling_batch_info.SamplingBatchInfo.adjusted_from_schedule_batch",
            after_sampling_batch_from_schedule,
            HookType.AFTER,
        ),
        (
            "sglang.srt.sampling.sampling_batch_info.SamplingBatchInfo.adjusted_merge_batch",
            after_sampling_batch_merge,
            HookType.AFTER,
        ),
        (
            "sglang.srt.layers.logits_processor.LogitsMetadata.from_forward_batch",
            _around_logits_metadata_from_forward_batch,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.logits_processor.LogitsProcessor._get_pruned_states",
            _around_logits_get_pruned_states,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.logits_processor.fused_softcap",
            around_fused_softcap,
            HookType.AROUND,
        ),
        # 3. RoPE cos/sin CPU build & reserve
        (
            "sglang.srt.layers.rotary_embedding.base.RotaryEmbedding._compute_cos_sin_cache",
            around_compute_cos_sin_cache,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.rotary_embedding.base.RotaryEmbedding._ensure_cos_sin_cache_length",
            around_ensure_cos_sin_cache_length,
            HookType.AROUND,
        ),
        # 4. MoE global expert ID preservation & shared-expert gate op
        (
            "sglang.srt.layers.moe.token_dispatcher.standard.StandardDispatcher.__init__",
            _after_standard_dispatcher_init,
            HookType.AFTER,
        ),
        (
            "sglang.kernels.ops.elementwise.elementwise.fused_sigmoid_mul",
            _around_fused_sigmoid_mul,
            HookType.AROUND,
        ),
        (
            "sglang.kernels.ops.elementwise.elementwise.sigmoid_gate_mul_broadcast",
            _around_sigmoid_gate_mul_broadcast,
            HookType.AROUND,
        ),
        (
            "sglang.kernels.ops.elementwise.elementwise.fused_gate_sigmoid_mul_add",
            _around_fused_gate_sigmoid_mul_add,
            HookType.AROUND,
        ),
        # 4. Hybrid GDN projection split & MambaPool 256B alignment / slot ops
        (
            "sglang.kernels.ops.attention.triton_gdn_fused_proj.fused_qkvzba_split_reshape_cat",
            _around_fused_qkvzba_split,
            HookType.AROUND,
        ),
        (
            "sglang.kernels.ops.attention.triton_gdn_fused_proj.fused_qkvzba_split_reshape_cat_contiguous",
            _around_fused_qkvzba_split,
            HookType.AROUND,
        ),
        (
            "sglang.srt.mem_cache.memory_pool.MambaPool.__init__",
            around_mamba_pool_init,
            HookType.AROUND,
        ),
        (
            "sglang.srt.mem_cache.memory_pool.MambaPool.clear_slots",
            around_mamba_pool_clear_slots,
            HookType.AROUND,
        ),
        (
            "sglang.srt.mem_cache.memory_pool.MambaPool.copy_from",
            around_mamba_pool_copy_from,
            HookType.AROUND,
        ),
        # 5. HiCache L2 Host RAM DMA transfers (MHA + Mamba)
        (
            "sglang.srt.mem_cache.pool_host.mha.MHATokenToKVPoolHost.load_to_device_per_layer",
            around_mha_host_load,
            HookType.AROUND,
        ),
        (
            "sglang.srt.mem_cache.pool_host.mha.MHATokenToKVPoolHost.backup_from_device_all_layer",
            around_mha_host_backup,
            HookType.AROUND,
        ),
        (
            "sglang.srt.mem_cache.pool_host.mha.MHATokenToKVPoolHost.get_dummy_flat_data_page",
            around_mha_host_dummy_page,
            HookType.AROUND,
        ),
        (
            "sglang.srt.mem_cache.pool_host.mamba.MambaPoolHost.load_to_device_per_layer",
            around_mamba_host_load,
            HookType.AROUND,
        ),
        (
            "sglang.srt.mem_cache.pool_host.mamba.MambaPoolHost.backup_from_device_all_layer",
            around_mamba_host_backup,
            HookType.AROUND,
        ),
        (
            "sglang.srt.mem_cache.pool_host.mamba.MambaPoolHost.get_dummy_flat_data_page",
            around_mamba_host_dummy_page,
            HookType.AROUND,
        ),
        # 6. Compressed-tensors W8A8 FP8 support
        (
            "sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_fp8.CompressedTensorsW8A8Fp8.process_weights_after_loading",
            _around_ct_w8a8_fp8_process_weights,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_fp8.CompressedTensorsW8A8Fp8.apply_weights",
            _around_ct_w8a8_fp8_apply_weights,
            HookType.AROUND,
        ),
        # 7. Compressed-KV attention, stream-mix mHC, host-mmap tables & clamped SwiGLU
        (
            "sglang.srt.models.deepseek_v4_mhc.HcState",
            _DynamoHcState,
            HookType.REPLACE,
        ),
        (
            "sglang.srt.mem_cache.kv_cache_configurator.reject_out_of_tree_path",
            _around_reject_oot_kv,
            HookType.AROUND,
        ),
        (
            "sglang.srt.mem_cache.kv_cache_configurator.KVCacheConfigurator._build_dsv4_kv_pool",
            _around_build_dsv4_kv_pool,
            HookType.AROUND,
        ),
        (
            "sglang.srt.mem_cache.kv_cache_configurator.KVCacheConfigurator._build_token_to_kv_pool_allocator",
            _around_build_kv_allocator,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.attention.attention_registry.create_dsv4_backend",
            _around_create_dsv4_backend,
            HookType.AROUND,
        ),
        (
            "sglang.srt.models.deepseek_v4.DeepseekV4ForCausalLM.__init__",
            _around_dsv4_causal_lm_init,
            HookType.AROUND,
        ),
        (
            "sglang.srt.models.deepseek_v4.DeepseekV4ForCausalLM._prewarm_mhc_kernels",
            _around_dsv4_prewarm_mhc,
            HookType.AROUND,
        ),
        (
            "sglang.kernels.ops.attention.dsv4.rope.precompute_freqs_cis",
            _around_precompute_freqs_cis,
            HookType.AROUND,
        ),
        (
            "sglang.srt.models.deepseek_v4.MQALayer.forward",
            _around_mqa_layer_forward,
            HookType.AROUND,
        ),
        (
            "sglang.srt.models.deepseek_v4_mhc.use_stats_stream",
            _around_mhc_use_stats_stream,
            HookType.AROUND,
        ),
        (
            "sglang.srt.models.deepseek_v4_mhc._mix_stats_impl",
            _around_mhc_mix_stats,
            HookType.AROUND,
        ),
        (
            "sglang.srt.models.deepseek_v4_mhc._combine",
            _around_mhc_combine,
            HookType.AROUND,
        ),
        (
            "sglang.srt.models.deepseek_v4_mhc.post",
            _around_mhc_post,
            HookType.AROUND,
        ),
        (
            "sglang.kernels.ops.layernorm.mhc.hc_broadcast",
            _around_hc_broadcast,
            HookType.AROUND,
        ),
        (
            "sglang.kernels.ops.layernorm.mhc.mhc_combine",
            _around_kernel_mhc_combine,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.engram.EngramEmbedding.__init__",
            _around_engram_embed_init,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.engram.EngramEmbedding._load_rows",
            _around_engram_embed_load_rows,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.engram.EngramEmbedding.finish_load",
            _around_engram_embed_finish_load,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.engram.Engram.embed_rows",
            _around_engram_embed_rows,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.engram.engram_gate",
            _around_engram_gate,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.engram.EngramHasher.__init__",
            _around_engram_hasher_init,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.engram.EngramHasher.init_history",
            _around_engram_hasher_init_history,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.engram.EngramHasher.forward",
            _around_engram_hasher_forward,
            HookType.AROUND,
        ),
        (
            "sglang.srt.environ.EnvField._resolve_default",
            _around_env_resolve_default,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.dp_attention.DpPaddingMode.get_dp_padding_mode",
            _around_dp_padding_mode,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.dp_attention._DpGatheredBufferWrapper.get_local_dp_buffer_len",
            _around_get_local_dp_buffer_len,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.dp_attention._DpGatheredBufferWrapper.get_global_dp_buffer_len",
            _around_get_global_dp_buffer_len,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.dp_attention._DpGatheredBufferWrapper.get_global_dp_buffer",
            _around_get_global_dp_buffer,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.dp_attention._DpGatheredBufferWrapper.get_local_dp_buffer",
            _around_get_local_dp_buffer,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.dp_attention.memcpy",
            _around_dp_memcpy,
            HookType.AROUND,
        ),
        (
            "sglang.srt.distributed.device_communicators.triton_symm_mem_ag.MultimemAllGatherer.__call__",
            _around_multimem_ag_call,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.moe.utils.should_use_dp_reduce_scatterv",
            _around_should_use_dp_reduce_scatterv,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.dp_attention.mask_dp_pad_moe_topk_ids",
            _around_mask_dp_pad_moe_topk_ids,
            HookType.AROUND,
        ),
        (
            "sglang.srt.models.deepseek_v2.DeepseekV2MLP.forward",
            _around_dsv2_mlp_forward,
            HookType.AROUND,
        ),
    ]

    for target, fn, hook_type in hooks:
        HookRegistry.register(target, fn, hook_type)

    # Optional constrained-decoding grammar bitmask hooks (only when backends are installed).
    def _around_mask_no_tail(orig, *args):
        return around_apply_vocab_mask(orig, *args, mask_tail=False)

    def _around_mask_with_tail(orig, *args):
        return around_apply_vocab_mask(orig, *args, mask_tail=True)

    for mod_name, targets in (
        (
            "sglang.srt.constrained.xgrammar_backend",
            [
                ("sglang.srt.constrained.xgrammar_backend.XGrammarGrammar.apply_vocab_mask", _around_mask_no_tail),
                ("sglang.srt.constrained.xgrammar_backend.XGrammarGrammarBackend.apply_vocab_mask", _around_mask_no_tail),
            ],
        ),
        (
            "sglang.srt.constrained.llguidance_backend",
            [
                ("sglang.srt.constrained.llguidance_backend.GuidanceGrammar.apply_vocab_mask", _around_mask_with_tail),
            ],
        ),
    ):
        try:
            __import__(mod_name)
        except ImportError:
            continue
        for target, fn in targets:
            HookRegistry.register(target, fn, HookType.AROUND)

    _HOOKS_REGISTERED = True
