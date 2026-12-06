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


def _around_logits_get_pruned_states(
    original_fn,
    self,
    hidden_states,
    hidden_states_before_norm,
    aux_hidden_states,
    logits_metadata,
):
    """Use PagedMetadata.last_token_indices on GaudiRT EXTEND to avoid dynamic cumsum indexing."""
    if (
        hidden_states.device.type == "gaudirt"
        and logits_metadata.forward_mode.is_extend()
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


def _around_ct_w8a8_fp8_apply_weights(original_fn, self, layer, x, bias=None):
    """Execute compressed-tensors W8A8 FP8 linear via GaudiRT fp8_linear."""
    if isinstance(x, torch.Tensor) and x.device.type == "gaudirt":
        from .fp8 import fp8_linear

        return fp8_linear(x, layer.weight, layer.weight_scale, bias=bias)
    return original_fn(self, layer, x, bias=bias)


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
