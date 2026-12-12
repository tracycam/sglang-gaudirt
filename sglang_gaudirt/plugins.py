# SPDX-License-Identifier: Apache-2.0
"""Minimal audited `HookRegistry` entries for upstream SGLang non-OOT Triton gaps.

Every hook in this module is strictly gated on `device == "gaudi"` and exists
ONLY because upstream SGLang 1.0+ does not yet expose an OOT platform method
at that call site. Zero Dynamo/FX hacks, zero Synapse/HCL, zero model-name checks.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch

from sglang.srt.plugins.hook_registry import HookRegistry, HookType

logger = logging.getLogger(__name__)

_HOOKS_REGISTERED = False
_SGLANG_DIST_PRIV1_LIB = None


def _is_2d_row_strided(t: torch.Tensor) -> bool:
    if t.is_contiguous():
        return True
    if t.dim() == 2:
        rows, cols = int(t.shape[0]), int(t.shape[1])
        return (cols <= 1 or t.stride(1) == 1) and (rows <= 1 or t.stride(0) >= cols)
    if t.dim() == 3 and int(t.shape[1]) == 1:
        rows, cols = int(t.shape[0]), int(t.shape[2])
        return (cols <= 1 or t.stride(2) == 1) and (rows <= 1 or t.stride(0) >= cols)
    return False


def _register_sglang_dist_privateuse1_ops() -> None:
    """Bind PrivateUse1 kernels for SGLang's distributed custom ops.

    Upstream `direct_register_custom_op` only registers `PrivateUse1` for NPU
    and defaults other platforms to `CUDA`. Binding the exact `GroupCoordinator`
    collective delegates on `PrivateUse1` routes all TP/EP/DP collectives
    directly to `ProcessGroupGaudi` (zero upstream patches, zero overhead).
    """
    global _SGLANG_DIST_PRIV1_LIB
    if _SGLANG_DIST_PRIV1_LIB is not None:
        return

    from sglang.srt.distributed import parallel_state as ps

    def _get_group(group_name: str):
        assert group_name in ps._groups, f"Group {group_name} is not found."
        group = ps._groups[group_name]()
        if group is None:
            raise ValueError(f"Group {group_name} is destroyed.")
        return group

    def _inplace_all_reduce(tensor: torch.Tensor, group_name: str) -> None:
        torch.distributed.all_reduce(tensor, group=_get_group(group_name).device_group)

    def _outplace_all_reduce(
        tensor: torch.Tensor, group_name: str, outplace_all_reduce_method: str
    ) -> torch.Tensor:
        out = tensor.clone()
        torch.distributed.all_reduce(out, group=_get_group(group_name).device_group)
        return out

    def _all_gather_into_tensor(
        output: torch.Tensor, input: torch.Tensor, group_name: str
    ) -> None:
        torch.distributed.all_gather_into_tensor(
            output, input, group=_get_group(group_name).device_group
        )

    def _reduce_scatter_tensor(
        output: torch.Tensor, input: torch.Tensor, group_name: str
    ) -> None:
        torch.distributed.reduce_scatter_tensor(
            output, input, group=_get_group(group_name).device_group
        )

    def _all_to_all_single(
        output: torch.Tensor, input: torch.Tensor, group_name: str
    ) -> None:
        torch.distributed.all_to_all_single(
            output, input, group=_get_group(group_name).device_group
        )

    lib = torch.library.Library("sglang", "IMPL", "PrivateUse1")
    for op_name, fn in (
        ("inplace_all_reduce", _inplace_all_reduce),
        ("outplace_all_reduce", _outplace_all_reduce),
        ("reg_all_gather_into_tensor", _all_gather_into_tensor),
        ("reg_reduce_scatter_tensor", _reduce_scatter_tensor),
        ("reg_all_to_all_single", _all_to_all_single),
    ):
        if hasattr(torch.ops.sglang, op_name):
            try:
                lib.impl(op_name, fn)
            except RuntimeError:
                pass
    _SGLANG_DIST_PRIV1_LIB = lib


def _hook_init_model_parallel_group(original_fn, *args, **kwargs):
    """Disable CUDA PyNccl/CustomAllReduce on `backend='gaudi'` groups so all
    collectives route cleanly through native RDMA `ProcessGroupGaudi`."""
    backend = (
        kwargs.get("backend")
        if "backend" in kwargs
        else (args[2] if len(args) > 2 else None)
    )
    if backend == "gaudi":
        if len(args) <= 3 and kwargs.get("use_pynccl") is None:
            kwargs["use_pynccl"] = False
        if len(args) <= 4 and kwargs.get("use_custom_allreduce") is None:
            kwargs["use_custom_allreduce"] = False
    return original_fn(*args, **kwargs)


def _hook_direct_register_custom_op(
    original_fn,
    op_name: str,
    op_func,
    mutates_args,
    fake_impl=None,
    target_lib=None,
):
    res = original_fn(
        op_name=op_name,
        op_func=op_func,
        mutates_args=mutates_args,
        fake_impl=fake_impl,
        target_lib=target_lib,
    )
    from sglang.srt.utils.common import sglang_lib

    my_lib = target_lib or sglang_lib
    try:
        my_lib.impl(op_name, op_func, "PrivateUse1")
    except RuntimeError:
        pass
    return res


def _hook_support_triton(original_fn, backend: str) -> bool:
    if backend == "gaudi":
        return False
    return original_fn(backend)


def _hook_get_last_loc(
    original_fn,
    req_to_token: torch.Tensor,
    req_pool_indices_tensor: torch.Tensor,
    prefix_lens_tensor: torch.Tensor,
) -> torch.Tensor:
    if req_to_token.device.type == "gaudi":
        from sglang.srt.mem_cache.allocation import get_last_loc_torch

        return get_last_loc_torch(
            req_to_token, req_pool_indices_tensor, prefix_lens_tensor
        )
    return original_fn(req_to_token, req_pool_indices_tensor, prefix_lens_tensor)


def _hook_resolve_decode_backend(original_fn, cuda_graph_runner):
    if cuda_graph_runner.model_runner.device == "gaudi":
        from sglang_gaudirt.graph_runner import GaudiFullGraphBackend

        return GaudiFullGraphBackend(cuda_graph_runner)
    return original_fn(cuda_graph_runner)


def _hook_validate_mamba_extra_buffer(original_fn, self, view, model_arch: str):
    """Allow `MambaRadixCache` `extra_buffer` strategy on `device == 'gaudi'`.

    Upstream `_validate_mamba_extra_buffer` enforces all real structural invariants
    and then checks `is_cuda() or is_musa() or is_npu() or is_hip()`. On Gaudi2,
    `GaudiGDNBackend` implements exact extend/decode/verify checkpoint tracking
    natively in GaudiRT without FLA/Triton.
    """
    if getattr(self, "device", None) != "gaudi":
        return original_fn(self, view, model_arch)

    from sglang.srt.arg_groups.overrides import supports_mamba_cache_extra_buffer

    assert supports_mamba_cache_extra_buffer(
        view, model_arch
    ), f"extra_buffer is not supported for {model_arch}; use no_buffer."
    if view.mamba_radix_cache_strategy == "extra_buffer_lazy":
        assert view.disaggregation_mode == "null", (
            "extra_buffer_lazy unsupported under PD disaggregation; use "
            "--mamba-radix-cache-strategy extra_buffer."
        )
        algo = (view.speculative_algorithm or "").upper()
        assert algo != "DFLASH", (
            f"extra_buffer_lazy unsupported with {view.speculative_algorithm}; "
            "use --mamba-radix-cache-strategy extra_buffer."
        )
    if view.speculative_num_draft_tokens is not None:
        assert view.mamba_track_interval >= view.speculative_num_draft_tokens
    if view.page_size is not None:
        assert view.mamba_track_interval % view.page_size == 0
        assert self.mamba_cache_chunk_size is not None


def _hook_attn_backend_wrapper(original_fn, runner, full_attn_backend):
    if runner.device != "gaudi":
        return original_fn(runner, full_attn_backend)

    from sglang.srt.configs.hybrid_arch import hybrid_gdn_config

    cfg = hybrid_gdn_config(runner.model_config)
    if cfg is not None:
        # MTP/EAGLE draft models for hybrid architectures (e.g. Qwen3_5ForCausalLMMTP)
        # use pure full attention without a MambaPool; route them directly to GaudiAttnBackend.
        if runner.is_draft_worker and getattr(
            runner.req_to_token_pool, "mamba_pool", None
        ) is None:
            return full_attn_backend
        from sglang_gaudirt.hybrid_attn import (
            GaudiGDNBackend,
            GaudiHybridLinearAttnBackend,
        )

        full_layers = (
            [0] if runner.is_draft_worker else list(cfg.full_attention_layer_ids)
        )
        linear_backend = GaudiGDNBackend(runner)
        logger.info(
            "Using GaudiHybridLinearAttnBackend (%d full-attn layers, native GaudiGDNBackend)",
            len(full_layers),
        )
        return GaudiHybridLinearAttnBackend(
            full_attn_backend, linear_backend, full_layers
        )

    return original_fn(runner, full_attn_backend)


def _hook_fused_sigmoid_mul(
    original_fn,
    attn_output: torch.Tensor,
    gate: torch.Tensor,
    inplace: bool = False,
) -> torch.Tensor:
    if attn_output.device.type != "gaudi":
        return original_fn(attn_output, gate, inplace=inplace)

    x_in = attn_output if _is_2d_row_strided(attn_output) else attn_output.contiguous()
    if gate.shape == x_in.shape and _is_2d_row_strided(gate):
        gate_in = gate
    else:
        gate_r = gate.reshape(x_in.shape)
        gate_in = gate_r if _is_2d_row_strided(gate_r) else gate_r.contiguous()
    if inplace and x_in.is_contiguous():
        out = x_in
    else:
        out = torch.empty(x_in.shape, dtype=x_in.dtype, device=x_in.device)
    torch.ops.gaudi.gated_mul_add_out(x_in, gate_in, out, None, True, False)
    if inplace and out.data_ptr() != attn_output.data_ptr():
        attn_output.copy_(out)
        return attn_output
    return out


def _hook_fused_qkvzba_split_contiguous(
    original_fn,
    mixed_qkvz: torch.Tensor,
    mixed_ba: torch.Tensor,
    num_heads_qk: int,
    num_heads_v: int,
    head_qk: int,
    head_v: int,
):
    if mixed_qkvz.device.type != "gaudi":
        return original_fn(
            mixed_qkvz, mixed_ba, num_heads_qk, num_heads_v, head_qk, head_v
        )
    # Contiguous layout (Qwen3.5): mixed_qkvz = [all_q | all_k | all_v | all_z],
    # mixed_ba = [all_b | all_a]. Pure zero-copy strided views consumed natively by
    # GaudiRT TPC TensorDesc strides (zero EDMA copies on mixed_qkv, b, a).
    T = int(mixed_qkvz.shape[0])
    qkv_dim = num_heads_qk * head_qk * 2 + num_heads_v * head_v
    z_dim = num_heads_v * head_v
    mixed_qkv, z_flat = torch.split(mixed_qkvz, [qkv_dim, z_dim], dim=-1)
    b, a = torch.split(mixed_ba, [num_heads_v, num_heads_v], dim=-1)
    return (
        mixed_qkv,
        z_flat.view(T, num_heads_v, head_v),
        b,
        a,
    )


def _hook_fused_qkvzba_split_interleaved(
    original_fn,
    mixed_qkvz: torch.Tensor,
    mixed_ba: torch.Tensor,
    num_heads_qk: int,
    num_heads_v: int,
    head_qk: int,
    head_v: int,
):
    if mixed_qkvz.device.type != "gaudi":
        return original_fn(
            mixed_qkvz, mixed_ba, num_heads_qk, num_heads_v, head_qk, head_v
        )
    # Interleaved group layout (Qwen3-Next): [T, H_qk, 2*D_qk + 2*(H_v/H_qk)*D_v].
    T = int(mixed_qkvz.shape[0])
    v_per_g = num_heads_v // num_heads_qk
    grp = mixed_qkvz.view(T, num_heads_qk, 2 * head_qk + 2 * v_per_g * head_v)
    q, k, v, z = torch.split(
        grp, [head_qk, head_qk, v_per_g * head_v, v_per_g * head_v], dim=-1
    )
    mixed_qkv = torch.cat(
        [q.reshape(T, -1), k.reshape(T, -1), v.reshape(T, -1)], dim=-1
    ).contiguous()
    z_out = z.contiguous().view(T, num_heads_v, head_v)
    ba_grp = mixed_ba.view(T, num_heads_qk, 2 * v_per_g)
    b_g, a_g = torch.split(ba_grp, [v_per_g, v_per_g], dim=-1)
    return mixed_qkv, z_out, b_g.reshape(T, num_heads_v).contiguous(), a_g.reshape(T, num_heads_v).contiguous()


def _gaudi_rms_norm_gated(
    x: torch.Tensor,
    z: Optional[torch.Tensor],
    weight: torch.Tensor,
    eps: float,
    activation: str,
    norm_before_gate: bool,
) -> torch.Tensor:
    orig_shape = x.shape
    x_in = x if _is_2d_row_strided(x) else x.contiguous()
    w_c = weight if weight.is_contiguous() else weight.contiguous()
    if z is None:
        out = torch.empty(x_in.shape, dtype=x_in.dtype, device=x_in.device)
        if w_c.dtype != x_in.dtype:
            w_c = w_c.to(x_in.dtype)
        torch.ops.gaudi.rms_norm_out(x_in, w_c, out, float(eps), 0.0)
        return out.view(orig_shape)

    z_in = z if _is_2d_row_strided(z) else z.contiguous()
    if z_in.dtype != x_in.dtype:
        z_in = z_in.to(x_in.dtype)
    out = torch.empty(x_in.shape, dtype=x_in.dtype, device=x_in.device)
    sigmoid_gate = activation == "sigmoid"
    torch.ops.gaudi.rms_norm_gated_out(
        x_in, z_in, w_c, out, float(eps), sigmoid_gate, bool(norm_before_gate)
    )
    return out.view(orig_shape)


def _hook_fla_rmsnorm_gated_forward(original_fn, self, x: torch.Tensor, z=None):
    if x.device.type == "gaudi" and self.group_size is None and self.bias is None:
        return _gaudi_rms_norm_gated(
            x,
            z,
            self.weight,
            float(self.eps),
            str(getattr(self, "activation", "swish")),
            bool(getattr(self, "norm_before_gate", True)),
        )
    return original_fn(self, x, z=z)


def _hook_fla_fused_rmsnorm_gated_forward(
    original_fn,
    self,
    x: torch.Tensor,
    g: torch.Tensor,
    residual=None,
    prenorm: bool = False,
    residual_in_fp32: bool = False,
):
    if (
        x.device.type == "gaudi"
        and residual is None
        and not prenorm
        and self.weight is not None
        and self.bias is None
    ):
        return _gaudi_rms_norm_gated(
            x,
            g,
            self.weight,
            float(self.eps),
            str(getattr(self, "activation", "swish")),
            True,
        )
    return original_fn(
        self,
        x,
        g,
        residual=residual,
        prenorm=prenorm,
        residual_in_fp32=residual_in_fp32,
    )


def register_gaudi_hooks() -> None:
    """Register the minimal audited `HookRegistry` entries for Gaudi2."""
    global _HOOKS_REGISTERED
    if _HOOKS_REGISTERED:
        return

    HookRegistry.register(
        "sglang.srt.distributed.parallel_state.init_model_parallel_group",
        _hook_init_model_parallel_group,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.utils.common.direct_register_custom_op",
        _hook_direct_register_custom_op,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.utils.common.support_triton",
        _hook_support_triton,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.mem_cache.allocation.get_last_loc",
        _hook_get_last_loc,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.model_executor.runner_backend.utils.resolve_decode_backend",
        _hook_resolve_decode_backend,
        HookType.AROUND,
    )
    from sglang.srt.server_args import ServerArgs

    if hasattr(ServerArgs, "_validate_mamba_extra_buffer"):
        HookRegistry.register(
            "sglang.srt.server_args.ServerArgs._validate_mamba_extra_buffer",
            _hook_validate_mamba_extra_buffer,
            HookType.AROUND,
        )
    HookRegistry.register(
        "sglang.srt.layers.attention.attention_registry.attn_backend_wrapper",
        _hook_attn_backend_wrapper,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.kernels.ops.elementwise.elementwise.fused_sigmoid_mul",
        _hook_fused_sigmoid_mul,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.kernels.ops.attention.triton_gdn_fused_proj.fused_qkvzba_split_reshape_cat_contiguous",
        _hook_fused_qkvzba_split_contiguous,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.kernels.ops.attention.triton_gdn_fused_proj.fused_qkvzba_split_reshape_cat",
        _hook_fused_qkvzba_split_interleaved,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.kernels.ops.attention.fla.layernorm_gated.RMSNorm.forward",
        _hook_fla_rmsnorm_gated_forward,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.kernels.ops.attention.fla.fused_norm_gate.FusedRMSNormGated.forward",
        _hook_fla_fused_rmsnorm_gated_forward,
        HookType.AROUND,
    )
    from sglang_gaudirt.speculative import register_gaudi_speculative_hooks

    register_gaudi_speculative_hooks()
    _HOOKS_REGISTERED = True
    logger.debug("Registered audited Gaudi HookRegistry entries")
