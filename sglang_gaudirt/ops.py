# SPDX-License-Identifier: Apache-2.0
"""Official `MultiPlatformOp` OOT registrations for Gaudi2 (`torch.ops.gaudi.*`)."""

from __future__ import annotations

import logging
from typing import Optional, Tuple, Union

import torch
import torch.nn.functional as F

from sglang.srt.layers.utils.multi_platform import MultiPlatformOp

logger = logging.getLogger(__name__)

_OPS_REGISTERED = False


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


def _as_3d_tok_strided(t: torch.Tensor, num_tokens: int, head_size: int) -> torch.Tensor:
    if t.dim() == 3 and int(t.shape[0]) == num_tokens and int(t.shape[2]) == head_size:
        t3 = t
    elif t.dim() == 2 and int(t.shape[0]) == num_tokens and (
        t.is_contiguous() or (int(t.shape[1]) <= 1 or t.stride(1) == 1)
    ):
        t3 = t.view(num_tokens, -1, head_size)
    else:
        return t.contiguous().view(num_tokens, -1, head_size)
    if t3.is_contiguous():
        return t3
    H = int(t3.shape[1])
    if (
        (head_size <= 1 or t3.stride(2) == 1)
        and (H <= 1 or t3.stride(1) == head_size)
        and (num_tokens <= 1 or t3.stride(0) >= H * head_size)
    ):
        return t3
    return t3.contiguous()


def _rms_norm_gaudi(
    self,
    x: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
    post_residual_addition: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    if x.numel() == 0:
        if residual is not None:
            if post_residual_addition is not None:
                residual = residual + post_residual_addition
            return x, residual
        return x

    if (
        self.variance_size_override is not None
        or self.cast_x_before_out_mul
        or self.fp32_residual
        or self.override_orig_dtype is not None
        or x.dtype != torch.bfloat16
        or self.weight.dtype != torch.bfloat16
    ):
        return self.forward_native(x, residual, post_residual_addition)

    w = self.weight.data
    if not w.is_contiguous():
        w = w.contiguous()

    if residual is not None:
        if not x.is_contiguous():
            x = x.contiguous()
        if post_residual_addition is not None:
            residual = residual + post_residual_addition
        if residual.dtype != torch.bfloat16:
            return self.forward_native(x, residual, None)
        if not residual.is_contiguous():
            residual = residual.contiguous()
        res_out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        norm_out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        torch.ops.gaudi.fused_add_rms_norm_out(
            x, residual, w, res_out, norm_out, float(self.variance_epsilon), 0.0
        )
        return norm_out, res_out

    if not _is_2d_row_strided(x):
        x = x.contiguous()
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    torch.ops.gaudi.rms_norm_out(x, w, out, float(self.variance_epsilon), 0.0)
    return out


def _gemma_rms_norm_gaudi(
    self,
    x: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
    post_residual_addition: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    if x.numel() == 0:
        if residual is not None:
            if post_residual_addition is not None:
                residual = residual + post_residual_addition
            return x, residual
        return x

    if x.dtype != torch.bfloat16 or self.weight.dtype != torch.bfloat16:
        return self.forward_native(x, residual, post_residual_addition)

    w = self.weight.data
    if not w.is_contiguous():
        w = w.contiguous()

    # GaudiRT natively fuses (1.0 + weight) via weight_offset=1.0 in the VLIW kernel.
    if residual is not None:
        if not x.is_contiguous():
            x = x.contiguous()
        if post_residual_addition is not None:
            residual = residual + post_residual_addition
        if residual.dtype != torch.bfloat16:
            return self.forward_native(x, residual, None)
        if not residual.is_contiguous():
            residual = residual.contiguous()
        res_out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        norm_out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        torch.ops.gaudi.fused_add_rms_norm_out(
            x, residual, w, res_out, norm_out, float(self.variance_epsilon), 1.0
        )
        return norm_out, res_out

    if not _is_2d_row_strided(x):
        x = x.contiguous()
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    torch.ops.gaudi.rms_norm_out(x, w, out, float(self.variance_epsilon), 1.0)
    return out


def _silu_and_mul_gaudi(self, x: torch.Tensor) -> torch.Tensor:
    if x.numel() == 0:
        return x.new_empty((*x.shape[:-1], x.shape[-1] // 2))
    if not x.is_contiguous():
        x = x.contiguous()
    out = torch.empty(
        (*x.shape[:-1], x.shape[-1] // 2), dtype=x.dtype, device=x.device
    )
    return torch.ops.gaudi.swiglu_out(x, out)


def _gelu_and_mul_gaudi(self, x: torch.Tensor) -> torch.Tensor:
    return self.forward_native(x)


# Per-device zero-sync MRoPE uniformity cache populated once per forward pass
# from ForwardBatch host metadata in AttentionBackend.init_forward_metadata*().
# Avoids any device-to-host `.item()` sync across all full-attention layers.
_MROPE_UNIFORM_HINT: dict[int, tuple[int, int, bool]] = {}


def note_forward_batch_mrope(forward_batch) -> None:
    """Record whether `forward_batch.mrope_positions` has identical 3 axes using host metadata only."""
    mrope_pos = getattr(forward_batch, "mrope_positions", None)
    if mrope_pos is None or mrope_pos.ndim != 2 or mrope_pos.shape[0] != 3:
        return
    dev_idx = mrope_pos.device.index if mrope_pos.device.index is not None else 0
    mm_list = getattr(forward_batch, "mm_inputs", None)
    is_uniform = True
    if mm_list:
        fmode = getattr(forward_batch, "forward_mode", None)
        is_dec = bool(fmode is not None and fmode.is_decode_or_idle())
        seq_cpu = getattr(forward_batch, "seq_lens_cpu", None)
        for i, m in enumerate(mm_list):
            if m is None:
                continue
            mp = getattr(m, "mrope_positions", None)
            if mp is None:
                continue
            if is_dec and seq_cpu is not None and i < int(seq_cpu.numel()):
                if int(mp.shape[1]) < int(seq_cpu[i].item()):
                    continue  # Standard scalar delta repeat across 3 axes.
            is_uniform = False
            break
    _MROPE_UNIFORM_HINT[dev_idx] = (
        int(mrope_pos.data_ptr()),
        int(mrope_pos.numel()),
        is_uniform,
    )


def _rotary_embedding_gaudi(
    self,
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    offsets: Optional[torch.Tensor] = None,
    fused_set_kv_buffer_arg=None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    orig_pos = positions
    if offsets is not None:
        positions = positions + offsets

    # Ensure cos_sin_cache lives on the active Gaudi device before ANY path.
    cos_sin = self.cos_sin_cache
    if cos_sin.device != query.device or cos_sin.dtype != torch.bfloat16:
        cos_sin = cos_sin.to(device=query.device, dtype=torch.bfloat16).contiguous()
        self.cos_sin_cache = cos_sin
    elif not cos_sin.is_contiguous():
        cos_sin = cos_sin.contiguous()
        self.cos_sin_cache = cos_sin

    # Collapse uniform 3-axis MRoPE positions [3, T] (all text prefills and standard
    # decode steps) to 1D [T] with ZERO device-to-host sync using the host-side
    # ForwardBatch hint; true multimodal image/video prefills run exact forward_native.
    eff_pos = positions
    if eff_pos.ndim == 2 and eff_pos.shape[0] == 3:
        if torch.gaudi.is_capturing():
            eff_pos = eff_pos[0]
        else:
            dev_idx = orig_pos.device.index if orig_pos.device.index is not None else 0
            hint = _MROPE_UNIFORM_HINT.get(dev_idx)
            if (
                hint is not None
                and hint[0] == int(orig_pos.data_ptr())
                and hint[1] == int(orig_pos.numel())
                and hint[2]
            ):
                eff_pos = eff_pos[0]

    if (
        fused_set_kv_buffer_arg is not None
        or eff_pos.ndim != 1
        or query.dtype != torch.bfloat16
        or key.dtype != torch.bfloat16
        or self.rotary_dim <= 0
        or (self.rotary_dim % 2) != 0
    ):
        return self.forward_native(positions, query, key)

    q_orig_shape = query.shape
    k_orig_shape = key.shape
    num_tokens = int(eff_pos.numel())
    if num_tokens == 0:
        return query, key

    head_size = int(self.head_size)
    q_3d = _as_3d_tok_strided(query, num_tokens, head_size)
    k_3d = _as_3d_tok_strided(key, num_tokens, head_size)
    pos_i32 = (
        eff_pos.contiguous()
        if eff_pos.dtype == torch.int32
        else eff_pos.to(torch.int32).contiguous()
    )

    q_out = torch.empty(q_3d.shape, dtype=q_3d.dtype, device=q_3d.device)
    k_out = torch.empty(k_3d.shape, dtype=k_3d.dtype, device=k_3d.device)
    torch.ops.gaudi.rotary_pos_out(
        q_3d, k_3d, pos_i32, cos_sin, q_out, k_out, bool(self.is_neox_style)
    )
    return q_out.view(q_orig_shape), k_out.view(k_orig_shape)


def _topk_gaudi(
    self,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    *,
    num_token_non_padded=None,
    expert_location_dispatch_info=None,
    dynamic_expert_bias=None,
    router_logits_partials=None,
):
    """Native 0-LUT VPU TopK router on Gaudi2 (`torch.ops.gaudi.moe_router_topk_out`)."""
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    cfg = self.topk_config
    scoring = str(cfg.scoring_func or "softmax").lower()
    # SGLang owns group selection, custom policies, shared slots and expert
    # remapping. Dispatch by semantics before launching any fused operation.
    if router_logits_partials is not None:
        raise NotImplementedError("Partial router logits require the ROCm reduction")
    if dynamic_expert_bias is not None and scoring != "sigmoid":
        raise ValueError("Per-token expert bias requires sigmoid routing")
    num_token_non_padded, dispatch = self._resolve_routing_inputs(
        num_token_non_padded, expert_location_dispatch_info
    )
    if (
        cfg.use_grouped_topk
        or cfg.custom_routing_function is not None
        or cfg.num_shared_topk_slots
        or dispatch is not None
        or dynamic_expert_bias is not None
    ):
        return self.forward_native(
            hidden_states, router_logits,
            num_token_non_padded=num_token_non_padded,
            expert_location_dispatch_info=dispatch,
            dynamic_expert_bias=dynamic_expert_bias,
        )
    if scoring not in ("softmax", "sigmoid", "sqrtsoftplus", "sqrt_softplus"):
        raise ValueError(f"Unsupported Gaudi router scoring function {scoring!r}")
    if router_logits.dim() != 2 or router_logits.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("Gaudi router logits must be a BF16 or FP32 matrix")

    T = int(router_logits.shape[0])
    K = int(cfg.top_k)
    dev = router_logits.device
    logits_c = router_logits if router_logits.is_contiguous() else router_logits.contiguous()
    cb = cfg.correction_bias
    if cb is not None:
        cb = cb if (cb.device == dev and cb.dtype == torch.float32 and cb.is_contiguous()) else cb.to(device=dev, dtype=torch.float32).contiguous()

    routed_scale = (
        float(cfg.routed_scaling_factor)
        if (
            cfg.apply_routed_scaling_factor_on_output
            and cfg.routed_scaling_factor is not None
        )
        else 1.0
    )

    out_w = torch.empty((T, K), dtype=torch.float32, device=dev)
    out_ids = torch.empty((T, K), dtype=torch.int32, device=dev)
    torch.ops.gaudi.moe_router_topk_out(
        logits_c, out_w, out_ids, K, cb, scoring, bool(cfg.renormalize), routed_scale
    )
    if num_token_non_padded is not None:
        rows = torch.arange(T, device=dev, dtype=num_token_non_padded.dtype)
        padding = (rows >= num_token_non_padded).unsqueeze(1)
        out_ids.masked_fill_(padding, -1)
        out_w.masked_fill_(padding, 0.0)
    out = StandardTopKOutput(
        topk_weights=out_w, topk_ids=out_ids, router_logits=router_logits
    )
    return self._apply_waterfill(out, T)


def _unquantized_moe_gaudi(self, layer: torch.nn.Module, dispatch_output):
    """Native BF16 FusedMoE execution on Gaudi2 via `torch.ops.gaudi.moe_routed_experts_out`."""
    from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput
    from sglang_gaudirt.quantization import map_sglang_moe_act

    x = dispatch_output.hidden_states
    topk_output = dispatch_output.topk_output
    topk_weights = topk_output.topk_weights
    topk_ids = topk_output.topk_ids
    if x.numel() == 0:
        return StandardCombineInput(hidden_states=torch.empty_like(x))

    cfg = getattr(layer, "moe_runner_config", None)
    is_gated = bool(getattr(cfg, "is_gated", True)) if cfg is not None else True
    with_bias = bool(getattr(layer, "with_bias", False))

    # Fast native GaudiRT MoE path (zero Python loop, zero host sync, 100% Graph-capturable).
    if is_gated and not with_bias and x.dtype == torch.bfloat16:
        if not getattr(layer, "_gaudi_moe_transposed", False):
            # Transpose weights ONCE in-place to GaudiRT canonical FCD-first layouts:
            #   w13: [E, 2*I, H] -> [E, H, 2*I],  w2: [E, H, I] -> [E, I, H]
            dev = layer.w13_weight.device
            w13_t = layer.w13_weight.data.cpu().transpose(1, 2).contiguous().to(dev)
            w2_t = layer.w2_weight.data.cpu().transpose(1, 2).contiguous().to(dev)
            layer.w13_weight = torch.nn.Parameter(w13_t, requires_grad=False)
            layer.w2_weight = torch.nn.Parameter(w2_t, requires_grad=False)
            layer._gaudi_moe_transposed = True

        x_in = x if x.is_contiguous() else x.contiguous()
        ids_i32 = (
            topk_ids
            if (topk_ids.dtype == torch.int32 and topk_ids.is_contiguous())
            else topk_ids.to(torch.int32).contiguous()
        )
        w_f32 = (
            topk_weights
            if (topk_weights.dtype == torch.float32 and topk_weights.is_contiguous())
            else topk_weights.to(torch.float32).contiguous()
        )
        if cfg is not None and getattr(cfg, "apply_router_weight_on_input", False):
            if int(ids_i32.shape[1]) != 1:
                raise NotImplementedError(
                    "apply_router_weight_on_input is only supported for top_k == 1"
                )
            x_in = (x_in * w_f32.to(x_in.dtype)).contiguous()
            w_f32 = torch.ones_like(w_f32)

        act_mode = map_sglang_moe_act(
            getattr(cfg, "activation", "silu") if cfg is not None else "silu"
        )
        clamp_limit = float(
            (
                getattr(cfg, "gemm1_clamp_limit", None)
                or getattr(cfg, "swiglu_limit", None)
                or 0.0
            )
            if cfg is not None
            else 0.0
        )
        num_local = int(layer.w13_weight.shape[0])
        num_global = max(int(getattr(layer, "num_experts", num_local)), num_local)
        out = torch.empty(x_in.shape, dtype=torch.bfloat16, device=x_in.device)
        torch.ops.gaudi.moe_routed_experts_out(
            x_in,
            ids_i32,
            w_f32,
            layer.w13_weight,
            layer.w2_weight,
            out,
            None,
            None,
            None,
            num_global,
            0,  # StandardDispatcher already remapped EP expert IDs to [0..num_local-1] / -1
            num_local,
            "bf16",
            act_mode,
            "auto",
            0,
            clamp_limit,
        )
        return StandardCombineInput(hidden_states=out)

    # General ATen fallback for biased / non-gated MoE layers.
    num_tokens = x.shape[0]
    top_k = topk_ids.shape[1]
    w13 = layer.w13_weight
    w2 = layer.w2_weight
    num_local_experts = w13.shape[0]
    inter_size = w2.shape[2]

    out = torch.zeros_like(x)
    flat_ids = topk_ids.reshape(-1)
    flat_weights = topk_weights.reshape(-1).to(x.dtype)
    tok_indices = (
        torch.arange(num_tokens, device=x.device, dtype=torch.int64)
        .unsqueeze(1)
        .expand(num_tokens, top_k)
        .reshape(-1)
    )
    for e_idx in range(num_local_experts):
        mask = flat_ids == e_idx
        sel = torch.nonzero(mask).reshape(-1)
        if sel.numel() == 0:
            continue
        t_idx = tok_indices[sel]
        x_e = x[t_idx]
        gu = F.linear(x_e, w13[e_idx])
        if gu.shape[-1] == 2 * inter_size:
            act = torch.empty(
                (gu.shape[0], inter_size), dtype=gu.dtype, device=gu.device
            )
            torch.ops.gaudi.swiglu_out(gu.contiguous(), act)
        else:
            act = F.silu(gu)
        y_e = F.linear(act, w2[e_idx]) * flat_weights[sel].unsqueeze(-1)
        out[t_idx] = out[t_idx] + y_e

    return StandardCombineInput(hidden_states=out)


def _mhc_mix_stats_gaudi(self, hc, x: torch.Tensor):
    cfg = hc.cfg
    T = int(x.shape[0])
    M = int(cfg.mult)
    dev = x.device
    if T == 0:
        return (
            torch.empty((0, M), dtype=torch.float32, device=dev),
            torch.empty((0, M), dtype=torch.float32, device=dev),
            torch.empty((0, M, M), dtype=torch.float32, device=dev),
        )
    out_pre = torch.empty((T, M), dtype=torch.float32, device=dev)
    out_post = torch.empty((T, M), dtype=torch.float32, device=dev)
    out_comb = torch.empty((T, M, M), dtype=torch.float32, device=dev)
    torch.ops.gaudi.stream_mix_stats_out(
        x,
        hc.fn,
        hc.scale,
        hc.base,
        out_pre,
        out_post,
        out_comb,
        int(cfg.sinkhorn_iters),
        float(cfg.rms_eps),
        float(cfg.eps),
    )
    return out_pre, out_post, out_comb


def _mhc_combine_gaudi(
    self, x_flat: torch.Tensor, apply_pre: torch.Tensor
) -> torch.Tensor:
    T = int(apply_pre.shape[0])
    M = int(apply_pre.shape[1])
    H = int(x_flat.shape[-1]) // M if x_flat.dim() == 2 else int(x_flat.shape[-1])
    if T == 0:
        return x_flat.new_empty((0, H))
    out = x_flat.new_empty((T, H))
    return torch.ops.gaudi.stream_mix_combine_out(x_flat, apply_pre, out)


def _mhc_post_gaudi(
    self,
    y: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb: torch.Tensor,
) -> torch.Tensor:
    if residual.shape[0] == 0:
        return torch.empty_like(residual)
    return torch.ops.gaudi.stream_mix_post_out(
        y, residual, post_mix, comb, torch.empty_like(residual)
    )


def _silu_and_mul_clamp_gaudi(
    self,
    input: torch.Tensor,
    output: torch.Tensor,
    swiglu_limit: float,
) -> None:
    if input.numel() == 0:
        return
    if (
        input.dtype == torch.bfloat16
        and output.dtype == torch.bfloat16
        and output.is_contiguous()
    ):
        x_c = input if input.is_contiguous() else input.contiguous()
        torch.ops.gaudi.swiglu_out(x_c, output, float(swiglu_limit))
        return
    x_c = (
        input
        if (input.dtype == torch.bfloat16 and input.is_contiguous())
        else input.to(torch.bfloat16).contiguous()
    )
    tmp = torch.empty(
        (*x_c.shape[:-1], x_c.shape[-1] // 2),
        dtype=torch.bfloat16,
        device=x_c.device,
    )
    torch.ops.gaudi.swiglu_out(x_c, tmp, float(swiglu_limit))
    output.copy_(tmp if output.dtype == torch.bfloat16 else tmp.to(output.dtype))


def _engram_gate_gaudi(
    self,
    x: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    clamp_value: float,
    input_ids: Optional[torch.Tensor] = None,
    image_token_id: Optional[int] = None,
) -> torch.Tensor:
    if x.shape[0] == 0:
        return torch.empty_like(x)
    orig_dtype = x.dtype
    x_c = (
        x
        if (x.dtype == torch.bfloat16 and x.is_contiguous())
        else x.to(torch.bfloat16).contiguous()
    )
    kv_c = (
        kv
        if (kv.dtype == torch.bfloat16 and kv.is_contiguous())
        else kv.to(torch.bfloat16).contiguous()
    )
    qw_c = (
        q_weight
        if (q_weight.dtype == torch.bfloat16 and q_weight.is_contiguous())
        else q_weight.to(torch.bfloat16).contiguous()
    )
    kw_c = (
        k_weight
        if (k_weight.dtype == torch.bfloat16 and k_weight.is_contiguous())
        else k_weight.to(torch.bfloat16).contiguous()
    )
    mask_ids = None
    skip_id = -1
    if input_ids is not None and image_token_id is not None:
        mask_ids = (
            input_ids
            if (
                input_ids.is_contiguous()
                and input_ids.dtype in (torch.int32, torch.int64)
            )
            else input_ids.to(torch.int32).contiguous()
        )
        skip_id = int(image_token_id)
    out = torch.empty(x_c.shape, dtype=torch.bfloat16, device=x_c.device)
    torch.ops.gaudi.gated_norm_residual_out(
        x_c,
        kv_c,
        qw_c,
        kw_c,
        out,
        mask_ids,
        float(eps),
        float(clamp_value),
        skip_id,
    )
    return out if orig_dtype == torch.bfloat16 else out.to(orig_dtype)


def _u64_to_i64(addr: Optional[int]) -> Optional[int]:
    if addr is None:
        return None
    v = int(addr)
    return v - (1 << 64) if v >= (1 << 63) else v


def _dsv4_rope_tail_gaudi(
    self,
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
    positions: Optional[torch.Tensor] = None,
    inverse: bool = False,
    inplace: bool = False,
) -> torch.Tensor:
    """Apply (inverse) tail-slice RoPE via native `rotary_pos_tail_out`."""
    if x.numel() == 0:
        return x if inplace else x.clone()
    if x.dim() not in (2, 3):
        return self.forward_native(x, freqs_cis, positions, inverse, inplace)
    orig_dtype = x.dtype
    was_contig_bf16 = x.dtype == torch.bfloat16 and x.is_contiguous()
    x_c = x if was_contig_bf16 else x.to(torch.bfloat16).contiguous()
    out = x_c if (inplace and was_contig_bf16) else torch.empty_like(x_c)
    freqs_c = freqs_cis if freqs_cis.is_contiguous() else freqs_cis.contiguous()
    if freqs_c.device != x_c.device:
        freqs_c = freqs_c.to(x_c.device)
    if positions is None:
        pos_c = torch.arange(x_c.shape[0], dtype=torch.int32, device=x_c.device)
    elif positions.is_contiguous() and positions.dtype in (torch.int32, torch.int64):
        pos_c = positions
    else:
        pos_c = positions.to(torch.int32).contiguous()
    torch.ops.gaudi.rotary_pos_tail_out(x_c, freqs_c, pos_c, out, bool(inverse))
    res = out if orig_dtype == torch.bfloat16 else out.to(orig_dtype)
    if inplace and not was_contig_bf16:
        x.copy_(res)
        return x
    return res


def _engram_gather_gaudi(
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
    mxfp4: bool = False,
) -> torch.Tensor:
    """Gather OCP E4M3FN + UE8M0 rows (from HBM or Host PMMU) into BF16 `out`."""
    if mxfp4:
        raise NotImplementedError(
            "Gaudi Engram gather supports E4M3FN + UE8M0 tables only"
        )
    idx_c = (
        indices
        if (indices.is_contiguous() and indices.dtype in (torch.int32, torch.int64))
        else indices.to(torch.int64).contiguous()
    )
    w_t = None if weight_dev_addr is not None else weight
    s_t = None if scale_dev_addr is not None else scale
    return torch.ops.gaudi.quantized_embedding_gather_out(
        w_t,
        s_t,
        idx_c,
        out,
        int(num_rows),
        int(dim),
        int(row_lo),
        "fp8_e4m3fn_ue8m0",
        int(block_size),
        _u64_to_i64(weight_dev_addr),
        _u64_to_i64(scale_dev_addr),
    )


def _index_score_reduce_gaudi(
    self, scores: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    if (
        scores.device.type == "gaudi"
        and scores.ndim == 3
        and scores.dtype == torch.bfloat16
        and weights.dtype in (torch.bfloat16, torch.float32)
        and 1 <= scores.shape[1] <= 128
        and scores.shape[0] > 0
        and scores.shape[2] > 0
    ):
        s_c = scores if scores.is_contiguous() else scores.contiguous()
        w_c = weights if weights.is_contiguous() else weights.contiguous()
        out = torch.empty(
            (s_c.shape[0], s_c.shape[2]), device=s_c.device, dtype=torch.float32
        )
        return torch.ops.gaudi.weighted_relu_reduce_out(s_c, w_c, out)
    return self.forward_native(scores, weights)


def _dynamic_slice_copy_gaudi(self, dst, src, dim, offset, sz, offset_src):
    assert dim == 0, "Only dim=0 supported"
    assert src.shape[1:] == dst.shape[1:], "src and dst must have same trailing shape"
    if dst.shape[0] == 0 or src.shape[0] == 0:
        return dst

    # Static host-int path -> single EDMA slice copy (zero scalar buffer overhead).
    if not isinstance(offset, torch.Tensor) and not isinstance(sz, torch.Tensor):
        return self.forward_native(dst, src, dim, offset, sz, offset_src)

    # Device-scalar path -> single 24-core 256B-SIMD `slice_copy_dynamic_` launch (0 sync, 0 temp).
    dev = dst.device

    def _to_dev_scalar(val):
        if isinstance(val, torch.Tensor):
            t = val if val.device == dev else val.to(device=dev)
            if t.dtype not in (torch.int32, torch.int64):
                t = t.to(torch.int64)
            return t.reshape(1).contiguous()
        return torch.tensor([int(val)], device=dev, dtype=torch.int64)

    off_t = _to_dev_scalar(offset)
    sz_t = _to_dev_scalar(sz)
    src_c = src if src.is_contiguous() else src.contiguous()
    if dst.is_contiguous():
        return torch.ops.gaudi.slice_copy_dynamic_(
            dst, src_c, off_t, sz_t, bool(offset_src)
        )
    dst_c = dst.contiguous()
    torch.ops.gaudi.slice_copy_dynamic_(dst_c, src_c, off_t, sz_t, bool(offset_src))
    dst.copy_(dst_c)
    return dst


def _create_gaudi_dsv4_backend(runner):
    from sglang_gaudirt.compressed_attention import GaudiCompressedAttnBackend

    return GaudiCompressedAttnBackend(runner)


def register_gaudi_ops() -> None:
    """Register all Gaudi2 `MultiPlatformOp`, `BaseFusedOp`, and OOT attention forwards."""
    global _OPS_REGISTERED
    if _OPS_REGISTERED:
        return

    from sglang.kernels.fused_op import BaseFusedOp
    from sglang.kernels.ops.activation.silu_and_mul_clamp import SiluAndMulClamp
    from sglang.kernels.ops.attention.dsv4.index_score_reduce import IndexScoreReduceOp
    from sglang.kernels.ops.attention.dsv4.norm_rope import DSV4RopeTail
    from sglang.kernels.ops.attention.fla.layernorm_gated import RMSNorm as GatedRMSNorm
    from sglang_gaudirt.plugins import _fla_rmsnorm_gated_forward
    from sglang.srt.layers.activation import GeluAndMul, SiluAndMul
    from sglang.srt.layers.attention.attention_registry import (
        register_oot_attention_backend,
    )
    from sglang.srt.layers.dp_attention import DynamicSliceCopy
    from sglang.srt.layers.engram import EngramGather, EngramGate
    from sglang.srt.layers.layernorm import GemmaRMSNorm, RMSNorm
    from sglang.srt.layers.moe.topk import TopK
    from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
    from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
    from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding
    from sglang.srt.models.deepseek_v4_mhc import MhcCombine, MhcMixStats, MhcPost

    register_oot_attention_backend("dsv4", _create_gaudi_dsv4_backend, "gaudi")

    BaseFusedOp.register_oot_forward(GatedRMSNorm, _fla_rmsnorm_gated_forward, "gaudi")
    BaseFusedOp.register_oot_forward(SiluAndMulClamp, _silu_and_mul_clamp_gaudi, "gaudi")
    BaseFusedOp.register_oot_forward(DSV4RopeTail, _dsv4_rope_tail_gaudi, "gaudi")
    BaseFusedOp.register_oot_forward(
        IndexScoreReduceOp, _index_score_reduce_gaudi, "gaudi"
    )
    BaseFusedOp.register_oot_forward(MhcMixStats, _mhc_mix_stats_gaudi, "gaudi")
    BaseFusedOp.register_oot_forward(MhcCombine, _mhc_combine_gaudi, "gaudi")
    BaseFusedOp.register_oot_forward(MhcPost, _mhc_post_gaudi, "gaudi")
    BaseFusedOp.register_oot_forward(EngramGather, _engram_gather_gaudi, "gaudi")
    BaseFusedOp.register_oot_forward(EngramGate, _engram_gate_gaudi, "gaudi")
    BaseFusedOp.register_oot_forward(
        DynamicSliceCopy, _dynamic_slice_copy_gaudi, "gaudi"
    )

    MultiPlatformOp.register_oot_forward(RMSNorm, _rms_norm_gaudi, "gaudi")
    MultiPlatformOp.register_oot_forward(GemmaRMSNorm, _gemma_rms_norm_gaudi, "gaudi")
    MultiPlatformOp.register_oot_forward(SiluAndMul, _silu_and_mul_gaudi, "gaudi")
    MultiPlatformOp.register_oot_forward(GeluAndMul, _gelu_and_mul_gaudi, "gaudi")
    MultiPlatformOp.register_oot_forward(
        RotaryEmbedding, _rotary_embedding_gaudi, "gaudi"
    )
    MultiPlatformOp.register_oot_forward(
        MRotaryEmbedding, _rotary_embedding_gaudi, "gaudi"
    )
    MultiPlatformOp.register_oot_forward(TopK, _topk_gaudi, "gaudi")
    MultiPlatformOp.register_oot_forward(
        UnquantizedFusedMoEMethod, _unquantized_moe_gaudi, "gaudi"
    )
    _OPS_REGISTERED = True
    logger.debug("Registered Gaudi MultiPlatformOp, BaseFusedOp, and OOT attention forwards")
