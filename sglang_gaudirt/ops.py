"""Official BaseFusedOp OOT registrations and collective op bindings for GaudiRT."""

from __future__ import annotations

import gaudirt
import torch

_OPS_REGISTERED = False
_COLLECTIVE_OPS_REGISTERED = False

_GATE_ACTIVATION_MODES = {
    "silu": 0,
    "swish": 0,
    "sigmoid": 1,
}


def rms_norm(self, x, residual=None, post_residual_addition=None):
    if (
        post_residual_addition is not None
        or self.variance_size_override is not None
        or self.cast_x_before_out_mul
        or self.fp32_residual
        or self.override_orig_dtype is not None
        or not self.has_weight
    ):
        raise ValueError("GaudiRT RMSNorm does not support these options")
    weight = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
    if residual is None:
        return torch.ops.gaudirt.rms_norm.default(x, weight, self.variance_epsilon)
    return torch.ops.gaudirt.fused_add_rms_norm.default(x, residual, weight, self.variance_epsilon)


def gemma_rms_norm(self, x, residual=None, post_residual_addition=None):
    if getattr(self, "variance_size_override", None) is not None or not getattr(
        self, "has_weight", True
    ):
        raise ValueError("GaudiRT GemmaRMSNorm does not support these options")
    weight = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
    if residual is None:
        if post_residual_addition is not None:
            raise ValueError(
                "GaudiRT GemmaRMSNorm requires residual when post_residual_addition is set"
            )
        return torch.ops.gaudirt.rms_norm.default(x, weight, self.variance_epsilon, 1.0)
    if post_residual_addition is not None:
        residual = residual + post_residual_addition
    return torch.ops.gaudirt.fused_add_rms_norm.default(
        x, residual, weight, self.variance_epsilon, 1.0
    )


def silu_and_mul(self, x):
    del self
    return torch.ops.gaudirt.silu_and_mul.default(x)


def gelu_and_mul(self, x):
    if self.approximate not in ("none", "tanh"):
        raise ValueError(
            f"GaudiRT GeluAndMul only supports 'none' or 'tanh', got {self.approximate!r}"
        )
    return torch.ops.gaudirt.gelu_and_mul.default(x, self.approximate)


def rms_norm_gated(self, x, z=None):
    """OOT forward for FLA layernorm_gated.RMSNorm backed by gaudirt::rms_norm_gated."""
    if z is None:
        raise ValueError("GaudiRT RMSNormGated requires a non-None gating tensor")
    group_size = getattr(self, "group_size", None)
    if group_size not in (None, self.weight.numel()):
        raise ValueError(
            f"GaudiRT RMSNormGated does not support grouped normalization (group_size={group_size})"
        )
    activation = getattr(self, "activation", "swish")
    mode = _GATE_ACTIVATION_MODES.get(activation)
    if mode is None:
        raise ValueError(f"GaudiRT RMSNormGated does not support activation={activation!r}")
    norm_before = 1 if getattr(self, "norm_before_gate", True) else 0
    if x.ndim == z.ndim + 1 and x.shape[0] == 1 and x.shape[1:] == z.shape:
        out = torch.ops.gaudirt.rms_norm_gated(
            x.squeeze(0), z, self.weight, float(self.eps), int(mode), norm_before
        )
        return out.unsqueeze(0)
    return torch.ops.gaudirt.rms_norm_gated(
        x, z, self.weight, float(self.eps), int(mode), norm_before
    )


def rotary_embedding(self, positions, query, key, offsets=None, fused_set_kv_buffer_arg=None):
    if offsets is not None or fused_set_kv_buffer_arg is not None or hasattr(self, "sin_cos_cache"):
        raise ValueError("GaudiRT RoPE does not support offsets or fused KV writes")
    from sglang.srt.model_executor.forward_context import get_attn_backend

    try:
        backend = get_attn_backend()
        backend = getattr(backend, "full_attn_backend", backend)
    except Exception:
        backend = None
    self._match_cos_sin_cache_dtype(query)
    if (
        backend is not None
        and getattr(backend, "metadata", None) is not None
        and positions is getattr(backend, "positions", None)
    ):
        return torch.ops.gaudirt._rotary_embedding_validated.default(
            query,
            key,
            self.cos_sin_cache,
            backend.rotary_positions,
            backend.rotary_header,
            backend.rotary_context,
            self.head_size,
            self.rotary_dim,
            self.is_neox_style,
        )
    return torch.ops.gaudirt.rotary_embedding_positions.default(
        query,
        key,
        self.cos_sin_cache,
        positions,
        self.head_size,
        self.rotary_dim,
        self.is_neox_style,
    )


def mrotary_embedding(self, positions, query, key, fused_set_kv_buffer_arg=None):
    from sglang.srt.model_executor.forward_context import get_attn_backend

    if positions.ndim == 2:
        if positions.shape[0] != 3:
            raise ValueError(
                f"GaudiRT MRotaryEmbedding expects 1D or (3, T) positions, got {tuple(positions.shape)}"
            )
        try:
            backend = get_attn_backend()
            backend = getattr(backend, "full_attn_backend", backend)
        except Exception:
            backend = None
        fb = getattr(backend, "forward_batch", None) if backend is not None else None
        has_mm = bool(fb is not None and fb.contains_image_inputs())
        if not has_mm and backend is not None and getattr(backend, "positions", None) is not None:
            return rotary_embedding(
                self,
                backend.positions,
                query,
                key,
                fused_set_kv_buffer_arg=fused_set_kv_buffer_arg,
            )
        from sglang.srt.layers.rotary_embedding.utils import apply_rotary_emb

        axis_map = getattr(self, "axis_map", None)
        if axis_map is None:
            raise ValueError("GaudiRT MRotaryEmbedding requires axis_map for 3-axis positions")
        pos_flat = positions.reshape(-1).to(dtype=torch.long)
        cos_sin = self.cos_sin_cache.index_select(0, pos_flat).view(3, positions.shape[1], -1)
        cos, sin = cos_sin.chunk(2, dim=-1)
        am = axis_map.to(device=cos.device)
        m0 = (am == 0).unsqueeze(0)
        m1 = (am == 1).unsqueeze(0)
        cos_m = torch.where(m0, cos[0], torch.where(m1, cos[1], cos[2]))
        sin_m = torch.where(m0, sin[0], torch.where(m1, sin[1], sin[2]))
        q_shape = query.shape
        q3 = query.view(q_shape[0], -1, self.head_size)
        q_rot = apply_rotary_emb(q3[..., : self.rotary_dim], cos_m, sin_m, self.is_neox_style)
        q_out = (
            torch.cat((q_rot, q3[..., self.rotary_dim :]), dim=-1).reshape(q_shape)
            if self.rotary_dim < self.head_size
            else q_rot.reshape(q_shape)
        )
        k_shape = key.shape
        k3 = key.view(k_shape[0], -1, self.head_size)
        k_rot = apply_rotary_emb(k3[..., : self.rotary_dim], cos_m, sin_m, self.is_neox_style)
        k_out = (
            torch.cat((k_rot, k3[..., self.rotary_dim :]), dim=-1).reshape(k_shape)
            if self.rotary_dim < self.head_size
            else k_rot.reshape(k_shape)
        )
        return q_out, k_out
    return rotary_embedding(
        self, positions, query, key, fused_set_kv_buffer_arg=fused_set_kv_buffer_arg
    )


def around_compute_cos_sin_cache(original_fn, self):
    """Build RoPE cos/sin table on CPU in single-threaded mode and transfer once to GaudiRT."""
    default_dev = torch.get_default_device()
    if default_dev.type != "gaudirt":
        return original_fn(self)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.device("cpu"):
            cache = original_fn(self)
    finally:
        torch.set_num_threads(threads)
    cache = cache.to(device=default_dev).contiguous()
    if cache.dtype == torch.bfloat16 and cache.ndim == 2:
        cache = gaudirt._reserve_rotary_cache(cache)
    return cache


def around_ensure_cos_sin_cache_length(original_fn, self, needed_max_pos: int):
    """Grow RoPE cos/sin table on CPU and re-reserve on GaudiRT when needed."""
    cache = getattr(self, "cos_sin_cache", None)
    if not isinstance(cache, torch.Tensor) or cache.device.type != "gaudirt":
        return original_fn(self, needed_max_pos)
    if int(needed_max_pos) < int(cache.shape[0]):
        return None
    dev = cache.device
    dtype = cache.dtype
    orig_max = self.max_position_embeddings
    self.max_position_embeddings = int(needed_max_pos) + 1
    try:
        with torch.device("cpu"):
            new_cache = self._compute_cos_sin_cache().to(dtype=dtype)
    finally:
        self.max_position_embeddings = max(orig_max, int(needed_max_pos) + 1)
    new_cache = new_cache.to(device=dev).contiguous()
    if dtype == torch.bfloat16 and new_cache.ndim == 2:
        new_cache = gaudirt._reserve_rotary_cache(new_cache)
    self.register_buffer("cos_sin_cache", new_cache, persistent=False)
    return None


def around_fused_softcap(original_fn, full_logits, final_logit_softcapping):
    if isinstance(full_logits, torch.Tensor) and full_logits.device.type == "gaudirt":
        return torch.ops.gaudirt.softcap_.default(full_logits, float(final_logit_softcapping))
    return original_fn(full_logits, final_logit_softcapping)


def around_apply_vocab_mask(original_fn, *args, mask_tail: bool = False):
    """Dispatch grammar vocab bitmask application to GaudiRT TPC op."""
    if len(args) == 2:
        logits, vocab_mask = args
    elif len(args) == 3:
        _, logits, vocab_mask = args
    else:
        return original_fn(*args)
    if isinstance(logits, torch.Tensor) and logits.device.type == "gaudirt":
        torch.ops.gaudirt.apply_token_bitmask_inplace_.default(
            logits, vocab_mask, None, -1, mask_tail
        )
        return None
    return original_fn(*args)


def _resolve_device_group(group_name: str):
    from sglang.srt.distributed.parallel_state import _groups

    entry = _groups.get(group_name)
    group = entry() if callable(entry) else entry
    if group is None:
        raise ValueError(f"GaudiRT collective: SGLang group {group_name!r} is not active")
    return group


def _resolve_sglang_comm_group(group_name: str):
    import sglang.srt.distributed.parallel_state as ps_mod

    groups = getattr(ps_mod, "_groups", None)
    if isinstance(groups, dict) and group_name in groups:
        entry = groups[group_name]
        coord = entry() if callable(entry) else entry
        if coord is None:
            raise RuntimeError(f"GaudiRT FX: collective group {group_name!r} was destroyed")
        return coord.device_group
    return None


def _register_collective_custom_ops() -> None:
    global _COLLECTIVE_OPS_REGISTERED
    if _COLLECTIVE_OPS_REGISTERED:
        return
    import sglang.srt.distributed.parallel_state  # noqa: F401

    gaudirt.register_comm_group_resolver(_resolve_sglang_comm_group)
    sgl_ns = getattr(torch.ops, "sglang", None)
    if sgl_ns is not None:
        kind = gaudirt._C.CollectiveKind
        for op_attr, ckind, mode, kwargs in (
            ("outplace_all_reduce", kind.AllReduce, "outplace", {"src_index": 0, "group_index": 1}),
            ("inplace_all_reduce", kind.AllReduce, "inplace_self", {"src_index": 0, "group_index": 1}),
            (
                "reg_all_gather_into_tensor",
                kind.AllGather,
                "inplace_out",
                {"src_index": 1, "out_index": 0, "group_index": 2},
            ),
            (
                "reg_reduce_scatter_tensor",
                kind.ReduceScatter,
                "inplace_out",
                {"src_index": 1, "out_index": 0, "group_index": 2},
            ),
            (
                "reg_all_to_all_single",
                kind.AllToAll,
                "inplace_out",
                {"src_index": 1, "out_index": 0, "group_index": 2},
            ),
        ):
            op_obj = getattr(sgl_ns, op_attr, None)
            if op_obj is not None:
                gaudirt.register_collective_op(op_obj, ckind, mode, **kwargs)

    def _register_p1_if_missing(op_name: str, fn):
        if not torch._C._dispatch_has_kernel_for_dispatch_key(op_name, "PrivateUse1"):
            torch.library.impl(op_name, "PrivateUse1")(fn)

    def _inplace_ar(tensor: torch.Tensor, group_name: str) -> None:
        group = _resolve_device_group(group_name)
        if group.world_size > 1:
            torch.distributed.all_reduce(tensor, group=group.device_group)

    def _outplace_ar(
        tensor: torch.Tensor, group_name: str, outplace_all_reduce_method: str
    ) -> torch.Tensor:
        del outplace_all_reduce_method
        group = _resolve_device_group(group_name)
        out = tensor.clone()
        if group.world_size > 1:
            torch.distributed.all_reduce(out, group=group.device_group)
        return out

    def _all_gather(output: torch.Tensor, input: torch.Tensor, group_name: str) -> None:
        group = _resolve_device_group(group_name)
        if group.world_size == 1:
            output.copy_(input)
        else:
            torch.distributed.all_gather_into_tensor(output, input, group=group.device_group)

    def _reduce_scatter(output: torch.Tensor, input: torch.Tensor, group_name: str) -> None:
        group = _resolve_device_group(group_name)
        if group.world_size == 1:
            output.copy_(input)
        else:
            torch.distributed.reduce_scatter_tensor(output, input, group=group.device_group)

    def _all_to_all(output: torch.Tensor, input: torch.Tensor, group_name: str) -> None:
        group = _resolve_device_group(group_name)
        if group.world_size == 1:
            output.copy_(input)
        else:
            torch.distributed.all_to_all_single(output, input, group=group.device_group)

    if sgl_ns is not None:
        for name, fn in (
            ("sglang::inplace_all_reduce", _inplace_ar),
            ("sglang::outplace_all_reduce", _outplace_ar),
            ("sglang::reg_all_gather_into_tensor", _all_gather),
            ("sglang::reg_reduce_scatter_tensor", _reduce_scatter),
            ("sglang::reg_all_to_all_single", _all_to_all),
        ):
            if hasattr(sgl_ns, name.split("::", 1)[1]):
                _register_p1_if_missing(name, fn)

    _COLLECTIVE_OPS_REGISTERED = True


def register_ops() -> None:
    """Register all GaudiRT OOT forwards via SGLang 1.0's official BaseFusedOp API."""
    global _OPS_REGISTERED
    if _OPS_REGISTERED:
        return

    from sglang.kernels.fused_op import BaseFusedOp
    from sglang.kernels.ops.attention.fla.layernorm_gated import RMSNorm as FLARMSNormGated
    from sglang.srt.layers.activation import GeluAndMul, SiluAndMul
    from sglang.srt.layers.layernorm import GemmaRMSNorm, RMSNorm
    from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
    from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding

    for cls, fn in (
        (RMSNorm, rms_norm),
        (GemmaRMSNorm, gemma_rms_norm),
        (SiluAndMul, silu_and_mul),
        (GeluAndMul, gelu_and_mul),
        (FLARMSNormGated, rms_norm_gated),
        (RotaryEmbedding, rotary_embedding),
        (MRotaryEmbedding, mrotary_embedding),
    ):
        BaseFusedOp.register_oot_forward(cls, fn, "gaudirt")

    _register_collective_custom_ops()
    _OPS_REGISTERED = True
