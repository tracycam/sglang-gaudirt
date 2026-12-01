"""SGLang operator dispatch into GaudiRT device primitives."""

import gaudirt
import torch


def rms_norm(self, x, residual=None, post_residual_addition=None):
    if (post_residual_addition is not None or self.variance_size_override is not None or
            self.cast_x_before_out_mul or self.fp32_residual or self.override_orig_dtype is not None or
            not self.has_weight):
        raise ValueError("GaudiRT RMSNorm does not support these options")
    weight = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
    if residual is None:
        return torch.ops.gaudirt.rms_norm.default(x, weight, self.variance_epsilon)
    return torch.ops.gaudirt.fused_add_rms_norm.default(x, residual, weight, self.variance_epsilon)


def gemma_rms_norm(self, x, residual=None, post_residual_addition=None):
    if getattr(self, "variance_size_override", None) is not None or not getattr(self, "has_weight", True):
        raise ValueError("GaudiRT GemmaRMSNorm does not support these options")
    weight = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
    if residual is None:
        if post_residual_addition is not None:
            raise ValueError("GaudiRT GemmaRMSNorm requires residual when post_residual_addition is set")
        return torch.ops.gaudirt.rms_norm.default(x, weight, self.variance_epsilon, 1.0)
    if post_residual_addition is not None:
        residual = residual + post_residual_addition
    return torch.ops.gaudirt.fused_add_rms_norm.default(x, residual, weight, self.variance_epsilon, 1.0)


def silu_and_mul(self, x):
    return torch.ops.gaudirt.silu_and_mul.default(x)


def gelu_and_mul(self, x):
    if self.approximate not in ("none", "tanh"):
        raise ValueError(f"GaudiRT GeluAndMul only supports 'none' or 'tanh', got {self.approximate!r}")
    return torch.ops.gaudirt.gelu_and_mul.default(x, self.approximate)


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
    if (backend is not None and getattr(backend, "metadata", None) is not None and
            positions is getattr(backend, "positions", None)):
        return torch.ops.gaudirt._rotary_embedding_validated.default(
            query, key, self.cos_sin_cache, backend.rotary_positions, backend.rotary_header,
            backend.rotary_context, self.head_size, self.rotary_dim, self.is_neox_style,
        )
    return torch.ops.gaudirt.rotary_embedding_positions.default(
        query, key, self.cos_sin_cache, positions, self.head_size, self.rotary_dim, self.is_neox_style,
    )


def mrotary_embedding(self, positions, query, key, fused_set_kv_buffer_arg=None):
    from sglang.srt.model_executor.forward_context import get_attn_backend

    if positions.ndim == 2:
        if positions.shape[0] != 3:
            raise ValueError(f"GaudiRT MRotaryEmbedding expects 1D or (3, T) positions, got {tuple(positions.shape)}")
        try:
            backend = get_attn_backend()
            backend = getattr(backend, "full_attn_backend", backend)
        except Exception:
            backend = None
        fb = getattr(backend, "forward_batch", None) if backend is not None else None
        has_mm = bool(fb is not None and fb.contains_image_inputs())
        if not has_mm and backend is not None and getattr(backend, "positions", None) is not None:
            # For text-only batches all 3 MRoPE axes equal the 1D token positions.
            return rotary_embedding(
                self, backend.positions, query, key, fused_set_kv_buffer_arg=fused_set_kv_buffer_arg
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
        if self.rotary_dim < self.head_size:
            q_out = torch.cat((q_rot, q3[..., self.rotary_dim :]), dim=-1).reshape(q_shape)
        else:
            q_out = q_rot.reshape(q_shape)
        k_shape = key.shape
        k3 = key.view(k_shape[0], -1, self.head_size)
        k_rot = apply_rotary_emb(k3[..., : self.rotary_dim], cos_m, sin_m, self.is_neox_style)
        if self.rotary_dim < self.head_size:
            k_out = torch.cat((k_rot, k3[..., self.rotary_dim :]), dim=-1).reshape(k_shape)
        else:
            k_out = k_rot.reshape(k_shape)
        return q_out, k_out
    return rotary_embedding(self, positions, query, key, fused_set_kv_buffer_arg=fused_set_kv_buffer_arg)


_collective_ops_registered = False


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


def _register_collective_custom_ops():
    global _collective_ops_registered
    if _collective_ops_registered:
        return
    # Ensure sglang custom ops are defined on torch.ops.sglang before attaching PrivateUse1 kernels.
    import gaudirt
    import sglang.srt.distributed.parallel_state  # noqa: F401

    gaudirt.register_comm_group_resolver(_resolve_sglang_comm_group)
    sgl_ns = getattr(torch.ops, "sglang", None)
    if sgl_ns is not None:
        kind = gaudirt._C.CollectiveKind
        gaudirt.register_collective_op(sgl_ns.outplace_all_reduce, kind.AllReduce, "outplace", src_index=0, group_index=1)
        gaudirt.register_collective_op(sgl_ns.inplace_all_reduce, kind.AllReduce, "inplace_self", src_index=0, group_index=1)
        gaudirt.register_collective_op(
            sgl_ns.reg_all_gather_into_tensor, kind.AllGather, "inplace_out", src_index=1, out_index=0, group_index=2
        )
        gaudirt.register_collective_op(
            sgl_ns.reg_reduce_scatter_tensor, kind.ReduceScatter, "inplace_out", src_index=1, out_index=0, group_index=2
        )
        gaudirt.register_collective_op(
            sgl_ns.reg_all_to_all_single, kind.AllToAll, "inplace_out", src_index=1, out_index=0, group_index=2
        )

    def _register_privateuse1_if_missing(op_name: str, fn):
        if not torch._C._dispatch_has_kernel_for_dispatch_key(op_name, "PrivateUse1"):
            torch.library.impl(op_name, "PrivateUse1")(fn)

    def _gaudirt_inplace_all_reduce(tensor: torch.Tensor, group_name: str) -> None:
        group = _resolve_device_group(group_name)
        if group.world_size > 1:
            torch.distributed.all_reduce(tensor, group=group.device_group)

    def _gaudirt_outplace_all_reduce(
        tensor: torch.Tensor, group_name: str, outplace_all_reduce_method: str
    ) -> torch.Tensor:
        del outplace_all_reduce_method
        group = _resolve_device_group(group_name)
        out = tensor.clone()
        if group.world_size > 1:
            torch.distributed.all_reduce(out, group=group.device_group)
        return out

    def _gaudirt_reg_all_gather_into_tensor(
        output: torch.Tensor, input: torch.Tensor, group_name: str
    ) -> None:
        group = _resolve_device_group(group_name)
        if group.world_size == 1:
            output.copy_(input)
        else:
            torch.distributed.all_gather_into_tensor(output, input, group=group.device_group)

    def _gaudirt_reg_reduce_scatter_tensor(
        output: torch.Tensor, input: torch.Tensor, group_name: str
    ) -> None:
        group = _resolve_device_group(group_name)
        if group.world_size == 1:
            output.copy_(input)
        else:
            torch.distributed.reduce_scatter_tensor(output, input, group=group.device_group)

    def _gaudirt_reg_all_to_all_single(
        output: torch.Tensor, input: torch.Tensor, group_name: str
    ) -> None:
        group = _resolve_device_group(group_name)
        if group.world_size == 1:
            output.copy_(input)
        else:
            torch.distributed.all_to_all_single(output, input, group=group.device_group)

    _register_privateuse1_if_missing("sglang::inplace_all_reduce", _gaudirt_inplace_all_reduce)
    _register_privateuse1_if_missing("sglang::outplace_all_reduce", _gaudirt_outplace_all_reduce)
    _register_privateuse1_if_missing("sglang::reg_all_gather_into_tensor", _gaudirt_reg_all_gather_into_tensor)
    _register_privateuse1_if_missing("sglang::reg_reduce_scatter_tensor", _gaudirt_reg_reduce_scatter_tensor)
    _register_privateuse1_if_missing("sglang::reg_all_to_all_single", _gaudirt_reg_all_to_all_single)

    _collective_ops_registered = True


def _register_grammar_mask_ops():
    def _wrap_static_apply(cls, mask_tail: bool):
        orig = cls.apply_vocab_mask
        if getattr(orig, "_gaudirt_patched", False):
            return

        @staticmethod
        def _gaudirt_apply(logits: torch.Tensor, vocab_mask: torch.Tensor) -> None:
            if logits.device.type == "gaudirt":
                torch.ops.gaudirt.apply_token_bitmask_inplace_.default(
                    logits, vocab_mask, None, -1, mask_tail
                )
                return
            orig(logits, vocab_mask)

        _gaudirt_apply._gaudirt_patched = True
        cls.apply_vocab_mask = _gaudirt_apply

    def _wrap_method_apply(cls, mask_tail: bool):
        orig = cls.apply_vocab_mask
        if getattr(orig, "_gaudirt_patched", False):
            return

        def _gaudirt_apply(self, logits: torch.Tensor, vocab_mask: torch.Tensor) -> None:
            if logits.device.type == "gaudirt":
                torch.ops.gaudirt.apply_token_bitmask_inplace_.default(
                    logits, vocab_mask, None, -1, mask_tail
                )
                return
            orig(self, logits, vocab_mask)

        _gaudirt_apply._gaudirt_patched = True
        cls.apply_vocab_mask = _gaudirt_apply

    try:
        from sglang.srt.constrained import xgrammar_backend
    except ImportError:
        xgrammar_backend = None
    if xgrammar_backend is not None:
        _wrap_method_apply(xgrammar_backend.XGrammarGrammar, False)
        _wrap_static_apply(xgrammar_backend.XGrammarGrammarBackend, False)

    try:
        from sglang.srt.constrained import llguidance_backend
    except ImportError:
        llguidance_backend = None
    if llguidance_backend is not None:
        _wrap_static_apply(llguidance_backend.GuidanceGrammar, True)


def register_ops():
    import sglang.srt.layers.logits_processor as logits_processor
    from sglang.srt.layers.activation import GeluAndMul, SiluAndMul
    from sglang.srt.layers.layernorm import GemmaRMSNorm, RMSNorm
    from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
    from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding
    from sglang.srt.layers.utils.multi_platform import MultiPlatformOp

    for cls, fn in ((RMSNorm, rms_norm), (GemmaRMSNorm, gemma_rms_norm),
                    (SiluAndMul, silu_and_mul), (GeluAndMul, gelu_and_mul),
                    (RotaryEmbedding, rotary_embedding),
                    (MRotaryEmbedding, mrotary_embedding)):
        MultiPlatformOp.register_oot_forward(cls, fn, "gaudirt")

    orig_compute_cache = RotaryEmbedding._compute_cos_sin_cache
    if not getattr(orig_compute_cache, "_gaudirt_oot", False):
        def _gaudirt_compute_cos_sin_cache(self):
            default_dev = torch.get_default_device()
            if default_dev.type != "gaudirt":
                return orig_compute_cache(self)
            threads = torch.get_num_threads()
            torch.set_num_threads(1)
            try:
                with torch.device("cpu"):
                    cache = orig_compute_cache(self)
            finally:
                torch.set_num_threads(threads)
            return cache.to(device=default_dev)

        _gaudirt_compute_cos_sin_cache._gaudirt_oot = True
        RotaryEmbedding._compute_cos_sin_cache = _gaudirt_compute_cos_sin_cache

    orig_ensure_len = getattr(RotaryEmbedding, "_ensure_cos_sin_cache_length", None)
    if orig_ensure_len is not None and not getattr(orig_ensure_len, "_gaudirt_oot", False):
        def _gaudirt_ensure_cos_sin_cache_length(self, needed_max_pos: int):
            cache = getattr(self, "cos_sin_cache", None)
            if not isinstance(cache, torch.Tensor) or cache.device.type != "gaudirt":
                return orig_ensure_len(self, needed_max_pos)
            if int(needed_max_pos) < int(cache.shape[0]):
                return
            dev = cache.device
            dtype = cache.dtype
            orig_max = self.max_position_embeddings
            self.max_position_embeddings = int(needed_max_pos) + 1
            try:
                with torch.device("cpu"):
                    new_cache = orig_compute_cache(self).to(dtype=dtype)
            finally:
                self.max_position_embeddings = max(orig_max, int(needed_max_pos) + 1)
            new_cache = new_cache.to(device=dev).contiguous()
            if dtype == torch.bfloat16 and new_cache.ndim == 2:
                new_cache = gaudirt._reserve_rotary_cache(new_cache)
            self.register_buffer("cos_sin_cache", new_cache, persistent=False)

        _gaudirt_ensure_cos_sin_cache_length._gaudirt_oot = True
        RotaryEmbedding._ensure_cos_sin_cache_length = _gaudirt_ensure_cos_sin_cache_length

    orig_fused_softcap = logits_processor.fused_softcap
    if not getattr(orig_fused_softcap, "_gaudirt_patched", False):
        def _gaudirt_fused_softcap(full_logits, final_logit_softcapping):
            if full_logits.device.type == "gaudirt":
                return torch.ops.gaudirt.softcap_.default(full_logits, float(final_logit_softcapping))
            return orig_fused_softcap(full_logits, final_logit_softcapping)

        _gaudirt_fused_softcap._gaudirt_patched = True
        logits_processor.fused_softcap = _gaudirt_fused_softcap

    _register_grammar_mask_ops()
    _register_collective_custom_ops()
