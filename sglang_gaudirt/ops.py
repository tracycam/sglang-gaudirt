"""SGLang operator dispatch into GaudiRT device primitives."""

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

    @torch.library.impl("sglang::inplace_all_reduce", "PrivateUse1")
    def _gaudirt_inplace_all_reduce(tensor: torch.Tensor, group_name: str) -> None:
        group = _resolve_device_group(group_name)
        if group.world_size > 1:
            torch.distributed.all_reduce(tensor, group=group.device_group)

    @torch.library.impl("sglang::outplace_all_reduce", "PrivateUse1")
    def _gaudirt_outplace_all_reduce(
        tensor: torch.Tensor, group_name: str, outplace_all_reduce_method: str
    ) -> torch.Tensor:
        del outplace_all_reduce_method
        group = _resolve_device_group(group_name)
        out = tensor.clone()
        if group.world_size > 1:
            torch.distributed.all_reduce(out, group=group.device_group)
        return out

    @torch.library.impl("sglang::reg_all_gather_into_tensor", "PrivateUse1")
    def _gaudirt_reg_all_gather_into_tensor(
        output: torch.Tensor, input: torch.Tensor, group_name: str
    ) -> None:
        group = _resolve_device_group(group_name)
        if group.world_size == 1:
            output.copy_(input)
        else:
            torch.distributed.all_gather_into_tensor(output, input, group=group.device_group)

    @torch.library.impl("sglang::reg_reduce_scatter_tensor", "PrivateUse1")
    def _gaudirt_reg_reduce_scatter_tensor(
        output: torch.Tensor, input: torch.Tensor, group_name: str
    ) -> None:
        group = _resolve_device_group(group_name)
        if group.world_size == 1:
            output.copy_(input)
        else:
            torch.distributed.reduce_scatter_tensor(output, input, group=group.device_group)

    @torch.library.impl("sglang::reg_all_to_all_single", "PrivateUse1")
    def _gaudirt_reg_all_to_all_single(
        output: torch.Tensor, input: torch.Tensor, group_name: str
    ) -> None:
        group = _resolve_device_group(group_name)
        if group.world_size == 1:
            output.copy_(input)
        else:
            torch.distributed.all_to_all_single(output, input, group=group.device_group)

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
    from sglang.srt.layers.utils.multi_platform import MultiPlatformOp

    for cls, fn in ((RMSNorm, rms_norm), (GemmaRMSNorm, gemma_rms_norm),
                    (SiluAndMul, silu_and_mul), (GeluAndMul, gelu_and_mul),
                    (RotaryEmbedding, rotary_embedding)):
        MultiPlatformOp.register_oot_forward(cls, fn, "gaudirt")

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
