"""GaudiRT hybrid linear attention (Gated DeltaNet) and MambaPool OOT integration for SGLang."""

import sys

import gaudirt
import torch
from torch import nn

_HYBRID_ATTN_REGISTERED = False
_GDN_BACKEND_CLS = None
_GDN_BACKEND_INSTALLED = False

_GATE_ACTIVATION_MODES = {
    "silu": 0,
    "swish": 0,
    "sigmoid": 1,
}


def _resolve_device(device):
    if isinstance(device, int):
        return torch.device("gaudirt", device)
    if device is None:
        return torch.get_default_device()
    dev = torch.device(device)
    if dev.type == "cuda":
        return torch.device("gaudirt", dev.index or 0)
    return dev


def _gate_mode(activation: str) -> int:
    mode = _GATE_ACTIVATION_MODES.get(activation)
    if mode is None:
        raise ValueError(f"GaudiRT RMSNormGated does not support activation={activation!r}")
    return mode


def _gaudirt_fused_qkvzba_split_reshape_cat(
    mixed_qkvz: torch.Tensor,
    mixed_ba: torch.Tensor,
    num_heads_qk: int,
    num_heads_v: int,
    head_qk: int,
    head_v: int,
):
    if num_heads_v % num_heads_qk != 0:
        raise ValueError(
            f"GaudiRT GDN: num_heads_v={num_heads_v} must be divisible by num_heads_qk={num_heads_qk}"
        )
    v_per_qk = num_heads_v // num_heads_qk
    rows = mixed_qkvz.shape[0]
    qkvz = mixed_qkvz.reshape(rows, num_heads_qk, 2 * head_qk + 2 * v_per_qk * head_v)
    q, k, v_grp, z_grp = torch.split(
        qkvz, [head_qk, head_qk, v_per_qk * head_v, v_per_qk * head_v], dim=-1
    )
    mixed_qkv = torch.cat(
        [
            q.reshape(rows, num_heads_qk * head_qk),
            k.reshape(rows, num_heads_qk * head_qk),
            v_grp.reshape(rows, num_heads_v * head_v),
        ],
        dim=-1,
    )
    z = z_grp.reshape(rows, num_heads_v, head_v)
    ba = mixed_ba.reshape(rows, num_heads_qk, 2 * v_per_qk)
    b_grp, a_grp = torch.split(ba, [v_per_qk, v_per_qk], dim=-1)
    b = b_grp.reshape(rows, num_heads_v)
    a = a_grp.reshape(rows, num_heads_v)
    return mixed_qkv, z, b, a


class GaudiRTFusedRMSNormGated(nn.Module):
    """OOT replacement for FLA FusedRMSNormGated backed by gaudirt::rms_norm_gated."""

    def __init__(
        self,
        hidden_size: int,
        elementwise_affine: bool = True,
        eps: float = 1e-5,
        activation: str = "swish",
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        if not elementwise_affine:
            raise ValueError("GaudiRT FusedRMSNormGated requires elementwise_affine=True")
        self.hidden_size = hidden_size
        self.elementwise_affine = True
        self.eps = float(eps)
        self.activation = activation
        self._gaudirt_gate_mode = _gate_mode(activation)
        self.weight = nn.Parameter(torch.ones(hidden_size, device=_resolve_device(device), dtype=dtype))
        self.register_parameter("bias", None)

    def forward(
        self,
        x: torch.Tensor,
        g: torch.Tensor,
        residual: torch.Tensor | None = None,
        prenorm: bool = False,
        residual_in_fp32: bool = False,
    ) -> torch.Tensor:
        del residual_in_fp32
        if residual is not None or prenorm:
            raise ValueError("GaudiRT FusedRMSNormGated does not support residual or prenorm")
        return torch.ops.gaudirt.rms_norm_gated(
            x, g, self.weight, float(self.eps), int(self._gaudirt_gate_mode), 1
        )


class GaudiRTRMSNormGated(nn.Module):
    """OOT replacement for FLA layernorm_gated.RMSNorm backed by gaudirt::rms_norm_gated."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-5,
        group_size: int | None = None,
        norm_before_gate: bool = True,
        device=None,
        dtype=None,
        activation: str = "swish",
    ) -> None:
        super().__init__()
        if group_size not in (None, hidden_size):
            raise ValueError(
                f"GaudiRT RMSNormGated does not support grouped normalization (group_size={group_size})"
            )
        self.eps = float(eps)
        self.activation = activation
        self._gaudirt_gate_mode = _gate_mode(activation)
        self.group_size = group_size
        self.norm_before_gate = bool(norm_before_gate)
        self.weight = nn.Parameter(torch.ones(hidden_size, device=_resolve_device(device), dtype=dtype))
        self.register_parameter("bias", None)

    def reset_parameters(self) -> None:
        with torch.no_grad():
            self.weight.fill_(1.0)

    def forward(self, x: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        if z is None:
            raise ValueError("GaudiRT RMSNormGated requires a non-None gating tensor")
        return torch.ops.gaudirt.rms_norm_gated(
            x,
            z,
            self.weight,
            float(self.eps),
            int(self._gaudirt_gate_mode),
            1 if self.norm_before_gate else 0,
        )


def _install_mamba_pool_oot_hooks():
    from sglang.srt.mem_cache.memory_pool import MambaPool

    orig_init = MambaPool.__init__
    if getattr(orig_init, "_gaudirt_oot", False):
        return
    orig_clear_slots = MambaPool.clear_slots
    orig_copy_from = MambaPool.copy_from

    def _gaudirt_mamba_pool_init(
        self,
        *,
        size: int,
        spec_state_size: int,
        cache_params,
        mamba_layer_ids: list[int],
        device: str,
        enable_memory_saver: bool = False,
        speculative_num_draft_tokens=None,
        speculative_eagle_topk=None,
        enable_linear_replayssm: bool = False,
        linear_replayssm_cache_len: int = 16,
        envelope_layout: bool = False,
        enable_linear_replayssm_spec: bool = False,
    ):
        if torch.device(device).type != "gaudirt":
            return orig_init(
                self,
                size=size,
                spec_state_size=spec_state_size,
                cache_params=cache_params,
                mamba_layer_ids=mamba_layer_ids,
                device=device,
                enable_memory_saver=enable_memory_saver,
                speculative_num_draft_tokens=speculative_num_draft_tokens,
                speculative_eagle_topk=speculative_eagle_topk,
                enable_linear_replayssm=enable_linear_replayssm,
                linear_replayssm_cache_len=linear_replayssm_cache_len,
                envelope_layout=envelope_layout,
                enable_linear_replayssm_spec=enable_linear_replayssm_spec,
            )

        if speculative_num_draft_tokens not in (None, 0):
            raise ValueError("GaudiRT MambaPool does not support speculative draft states")
        if enable_linear_replayssm or enable_linear_replayssm_spec:
            raise ValueError("GaudiRT MambaPool does not support linear replayssm")
        if envelope_layout:
            raise ValueError("GaudiRT MambaPool does not support envelope_layout")

        # Pad physical slot count to a multiple of 128 so every per-layer slice starts at a 256B boundary.
        alloc_size = ((size + 1 + 127) // 128) * 128 - 1
        orig_init(
            self,
            size=alloc_size,
            spec_state_size=spec_state_size,
            cache_params=cache_params,
            mamba_layer_ids=mamba_layer_ids,
            device=device,
            enable_memory_saver=enable_memory_saver,
            speculative_num_draft_tokens=None,
            speculative_eagle_topk=speculative_eagle_topk,
            enable_linear_replayssm=False,
            linear_replayssm_cache_len=linear_replayssm_cache_len,
            envelope_layout=False,
            enable_linear_replayssm_spec=False,
        )
        self.size = size
        for conv in self.mamba_cache.conv:
            gaudirt.mark_static(conv)
        gaudirt.mark_static(self.mamba_cache.temporal)

    def _gaudirt_clear_slots(self, indices: torch.Tensor):
        dev = self.mamba_cache.temporal.device
        if dev.type != "gaudirt":
            return orig_clear_slots(self, indices)
        if indices.numel() == 0:
            return
        slots = indices if indices.device == dev else indices.to(dev)
        for conv in self.mamba_cache.conv:
            torch.ops.gaudirt._mamba_slot_clear_(conv, slots)
        torch.ops.gaudirt._mamba_slot_clear_(self.mamba_cache.temporal, slots)

    def _gaudirt_copy_from(self, src_indices: torch.Tensor, dst_indices: torch.Tensor):
        dev = self.mamba_cache.temporal.device
        if dev.type != "gaudirt":
            return orig_copy_from(self, src_indices, dst_indices)
        if src_indices.numel() != dst_indices.numel():
            raise ValueError(
                f"MambaPool copy_from length mismatch: {src_indices.numel()} vs {dst_indices.numel()}"
            )
        if src_indices.numel() == 0:
            return
        srcs = src_indices if src_indices.device == dev else src_indices.to(dev)
        dsts = dst_indices if dst_indices.device == dev else dst_indices.to(dev)
        for conv in self.mamba_cache.conv:
            torch.ops.gaudirt._mamba_slot_copy_(conv, srcs, dsts)
        torch.ops.gaudirt._mamba_slot_copy_(self.mamba_cache.temporal, srcs, dsts)

    _gaudirt_mamba_pool_init._gaudirt_oot = True
    MambaPool.__init__ = _gaudirt_mamba_pool_init
    MambaPool.clear_slots = _gaudirt_clear_slots
    MambaPool.copy_from = _gaudirt_copy_from


def _prepare_gdn_layer_weights(layer) -> None:
    if layer.activation not in ("silu", "swish", None):
        raise ValueError(f"GaudiRT GDN does not support conv activation={layer.activation!r}")
    if layer.A_log is None or layer.dt_bias is None:
        raise ValueError("GaudiRT GDN requires both A_log and dt_bias parameters")
    src_w = layer.conv_weights
    if src_w is None:
        raise ValueError("GaudiRT GDN requires conv_weights")
    src_ptr = src_w.data_ptr()
    if (
        getattr(layer, "_gaudirt_conv_weight_t", None) is None
        or getattr(layer, "_gaudirt_conv_weight_src_ptr", None) != src_ptr
        or getattr(layer, "_gaudirt_a_log_f32", None) is None
        or getattr(layer, "_gaudirt_dt_bias_f32", None) is None
    ):
        layer._gaudirt_conv_weight_t = gaudirt.mark_static(
            src_w.detach().transpose(0, 1).to(dtype=torch.float32).contiguous()
        )
        layer._gaudirt_a_log_f32 = gaudirt.mark_static(
            layer.A_log.detach().to(dtype=torch.float32).contiguous()
        )
        layer._gaudirt_dt_bias_f32 = gaudirt.mark_static(
            layer.dt_bias.detach().to(dtype=torch.float32).contiguous()
        )
        layer._gaudirt_bias_f32 = (
            gaudirt.mark_static(layer.bias.detach().to(dtype=torch.float32).contiguous())
            if layer.bias is not None
            else None
        )
        layer._gaudirt_conv_weight_src_ptr = src_ptr


def install_gdn_backend():
    """Lazily define and register GaudiRTGDNAttnBackend after ModelRunner finishes initializing."""
    global _GDN_BACKEND_CLS, _GDN_BACKEND_INSTALLED
    if _GDN_BACKEND_INSTALLED:
        return _GDN_BACKEND_CLS

    from sglang.srt.layers.attention.hybrid_linear_attn_backend import MambaAttnBackendBase
    import sglang.srt.layers.attention.linear.gdn_backend as gdn_backend_mod

    class GaudiRTGDNAttnBackend(MambaAttnBackendBase):
        """Gated DeltaNet attention backend delegating conv1d + recurrence to GaudiRT native ops."""

        needs_cpu_seq_lens: bool = False

        def __init__(self, model_runner):
            super().__init__(model_runner)
            self._model_runner = model_runner
            self._layers_prepared = False
            self._cache_indices = None
            self._query_start_loc = None
            self._has_initial_state = None
            self._decode_buf_cap = 0
            self._decode_iota = None
            self._decode_ones = None
            self._decode_pads = None
            self._ensure_decode_buffers(max(4096, int(self.req_to_token_pool.size) + 2))
            for layer_id in self.req_to_token_pool.mamba_map:
                layer_cache = self.req_to_token_pool.mamba2_layer_cache(layer_id)
                gaudirt.mark_static(layer_cache.conv[0])
                gaudirt.mark_static(layer_cache.temporal)

        def _ensure_decode_buffers(self, min_bs: int):
            if self._decode_buf_cap >= min_bs:
                return
            cap = max(4096, min_bs)
            self._decode_iota = torch.arange(0, cap + 1, dtype=torch.int32, device="cpu").to(self.device)
            self._decode_ones = torch.ones((cap,), dtype=torch.int32, device="cpu").to(self.device)
            self._decode_pads = torch.full((cap,), int(self.pad_slot_id), dtype=torch.int32, device="cpu").to(
                self.device
            )
            self._decode_buf_cap = cap

        def _prepare_model_layers_once(self):
            if self._layers_prepared:
                return
            model = getattr(self._model_runner, "model", None)
            if model is None:
                return
            prepare_model_hybrid_static_bindings(model)
            self._layers_prepared = True

        def init_forward_metadata(self, forward_batch):
            self._prepare_model_layers_once()
            fm = forward_batch.forward_mode
            is_draft_ext = getattr(fm, "is_draft_extend_v2", getattr(fm, "is_draft_extend", lambda: False))()
            if fm.is_target_verify() or is_draft_ext:
                raise ValueError(
                    f"GaudiRT GDN does not support speculative forward_mode={forward_batch.forward_mode}"
                )
            track_mask = getattr(forward_batch, "mamba_track_mask", None)
            if track_mask is not None and bool(track_mask.any().item()):
                raise ValueError("GaudiRT GDN does not support mamba state tracking")

            bs = int(forward_batch.batch_size)
            mamba_indices = self.req_to_token_pool.get_mamba_indices(forward_batch.req_pool_indices)
            mamba_indices = self._translate_mamba_indices(mamba_indices)
            if mamba_indices.device != self.device:
                idx_i32 = mamba_indices.to(device=self.device, dtype=torch.int32)
            elif mamba_indices.dtype != torch.int32:
                idx_i32 = mamba_indices.to(dtype=torch.int32, non_blocking=True)
            else:
                idx_i32 = mamba_indices
            if not idx_i32.is_contiguous():
                idx_i32 = idx_i32.contiguous()

            n_idx = idx_i32.shape[0]
            real_bs = getattr(forward_batch, "_original_batch_size", None)
            if real_bs is not None and int(real_bs) < n_idx:
                rbs = max(0, int(real_bs))
                self._ensure_decode_buffers(n_idx)
                padded = torch.empty((n_idx,), dtype=torch.int32, device=self.device)
                if rbs > 0:
                    padded[:rbs].copy_(idx_i32[:rbs], non_blocking=True)
                padded[rbs:n_idx].copy_(self._decode_pads[: n_idx - rbs], non_blocking=True)
                self._cache_indices = padded
            else:
                self._cache_indices = idx_i32

            if forward_batch.forward_mode.is_decode_or_idle():
                self._ensure_decode_buffers(bs)
                self._query_start_loc = self._decode_iota[: bs + 1]
                self._has_initial_state = self._decode_ones[:bs]
            else:
                seq_lens = getattr(forward_batch, "extend_seq_lens_cpu", None)
                seq_lens_t = (
                    torch.as_tensor(seq_lens, dtype=torch.int32, device="cpu")
                    if seq_lens is not None
                    else forward_batch.extend_seq_lens.detach().to(device="cpu", dtype=torch.int32)
                )
                qsl_cpu = torch.zeros((seq_lens_t.numel() + 1,), dtype=torch.int32, device="cpu")
                torch.cumsum(seq_lens_t, dim=0, out=qsl_cpu[1:])
                self._query_start_loc = qsl_cpu.to(self.device)

                prefix_lens = getattr(forward_batch, "extend_prefix_lens_cpu", None)
                prefix_t = (
                    torch.as_tensor(prefix_lens, dtype=torch.int32, device="cpu")
                    if prefix_lens is not None
                    else forward_batch.extend_prefix_lens.detach().to(device="cpu", dtype=torch.int32)
                )
                self._has_initial_state = (prefix_t > 0).to(dtype=torch.int32).to(self.device)

        def mark_capture_inputs(self):
            import torch._dynamo

            for tensor in (self._cache_indices, self._query_start_loc, self._has_initial_state):
                if tensor is not None:
                    torch._dynamo.mark_dynamic(tensor, 0)

        def _forward_gdn(self, layer, mixed_qkv: torch.Tensor, a: torch.Tensor, b: torch.Tensor, is_decode: bool):
            layer_cache = self.req_to_token_pool.mamba2_layer_cache(layer.layer_id)
            conv_states = gaudirt.mark_static(layer_cache.conv[0])
            ssm_states = gaudirt.mark_static(layer_cache.temporal)

            weight_t = getattr(layer, "_gaudirt_conv_weight_t", None)
            if weight_t is None:
                weight_t = layer.conv_weights.transpose(0, 1).to(dtype=torch.float32).contiguous()
            bias_f32 = getattr(layer, "_gaudirt_bias_f32", layer.bias)
            a_log_f32 = getattr(layer, "_gaudirt_a_log_f32", layer.A_log)
            dt_bias_f32 = getattr(layer, "_gaudirt_dt_bias_f32", layer.dt_bias)
            apply_silu = layer.activation in ("silu", "swish")

            if is_decode:
                mixed_qkv = torch.ops.gaudirt._causal_conv1d_update_validated(
                    mixed_qkv,
                    conv_states,
                    weight_t,
                    bias_f32,
                    self._cache_indices,
                    bool(apply_silu),
                    int(self.pad_slot_id),
                )
            else:
                mixed_qkv = torch.ops.gaudirt._causal_conv1d_fn_validated(
                    mixed_qkv,
                    conv_states,
                    weight_t,
                    bias_f32,
                    self._query_start_loc,
                    self._cache_indices,
                    self._has_initial_state,
                    bool(apply_silu),
                    int(self.pad_slot_id),
                )

            query, key, value = torch.split(mixed_qkv, [layer.q_dim, layer.k_dim, layer.v_dim], dim=-1)
            query = query.reshape(-1, layer.num_q_heads, layer.head_q_dim)
            key = key.reshape(-1, layer.num_k_heads, layer.head_k_dim)
            value = value.reshape(-1, layer.num_v_heads, layer.head_v_dim)
            return torch.ops.gaudirt._gdn_recurrent_validated(
                query,
                key,
                value,
                a,
                b,
                a_log_f32,
                dt_bias_f32,
                self._query_start_loc,
                self._cache_indices,
                self._has_initial_state,
                ssm_states,
                float(layer.head_k_dim**-0.5),
            )

        def forward_decode(self, layer, forward_batch, mixed_qkv, a, b, **kwargs):
            del forward_batch, kwargs
            return self._forward_gdn(layer, mixed_qkv, a, b, is_decode=True)

        def forward_extend(self, layer, forward_batch, mixed_qkv, a, b, **kwargs):
            del forward_batch, kwargs
            return self._forward_gdn(layer, mixed_qkv, a, b, is_decode=False)

    gdn_backend_mod.GDNAttnBackend = GaudiRTGDNAttnBackend
    gdn_backend_mod.maybe_set_default_flashinfer_gdn_prefill = lambda model_runner: None
    _GDN_BACKEND_CLS = GaudiRTGDNAttnBackend
    _GDN_BACKEND_INSTALLED = True
    return _GDN_BACKEND_CLS


def prepare_model_hybrid_static_bindings(model: torch.nn.Module) -> None:
    """Eagerly stage static FP32 GDN conv/gate tensors before FX capture."""
    from sglang.srt.layers.radix_linear_attention import RadixLinearAttention

    install_gdn_backend()
    for module in model.modules():
        if isinstance(module, RadixLinearAttention):
            _prepare_gdn_layer_weights(module)


def register_hybrid_attn():
    """Register OOT FLA norm classes, GDN projection split op, and MambaPool slot hooks."""
    global _HYBRID_ATTN_REGISTERED
    if _HYBRID_ATTN_REGISTERED:
        return

    if "sglang.srt.models.qwen3_next" in sys.modules:
        raise RuntimeError(
            "GaudiRT platform must initialize before importing sglang.srt.models.qwen3_next"
        )

    import sglang.kernels.ops.attention.fla.fused_norm_gate as fused_norm_mod
    import sglang.kernels.ops.attention.fla.layernorm_gated as ln_gated_mod
    import sglang.kernels.ops.attention.triton_gdn_fused_proj as gdn_proj_mod

    orig_split_op = gdn_proj_mod.fused_qkvzba_split_reshape_cat
    if not getattr(orig_split_op, "_gaudirt_oot", False):
        def _dispatch_qkvzba_split_reshape_cat(
            mixed_qkvz, mixed_ba, num_heads_qk, num_heads_v, head_qk, head_v
        ):
            if mixed_qkvz.device.type == "gaudirt":
                return _gaudirt_fused_qkvzba_split_reshape_cat(
                    mixed_qkvz, mixed_ba, num_heads_qk, num_heads_v, head_qk, head_v
                )
            return orig_split_op(mixed_qkvz, mixed_ba, num_heads_qk, num_heads_v, head_qk, head_v)

        _dispatch_qkvzba_split_reshape_cat._gaudirt_oot = True
        gdn_proj_mod.fused_qkvzba_split_reshape_cat = _dispatch_qkvzba_split_reshape_cat

    fused_norm_mod.FusedRMSNormGated = GaudiRTFusedRMSNormGated
    ln_gated_mod.RMSNorm = GaudiRTRMSNormGated

    _install_mamba_pool_oot_hooks()
    _HYBRID_ATTN_REGISTERED = True
