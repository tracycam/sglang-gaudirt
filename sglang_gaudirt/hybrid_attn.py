"""GaudiRT hybrid linear attention (Gated DeltaNet) and MambaPool OOT integration for SGLang."""

import sys

import gaudirt
import torch
from torch import nn

_HYBRID_ATTN_REGISTERED = False
_GDN_BACKEND_CLS = None
_KDA_BACKEND_CLS = None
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
    return mixed_qkv, z, b_grp.reshape(rows, num_heads_v), a_grp.reshape(rows, num_heads_v)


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
        if x.ndim == g.ndim + 1 and x.shape[0] == 1 and x.shape[1:] == g.shape:
            out = torch.ops.gaudirt.rms_norm_gated(
                x.squeeze(0), g, self.weight, float(self.eps), int(self._gaudirt_gate_mode), 1
            )
            return out.unsqueeze(0)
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

        # Ensure every per-layer slice starts on a 256B boundary without over-allocating
        # hundreds of empty slots on large-SSM models (e.g. 128 slots = 18 GB for 48L GDN).
        import math

        slot_align = 1
        conv_dtypes = (
            cache_params.dtype.conv
            if isinstance(cache_params.dtype.conv, (tuple, list))
            else (cache_params.dtype.conv,) * len(cache_params.shape.conv)
        )
        for shape, dtype in zip(cache_params.shape.conv, conv_dtypes):
            slot_bytes = math.prod(int(d) for d in shape) * torch.empty((), dtype=dtype).element_size()
            slot_align = math.lcm(slot_align, 256 // math.gcd(256, max(slot_bytes, 1)))
        temp_bytes = (
            math.prod(int(d) for d in cache_params.shape.temporal)
            * torch.empty((), dtype=cache_params.dtype.temporal).element_size()
        )
        slot_align = math.lcm(slot_align, 256 // math.gcd(256, max(temp_bytes, 1)))
        alloc_size = ((size + 1 + slot_align - 1) // slot_align) * slot_align - 1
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
        hv = int(layer.num_v_heads)
        hk = int(layer.head_k_dim)
        layer._gaudirt_conv_weight_t = gaudirt.mark_static(
            src_w.detach().transpose(0, 1).to(dtype=torch.float32).contiguous()
        )
        layer._gaudirt_a_log_f32 = gaudirt.mark_static(
            layer.A_log.detach().to(dtype=torch.float32).reshape(hv).contiguous()
        )
        dt_raw = layer.dt_bias.detach().to(dtype=torch.float32)
        dt_shape = (hv, hk) if dt_raw.numel() == hv * hk else (hv,)
        layer._gaudirt_dt_bias_f32 = gaudirt.mark_static(dt_raw.reshape(dt_shape).contiguous())
        layer._gaudirt_bias_f32 = (
            gaudirt.mark_static(layer.bias.detach().to(dtype=torch.float32).contiguous())
            if layer.bias is not None
            else None
        )
        layer._gaudirt_conv_weight_src_ptr = src_ptr


def install_gdn_backend():
    """Lazily define and register GaudiRT GDN and KDA backends after ModelRunner initializes."""
    global _GDN_BACKEND_CLS, _KDA_BACKEND_CLS, _GDN_BACKEND_INSTALLED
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
            self._dec_cap = 8192
            self._ext_cap = max(1024, 1 << (max(1, int(self.req_to_token_pool.size) + 2) - 1).bit_length())
            pad_id = int(self.pad_slot_id)
            self._dec_pads = torch.full((max(self._dec_cap, self._ext_cap),), pad_id, dtype=torch.int32, device="cpu").to(
                self.device
            )
            self._dec_qsl = gaudirt.mark_static(
                torch.arange(0, self._dec_cap + 1, dtype=torch.int32, device="cpu").to(self.device)
            )
            self._dec_hinit = gaudirt.mark_static(
                torch.ones((self._dec_cap,), dtype=torch.int32, device="cpu").to(self.device)
            )
            self._dec_cidx = gaudirt.mark_static(
                torch.full((self._dec_cap,), pad_id, dtype=torch.int32, device="cpu").to(self.device)
            )
            self._ext_qsl = gaudirt.mark_static(
                torch.full((self._ext_cap + 1,), -1, dtype=torch.int32, device="cpu").to(self.device)
            )
            self._ext_hinit = gaudirt.mark_static(
                torch.zeros((self._ext_cap,), dtype=torch.int32, device="cpu").to(self.device)
            )
            self._ext_cidx = gaudirt.mark_static(
                torch.full((self._ext_cap,), pad_id, dtype=torch.int32, device="cpu").to(self.device)
            )
            self._layer_caches: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            for layer_id in self.req_to_token_pool.mamba_map:
                layer_cache = self.req_to_token_pool.mamba2_layer_cache(layer_id)
                self._layer_caches[int(layer_id)] = (
                    gaudirt.mark_static(layer_cache.conv[0]),
                    gaudirt.mark_static(layer_cache.temporal),
                )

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
            mapping = getattr(self.req_to_token_pool, "req_index_to_mamba_index_mapping", None)
            if isinstance(mapping, torch.Tensor) and mapping.device.type == "gaudirt":
                mamba_indices = torch.ops.gaudirt._index_select_validated(
                    mapping, 0, forward_batch.req_pool_indices
                )
            else:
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

            n_idx = int(idx_i32.shape[0])
            real_bs = getattr(forward_batch, "_original_batch_size", None)
            rbs = n_idx if real_bs is None else max(0, min(n_idx, int(real_bs)))

            if forward_batch.forward_mode.is_decode_or_idle():
                if max(bs, n_idx) > self._dec_cap:
                    raise RuntimeError(
                        f"GaudiRT GDN: decode batch_size {max(bs, n_idx)} exceeds static capacity {self._dec_cap}"
                    )
                if rbs > 0:
                    self._dec_cidx[:rbs].copy_(idx_i32[:rbs], non_blocking=True)
                pad_end = min(self._dec_cap, max(n_idx, 1 << (max(1, bs) - 1).bit_length()))
                if pad_end > rbs:
                    self._dec_cidx[rbs:pad_end].copy_(self._dec_pads[: pad_end - rbs], non_blocking=True)
            else:
                seq_lens = getattr(forward_batch, "extend_seq_lens_cpu", None)
                seq_lens_t = (
                    torch.as_tensor(seq_lens, dtype=torch.int32, device="cpu")
                    if seq_lens is not None
                    else forward_batch.extend_seq_lens.detach().to(device="cpu", dtype=torch.int32)
                )
                n_ext = int(seq_lens_t.numel())
                if max(n_ext, n_idx) > self._ext_cap:
                    raise RuntimeError(
                        f"GaudiRT GDN: extend batch_size {max(n_ext, n_idx)} exceeds static capacity {self._ext_cap}"
                    )
                if rbs > 0:
                    self._ext_cidx[:rbs].copy_(idx_i32[:rbs], non_blocking=True)
                if rbs < self._ext_cap:
                    self._ext_cidx[rbs : self._ext_cap].copy_(
                        self._dec_pads[: self._ext_cap - rbs], non_blocking=True
                    )

                qsl_cpu = torch.full((self._ext_cap + 1,), -1, dtype=torch.int32)
                qsl_cpu[0] = 0
                if n_ext > 0:
                    torch.cumsum(seq_lens_t, dim=0, out=qsl_cpu[1 : n_ext + 1])
                self._ext_qsl.copy_(qsl_cpu)

                prefix_lens = getattr(forward_batch, "extend_prefix_lens_cpu", None)
                prefix_t = (
                    torch.as_tensor(prefix_lens, dtype=torch.int32, device="cpu")
                    if prefix_lens is not None
                    else forward_batch.extend_prefix_lens.detach().to(device="cpu", dtype=torch.int32)
                )
                hinit_cpu = torch.zeros((self._ext_cap,), dtype=torch.int32)
                n_pref = min(n_ext, int(prefix_t.numel()))
                if n_pref > 0:
                    hinit_cpu[:n_pref] = (prefix_t[:n_pref] > 0).to(dtype=torch.int32)
                self._ext_hinit.copy_(hinit_cpu)

        def mark_capture_inputs(self):
            self._prepare_model_layers_once()
            for buf in (
                self._dec_qsl,
                self._dec_cidx,
                self._dec_hinit,
                self._ext_qsl,
                self._ext_cidx,
                self._ext_hinit,
            ):
                gaudirt.mark_static(buf)
            for conv_st, ssm_st in self._layer_caches.values():
                gaudirt.mark_static(conv_st)
                gaudirt.mark_static(ssm_st)
            model = getattr(self._model_runner, "model", None)
            if model is not None:
                from sglang.srt.layers.radix_linear_attention import RadixLinearAttention

                for module in model.modules():
                    if isinstance(module, RadixLinearAttention):
                        for attr in (
                            "_gaudirt_conv_weight_t",
                            "_gaudirt_a_log_f32",
                            "_gaudirt_dt_bias_f32",
                            "_gaudirt_bias_f32",
                        ):
                            gaudirt.mark_static(getattr(module, attr, None))

        def _forward_gdn(self, layer, mixed_qkv: torch.Tensor, a: torch.Tensor, b: torch.Tensor, is_decode: bool):
            lid = int(layer.layer_id)
            if lid in self._layer_caches:
                conv_states, ssm_states = self._layer_caches[lid]
            else:
                layer_cache = self.req_to_token_pool.mamba2_layer_cache(layer.layer_id)
                conv_states, ssm_states = layer_cache.conv[0], layer_cache.temporal

            weight_t = getattr(layer, "_gaudirt_conv_weight_t", None)
            if weight_t is None:
                weight_t = layer.conv_weights.transpose(0, 1).to(dtype=torch.float32).contiguous()
            bias_f32 = getattr(layer, "_gaudirt_bias_f32", layer.bias)
            a_log_f32 = getattr(layer, "_gaudirt_a_log_f32", layer.A_log)
            dt_bias_f32 = getattr(layer, "_gaudirt_dt_bias_f32", layer.dt_bias)
            apply_silu = layer.activation in ("silu", "swish")
            qsl = self._dec_qsl if is_decode else self._ext_qsl
            cidx = self._dec_cidx if is_decode else self._ext_cidx
            hinit = self._dec_hinit if is_decode else self._ext_hinit

            return torch.ops.gaudirt._gdn_attn_validated(
                mixed_qkv,
                conv_states,
                weight_t,
                bias_f32,
                a,
                b,
                a_log_f32,
                dt_bias_f32,
                qsl,
                cidx,
                hinit,
                ssm_states,
                int(layer.num_k_heads),
                int(layer.num_v_heads),
                int(layer.head_k_dim),
                int(layer.head_v_dim),
                bool(apply_silu),
                int(self.pad_slot_id),
                bool(is_decode),
                float(layer.head_k_dim**-0.5),
            )

        def forward_decode(self, layer, forward_batch, mixed_qkv, a, b, **kwargs):
            del forward_batch, kwargs
            return self._forward_gdn(layer, mixed_qkv, a, b, is_decode=True)

        def forward_extend(self, layer, forward_batch, mixed_qkv, a, b, **kwargs):
            del forward_batch, kwargs
            return self._forward_gdn(layer, mixed_qkv, a, b, is_decode=False)

    class GaudiRTKDAAttnBackend(GaudiRTGDNAttnBackend):
        """Kimi Delta Attention backend delegating conv1d + KDA recurrence to GaudiRT native ops."""

        def __init__(self, model_runner):
            super().__init__(model_runner)
            # KimiLinearStateShape allocates conv as [num_slots, W-1, D_total]; reinterpret
            # each contiguous slot in-place as [num_slots, D_total, W-1] for GaudiRT conv1d.
            for lid, (conv_st, ssm_st) in list(self._layer_caches.items()):
                if conv_st.ndim == 3 and conv_st.shape[1] < conv_st.shape[2]:
                    conv_view = gaudirt.mark_static(
                        conv_st.view(conv_st.shape[0], conv_st.shape[2], conv_st.shape[1])
                    )
                    self._layer_caches[lid] = (conv_view, ssm_st)

        def _forward_kda(self, layer, mixed_qkv: torch.Tensor, a: torch.Tensor, b: torch.Tensor, is_decode: bool):
            lid = int(layer.layer_id)
            if lid in self._layer_caches:
                conv_states, ssm_states = self._layer_caches[lid]
            else:
                layer_cache = self.req_to_token_pool.mamba2_layer_cache(layer.layer_id)
                conv_states, ssm_states = layer_cache.conv[0], layer_cache.temporal
                if conv_states.ndim == 3 and conv_states.shape[1] < conv_states.shape[2]:
                    conv_states = conv_states.view(
                        conv_states.shape[0], conv_states.shape[2], conv_states.shape[1]
                    )

            weight_t = getattr(layer, "_gaudirt_conv_weight_t", None)
            if weight_t is None:
                weight_t = layer.conv_weights.transpose(0, 1).to(dtype=torch.float32).contiguous()
            bias_f32 = getattr(layer, "_gaudirt_bias_f32", layer.bias)
            hv = int(layer.num_v_heads)
            hk = int(layer.head_k_dim)
            a_log_f32 = getattr(layer, "_gaudirt_a_log_f32", None)
            if a_log_f32 is None:
                a_log_f32 = layer.A_log.to(dtype=torch.float32).reshape(hv).contiguous()
            dt_bias_f32 = getattr(layer, "_gaudirt_dt_bias_f32", None)
            if dt_bias_f32 is None:
                dt_bias_f32 = layer.dt_bias.to(dtype=torch.float32).reshape(hv, hk).contiguous()
            apply_silu = layer.activation in ("silu", "swish")
            qsl = self._dec_qsl if is_decode else self._ext_qsl
            cidx = self._dec_cidx if is_decode else self._ext_cidx
            hinit = self._dec_hinit if is_decode else self._ext_hinit
            t = mixed_qkv.shape[0]
            if a.ndim == 3:
                a = a.squeeze(0)
            if b.ndim == 3:
                b = b.squeeze(0)
            a_3d = a.reshape(t, hv, hk)
            b_2d = b if b.ndim == 2 else b.reshape(t, hv)
            lower_bound = float(getattr(layer, "lower_bound", None) or 0.0)

            out = torch.ops.gaudirt._gdn_attn_validated(
                mixed_qkv,
                conv_states,
                weight_t,
                bias_f32,
                a_3d,
                b_2d,
                a_log_f32,
                dt_bias_f32,
                qsl,
                cidx,
                hinit,
                ssm_states,
                int(layer.num_k_heads),
                hv,
                hk,
                int(layer.head_v_dim),
                bool(apply_silu),
                int(self.pad_slot_id),
                bool(is_decode),
                float(hk**-0.5),
                lower_bound,
            )
            return out.unsqueeze(0)

        def forward_decode(self, layer, forward_batch, mixed_qkv, a, b, **kwargs):
            del forward_batch, kwargs
            return self._forward_kda(layer, mixed_qkv, a, b, is_decode=True)

        def forward_extend(self, layer, forward_batch, mixed_qkv, a, b, **kwargs):
            del forward_batch, kwargs
            return self._forward_kda(layer, mixed_qkv, a, b, is_decode=False)

    gdn_backend_mod.GDNAttnBackend = GaudiRTGDNAttnBackend
    gdn_backend_mod.maybe_set_default_flashinfer_gdn_prefill = lambda model_runner: None
    gdn_backend_mod.flashinfer_gdn_prefill_default = lambda model_runner: None
    _GDN_BACKEND_CLS = GaudiRTGDNAttnBackend
    _KDA_BACKEND_CLS = GaudiRTKDAAttnBackend
    _GDN_BACKEND_INSTALLED = True
    return _GDN_BACKEND_CLS


def get_kda_backend_cls():
    install_gdn_backend()
    return _KDA_BACKEND_CLS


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
    try:
        from sglang.kernels.ops.layernorm import mhc as mhc_mod
    except ImportError:
        mhc_mod = None
    if mhc_mod is not None and hasattr(mhc_mod, "register_oot_mhc"):
        def _gaudirt_hc_pre(
            x, hc_fn, hc_scale, hc_base, hc_mult, rms_eps, hc_eps, sinkhorn_iters,
            post_mult_value=2.0, hc_norm_weight=None, out_norm_weight=None, out_norm_eps=None,
        ):
            del out_norm_weight, out_norm_eps
            if x.device.type != "gaudirt" or hc_mult != 4 or (x.shape[-1] % 512) != 0:
                return None
            fn = hc_fn if hc_norm_weight is None else hc_fn * hc_norm_weight
            y, h_res, h_post = torch.ops.gaudirt.mhc_pre(
                x, fn, hc_scale, hc_base,
                float(rms_eps), float(hc_eps), float(hc_eps),
                float(post_mult_value), int(sinkhorn_iters),
            )
            return y, h_res, h_post, False

        def _gaudirt_hc_post(x, residual, h_post, h_res, hc_mult):
            if x.device.type != "gaudirt" or hc_mult != 4 or (x.shape[-1] % 128) != 0:
                return None
            return torch.ops.gaudirt.mhc_post(x, residual, h_post, h_res)

        mhc_mod.register_oot_mhc(_gaudirt_hc_pre, _gaudirt_hc_post)

    _install_mamba_pool_oot_hooks()
    _HYBRID_ATTN_REGISTERED = True
