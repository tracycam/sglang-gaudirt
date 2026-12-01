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
        _supports_in_kernel_checkpoint_split: bool = True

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
            self._post_forward_track_pairs: tuple[torch.Tensor, torch.Tensor] | None = None
            self._unaligned_extend_plan: dict | None = None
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

        def has_unaligned_extend_track(self) -> bool:
            return self._unaligned_extend_plan is not None

        def post_forward_mamba_track(self, forward_batch) -> None:
            del forward_batch
            pairs = self._post_forward_track_pairs
            self._post_forward_track_pairs = None
            self._unaligned_extend_plan = None
            if pairs is None:
                return
            src_slots, dst_slots = pairs
            if src_slots.numel() > 0:
                self.req_to_token_pool.mamba_pool.copy_from(src_slots, dst_slots)

        def _resolve_track_slots_i32(self, forward_batch, rbs: int) -> torch.Tensor | None:
            track_indices = getattr(forward_batch, "mamba_track_indices", None)
            if track_indices is None or rbs <= 0:
                return None
            translated = self._translate_mamba_indices(track_indices[:rbs])
            if translated.device != self.device:
                t_i32 = translated.to(device=self.device, dtype=torch.int32, non_blocking=True)
            elif translated.dtype != torch.int32:
                t_i32 = translated.to(dtype=torch.int32, non_blocking=True)
            else:
                t_i32 = translated
            return t_i32.contiguous() if not t_i32.is_contiguous() else t_i32

        def init_forward_metadata(self, forward_batch):
            self._prepare_model_layers_once()
            self._post_forward_track_pairs = None
            self._unaligned_extend_plan = None
            fm = forward_batch.forward_mode
            is_draft_ext = getattr(fm, "is_draft_extend_v2", getattr(fm, "is_draft_extend", lambda: False))()
            if fm.is_target_verify() or is_draft_ext:
                raise ValueError(
                    f"GaudiRT GDN does not support speculative forward_mode={forward_batch.forward_mode}"
                )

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

                # Extra-buffer decode state tracking: compute tracked rows purely on CPU
                # from seq_lens_cpu % mamba_track_interval == 0 (zero D2H sync on every step).
                track_mask = getattr(forward_batch, "mamba_track_mask", None)
                if track_mask is not None and rbs > 0 and not fm.is_idle():
                    from sglang.srt.runtime_context import get_exec

                    interval = int(get_exec().mamba.mamba_track_interval)
                    seq_lens_cpu = getattr(forward_batch, "seq_lens_cpu", None)
                    if interval > 0 and seq_lens_cpu is not None:
                        sl_list = seq_lens_cpu.tolist() if isinstance(seq_lens_cpu, torch.Tensor) else seq_lens_cpu
                        tracked_rows = [
                            i for i in range(min(rbs, len(sl_list)))
                            if int(sl_list[i]) > 0 and (int(sl_list[i]) % interval) == 0
                        ]
                        if tracked_rows:
                            track_i32 = self._resolve_track_slots_i32(forward_batch, rbs)
                            if track_i32 is not None:
                                rows_t = torch.tensor(tracked_rows, dtype=torch.int64, device="cpu").to(
                                    self.device, non_blocking=True
                                )
                                src_slots = idx_i32[:rbs].index_select(0, rows_t)
                                dst_slots = track_i32.index_select(0, rows_t)
                                self._post_forward_track_pairs = (src_slots, dst_slots)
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

                # Extra-buffer extend state tracking:
                # - Aligned checkpoints copy work_slot -> track_slot after compiled forward.
                # - Unaligned mid-extend checkpoints split the request into two consecutive
                #   segments in _ext_qsl/_ext_cidx/_ext_hinit (has_init == -2 continues
                #   directly from VRF state + read-only x history in causal_conv1d_fn and
                #   gdn_wy_scan), staying 100% inside compiled BucketProgram with zero
                #   eager fallback and zero per-length recompilation.
                prefill_mask = getattr(forward_batch, "mamba_prefill_track_mask_cpu", None)
                track_seqlens = getattr(forward_batch, "mamba_track_seqlens_cpu", None)
                if prefill_mask is not None and track_seqlens is not None and rbs > 0:
                    from sglang.srt.runtime_context import mamba_cache_chunk_size

                    chunk_size = max(1, int(mamba_cache_chunk_size() or 64))
                    seq_list = [int(x) for x in seq_lens_t[:rbs].tolist()]
                    pref_list = [int(prefix_t[i]) if i < n_pref else 0 for i in range(rbs)]
                    aligned_rows: list[int] = []
                    pre_copy_rows: list[int] = []
                    split_at: dict[int, int] = {}
                    for i in range(min(rbs, len(prefill_mask), len(track_seqlens))):
                        if not prefill_mask[i]:
                            continue
                        ext_len = seq_list[i]
                        raw_track = int(track_seqlens[i]) - pref_list[i]
                        local_track = (raw_track // chunk_size) * chunk_size
                        if local_track <= 0:
                            pre_copy_rows.append(i)
                        elif local_track >= ext_len:
                            aligned_rows.append(i)
                        else:
                            split_at[i] = local_track
                    if pre_copy_rows or aligned_rows or split_at:
                        track_i32 = self._resolve_track_slots_i32(forward_batch, rbs)
                        if track_i32 is not None:
                            if aligned_rows:
                                al_t = torch.tensor(aligned_rows, dtype=torch.int64, device="cpu").to(
                                    self.device, non_blocking=True
                                )
                                self._post_forward_track_pairs = (
                                    idx_i32[:rbs].index_select(0, al_t),
                                    track_i32.index_select(0, al_t),
                                )
                            if split_at and self._supports_in_kernel_checkpoint_split:
                                # Any split request with a cached prefix copies work_slot -> track_slot
                                # before forward so segment 0 starts from the cached prefix state.
                                init_copy_rows = list(pre_copy_rows)
                                for i in sorted(split_at.keys()):
                                    if pref_list[i] > 0:
                                        init_copy_rows.append(i)
                                if init_copy_rows:
                                    pre_t = torch.tensor(init_copy_rows, dtype=torch.int64, device="cpu").to(
                                        self.device, non_blocking=True
                                    )
                                    self.req_to_token_pool.mamba_pool.copy_from(
                                        idx_i32[:rbs].index_select(0, pre_t),
                                        track_i32.index_select(0, pre_t),
                                    )
                                seg_ends: list[int] = []
                                seg_slot_src: list[int] = []
                                seg_hinit: list[int] = []
                                off = 0
                                for i in range(rbs):
                                    ln = seq_list[i]
                                    h_i = 1 if pref_list[i] > 0 else 0
                                    if i in split_at:
                                        sp = split_at[i]
                                        # Seg 0: [off, off + sp) -> writes checkpoint directly to track_slot
                                        seg_ends.append(off + sp)
                                        seg_slot_src.append(rbs + i)
                                        seg_hinit.append(h_i)
                                        # Seg 1: [off + sp, off + ln) -> continues in-VRF (-2) to work_slot
                                        seg_ends.append(off + ln)
                                        seg_slot_src.append(i)
                                        seg_hinit.append(-2)
                                    else:
                                        seg_ends.append(off + ln)
                                        seg_slot_src.append(i)
                                        seg_hinit.append(h_i)
                                    off += ln
                                n_segs = len(seg_ends)
                                if n_segs > self._ext_cap:
                                    raise RuntimeError(
                                        f"GaudiRT GDN: split extend segments {n_segs} exceeds capacity {self._ext_cap}"
                                    )
                                qsl_split = torch.full((self._ext_cap + 1,), -1, dtype=torch.int32)
                                qsl_split[0] = 0
                                qsl_split[1 : n_segs + 1] = torch.tensor(seg_ends, dtype=torch.int32)
                                self._ext_qsl.copy_(qsl_split)
                                hinit_split = torch.zeros((self._ext_cap,), dtype=torch.int32)
                                hinit_split[:n_segs] = torch.tensor(seg_hinit, dtype=torch.int32)
                                self._ext_hinit.copy_(hinit_split)
                                combined_slots = torch.cat([idx_i32[:rbs], track_i32[:rbs]], dim=0)
                                gather_idx = torch.tensor(seg_slot_src, dtype=torch.int64, device="cpu").to(
                                    self.device, non_blocking=True
                                )
                                self._ext_cidx[:n_segs].copy_(
                                    combined_slots.index_select(0, gather_idx), non_blocking=True
                                )
                                if n_segs < self._ext_cap:
                                    self._ext_cidx[n_segs : self._ext_cap].copy_(
                                        self._dec_pads[: self._ext_cap - n_segs], non_blocking=True
                                    )
                            else:
                                if pre_copy_rows:
                                    pre_t = torch.tensor(pre_copy_rows, dtype=torch.int64, device="cpu").to(
                                        self.device, non_blocking=True
                                    )
                                    self.req_to_token_pool.mamba_pool.copy_from(
                                        idx_i32[:rbs].index_select(0, pre_t),
                                        track_i32.index_select(0, pre_t),
                                    )
                                if split_at:
                                    u_rows = sorted(split_at.keys())
                                    u_t = torch.tensor(u_rows, dtype=torch.int64, device="cpu").to(
                                        self.device, non_blocking=True
                                    )
                                    p1_lens = [split_at.get(i, seq_list[i]) for i in range(rbs)]
                                    p2_lens = [seq_list[i] - split_at[i] for i in u_rows]
                                    p1_qsl = torch.full((self._ext_cap + 1,), -1, dtype=torch.int32)
                                    p1_qsl[0] = 0
                                    torch.cumsum(torch.tensor(p1_lens, dtype=torch.int32), dim=0, out=p1_qsl[1 : rbs + 1])
                                    p2_qsl = torch.full((self._ext_cap + 1,), -1, dtype=torch.int32)
                                    p2_qsl[0] = 0
                                    torch.cumsum(torch.tensor(p2_lens, dtype=torch.int32), dim=0, out=p2_qsl[1 : len(u_rows) + 1])
                                    p2_cidx = torch.full((self._ext_cap,), int(self.pad_slot_id), dtype=torch.int32, device=self.device)
                                    p2_cidx[: len(u_rows)].copy_(idx_i32[:rbs].index_select(0, u_t), non_blocking=True)
                                    p2_hinit = torch.zeros((self._ext_cap,), dtype=torch.int32)
                                    p2_hinit[: len(u_rows)] = 1
                                    self._unaligned_extend_plan = {
                                        "rbs": rbs,
                                        "seq_lens": seq_list,
                                        "split_at": split_at,
                                        "u_rows": u_rows,
                                        "p1_lens": p1_lens,
                                        "p2_lens": p2_lens,
                                        "p1_qsl": p1_qsl.to(self.device),
                                        "p1_cidx": self._ext_cidx,
                                        "p1_hinit": self._ext_hinit,
                                        "p2_qsl": p2_qsl.to(self.device),
                                        "p2_cidx": p2_cidx,
                                        "p2_hinit": p2_hinit.to(self.device),
                                        "snap_src": idx_i32[:rbs].index_select(0, u_t),
                                        "snap_dst": track_i32.index_select(0, u_t),
                                    }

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

        def _run_gdn_with_optional_split(
            self,
            *,
            mixed_qkv: torch.Tensor,
            conv_states: torch.Tensor,
            weight_t: torch.Tensor,
            bias_f32,
            a: torch.Tensor,
            b: torch.Tensor,
            a_log_f32: torch.Tensor,
            dt_bias_f32: torch.Tensor,
            ssm_states: torch.Tensor,
            num_k_heads: int,
            num_v_heads: int,
            head_k_dim: int,
            head_v_dim: int,
            apply_silu: bool,
            is_decode: bool,
            q_scale: float,
            lower_bound: float | None = None,
        ) -> torch.Tensor:
            def _invoke(qkv_in, a_in, b_in, qsl, cidx, hinit):
                args = (
                    qkv_in,
                    conv_states,
                    weight_t,
                    bias_f32,
                    a_in,
                    b_in,
                    a_log_f32,
                    dt_bias_f32,
                    qsl,
                    cidx,
                    hinit,
                    ssm_states,
                    num_k_heads,
                    num_v_heads,
                    head_k_dim,
                    head_v_dim,
                    apply_silu,
                    int(self.pad_slot_id),
                    is_decode,
                    q_scale,
                )
                if lower_bound is not None:
                    return torch.ops.gaudirt._gdn_attn_validated(*args, lower_bound)
                return torch.ops.gaudirt._gdn_attn_validated(*args)

            plan = None if is_decode else self._unaligned_extend_plan
            if plan is None:
                qsl = self._dec_qsl if is_decode else self._ext_qsl
                cidx = self._dec_cidx if is_decode else self._ext_cidx
                hinit = self._dec_hinit if is_decode else self._ext_hinit
                return _invoke(mixed_qkv, a, b, qsl, cidx, hinit)

            rbs = plan["rbs"]
            seq_lens = plan["seq_lens"]
            split_at = plan["split_at"]
            u_rows = plan["u_rows"]
            total_t = int(mixed_qkv.shape[0])
            active_t = sum(seq_lens)

            if rbs == 1 and 0 in split_at:
                s0 = split_at[0]
                out1 = _invoke(
                    mixed_qkv[:s0], a[:s0], b[:s0],
                    plan["p1_qsl"], plan["p1_cidx"], plan["p1_hinit"],
                )
                torch.ops.gaudirt._mamba_slot_copy_(conv_states.unsqueeze(0), plan["snap_src"], plan["snap_dst"])
                torch.ops.gaudirt._mamba_slot_copy_(ssm_states.unsqueeze(0), plan["snap_src"], plan["snap_dst"])
                out2 = _invoke(
                    mixed_qkv[s0:active_t], a[s0:active_t], b[s0:active_t],
                    plan["p2_qsl"], plan["p2_cidx"], plan["p2_hinit"],
                )
                if active_t < total_t:
                    pad_tail = torch.zeros((total_t - active_t, *out1.shape[1:]), dtype=out1.dtype, device=out1.device)
                    return torch.cat([out1, out2, pad_tail], dim=0)
                return torch.cat([out1, out2], dim=0)

            # General multi-request batch with mixed aligned/unaligned extend checkpoints.
            p1_qkv_parts, p1_a_parts, p1_b_parts = [], [], []
            p2_qkv_parts, p2_a_parts, p2_b_parts = [], [], []
            off = 0
            for i in range(rbs):
                ln = seq_lens[i]
                sp = split_at.get(i, ln)
                p1_qkv_parts.append(mixed_qkv[off : off + sp])
                p1_a_parts.append(a[off : off + sp])
                p1_b_parts.append(b[off : off + sp])
                if sp < ln:
                    p2_qkv_parts.append(mixed_qkv[off + sp : off + ln])
                    p2_a_parts.append(a[off + sp : off + ln])
                    p2_b_parts.append(b[off + sp : off + ln])
                off += ln
            out1 = _invoke(
                torch.cat(p1_qkv_parts, dim=0),
                torch.cat(p1_a_parts, dim=0),
                torch.cat(p1_b_parts, dim=0),
                plan["p1_qsl"], plan["p1_cidx"], plan["p1_hinit"],
            )
            torch.ops.gaudirt._mamba_slot_copy_(conv_states.unsqueeze(0), plan["snap_src"], plan["snap_dst"])
            torch.ops.gaudirt._mamba_slot_copy_(ssm_states.unsqueeze(0), plan["snap_src"], plan["snap_dst"])
            out2 = _invoke(
                torch.cat(p2_qkv_parts, dim=0),
                torch.cat(p2_a_parts, dim=0),
                torch.cat(p2_b_parts, dim=0),
                plan["p2_qsl"], plan["p2_cidx"], plan["p2_hinit"],
            )
            merged = []
            o1_off = 0
            o2_off = 0
            u_set = set(u_rows)
            for i in range(rbs):
                p1_l = plan["p1_lens"][i]
                merged.append(out1[o1_off : o1_off + p1_l])
                o1_off += p1_l
                if i in u_set:
                    p2_l = seq_lens[i] - p1_l
                    merged.append(out2[o2_off : o2_off + p2_l])
                    o2_off += p2_l
            if active_t < total_t:
                merged.append(torch.zeros((total_t - active_t, *out1.shape[1:]), dtype=out1.dtype, device=out1.device))
            return torch.cat(merged, dim=0)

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

            return self._run_gdn_with_optional_split(
                mixed_qkv=mixed_qkv,
                conv_states=conv_states,
                weight_t=weight_t,
                bias_f32=bias_f32,
                a=a,
                b=b,
                a_log_f32=a_log_f32,
                dt_bias_f32=dt_bias_f32,
                ssm_states=ssm_states,
                num_k_heads=int(layer.num_k_heads),
                num_v_heads=int(layer.num_v_heads),
                head_k_dim=int(layer.head_k_dim),
                head_v_dim=int(layer.head_v_dim),
                apply_silu=bool(apply_silu),
                is_decode=bool(is_decode),
                q_scale=float(layer.head_k_dim**-0.5),
            )

        def forward_decode(self, layer, forward_batch, mixed_qkv, a, b, **kwargs):
            del forward_batch, kwargs
            return self._forward_gdn(layer, mixed_qkv, a, b, is_decode=True)

        def forward_extend(self, layer, forward_batch, mixed_qkv, a, b, **kwargs):
            del forward_batch, kwargs
            return self._forward_gdn(layer, mixed_qkv, a, b, is_decode=False)

    class GaudiRTKDAAttnBackend(GaudiRTGDNAttnBackend):
        """Kimi Delta Attention backend delegating conv1d + KDA recurrence to GaudiRT native ops."""

        _supports_in_kernel_checkpoint_split: bool = False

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
            t = mixed_qkv.shape[0]
            if a.ndim == 3:
                a = a.squeeze(0)
            if b.ndim == 3:
                b = b.squeeze(0)
            a_3d = a.reshape(t, hv, hk)
            b_2d = b if b.ndim == 2 else b.reshape(t, hv)
            lower_bound = float(getattr(layer, "lower_bound", None) or 0.0)
            out = self._run_gdn_with_optional_split(
                mixed_qkv=mixed_qkv,
                conv_states=conv_states,
                weight_t=weight_t,
                bias_f32=bias_f32,
                a=a_3d,
                b=b_2d,
                a_log_f32=a_log_f32,
                dt_bias_f32=dt_bias_f32,
                ssm_states=ssm_states,
                num_k_heads=int(layer.num_k_heads),
                num_v_heads=hv,
                head_k_dim=hk,
                head_v_dim=int(layer.head_v_dim),
                apply_silu=bool(apply_silu),
                is_decode=bool(is_decode),
                q_scale=float(hk**-0.5),
                lower_bound=lower_bound,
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
