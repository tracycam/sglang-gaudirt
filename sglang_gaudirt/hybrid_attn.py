# SPDX-License-Identifier: Apache-2.0
"""Gaudi2 native Gated Delta Network (GDN) & Hybrid linear-attention backend."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import torch

from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)

_PAD_SLOT_ID = -1


def _is_2d_row_strided(t: torch.Tensor) -> bool:
    if t.is_contiguous():
        return True
    if t.dim() != 2:
        return False
    rows, cols = int(t.shape[0]), int(t.shape[1])
    return (cols <= 1 or t.stride(1) == 1) and (rows <= 1 or t.stride(0) >= cols)


@dataclass
class _ExtendTrackPlan:
    """Precomputed MambaRadixCache `extra_buffer` checkpoint plan for an extend batch."""

    track_src_i64: torch.Tensor
    track_dst_i64: torch.Tensor
    is_split: bool = False
    # Fast-path zero-copy single-sequence split `[0:single_split_pos]` / `[single_split_pos:]`.
    single_split_pos: int = 0
    # General multi-sequence split indices/metadata (computed once per batch, reused across all GDN layers).
    pass1_tok_idx: Optional[torch.Tensor] = None
    pass2_tok_idx: Optional[torch.Tensor] = None
    qsl1_i32: Optional[torch.Tensor] = None
    qsl2_i32: Optional[torch.Tensor] = None
    cache2_i32: Optional[torch.Tensor] = None
    has_init2_i32: Optional[torch.Tensor] = None


@dataclass
class _GDNForwardMetadata:
    batch_size: int
    query_start_loc_i32: torch.Tensor
    cache_indices_i32: torch.Tensor
    has_initial_state_i32: torch.Tensor
    mamba_track_indices: Optional[torch.Tensor] = None
    mamba_track_mask: Optional[torch.Tensor] = None
    decode_track_src_i64: Optional[torch.Tensor] = None
    decode_track_dst_i64: Optional[torch.Tensor] = None
    extend_track_plan: Optional[_ExtendTrackPlan] = None
    is_target_verify: bool = False
    draft_token_num: int = 1
    parent_idx_i32: Optional[torch.Tensor] = None


class GaudiGDNBackend(AttentionBackend):
    """Zero-Triton GDN linear-attention backend powered by GaudiRT kernels.

    Consumes SGLang's native `MambaPool` directly with zero extra HBM:
      - `mamba_cache.conv[0]` is viewed once at init as `[L, slots, W-1, D]`
        (matching `torch.ops.gaudi.causal_conv1d_*` directly with zero copy).
      - `mamba_cache.temporal` already has shape `[L, slots, HV, V, K]`
        (matching `torch.ops.gaudi.delta_rule_*` 1:1).
    """

    needs_cpu_seq_lens: bool = False

    def __init__(self, model_runner: "ModelRunner"):
        super().__init__()
        self.model_runner = model_runner
        self.device = model_runner.device
        self.req_to_token_pool = model_runner.req_to_token_pool
        self.token_to_kv_pool = model_runner.token_to_kv_pool
        self.forward_metadata: Optional[_GDNForwardMetadata] = None

        # View MambaPool conv_state in-place from [L, S, D, W-1] -> [L, S, W-1, D]
        # while it is zero-initialized. MambaPool.clear_slots/copy_from only index
        # dims 0 and 1, so this preserves all pool invariants with zero extra HBM.
        mamba_cache = self.req_to_token_pool.mamba_pool.mamba_cache
        conv0 = mamba_cache.conv[0]
        if conv0.dim() == 4 and conv0.shape[2] > conv0.shape[3]:
            L, S, D, W_m1 = conv0.shape
            mamba_cache.conv[0] = conv0.view(L, S, W_m1, D)
        inter_conv_list = getattr(mamba_cache, "intermediate_conv_window", None)
        if inter_conv_list is not None and len(inter_conv_list) > 0:
            ic0 = inter_conv_list[0]
            if ic0.dim() == 5 and ic0.shape[3] > ic0.shape[4]:
                L, S, K, D, W_m1 = ic0.shape
                inter_conv_list[0] = ic0.view(L, S, K, W_m1, D)

        # Per-layer cached transposed conv weights [W, D] and FP32 (A_log, dt_bias)
        # populated lazily on first eager/warmup call (zero runtime work in capture).
        self._conv_w_cache: Dict[int, Tuple[int, torch.Tensor]] = {}
        self._gate_param_cache: Dict[
            int, Tuple[int, int, torch.Tensor, torch.Tensor]
        ] = {}

        # Static graph-capture buffers.
        self._cg_state_indices_list: List[torch.Tensor] = []
        self._cg_qsl_list: List[torch.Tensor] = []
        self._cg_has_init_list: List[torch.Tensor] = []
        self._cg_track_indices_buf: Optional[torch.Tensor] = None

    def _state_layer_cache(self, layer_id: int):
        from sglang.srt.mem_cache.kv.decl import STATE_PART

        state = self.token_to_kv_pool.layer_router.read(layer_id, STATE_PART)
        return state.view.mamba2_layer_cache(state.view_layer_id)

    def _get_conv_weight(self, layer: "RadixLinearAttention") -> torch.Tensor:
        w = layer.conv_weights
        ptr = int(w.data_ptr())
        cached = self._conv_w_cache.get(layer.layer_id)
        if cached is not None and cached[0] == ptr:
            return cached[1]
        # SGLang stores conv_weights as [D, W]; GaudiRT expects [W, D] contiguous.
        if w.dim() == 3 and w.shape[1] == 1:
            w = w.squeeze(1)
        w_t = w.transpose(0, 1).to(torch.bfloat16).contiguous()
        self._conv_w_cache[layer.layer_id] = (ptr, w_t)
        return w_t

    def _get_gate_params(
        self, layer: "RadixLinearAttention"
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        a_log = layer.A_log
        dt_bias = layer.dt_bias
        p_a = int(a_log.data_ptr())
        p_b = int(dt_bias.data_ptr())
        cached = self._gate_param_cache.get(layer.layer_id)
        if cached is not None and cached[0] == p_a and cached[1] == p_b:
            return cached[2], cached[3]
        # GaudiRT delta_rule_prepare_gates requires matching dtype for A_log & dt_bias.
        a_f32 = a_log.to(torch.float32).contiguous()
        b_f32 = dt_bias.to(torch.float32).contiguous()
        self._gate_param_cache[layer.layer_id] = (p_a, p_b, a_f32, b_f32)
        return a_f32, b_f32

    def support_triton(self) -> bool:
        return False

    @property
    def state_tracking_indices(self) -> Optional[torch.Tensor]:
        return (
            None
            if self.forward_metadata is None
            else self.forward_metadata.mamba_track_indices
        )

    def forward_state_slots(
        self, num_requests: int, track_ids: Optional[torch.Tensor]
    ):
        from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardStateSlots

        md = self.forward_metadata
        assert md is not None, "GaudiGDNBackend: no forward metadata prepared"
        track = None
        if track_ids is not None:
            assert md.mamba_track_indices is not None
            track = md.mamba_track_indices[:num_requests]
        return ForwardStateSlots(
            md.cache_indices_i32[:num_requests],
            track,
            None,
        )

    def get_cuda_graph_seq_len_fill_value(self) -> int:
        return 1

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int) -> None:
        self._cg_state_indices_list = []
        self._cg_qsl_list = []
        self._cg_has_init_list = []
        for bs in range(1, max_bs + 1):
            self._cg_state_indices_list.append(
                torch.full((bs,), _PAD_SLOT_ID, dtype=torch.int32, device=self.device)
            )
            self._cg_qsl_list.append(
                torch.arange(0, bs + 1, dtype=torch.int32, device=self.device)
            )
            self._cg_has_init_list.append(
                torch.ones((bs,), dtype=torch.int32, device=self.device)
            )
        self._cg_track_indices_buf = torch.zeros(
            (max_bs,), dtype=torch.int64, device=self.device
        )

    def _resolve_mamba_indices(
        self, req_pool_indices: torch.Tensor, as_int32: bool = True
    ) -> torch.Tensor:
        idx = self.req_to_token_pool.get_mamba_indices(req_pool_indices)
        if hasattr(self.req_to_token_pool, "translate_mamba_indices"):
            idx = self.req_to_token_pool.translate_mamba_indices(idx)
        if as_int32 and idx.dtype != torch.int32:
            idx = idx.to(torch.int32)
        return idx if idx.is_contiguous() else idx.contiguous()

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ) -> None:
        bs = int(forward_batch.batch_size)
        num_padding = (
            0
            if in_capture
            else int(getattr(forward_batch, "num_padding", 0) or 0)
        )
        req_idx = forward_batch.req_pool_indices[:bs]
        static_idx = self._cg_state_indices_list[bs - 1]
        if num_padding > 0:
            req_idx = req_idx.clone()
            req_idx[bs - num_padding :] = 0
            mamba_idx = self._resolve_mamba_indices(req_idx, as_int32=True)
            mamba_idx = mamba_idx.clone()
            mamba_idx[bs - num_padding :] = _PAD_SLOT_ID
            static_idx.copy_(mamba_idx)
        else:
            # Direct int64 -> int32 zero-allocation 2D-EDMA narrowing into static_idx.
            mamba_idx = self._resolve_mamba_indices(req_idx, as_int32=False)
            static_idx.copy_(mamba_idx)

        track_indices = getattr(forward_batch, "mamba_track_indices", None)
        track_buf = None
        if track_indices is not None and self._cg_track_indices_buf is not None:
            track_buf = self._cg_track_indices_buf[:bs]
            if hasattr(self.req_to_token_pool, "translate_mamba_indices"):
                track_indices = self.req_to_token_pool.translate_mamba_indices(
                    track_indices
                )
            track_buf.copy_(track_indices[:bs])

        is_verify = forward_batch.forward_mode.is_target_verify()
        spec_info = getattr(forward_batch, "spec_info", None)
        draft_token_num = (
            int(spec_info.draft_token_num)
            if (is_verify and spec_info is not None and spec_info.draft_token_num)
            else 1
        )

        self.forward_metadata = _GDNForwardMetadata(
            batch_size=bs,
            query_start_loc_i32=self._cg_qsl_list[bs - 1],
            cache_indices_i32=static_idx,
            has_initial_state_i32=self._cg_has_init_list[bs - 1],
            mamba_track_indices=track_buf,
            mamba_track_mask=getattr(forward_batch, "mamba_track_mask", None),
            is_target_verify=is_verify,
            draft_token_num=draft_token_num,
            parent_idx_i32=None,
        )

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch) -> None:
        return None

    def init_forward_metadata(self, forward_batch: ForwardBatch) -> None:
        bs = int(forward_batch.batch_size)
        mamba_idx = self._resolve_mamba_indices(forward_batch.req_pool_indices)
        orig_bs = getattr(forward_batch, "_original_batch_size", None)
        if orig_bs is not None and orig_bs < mamba_idx.shape[0]:
            mamba_idx = mamba_idx.clone()
            mamba_idx[orig_bs:] = _PAD_SLOT_ID

        is_verify = forward_batch.forward_mode.is_target_verify()
        spec_info = getattr(forward_batch, "spec_info", None)
        draft_token_num = 1

        if forward_batch.forward_mode.is_decode_or_idle():
            qsl = torch.arange(0, bs + 1, dtype=torch.int32, device=self.device)
            has_init = torch.ones((bs,), dtype=torch.int32, device=self.device)
        elif is_verify:
            draft_token_num = int(spec_info.draft_token_num)
            qsl = (
                torch.arange(0, bs + 1, dtype=torch.int32, device=self.device)
                * draft_token_num
            )
            has_init = torch.ones((bs,), dtype=torch.int32, device=self.device)
        elif forward_batch.forward_mode.is_extend():
            qsl = torch.empty((bs + 1,), dtype=torch.int32, device=self.device)
            qsl[:bs] = forward_batch.extend_start_loc.to(torch.int32)
            qsl[bs] = (
                forward_batch.extend_start_loc[-1] + forward_batch.extend_seq_lens[-1]
            ).to(torch.int32)
            has_init = (
                (forward_batch.extend_prefix_lens > 0).to(torch.int32).contiguous()
            )
        else:
            raise ValueError(
                f"GaudiGDNBackend: unsupported forward_mode {forward_batch.forward_mode}"
            )

        track_indices = getattr(forward_batch, "mamba_track_indices", None)
        if track_indices is not None and hasattr(
            self.req_to_token_pool, "translate_mamba_indices"
        ):
            track_indices = self.req_to_token_pool.translate_mamba_indices(
                track_indices
            )

        track_mask = getattr(forward_batch, "mamba_track_mask", None)
        decode_track_src = None
        decode_track_dst = None
        extend_track_plan = None

        if (
            forward_batch.forward_mode.is_decode()
            and not is_verify
            and track_mask is not None
            and track_indices is not None
        ):
            decode_track_src, decode_track_dst = self._build_decode_track_pairs(
                forward_batch, mamba_idx, track_indices, track_mask
            )
        elif (
            forward_batch.forward_mode.is_extend()
            and not is_verify
            and track_mask is not None
            and track_indices is not None
            and getattr(forward_batch, "mamba_track_seqlens", None) is not None
        ):
            extend_track_plan = self._build_extend_track_plan(
                forward_batch, mamba_idx, track_indices, track_mask
            )

        self.forward_metadata = _GDNForwardMetadata(
            batch_size=bs,
            query_start_loc_i32=qsl,
            cache_indices_i32=mamba_idx,
            has_initial_state_i32=has_init,
            mamba_track_indices=track_indices,
            mamba_track_mask=track_mask,
            decode_track_src_i64=decode_track_src,
            decode_track_dst_i64=decode_track_dst,
            extend_track_plan=extend_track_plan,
            is_target_verify=is_verify,
            draft_token_num=draft_token_num,
            parent_idx_i32=None,
        )

    def _build_decode_track_pairs(
        self,
        forward_batch: ForwardBatch,
        cache_indices_i32: torch.Tensor,
        track_indices: torch.Tensor,
        track_mask: torch.Tensor,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Resolve `(src_slots, dst_slots)` for decode track crossings with zero sync on non-crossing steps."""
        raw_bs = int(
            getattr(forward_batch, "_original_batch_size", None)
            or forward_batch.batch_size
        )
        seq_cpu = getattr(forward_batch, "seq_lens_cpu", None)
        from sglang.srt.runtime_context import get_exec

        interval = int(getattr(get_exec().mamba, "mamba_track_interval", 0) or 0)
        if seq_cpu is not None and interval > 0 and seq_cpu.numel() >= raw_bs:
            cpu_mask = (seq_cpu[:raw_bs] % interval) == 0
            if not bool(cpu_mask.any().item()):
                return None, None
            mask_idx = torch.nonzero(cpu_mask, as_tuple=False).reshape(-1).to(self.device)
        else:
            mask_idx = torch.nonzero(track_mask[:raw_bs], as_tuple=False).reshape(-1)
            if mask_idx.numel() == 0:
                return None, None
        src = cache_indices_i32[:raw_bs].index_select(0, mask_idx).to(torch.int64)
        dst = track_indices[:raw_bs].index_select(0, mask_idx).to(torch.int64)
        valid = (src >= 0) & (dst >= 0)
        if not bool(valid.all().item()):
            src = src[valid]
            dst = dst[valid]
        if src.numel() == 0:
            return None, None
        return src, dst

    def _build_extend_track_plan(
        self,
        forward_batch: ForwardBatch,
        cache_indices_i32: torch.Tensor,
        track_indices: torch.Tensor,
        track_mask: torch.Tensor,
    ) -> Optional[_ExtendTrackPlan]:
        """Build exact zero-extra-HBM checkpoint plan for extend/prefill MambaRadixCache."""
        bs = int(forward_batch.batch_size)
        mask_cpu = track_mask[:bs].to("cpu").tolist()
        if not any(mask_cpu):
            return None

        from sglang.srt.runtime_context import mamba_cache_chunk_size

        chunk_sz = int(mamba_cache_chunk_size())
        ext_cpu = (
            [int(x) for x in forward_batch.extend_seq_lens_cpu]
            if getattr(forward_batch, "extend_seq_lens_cpu", None) is not None
            else [int(x) for x in forward_batch.extend_seq_lens[:bs].to("cpu").tolist()]
        )
        pref_cpu = (
            [int(x) for x in forward_batch.extend_prefix_lens_cpu]
            if getattr(forward_batch, "extend_prefix_lens_cpu", None) is not None
            else [int(x) for x in forward_batch.extend_prefix_lens[:bs].to("cpu").tolist()]
        )
        tseq_cpu = [
            int(x) for x in forward_batch.mamba_track_seqlens[:bs].to("cpu").tolist()
        ]
        src_cpu = [int(x) for x in cache_indices_i32[:bs].to("cpu").tolist()]
        dst_cpu = [int(x) for x in track_indices[:bs].to("cpu").tolist()]

        track_src_list: List[int] = []
        track_dst_list: List[int] = []
        seg1_lens: List[int] = []
        pass2_seqs: List[Tuple[int, int, int, int]] = []  # (b, start_tok, tail_len, slot)

        tok_off = 0
        for b in range(bs):
            elen = ext_cpu[b]
            if mask_cpu[b] and src_cpu[b] >= 0 and dst_cpu[b] >= 0 and elen > 0:
                t_len = ((tseq_cpu[b] - pref_cpu[b]) // chunk_sz) * chunk_sz
                t_len = max(0, min(t_len, elen))
                if t_len > 0:
                    track_src_list.append(src_cpu[b])
                    track_dst_list.append(dst_cpu[b])
                    seg1_lens.append(t_len)
                    if t_len < elen:
                        pass2_seqs.append((b, tok_off + t_len, elen - t_len, src_cpu[b]))
                else:
                    seg1_lens.append(elen)
            else:
                seg1_lens.append(elen)
            tok_off += elen

        if not track_src_list:
            return None

        track_src_t = torch.tensor(track_src_list, dtype=torch.int64, device=self.device)
        track_dst_t = torch.tensor(track_dst_list, dtype=torch.int64, device=self.device)
        if not pass2_seqs:
            return _ExtendTrackPlan(
                track_src_i64=track_src_t,
                track_dst_i64=track_dst_t,
                is_split=False,
            )

        # Single-sequence zero-copy fast path (`[0:t_len]` + `[t_len:elen]`).
        if bs == 1:
            t_len = seg1_lens[0]
            tail_len = ext_cpu[0] - t_len
            return _ExtendTrackPlan(
                track_src_i64=track_src_t,
                track_dst_i64=track_dst_t,
                is_split=True,
                single_split_pos=t_len,
                qsl1_i32=torch.tensor([0, t_len], dtype=torch.int32, device=self.device),
                qsl2_i32=torch.tensor([0, tail_len], dtype=torch.int32, device=self.device),
                cache2_i32=cache_indices_i32[:1].contiguous(),
                has_init2_i32=torch.ones((1,), dtype=torch.int32, device=self.device),
            )

        # General multi-sequence split: precompute gather/scatter indices once per batch.
        p1_idx: List[int] = []
        p2_idx: List[int] = []
        qsl1 = [0]
        cur_off = 0
        for b in range(bs):
            s1 = seg1_lens[b]
            p1_idx.extend(range(cur_off, cur_off + s1))
            qsl1.append(qsl1[-1] + s1)
            cur_off += ext_cpu[b]

        qsl2 = [0]
        cache2: List[int] = []
        for _b, st_tok, tlen, slot in pass2_seqs:
            p2_idx.extend(range(st_tok, st_tok + tlen))
            qsl2.append(qsl2[-1] + tlen)
            cache2.append(slot)

        return _ExtendTrackPlan(
            track_src_i64=track_src_t,
            track_dst_i64=track_dst_t,
            is_split=True,
            single_split_pos=0,
            pass1_tok_idx=torch.tensor(p1_idx, dtype=torch.int64, device=self.device),
            pass2_tok_idx=torch.tensor(p2_idx, dtype=torch.int64, device=self.device),
            qsl1_i32=torch.tensor(qsl1, dtype=torch.int32, device=self.device),
            qsl2_i32=torch.tensor(qsl2, dtype=torch.int32, device=self.device),
            cache2_i32=torch.tensor(cache2, dtype=torch.int32, device=self.device),
            has_init2_i32=torch.ones(
                (len(cache2),), dtype=torch.int32, device=self.device
            ),
        )

    def _maybe_track_state(
        self,
        conv_states: torch.Tensor,
        ssm_states: torch.Tensor,
        meta: _GDNForwardMetadata,
    ) -> None:
        if torch.gaudi.is_capturing():
            return
        src = meta.decode_track_src_i64
        dst = meta.decode_track_dst_i64
        if src is not None and dst is not None and src.numel() > 0:
            conv_states[dst] = conv_states[src]
            ssm_states[dst] = ssm_states[src]

    def forward_decode(
        self,
        layer: "RadixLinearAttention",
        forward_batch: ForwardBatch,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        meta = self.forward_metadata
        assert meta is not None

        layer_cache = self._state_layer_cache(layer.layer_id)
        conv_states = layer_cache.conv[0]  # [num_slots, W-1, conv_dim]
        ssm_states = layer_cache.temporal  # [num_slots, HV, V, K]

        bs = int(mixed_qkv.shape[0])
        conv_w = self._get_conv_weight(layer)
        bias = layer.bias.contiguous() if layer.bias is not None else None
        apply_silu = layer.activation in ("silu", "swish")

        x_conv = mixed_qkv if _is_2d_row_strided(mixed_qkv) else mixed_qkv.contiguous()
        conv_out = torch.empty(x_conv.shape, dtype=x_conv.dtype, device=x_conv.device)
        torch.ops.gaudi.causal_conv1d_update_out(
            x_conv,
            conv_w,
            bias,
            meta.cache_indices_i32,
            conv_states,
            conv_out,
            apply_silu,
            _PAD_SLOT_ID,
        )

        # Zero-copy 3D token-strided views directly over `conv_out` (consumed natively by GaudiRT).
        q_flat, k_flat, v_flat = torch.split(
            conv_out, [layer.q_dim, layer.k_dim, layer.v_dim], dim=-1
        )
        q = q_flat.view(bs, layer.num_q_heads, layer.head_q_dim)
        k = k_flat.view(bs, layer.num_k_heads, layer.head_k_dim)
        v = v_flat.view(bs, layer.num_v_heads, layer.head_v_dim)

        a_2d = a if a.dim() == 2 else a.view(bs, layer.num_v_heads)
        b_2d = b if b.dim() == 2 else b.view(bs, layer.num_v_heads)
        a_c = a_2d if _is_2d_row_strided(a_2d) else a_2d.contiguous()
        b_c = b_2d if _is_2d_row_strided(b_2d) else b_2d.contiguous()
        a_log_f32, dt_bias_f32 = self._get_gate_params(layer)
        log_decay = torch.empty(
            (bs, layer.num_v_heads), dtype=torch.float32, device=x_conv.device
        )
        beta = torch.empty(
            (bs, layer.num_v_heads), dtype=torch.float32, device=x_conv.device
        )
        torch.ops.gaudi.delta_rule_prepare_gates_out(
            a_c, b_c, a_log_f32, dt_bias_f32, log_decay, beta
        )

        out = torch.empty(
            (bs, layer.num_v_heads, layer.head_v_dim),
            dtype=x_conv.dtype,
            device=x_conv.device,
        )
        torch.ops.gaudi.delta_rule_recurrent_out(
            q,
            k,
            v,
            log_decay,
            beta,
            meta.query_start_loc_i32,
            meta.cache_indices_i32,
            meta.has_initial_state_i32,
            ssm_states,
            out,
            "scalar",
            True,  # l2_norm_qk
            None,  # q_scale = 1 / sqrt(head_k_dim)
            _PAD_SLOT_ID,
        )
        self._maybe_track_state(conv_states, ssm_states, meta)
        return out

    def _run_prefill_segment(
        self,
        layer: "RadixLinearAttention",
        x_seg: torch.Tensor,
        a_seg: torch.Tensor,
        b_seg: torch.Tensor,
        conv_w: torch.Tensor,
        bias: Optional[torch.Tensor],
        apply_silu: bool,
        a_log_f32: torch.Tensor,
        dt_bias_f32: torch.Tensor,
        qsl_i32: torch.Tensor,
        cache_indices_i32: torch.Tensor,
        has_init_i32: torch.Tensor,
        conv_states: torch.Tensor,
        ssm_states: torch.Tensor,
        out_seg: torch.Tensor,
    ) -> torch.Tensor:
        seg_len = int(x_seg.shape[0])
        if seg_len == 0:
            return out_seg
        x_c = x_seg if _is_2d_row_strided(x_seg) else x_seg.contiguous()
        conv_out = torch.empty(x_c.shape, dtype=x_c.dtype, device=x_c.device)
        torch.ops.gaudi.causal_conv1d_prefill_out(
            x_c,
            conv_w,
            bias,
            qsl_i32,
            cache_indices_i32,
            has_init_i32,
            conv_states,
            conv_out,
            apply_silu,
            _PAD_SLOT_ID,
        )
        q_flat, k_flat, v_flat = torch.split(
            conv_out, [layer.q_dim, layer.k_dim, layer.v_dim], dim=-1
        )
        q = q_flat.view(seg_len, layer.num_q_heads, layer.head_q_dim)
        k = k_flat.view(seg_len, layer.num_k_heads, layer.head_k_dim)
        v = v_flat.view(seg_len, layer.num_v_heads, layer.head_v_dim)

        a_2d = a_seg if a_seg.dim() == 2 else a_seg.view(seg_len, layer.num_v_heads)
        b_2d = b_seg if b_seg.dim() == 2 else b_seg.view(seg_len, layer.num_v_heads)
        a_c = a_2d if _is_2d_row_strided(a_2d) else a_2d.contiguous()
        b_c = b_2d if _is_2d_row_strided(b_2d) else b_2d.contiguous()
        log_decay = torch.empty(
            (seg_len, layer.num_v_heads), dtype=torch.float32, device=x_c.device
        )
        beta = torch.empty(
            (seg_len, layer.num_v_heads), dtype=torch.float32, device=x_c.device
        )
        torch.ops.gaudi.delta_rule_prepare_gates_out(
            a_c, b_c, a_log_f32, dt_bias_f32, log_decay, beta
        )
        use_wy = (
            seg_len >= 16
            and layer.head_k_dim >= 8
            and (layer.head_k_dim % 8) == 0
        )
        if use_wy:
            torch.ops.gaudi.delta_rule_prefill_wy_out(
                q,
                k,
                v,
                log_decay,
                beta,
                qsl_i32,
                cache_indices_i32,
                has_init_i32,
                ssm_states,
                out_seg,
                True,  # l2_norm_qk
                None,
                _PAD_SLOT_ID,
            )
        else:
            torch.ops.gaudi.delta_rule_recurrent_out(
                q,
                k,
                v,
                log_decay,
                beta,
                qsl_i32,
                cache_indices_i32,
                has_init_i32,
                ssm_states,
                out_seg,
                "scalar",
                True,  # l2_norm_qk
                None,
                _PAD_SLOT_ID,
            )
        return out_seg

    def forward_extend(
        self,
        layer: "RadixLinearAttention",
        forward_batch: ForwardBatch,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        meta = self.forward_metadata
        assert meta is not None

        layer_cache = self._state_layer_cache(layer.layer_id)
        conv_states = layer_cache.conv[0]  # [num_slots, W-1, conv_dim]
        ssm_states = layer_cache.temporal  # [num_slots, HV, V, K]

        seq_len = int(mixed_qkv.shape[0])
        if seq_len == 0:
            return mixed_qkv.new_empty((0, layer.num_v_heads, layer.head_v_dim))

        conv_w = self._get_conv_weight(layer)
        bias = layer.bias.contiguous() if layer.bias is not None else None
        apply_silu = layer.activation in ("silu", "swish")
        a_log_f32, dt_bias_f32 = self._get_gate_params(layer)

        is_verify = forward_batch.forward_mode.is_target_verify()
        if is_verify:
            x_conv = (
                mixed_qkv if _is_2d_row_strided(mixed_qkv) else mixed_qkv.contiguous()
            )
            conv_out = torch.empty(
                x_conv.shape, dtype=x_conv.dtype, device=x_conv.device
            )
            inter_conv = layer_cache.intermediate_conv_window[0]
            inter_ssm = layer_cache.intermediate_ssm
            assert inter_conv is not None and inter_ssm is not None, (
                "GaudiGDNBackend TARGET_VERIFY requires MambaPool speculative intermediate buffers"
            )
            torch.ops.gaudi.causal_conv1d_verify_out(
                x_conv,
                conv_w,
                bias,
                meta.cache_indices_i32,
                conv_states,
                inter_conv,
                conv_out,
                meta.parent_idx_i32,
                apply_silu,
                _PAD_SLOT_ID,
            )
            q_flat, k_flat, v_flat = torch.split(
                conv_out, [layer.q_dim, layer.k_dim, layer.v_dim], dim=-1
            )
            q = q_flat.view(seq_len, layer.num_q_heads, layer.head_q_dim)
            k = k_flat.view(seq_len, layer.num_k_heads, layer.head_k_dim)
            v = v_flat.view(seq_len, layer.num_v_heads, layer.head_v_dim)

            a_2d = a if a.dim() == 2 else a.view(seq_len, layer.num_v_heads)
            b_2d = b if b.dim() == 2 else b.view(seq_len, layer.num_v_heads)
            a_c = a_2d if _is_2d_row_strided(a_2d) else a_2d.contiguous()
            b_c = b_2d if _is_2d_row_strided(b_2d) else b_2d.contiguous()
            log_decay = torch.empty(
                (seq_len, layer.num_v_heads), dtype=torch.float32, device=x_conv.device
            )
            beta = torch.empty(
                (seq_len, layer.num_v_heads), dtype=torch.float32, device=x_conv.device
            )
            torch.ops.gaudi.delta_rule_prepare_gates_out(
                a_c, b_c, a_log_f32, dt_bias_f32, log_decay, beta
            )
            out = torch.empty(
                (seq_len, layer.num_v_heads, layer.head_v_dim),
                dtype=x_conv.dtype,
                device=x_conv.device,
            )
            torch.ops.gaudi.delta_rule_verify_out(
                q,
                k,
                v,
                log_decay,
                beta,
                meta.cache_indices_i32,
                ssm_states,
                inter_ssm,
                out,
                meta.parent_idx_i32,
                "scalar",
                True,  # l2_norm_qk
                None,
                _PAD_SLOT_ID,
            )
            return out

        out = torch.empty(
            (seq_len, layer.num_v_heads, layer.head_v_dim),
            dtype=mixed_qkv.dtype,
            device=mixed_qkv.device,
        )
        tplan = meta.extend_track_plan
        if tplan is None or not tplan.is_split:
            self._run_prefill_segment(
                layer,
                mixed_qkv,
                a,
                b,
                conv_w,
                bias,
                apply_silu,
                a_log_f32,
                dt_bias_f32,
                meta.query_start_loc_i32,
                meta.cache_indices_i32,
                meta.has_initial_state_i32,
                conv_states,
                ssm_states,
                out,
            )
            if tplan is not None:
                conv_states[tplan.track_dst_i64] = conv_states[tplan.track_src_i64]
                ssm_states[tplan.track_dst_i64] = ssm_states[tplan.track_src_i64]
            return out

        # Unaligned / branching extend tracking: split into exact checkpoint prefix + tail.
        a_2d = a if a.dim() == 2 else a.view(seq_len, layer.num_v_heads)
        b_2d = b if b.dim() == 2 else b.view(seq_len, layer.num_v_heads)
        if tplan.single_split_pos > 0:
            p = tplan.single_split_pos
            self._run_prefill_segment(
                layer,
                mixed_qkv[:p],
                a_2d[:p],
                b_2d[:p],
                conv_w,
                bias,
                apply_silu,
                a_log_f32,
                dt_bias_f32,
                tplan.qsl1_i32,
                meta.cache_indices_i32,
                meta.has_initial_state_i32,
                conv_states,
                ssm_states,
                out[:p],
            )
            conv_states[tplan.track_dst_i64] = conv_states[tplan.track_src_i64]
            ssm_states[tplan.track_dst_i64] = ssm_states[tplan.track_src_i64]
            self._run_prefill_segment(
                layer,
                mixed_qkv[p:],
                a_2d[p:],
                b_2d[p:],
                conv_w,
                bias,
                apply_silu,
                a_log_f32,
                dt_bias_f32,
                tplan.qsl2_i32,
                tplan.cache2_i32,
                tplan.has_init2_i32,
                conv_states,
                ssm_states,
                out[p:],
            )
            return out

        # Multi-sequence mixed split extend.
        p1_idx = tplan.pass1_tok_idx
        p2_idx = tplan.pass2_tok_idx
        assert p1_idx is not None and p2_idx is not None
        out1 = torch.empty(
            (int(p1_idx.shape[0]), layer.num_v_heads, layer.head_v_dim),
            dtype=mixed_qkv.dtype,
            device=mixed_qkv.device,
        )
        self._run_prefill_segment(
            layer,
            mixed_qkv.index_select(0, p1_idx),
            a_2d.index_select(0, p1_idx),
            b_2d.index_select(0, p1_idx),
            conv_w,
            bias,
            apply_silu,
            a_log_f32,
            dt_bias_f32,
            tplan.qsl1_i32,
            meta.cache_indices_i32,
            meta.has_initial_state_i32,
            conv_states,
            ssm_states,
            out1,
        )
        conv_states[tplan.track_dst_i64] = conv_states[tplan.track_src_i64]
        ssm_states[tplan.track_dst_i64] = ssm_states[tplan.track_src_i64]
        out2 = torch.empty(
            (int(p2_idx.shape[0]), layer.num_v_heads, layer.head_v_dim),
            dtype=mixed_qkv.dtype,
            device=mixed_qkv.device,
        )
        self._run_prefill_segment(
            layer,
            mixed_qkv.index_select(0, p2_idx),
            a_2d.index_select(0, p2_idx),
            b_2d.index_select(0, p2_idx),
            conv_w,
            bias,
            apply_silu,
            a_log_f32,
            dt_bias_f32,
            tplan.qsl2_i32,
            tplan.cache2_i32,
            tplan.has_init2_i32,
            conv_states,
            ssm_states,
            out2,
        )
        out[p1_idx] = out1
        out[p2_idx] = out2
        return out


class GaudiHybridLinearAttnBackend(AttentionBackend):
    """Routes full-attention layers to `GaudiAttnBackend` and linear layers to `GaudiGDNBackend`."""

    def __init__(
        self,
        full_attn_backend: AttentionBackend,
        linear_attn_backend: GaudiGDNBackend,
        full_attn_layers: List[int],
    ):
        self.full_attn_layers = set(full_attn_layers)
        self.full_attn_backend = full_attn_backend
        self.linear_attn_backend = linear_attn_backend
        self.attn_backend_list = [full_attn_backend, linear_attn_backend]
        self.token_to_kv_pool = full_attn_backend.token_to_kv_pool
        self.req_to_token_pool = full_attn_backend.req_to_token_pool
        self.max_context_len = getattr(full_attn_backend, "max_context_len", None)
        self.graph_kv_bucket_len = getattr(
            full_attn_backend, "graph_kv_bucket_len", None
        )
        self.needs_cpu_seq_lens = (
            full_attn_backend.needs_cpu_seq_lens
            or linear_attn_backend.needs_cpu_seq_lens
        )

    @property
    def data_type(self):
        return self.full_attn_backend.data_type

    def can_run_graph_batch(
        self, forward_batch: ForwardBatch, extra: int = 0
    ) -> bool:
        check = getattr(self.full_attn_backend, "can_run_graph_batch", None)
        return True if check is None else bool(check(forward_batch, extra))

    def _is_full_attn(
        self, layer: Optional["RadixAttention"], layer_id: Optional[int] = None
    ) -> bool:
        if layer is not None:
            layer_id = layer.layer_id
        assert layer_id is not None
        return layer_id in self.full_attn_layers

    def init_forward_metadata_out_graph(
        self, forward_batch: ForwardBatch, in_capture: bool = False
    ) -> None:
        for be in self.attn_backend_list:
            be.init_forward_metadata_out_graph(forward_batch, in_capture=in_capture)

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch) -> None:
        for be in self.attn_backend_list:
            be.init_forward_metadata_in_graph(forward_batch)

    def init_forward_metadata(self, forward_batch: ForwardBatch) -> None:
        if forward_batch.forward_mode.is_draft_extend_v2():
            self.full_attn_backend.init_forward_metadata(forward_batch)
            return
        for be in self.attn_backend_list:
            be.init_forward_metadata(forward_batch)

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int) -> None:
        for be in self.attn_backend_list:
            be.init_cuda_graph_state(max_bs, max_num_tokens)

    def support_triton(self) -> bool:
        return False

    def forward_state_slots(
        self, num_requests: int, track_ids: Optional[torch.Tensor]
    ):
        return self.linear_attn_backend.forward_state_slots(num_requests, track_ids)

    def get_indexer_metadata(self, layer_id: int, forward_batch: ForwardBatch):
        get_meta = getattr(self.full_attn_backend, "get_indexer_metadata", None)
        return None if get_meta is None else get_meta(layer_id, forward_batch)

    def set_mtp_shared_sparse_indices(self, state) -> None:
        setter = getattr(
            self.full_attn_backend, "set_mtp_shared_sparse_indices", None
        )
        if setter is not None:
            setter(state)

    def get_cuda_graph_seq_len_fill_value(self) -> int:
        return self.full_attn_backend.get_cuda_graph_seq_len_fill_value()

    def forward_decode(
        self,
        layer,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        q: Optional[torch.Tensor] = None,
        k: Optional[torch.Tensor] = None,
        v: Optional[torch.Tensor] = None,
        mixed_qkv: Optional[torch.Tensor] = None,
        a: Optional[torch.Tensor] = None,
        b: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        if self._is_full_attn(layer, kwargs.get("layer_id")):
            return self.full_attn_backend.forward_decode(
                q, k, v, layer, forward_batch, save_kv_cache, **kwargs
            )
        return self.linear_attn_backend.forward_decode(
            layer=layer,
            forward_batch=forward_batch,
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            **kwargs,
        )

    def forward_extend(
        self,
        layer,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        q: Optional[torch.Tensor] = None,
        k: Optional[torch.Tensor] = None,
        v: Optional[torch.Tensor] = None,
        mixed_qkv: Optional[torch.Tensor] = None,
        a: Optional[torch.Tensor] = None,
        b: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        if self._is_full_attn(layer, kwargs.get("layer_id")):
            return self.full_attn_backend.forward_extend(
                q, k, v, layer, forward_batch, save_kv_cache, **kwargs
            )
        return self.linear_attn_backend.forward_extend(
            layer=layer,
            forward_batch=forward_batch,
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            **kwargs,
        )

    def forward(
        self,
        q: Optional[torch.Tensor] = None,
        k: Optional[torch.Tensor] = None,
        v: Optional[torch.Tensor] = None,
        layer=None,
        forward_batch: ForwardBatch = None,
        save_kv_cache: bool = True,
        mixed_qkv: Optional[torch.Tensor] = None,
        a: Optional[torch.Tensor] = None,
        b: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        is_linear = not self._is_full_attn(layer, kwargs.get("layer_id"))
        if forward_batch.forward_mode.is_idle():
            if is_linear:
                return mixed_qkv.new_empty(
                    mixed_qkv.shape[0], layer.num_v_heads, layer.head_v_dim
                )
            return q.new_empty(q.shape[0], layer.tp_q_head_num * layer.v_head_dim)
        if forward_batch.forward_mode.is_decode():
            return self.forward_decode(
                layer,
                forward_batch,
                save_kv_cache,
                q,
                k,
                v,
                mixed_qkv,
                a,
                b,
                **kwargs,
            )
        return self.forward_extend(
            layer,
            forward_batch,
            save_kv_cache,
            q,
            k,
            v,
            mixed_qkv,
            a,
            b,
            **kwargs,
        )

    def track_decode_states_after_graph(self, forward_batch: ForwardBatch) -> None:
        """Snapshot MambaRadixCache `extra_buffer` checkpoints after single-graph decode replay.

        Zero device sync on the 255/256 decode steps where no sequence crosses
        `mamba_track_interval`; copies all linear layers in one `MambaPool.copy_from`
        on crossing steps.
        """
        track_mask = getattr(forward_batch, "mamba_track_mask", None)
        track_indices = getattr(forward_batch, "mamba_track_indices", None)
        if track_mask is None or track_indices is None:
            return
        meta = self.linear_attn_backend.forward_metadata
        if meta is None:
            return
        if hasattr(self.req_to_token_pool, "translate_mamba_indices"):
            track_indices = self.req_to_token_pool.translate_mamba_indices(
                track_indices
            )
        src, dst = self.linear_attn_backend._build_decode_track_pairs(
            forward_batch, meta.cache_indices_i32, track_indices, track_mask
        )
        if src is not None and dst is not None and src.numel() > 0:
            self.req_to_token_pool.mamba_pool.copy_from(src, dst)

    def update_mamba_state_after_mtp_verify(
        self,
        last_correct_step_indices: torch.Tensor,
        mamba_track_indices: Optional[torch.Tensor],
        mamba_steps_to_track: Optional[torch.Tensor],
        model,
    ) -> None:
        """Commit accepted per-step GDN conv/SSM states back into MambaPool on-device."""
        bs = int(last_correct_step_indices.shape[0])
        if bs == 0:
            return
        meta = self.linear_attn_backend.forward_metadata
        assert meta is not None
        dst_slots = meta.cache_indices_i32[:bs].contiguous()
        src_steps = last_correct_step_indices.to(torch.int32).contiguous()

        track_dst = None
        track_steps = None
        if mamba_track_indices is not None and mamba_steps_to_track is not None:
            t_idx = mamba_track_indices[:bs]
            if hasattr(self.req_to_token_pool, "translate_mamba_indices"):
                t_idx = self.req_to_token_pool.translate_mamba_indices(t_idx)
            track_dst = t_idx.to(torch.int32).contiguous()
            track_steps = mamba_steps_to_track[:bs].to(torch.int32).contiguous()

        from sglang.srt.mem_cache.kv.decl import STATE_PART

        mamba_caches = self.token_to_kv_pool.layer_router.part_view(
            STATE_PART
        ).mamba_cache
        torch.ops.gaudi.state_pool_spec_commit_(
            mamba_caches.conv[0],
            mamba_caches.intermediate_conv_window[0],
            dst_slots,
            src_steps,
            track_dst,
            track_steps,
            _PAD_SLOT_ID,
        )
        torch.ops.gaudi.state_pool_spec_commit_(
            mamba_caches.temporal,
            mamba_caches.intermediate_ssm,
            dst_slots,
            src_steps,
            track_dst,
            track_steps,
            _PAD_SLOT_ID,
        )
