# SPDX-License-Identifier: Apache-2.0
"""BF16 paged KV, low-ratio indexing and dual-source sparse attention for Gaudi2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Sequence, Tuple, Union

import torch

from sglang.kernels.ops.attention.dsv4.attn_metadata_kernels import (
    BuildCausalSwaPageIndices,
    BuildPageTablePositions,
)
from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.srt.layers.attention.deepseek_v4_backend import (
    PAGE_INDEX_ALIGNED_SIZE,
    SWA_WINDOW,
    DeepseekV4AttnBackend,
    DSV4AttnMetadata,
    _low_ratio_sparse_buffers,
    _pad_last_dim,
    _pad_tensor_to_size,
)
from sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks import (
    BlockIds,
    DenseBlocksBackend,
)
from sglang.srt.layers.attention.dsv4.v41_indexer.full_topk import FullTopKIndexer
from sglang.srt.layers.attention.dsv4.v41_indexer.types import (
    CandidateMetadata,
    DecodeInputs,
    PrefillInputs,
)
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
    DeepSeekV4IndexerPool,
    DeepSeekV4SingleKVPool,
    DeepSeekV4TokenToKVPool,
    _num_dsv4_physical_kv_pages,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.runner_utils.capture_mode import (
    get_is_capture_mode,
)

from sglang_gaudirt.kv_pool import (
    gaudi_kv_bytes_per_token,
    gaudi_kv_format_spec,
)


def _to_i32_contig(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.int32 and t.is_contiguous():
        return t
    return t.to(torch.int32).contiguous()


def _gaudi_kv_store_rows(
    src: torch.Tensor,
    loc: torch.Tensor,
    dst_data: torch.Tensor,
    dst_scale: Optional[torch.Tensor] = None,
    kv_format: str = "bf16",
) -> None:
    if loc.numel() == 0 or src.shape[0] == 0:
        return
    src_bf16 = (
        src
        if (src.dtype == torch.bfloat16 and src.is_contiguous())
        else src.to(torch.bfloat16).contiguous()
    )
    if src_bf16.ndim > 2:
        src_bf16 = src_bf16.reshape(src_bf16.shape[0], -1)
    dst_2d = (
        dst_data
        if dst_data.ndim == 2
        else dst_data.reshape(-1, dst_data.shape[-1])
    )
    sc_2d = (
        None
        if dst_scale is None
        else (
            dst_scale
            if dst_scale.ndim == 2
            else dst_scale.reshape(-1, dst_scale.shape[-1])
        )
    )
    loc_i32 = _to_i32_contig(loc.reshape(-1))
    torch.ops.gaudi.kv_store_rows_(src_bf16, loc_i32, dst_2d, sc_2d, kv_format)


def _gaudi_row_gather(src: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    slots_flat = _to_i32_contig(slots.reshape(-1))
    out = torch.empty(
        (slots_flat.numel(), src.shape[-1]), dtype=src.dtype, device=src.device
    )
    if slots_flat.numel() == 0:
        return out
    torch.ops.gaudi.row_gather_out(src, slots_flat, out, True, 1, 0)
    return out


class GaudiSingleBF16KVPool(DeepSeekV4SingleKVPool):
    """Native flat Gaudi2 KV pool `[num_pages * page_size, D_stored]` (BF16 / FP8_143 / MXFP4)."""

    def _create_buffers(self):
        head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.kv_format, self._kv_storage_dtype, self._data_dim, self._scale_dim = (
            gaudi_kv_format_spec(self.dtype, head_dim)
        )
        super()._create_buffers()
        if self.kv_format != "bf16":
            num_pages = _num_dsv4_physical_kv_pages(
                self.size, self.page_size, self.global_page_size
            )
            self.kv_scale_buffer: Optional[list[torch.Tensor]] = [
                torch.zeros(
                    (num_pages * self.page_size, self._scale_dim),
                    dtype=torch.uint8,
                    device=self.device,
                )
                for _ in range(self.layer_num)
            ]
        else:
            self.kv_scale_buffer = None

    def get_bytes_per_token(self) -> int:
        head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        return gaudi_kv_bytes_per_token(head_dim, self.dtype)

    def create_buffer(self, *, num_pages: int) -> torch.Tensor:
        self.kv_cache_total_dim = self.get_bytes_per_token()
        self.bytes_per_page_padded = self.page_size * self.kv_cache_total_dim
        return torch.zeros(
            (num_pages * self.page_size, self._data_dim),
            dtype=self._kv_storage_dtype,
            device=self.device,
        )

    def get_key_buffer(self, layer_id: int) -> torch.Tensor:
        return self.kv_buffer[layer_id]

    def get_scale_buffer(self, layer_id: int) -> Optional[torch.Tensor]:
        if self.kv_scale_buffer is None:
            return None
        return self.kv_scale_buffer[layer_id]

    def set_key_buffer_fused(
        self,
        layer_id: int,
        loc: torch.Tensor,
        cache_k: torch.Tensor,
        freqs_cis: Optional[torch.Tensor] = None,
    ) -> None:
        k = (
            cache_k
            if (cache_k.dtype == torch.bfloat16 and cache_k.is_contiguous())
            else cache_k.to(torch.bfloat16).contiguous()
        )
        if freqs_cis is not None and k.shape[0] > 0:
            pos = torch.arange(k.shape[0], dtype=torch.int32, device=k.device)
            k_rot = torch.empty_like(k)
            torch.ops.gaudi.rotary_pos_tail_out(
                k, freqs_cis.contiguous(), pos, k_rot, False
            )
            k = k_rot
        _gaudi_kv_store_rows(
            k,
            loc,
            self.kv_buffer[layer_id],
            self.get_scale_buffer(layer_id),
            self.kv_format,
        )


class GaudiIndexerBF16Pool(DeepSeekV4IndexerPool):
    """Native flat Gaudi2 Index-K pool `[num_pages * page_size, D_stored]` (BF16 / FP8_143 / MXFP4)."""

    @property
    def index_key_bytes_per_token(self) -> int:
        return gaudi_kv_bytes_per_token(self.index_head_dim, self.dtype)

    def get_bytes_per_token(self) -> int:
        return self.index_key_bytes_per_token

    def _create_buffer(self) -> None:
        num_pages = _num_dsv4_physical_kv_pages(
            self.size, self.page_size, self.global_page_size
        )
        self.kv_format, self._kv_storage_dtype, self._data_dim, self._scale_dim = (
            gaudi_kv_format_spec(self.dtype, self.index_head_dim)
        )
        self.uses_aiter_fp4_layout = False
        self.index_k_page8 = False
        self.index_k_with_scale_buffer = [
            torch.zeros(
                (num_pages * self.page_size, self._data_dim),
                dtype=self._kv_storage_dtype,
                device=self.device,
            )
            for _ in range(self.layer_num)
        ]
        if self.kv_format != "bf16":
            self.index_k_scale_buffer: Optional[list[torch.Tensor]] = [
                torch.zeros(
                    (num_pages * self.page_size, self._scale_dim),
                    dtype=torch.uint8,
                    device=self.device,
                )
                for _ in range(self.layer_num)
            ]
        else:
            self.index_k_scale_buffer = None

    def set_index_fused(
        self, layer_id: int, loc: torch.Tensor, cache_k: torch.Tensor
    ) -> None:
        local_idx = layer_id - self.start_layer
        buf = self.index_k_with_scale_buffer[local_idx]
        sc = (
            None
            if self.index_k_scale_buffer is None
            else self.index_k_scale_buffer[local_idx]
        )
        _gaudi_kv_store_rows(cache_k, loc, buf, sc, self.kv_format)

    def set_index_fp4(
        self, layer_id: int, loc: torch.Tensor, cache_k: torch.Tensor
    ) -> None:
        # The indexer passes BF16 rows; `kv_store_rows_` quantizes per `self.kv_format`.
        self.set_index_fused(layer_id, loc, cache_k)

    def get_index_k_dequant(
        self, layer_id: int, slots: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        local_idx = layer_id - self.start_layer
        buf = self.index_k_with_scale_buffer[local_idx]
        if slots is None:
            if self.kv_format != "bf16":
                raise NotImplementedError(
                    f"GaudiIndexerPool({self.kv_format}) prohibits whole-pool HBM dequant; pass explicit slots"
                )
            return buf[: self.size]
        slots_flat = _to_i32_contig(slots.reshape(-1))
        out = torch.empty(
            (slots_flat.numel(), self.index_head_dim),
            dtype=torch.bfloat16,
            device=buf.device,
        )
        if slots_flat.numel() == 0:
            return out
        sc = (
            None
            if self.index_k_scale_buffer is None
            else self.index_k_scale_buffer[local_idx]
        )
        torch.ops.gaudi.kv_gather_rows_out(buf, sc, slots_flat, out, self.kv_format)
        return out


class GaudiCompressedKVPool(DeepSeekV4TokenToKVPool):
    """Gaudi2 storage-orthogonal compressed KV pool (BF16 / FP8_143 / MXFP4)."""

    @property
    def kv_format(self) -> str:
        head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        return gaudi_kv_format_spec(self.dtype, head_dim)[0]

    @staticmethod
    def paged_token_bytes(
        head_dim: int, index_head_dim: int, dtype: torch.dtype
    ) -> tuple[int, int]:
        """Exact physical HBM bytes per token for main KV and index-K pools."""
        return (
            gaudi_kv_bytes_per_token(head_dim, dtype),
            gaudi_kv_bytes_per_token(index_head_dim, dtype),
        )

    def _make_kv_pool(
        self,
        *,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        layer_num: int,
        device: str,
        enable_memory_saver: bool,
        global_page_size: int,
        cls: type = DeepSeekV4SingleKVPool,
        kv_layout: KVLayout = KVLayout.V4,
    ) -> DeepSeekV4SingleKVPool:
        return GaudiSingleBF16KVPool(
            size,
            page_size,
            dtype,
            self.qk_nope_head_dim,
            self.qk_rope_head_dim,
            layer_num,
            device,
            enable_memory_saver,
            global_page_size=global_page_size,
            kv_layout=kv_layout,
        )

    def _make_indexer_pool(
        self,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        index_head_dim: int,
        layer_num: int,
        device: str,
        enable_memory_saver: bool,
        force_fp4: bool = False,
        global_page_size: Optional[int] = None,
        index_k_page8: bool = False,
    ) -> DeepSeekV4IndexerPool:
        pool = GaudiIndexerBF16Pool(
            size,
            page_size,
            dtype,
            index_head_dim,
            layer_num,
            device,
            enable_memory_saver,
            use_fp4_indexer=force_fp4,
            global_page_size=global_page_size,
        )
        pool.index_k_rne = bool(force_fp4)
        pool.index_k_page8 = False
        return pool

    def get_swa_scale_buffer(self, layer_id: int) -> Optional[torch.Tensor]:
        if self.request_window is not None:
            if self.kv_format != "bf16":
                raise NotImplementedError(
                    f"GaudiCompressedKVPool({self.kv_format}) does not support request_window"
                )
            return None
        return self.swa_kv_pool.get_scale_buffer(self._swa_local_layer_id(layer_id))

    def get_extra_scale_buffer(self, layer_id: int) -> Optional[torch.Tensor]:
        self.wait_layer_transfer(layer_id)
        _, compress_layer_id, compress_kv_pool = self.layer_mapping[layer_id]
        assert compress_kv_pool is not None
        return compress_kv_pool.get_scale_buffer(compress_layer_id)

    def set_swa_key_buffer_radix_fused(
        self,
        layer_id: int,
        swa_loc: torch.Tensor,
        cache_k: torch.Tensor,
    ) -> None:
        buf = self.get_swa_raw_buffer(layer_id)
        sc = self.get_swa_scale_buffer(layer_id)
        _gaudi_kv_store_rows(cache_k, swa_loc, buf, sc, self.kv_format)

    def set_swa_key_buffer_radix_fused_norm_rope(
        self,
        layer_id: int,
        swa_loc: torch.Tensor,
        kv: torch.Tensor,
        kv_weight: torch.Tensor,
        eps: float,
        freqs_cis: torch.Tensor,
        positions: torch.Tensor,
        q: Optional[torch.Tensor] = None,
    ) -> None:
        kv_c = kv if (kv.dtype == torch.bfloat16 and kv.is_contiguous()) else kv.to(torch.bfloat16).contiguous()
        w_c = kv_weight if (kv_weight.dtype == torch.bfloat16 and kv_weight.is_contiguous()) else kv_weight.to(torch.bfloat16).contiguous()
        kv_norm = torch.empty_like(kv_c)
        torch.ops.gaudi.rms_norm_out(kv_c, w_c, kv_norm, float(eps), 0.0)
        freqs_c = freqs_cis.contiguous()
        pos_c = positions.contiguous()
        torch.ops.gaudi.rotary_pos_tail_out(kv_norm, freqs_c, pos_c, kv_norm, False)
        if q is not None and q.shape[0] > 0:
            q_c = q.contiguous()
            torch.ops.gaudi.rotary_pos_tail_out(q_c, freqs_c, pos_c, q_c, False)
            if q_c.data_ptr() != q.data_ptr():
                q.copy_(q_c)
        buf = self.get_swa_raw_buffer(layer_id)
        sc = self.get_swa_scale_buffer(layer_id)
        _gaudi_kv_store_rows(kv_norm, swa_loc, buf, sc, self.kv_format)

    def get_low_ratio_index_k_pool(self, layer_id: int) -> torch.Tensor:
        """Return the raw flat index-K pool buffer for paged device-side scoring."""
        data_buf, _, _ = self.get_low_ratio_index_k_pool_with_scale(layer_id)
        return data_buf

    def get_low_ratio_index_k_pool_with_scale(
        self, layer_id: int
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], str]:
        """Return `(k_pool, k_scale_pool, kv_format)` for paged device-side scoring."""
        self.wait_layer_transfer(layer_id)
        compress_ratio, compress_layer_id, _ = self.layer_mapping[layer_id]
        idx_pool = self._indexer_pool(compress_ratio)
        local_idx = compress_layer_id - idx_pool.start_layer
        data_buf = idx_pool.index_k_with_scale_buffer[local_idx]
        sc_list = getattr(idx_pool, "index_k_scale_buffer", None)
        scale_buf = None if sc_list is None else sc_list[local_idx]
        return data_buf, scale_buf, getattr(idx_pool, "kv_format", "bf16")


@dataclass(frozen=True)
class _IndexRows(CandidateMetadata):
    """Request-local order and physical K slots shared by the consuming layers."""

    slots: torch.Tensor
    valid: torch.Tensor
    ratio: int
    columns: Optional[torch.Tensor] = None
    row_lens: Optional[torch.Tensor] = None


def _resolve_index_k_pool(
    pool: DeepSeekV4TokenToKVPool, layer_id: int
) -> tuple[torch.Tensor, Optional[torch.Tensor], str]:
    get_pool_sc = getattr(pool, "get_low_ratio_index_k_pool_with_scale", None)
    if get_pool_sc is not None:
        buf, sc, kv_format = get_pool_sc(layer_id)
    else:
        get_pool = getattr(pool, "get_low_ratio_index_k_pool", None)
        if get_pool is not None:
            buf = get_pool(layer_id)
        else:
            buf = pool.get_low_ratio_index_k_dequant(layer_id, None)
        sc = None
        kv_format = "bf16"
    if buf.ndim > 2:
        buf = buf.reshape(-1, buf.shape[-1])
    if kv_format == "bf16":
        if buf.dtype != torch.bfloat16 or not buf.is_contiguous():
            buf = buf.to(torch.bfloat16).contiguous()
        return buf, None, "bf16"
    if not buf.is_contiguous():
        buf = buf.contiguous()
    if sc is not None:
        if sc.ndim > 2:
            sc = sc.reshape(-1, sc.shape[-1])
        if not sc.is_contiguous():
            sc = sc.contiguous()
    return buf, sc, kv_format


def _prepare_indexer_qw(
    inputs: DecodeInputs,
) -> tuple[torch.Tensor, torch.Tensor]:
    q = inputs.indexer.queries(
        inputs.q_lora, inputs.freqs_cis, positions=inputs.positions
    )
    weights = inputs.indexer.head_weights(inputs.x)
    q_c = (
        q
        if (q.dtype == torch.bfloat16 and q.is_contiguous())
        else q.to(torch.bfloat16).contiguous()
    )
    w_c = (
        weights
        if (
            weights.dtype in (torch.bfloat16, torch.float32)
            and weights.is_contiguous()
        )
        else weights.to(torch.float32).contiguous()
    )
    return q_c, w_c


def _gather_all_short_rows(
    req_to_token: torch.Tensor,
    req_rows: torch.Tensor,
    lens: torch.Tensor,
    width: int,
    ratio: int,
) -> torch.Tensor:
    batch = int(req_rows.shape[0])
    shift = ratio.bit_length() - 1
    cols = (
        torch.arange(width, dtype=torch.int32, device=lens.device)
        .unsqueeze(0)
        .expand(batch, width)
        .contiguous()
    )
    slots = torch.empty((batch, width), dtype=torch.int32, device=lens.device)
    torch.ops.gaudi.gather_strided_2d_out(
        req_to_token, req_rows, cols, slots, lens, ratio, shift
    )
    return slots


def _paged_score_and_gather_slots(
    inputs: DecodeInputs,
    pool: DeepSeekV4TokenToKVPool,
    req_to_token: torch.Tensor,
    req_rows: torch.Tensor,
    lens: torch.Tensor,
    max_cols: int,
    ratio: int,
    *,
    block_size: int = 0,
) -> Optional[torch.Tensor]:
    """Composable B2.3 paged scoring + streaming Top-K (+ optional block_max).

    Zero `[B, max_cols]` dense score or key HBM materialization; reads `lens` on
    device and omits `out_topk_vals` so runtime work is strictly `O(lens[b])` and
    short-circuits scoring completely whenever `lens[b] <= k` inside a single graph.
    """
    batch = int(req_rows.shape[0])
    k = min(int(inputs.indexer.index_topk), max_cols)
    shift = ratio.bit_length() - 1
    q_c, w_c = _prepare_indexer_qw(inputs)
    k_pool, k_scale_pool, kv_format = _resolve_index_k_pool(pool, inputs.layer_id)

    out_idx = torch.empty((batch, k), dtype=torch.int32, device=q_c.device)
    block_max: Optional[torch.Tensor] = None
    if block_size > 0:
        max_blocks = (max_cols + block_size - 1) // block_size
        block_max = torch.empty(
            (batch, max_blocks), dtype=torch.float32, device=q_c.device
        )

    torch.ops.gaudi.paged_weighted_score_topk_out(
        q_c,
        w_c,
        k_pool,
        req_to_token,
        None,
        out_idx,
        req_rows,
        lens,
        block_max,
        max_cols,
        ratio,
        shift,
        block_size,
        kv_format,
        k_scale_pool,
    )
    out_slots = torch.empty((batch, k), dtype=torch.int32, device=q_c.device)
    torch.ops.gaudi.gather_strided_2d_out(
        req_to_token, req_rows, out_idx, out_slots, lens, ratio, shift
    )
    inputs.out_page_indices[:batch, :k] = out_slots
    return block_max


_PREFILL_SCORE_BUDGET_BYTES = 512 << 20


def _gaudi_prefill_req_slices(
    inputs: PrefillInputs, local_start: int, local_end: int
) -> list[tuple[int, int, int, int, Union[slice, torch.Tensor]]]:
    """Return `(req_id, k_start, lc, num_rows, tok_local)` tuples for `[local_start, local_end)`."""
    ratio = inputs.compress_ratio
    seq_lens = inputs.seq_lens_cpu or []
    n_local = local_end - local_start
    if n_local <= 0 or not seq_lens:
        return []
    if len(seq_lens) == 1:
        lc = int(seq_lens[0]) // ratio
        if lc <= 0:
            return []
        return [(int(inputs.req_pool_indices[0].item()), 0, lc, n_local, slice(0, n_local))]
    pool_ids = inputs.req_pool_indices.tolist()
    k_starts = {}
    k_lens = {}
    off = 0
    for rid, slen in zip(pool_ids, seq_lens):
        lc = int(slen) // ratio
        k_starts[int(rid)] = off
        k_lens[int(rid)] = lc
        off += lc
    req_local = inputs.req_rows[local_start:local_end]
    out = []
    for rid in torch.unique_consecutive(req_local).tolist():
        rid_i = int(rid)
        lc = k_lens.get(rid_i, 0)
        if lc <= 0:
            continue
        tok_l = (req_local == rid_i).nonzero().squeeze(1)
        if tok_l.numel() > 0:
            out.append((rid_i, k_starts[rid_i], lc, int(tok_l.numel()), tok_l))
    return out


def _gaudi_prefill_index_score(
    pool: DeepSeekV4TokenToKVPool,
    inputs: PrefillInputs,
    *,
    topk_blocks: int = 0,
    block_size: int = 0,
    candidate_blocks: Optional[torch.Tensor] = None,
) -> Optional[BlockIds]:
    """Gaudi2 native prefill indexer using `weighted_relu_reduce_out`, `row_topk_dynamic_out`,
    `paged_weighted_score_topk_out` (for candidate consumption), and optional `RowShard` TP."""
    ratio = inputs.compress_ratio
    indexer = inputs.indexer
    topk = int(indexer.index_topk)
    T = int(inputs.positions.shape[0])
    dev = inputs.positions.device
    publish = topk_blocks > 0 and block_size > 0
    inputs.reset_outputs()
    if T == 0:
        if publish:
            return BlockIds(
                blocks=torch.empty((0, 0), dtype=torch.int32, device=dev),
                rows_per_request=inputs.rows_per_request,
            )
        return None

    seq_lens = inputs.seq_lens_cpu or []
    max_lc = max((int(s) // ratio for s in seq_lens), default=0)
    max_b_width = (
        min(topk_blocks, (max_lc + block_size - 1) // block_size) if publish and max_lc > 0 else 0
    )
    if max_lc == 0:
        if publish:
            return BlockIds(
                blocks=torch.empty((T, 0), dtype=torch.int32, device=dev),
                rows_per_request=inputs.rows_per_request,
            )
        return None

    shard = inputs.row_shard
    if shard is not None:
        local_sl = shard.local_rows(T)
        lo, hi = int(local_sl.start), int(local_sl.stop)
        local_cap = int(shard.rows_per_rank(T))
    else:
        lo, hi = 0, T
        local_cap = T

    local_raw = torch.full((local_cap, topk), -1, dtype=torch.int32, device=dev)
    local_blocks = (
        torch.full((local_cap, max_b_width), -1, dtype=torch.int32, device=dev)
        if publish and max_b_width > 0
        else None
    )

    req_slices = _gaudi_prefill_req_slices(inputs, lo, hi)
    if req_slices:
        pos_l = inputs.positions[lo:hi]
        lens_l = _to_i32_contig((pos_l.int() + 1) // ratio)
        need_score = any(lc > topk or (publish and (lc + block_size - 1) // block_size > topk_blocks) for _, _, lc, _, _ in req_slices)
        q_l: Optional[torch.Tensor] = None
        w_l: Optional[torch.Tensor] = None
        if need_score:
            q_raw = indexer.queries(inputs.q_lora[lo:hi], inputs.freqs_cis, positions=pos_l)
            w_raw = indexer.head_weights(inputs.x[lo:hi])
            q_l = q_raw if (q_raw.dtype == torch.bfloat16 and q_raw.is_contiguous()) else q_raw.to(torch.bfloat16).contiguous()
            w_l = (
                w_raw
                if (w_raw.dtype in (torch.bfloat16, torch.float32) and w_raw.is_contiguous())
                else w_raw.to(torch.float32).contiguous()
            )

        use_cand_pool = (
            candidate_blocks is not None
            and block_size > 0
            and candidate_blocks.shape[1] > 0
        )
        k_pool = k_scale_pool = None
        kv_format = "bf16"
        offsets_bs: Optional[torch.Tensor] = None
        if use_cand_pool:
            k_pool, k_scale_pool, kv_format = _resolve_index_k_pool(pool, inputs.layer_id)
            offsets_bs = torch.arange(block_size, dtype=torch.int32, device=dev)

        for _, k_start, lc, n_r, tok_l in req_slices:
            lens_r = _to_i32_contig(lens_l[tok_l])
            k_eff = min(topk, lc)
            nb_req = (lc + block_size - 1) // block_size if publish else 0
            kb_eff = min(topk_blocks, nb_req) if publish else 0

            # Exact short-circuit: every visible compressed position fits in topk (and topk_blocks).
            if lc <= topk and (not publish or nb_req <= topk_blocks):
                ar_k = torch.arange(k_eff, dtype=torch.int32, device=dev).unsqueeze(0)
                local_raw[tok_l, :k_eff] = torch.where(ar_k < lens_r.unsqueeze(1), ar_k, -1)
                if local_blocks is not None and kb_eff > 0:
                    vb = (lens_r + block_size - 1) // block_size
                    ar_b = torch.arange(kb_eff, dtype=torch.int32, device=dev).unsqueeze(0)
                    local_blocks[tok_l, :kb_eff] = torch.where(ar_b < vb.unsqueeze(1), ar_b, -1)
                continue

            assert q_l is not None and w_l is not None
            q_r = q_l[tok_l]
            w_r = w_l[tok_l]
            slots_r = inputs.k_slots[k_start : k_start + lc]

            # Candidate-restricted consumption when context exceeds candidate span.
            if use_cand_pool and candidate_blocks is not None and lc > candidate_blocks.shape[1] * block_size:
                assert k_pool is not None and offsets_bs is not None
                b_local = (
                    candidate_blocks[lo:hi][tok_l]
                    if not isinstance(tok_l, slice)
                    else candidate_blocks[lo + tok_l.start : lo + tok_l.stop]
                )
                slots_i32 = _to_i32_contig(slots_r)
                cand_w = int(b_local.shape[1]) * block_size
                batch_c = 64
                out_sel = torch.full((n_r, k_eff), -1, dtype=torch.int32, device=dev)
                for s0 in range(0, n_r, batch_c):
                    s1 = min(n_r, s0 + batch_c)
                    tc = s1 - s0
                    bc = _to_i32_contig(b_local[s0:s1])
                    lc_c = lens_r[s0:s1]
                    cols = (bc[:, :, None] * block_size + offsets_bs).flatten(1)
                    valid = (
                        (bc[:, :, None] >= 0).expand(-1, -1, block_size).flatten(1)
                        & (cols < lc_c[:, None])
                        & (cols < lc)
                    )
                    cols = cols.masked_fill(~valid, -1).contiguous()
                    cslots = slots_i32[cols.clamp_min(0).long()].masked_fill(~valid, -1).contiguous()
                    # BlockIds contract: valid block IDs are left-packed, trailing entries are -1.
                    clens = ((bc >= 0).sum(dim=1, dtype=torch.int32) * block_size).contiguous()
                    picks = torch.empty((tc, k_eff), dtype=torch.int32, device=dev)
                    torch.ops.gaudi.paged_weighted_score_topk_out(
                        q_r[s0:s1].contiguous(),
                        w_r[s0:s1].contiguous(),
                        k_pool,
                        cslots,
                        None,
                        picks,
                        None,
                        clens,
                        None,
                        cand_w,
                        1,
                        0,
                        0,
                        kv_format,
                        k_scale_pool,
                    )
                    pv = picks >= 0
                    safe = picks.clamp_min(0).long()
                    chosen = cols.gather(1, safe).masked_fill(~pv, -1)
                    out_sel[s0:s1] = chosen
                local_raw[tok_l, :k_eff] = out_sel
                continue

            index_k = pool.get_low_ratio_index_k_dequant(inputs.layer_id, slots_r)
            index_k = index_k if (index_k.dtype == torch.bfloat16 and index_k.is_contiguous()) else index_k.to(torch.bfloat16).contiguous()
            H, D = int(q_r.shape[1]), int(q_r.shape[2])
            k_t = index_k.t()
            rows_per_chunk = max(1, _PREFILL_SCORE_BUDGET_BYTES // (H * lc * 2))
            if lc <= 16384:
                rows_per_chunk = min(rows_per_chunk, 256)
            out_sel = torch.full((n_r, k_eff), -1, dtype=torch.int32, device=dev)
            out_blk = (
                torch.full((n_r, kb_eff), -1, dtype=torch.int32, device=dev)
                if publish and kb_eff > 0
                else None
            )
            pad_b = (-lc) % block_size if publish else 0
            for s0 in range(0, n_r, rows_per_chunk):
                s1 = min(n_r, s0 + rows_per_chunk)
                tc = s1 - s0
                lc_c = lens_r[s0:s1]
                s_mat = torch.matmul(q_r[s0:s1].contiguous().view(tc * H, D), k_t).view(tc, H, lc)
                scores = torch.empty((tc, lc), dtype=torch.float32, device=dev)
                torch.ops.gaudi.weighted_relu_reduce_out(s_mat, w_r[s0:s1].contiguous(), scores)
                if out_blk is not None:
                    s_pad = (
                        torch.nn.functional.pad(scores, (0, pad_b), value=float("-inf"))
                        if pad_b
                        else scores
                    )
                    bmax = s_pad.view(tc, nb_req, block_size).amax(dim=-1).contiguous()
                    vb = ((lc_c + block_size - 1) // block_size).clamp(0, nb_req).to(torch.int32).contiguous()
                    last_blk = ((lc_c - 1) // block_size).clamp(0, nb_req - 1).unsqueeze(1).long()
                    bmax.scatter_(1, last_blk, float("inf"))
                    bv = torch.empty((tc, kb_eff), dtype=torch.float32, device=dev)
                    bi = torch.empty((tc, kb_eff), dtype=torch.int32, device=dev)
                    torch.ops.gaudi.row_topk_dynamic_out(bmax, vb, bv, bi, False)
                    out_blk[s0:s1] = bi
                tv = torch.empty((tc, k_eff), dtype=torch.float32, device=dev)
                ti = torch.empty((tc, k_eff), dtype=torch.int32, device=dev)
                torch.ops.gaudi.row_topk_dynamic_out(scores, lc_c, tv, ti, False)
                out_sel[s0:s1] = ti
            local_raw[tok_l, :k_eff] = out_sel
            if local_blocks is not None and out_blk is not None:
                local_blocks[tok_l, :kb_eff] = out_blk

    full_raw = shard.gather(local_raw, T) if shard is not None else local_raw
    inputs.out_raw_indices[:T, :topk] = full_raw
    if inputs.out_page_indices is not None:
        all_reqs = _gaudi_prefill_req_slices(inputs, 0, T)
        for _, k_start, lc, _, tok_g in all_reqs:
            slots_i32 = _to_i32_contig(inputs.k_slots[k_start : k_start + lc])
            sel = full_raw[tok_g]
            valid_sel = sel >= 0
            inputs.out_page_indices[tok_g, :topk] = torch.where(
                valid_sel, slots_i32[sel.clamp_min(0).long()], -1
            )

    if publish:
        if local_blocks is not None:
            full_blocks = shard.gather(local_blocks, T) if shard is not None else local_blocks
        else:
            full_blocks = torch.empty((T, 0), dtype=torch.int32, device=dev)
        return BlockIds(blocks=full_blocks, rows_per_request=inputs.rows_per_request)
    return None


class _GaudiFullTopKIndexer(FullTopKIndexer):
    def __init__(self, *, token_to_kv_pool, req_to_token):
        super().__init__(
            token_to_kv_pool=token_to_kv_pool,
            req_to_token=req_to_token,
            use_deep_gemm_prefill=False,
            use_deep_gemm_decode=False,
        )
        self.use_deep_select_decode = False

    def topk_prefill(self, inputs: PrefillInputs) -> None:
        if (
            inputs.req_rows is not None
            and inputs.seq_lens_cpu is not None
            and inputs.compress_ratio in (1, 2)
            and int(inputs.indexer.index_topk) <= 2048
        ):
            with torch.gaudi.profiler.scope("dsv4.indexer_prefill_full", category="mme"):
                _gaudi_prefill_index_score(self.token_to_kv_pool, inputs)
            return
        self._torch_prefill(inputs)

    def topk_decode(self, inputs: DecodeInputs) -> None:
        with torch.gaudi.profiler.scope("dsv4.indexer_decode_full", category="tpc"):
            inputs.reset_outputs()
            ratio = inputs.compress_ratio
            if ratio not in (1, 2):
                raise ValueError("Low-ratio index rows require compression ratio 1 or 2")
            req_rows = _to_i32_contig(inputs.req_rows)
            batch = int(req_rows.shape[0])
            req_to_token = _to_i32_contig(self.req_to_token)
            max_cols = min(
                int(inputs.paged_metadata.max_compressed_seq_len),
                int(req_to_token.shape[1]) // ratio,
            )
            if batch == 0 or max_cols == 0:
                return
            lens = _to_i32_contig((inputs.positions.int() + 1) // ratio)
            if max_cols <= int(inputs.indexer.index_topk):
                slots = _gather_all_short_rows(
                    req_to_token, req_rows, lens, max_cols, ratio
                )
                inputs.out_page_indices[:batch, :max_cols] = slots
                return
            _paged_score_and_gather_slots(
                inputs,
                self.token_to_kv_pool,
                req_to_token,
                req_rows,
                lens,
                max_cols,
                ratio,
                block_size=0,
            )


class _GaudiCandidateIndexer(DenseBlocksBackend):
    def __init__(self, *, token_to_kv_pool, req_to_token, candidate_topk_blocks, candidate_block_size):
        super().__init__(
            token_to_kv_pool=token_to_kv_pool,
            req_to_token=req_to_token,
            candidate_topk_blocks=candidate_topk_blocks,
            candidate_block_size=candidate_block_size,
            use_deep_gemm_publish=False,
            use_deep_gemm_consume=False,
        )

    def publish_prefill(self, inputs: PrefillInputs):
        if (
            inputs.req_rows is not None
            and inputs.seq_lens_cpu is not None
            and inputs.compress_ratio in (1, 2)
            and int(inputs.indexer.index_topk) <= 2048
            and self.topk_blocks <= 2048
            and self.block_size > 0
        ):
            with torch.gaudi.profiler.scope("dsv4.indexer_prefill_publish", category="mme"):
                return _gaudi_prefill_index_score(
                    self.token_to_kv_pool,
                    inputs,
                    topk_blocks=self.topk_blocks,
                    block_size=self.block_size,
                )
        return self._torch_publish_prefill(inputs)

    def consume_prefill(
        self, inputs: PrefillInputs, published: Optional[BlockIds]
    ) -> None:
        if published is None:
            inputs.reset_outputs()
            return
        if (
            inputs.req_rows is not None
            and inputs.seq_lens_cpu is not None
            and inputs.compress_ratio in (1, 2)
            and int(inputs.indexer.index_topk) <= 2048
            and self.block_size > 0
            and isinstance(published, BlockIds)
        ):
            with torch.gaudi.profiler.scope("dsv4.indexer_prefill_consume", category="mme"):
                _gaudi_prefill_index_score(
                    self.token_to_kv_pool,
                    inputs,
                    block_size=self.block_size,
                    candidate_blocks=published.blocks,
                )
            return
        self._torch_consume_prefill(inputs, published)

    def publish_decode(self, inputs: DecodeInputs) -> Optional[_IndexRows]:
        with torch.gaudi.profiler.scope("dsv4.indexer_decode_publish", category="tpc"):
            inputs.reset_outputs()
            ratio = inputs.compress_ratio
            if ratio not in (1, 2):
                raise ValueError("Low-ratio index rows require compression ratio 1 or 2")
            req_rows = _to_i32_contig(inputs.req_rows)
            batch = int(req_rows.shape[0])
            req_to_token = _to_i32_contig(self.req_to_token)
            max_cols = min(
                int(inputs.paged_metadata.max_compressed_seq_len),
                int(req_to_token.shape[1]) // ratio,
            )
            if batch == 0 or max_cols == 0:
                return None
            lens = _to_i32_contig((inputs.positions.int() + 1) // ratio)
            span = self.topk_blocks * self.block_size
            if max_cols <= int(inputs.indexer.index_topk) and (
                span <= 0 or max_cols <= span
            ):
                slots = _gather_all_short_rows(
                    req_to_token, req_rows, lens, max_cols, ratio
                )
                inputs.out_page_indices[:batch, :max_cols] = slots
                return _IndexRows(slots, slots >= 0, ratio)

            block_max = _paged_score_and_gather_slots(
                inputs,
                self.token_to_kv_pool,
                req_to_token,
                req_rows,
                lens,
                max_cols,
                ratio,
                block_size=self.block_size,
            )
            assert block_max is not None
            # Model-layer candidate-block publishing policy: strictly O(valid_blocks)
            # with zero [B, max_blocks] dense mask/arange scans. Pin the newest valid
            # block (+inf) in O(B) via single-element scatter_, then run dynamic-length
            # descending-score Top-K so tie-breaking matches upstream `topk(..., sorted=True)`.
            max_blocks = int(block_max.shape[1])
            valid_blocks = (
                (lens + self.block_size - 1) // self.block_size
            ).clamp(0, max_blocks).to(torch.int32).contiguous()
            last_blk = (
                (lens - 1) // self.block_size
            ).clamp(0, max_blocks - 1).unsqueeze(1).long()
            block_max.scatter_(1, last_blk, float("inf"))
            k_blocks = min(self.topk_blocks, max_blocks)
            top_vals = torch.empty((batch, k_blocks), dtype=torch.float32, device=block_max.device)
            blocks = torch.empty((batch, k_blocks), dtype=torch.int32, device=block_max.device)
            torch.ops.gaudi.row_topk_dynamic_out(
                block_max, valid_blocks, top_vals, blocks, True
            )
            blocks.masked_fill_(~(top_vals > -torch.inf), -1)
            offsets = torch.arange(
                self.block_size, dtype=torch.int32, device=blocks.device
            )
            cols = (blocks[:, :, None] * self.block_size + offsets).flatten(1)
            page_size = int(getattr(inputs.paged_metadata, "page_size", 0) or 0)
            block_stride = self.block_size * ratio
            if page_size > 0 and page_size % block_stride == 0:
                # Each page_size tokens is contiguous in req_to_token, so a single
                # block-base gather per block replaces `block_size` indirect lookups.
                blk_base = torch.empty_like(blocks)
                torch.ops.gaudi.gather_strided_2d_out(
                    req_to_token,
                    req_rows,
                    blocks,
                    blk_base,
                    valid_blocks,
                    block_stride,
                    ratio.bit_length() - 1,
                )
                blk_ok = (blocks >= 0) & (blk_base >= 0)
                valid = (
                    blk_ok[:, :, None].expand(-1, -1, self.block_size).flatten(1)
                    & (cols < lens[:, None])
                    & (cols < max_cols)
                )
                cand_slots = (
                    (blk_base[:, :, None] + offsets)
                    .flatten(1)
                    .masked_fill(~valid, -1)
                    .contiguous()
                )
            else:
                valid = (
                    (blocks[:, :, None] >= 0).expand(-1, -1, self.block_size).flatten(1)
                    & (cols < lens[:, None])
                    & (cols < max_cols)
                )
                cand_cols = cols.masked_fill(~valid, -1).contiguous()
                cand_slots = torch.empty_like(cand_cols)
                torch.ops.gaudi.gather_strided_2d_out(
                    req_to_token,
                    req_rows,
                    cand_cols,
                    cand_slots,
                    lens,
                    ratio,
                    ratio.bit_length() - 1,
                )
            cand_lens = (
                valid_blocks.clamp(0, k_blocks) * self.block_size
            ).to(torch.int32).contiguous()
            return _IndexRows(
                cand_slots,
                valid,
                ratio,
                cols.masked_fill(~valid, max_cols),
                row_lens=cand_lens,
            )

    def consume_decode(self, inputs: DecodeInputs, published: Optional[_IndexRows]) -> None:
        with torch.gaudi.profiler.scope("dsv4.indexer_decode_consume", category="tpc"):
            inputs.reset_outputs()
            if inputs.req_rows.numel() == 0 or inputs.paged_metadata.max_compressed_seq_len == 0:
                return
            if published is None or published.ratio != inputs.compress_ratio:
                raise ValueError("Candidate decode needs a publication at the same compression ratio")
            batch, width = published.slots.shape
            if batch == 0 or width == 0:
                return
            if width <= int(inputs.indexer.index_topk):
                if published.columns is None:
                    selected = published.slots.masked_fill(~published.valid, -1)
                else:
                    order = published.columns.sort(dim=-1).indices
                    selected = published.slots.gather(1, order).masked_fill(
                        ~published.valid.gather(1, order), -1
                    )
                inputs.out_page_indices[:batch, :width] = selected
                return

            q_c, w_c = _prepare_indexer_qw(inputs)
            k_pool, k_scale_pool, kv_format = _resolve_index_k_pool(
                self.token_to_kv_pool, inputs.layer_id
            )
            k = min(int(inputs.indexer.index_topk), width)
            # publish_decode guarantees published.slots is int32 contiguous with -1
            # on every invalid entry; skip redundant masked_fill when already contiguous.
            direct_slots = (
                published.slots
                if (published.slots.dtype == torch.int32 and published.slots.is_contiguous())
                else _to_i32_contig(published.slots.masked_fill(~published.valid, -1))
            )
            picks = torch.empty((batch, k), dtype=torch.int32, device=q_c.device)
            torch.ops.gaudi.paged_weighted_score_topk_out(
                q_c,
                w_c,
                k_pool,
                direct_slots,
                None,
                picks,
                None,
                published.row_lens,
                None,
                width,
                1,
                0,
                0,
                kv_format,
                k_scale_pool,
            )
            pick_valid = picks >= 0
            safe_picks = picks.masked_fill(~pick_valid, 0).long()
            if published.columns is not None:
                # Reorder ONLY the k selected entries into ascending logical token order,
                # placing invalid (-1) sentinel slots at the tail with zero D2H sync.
                picked_cols = published.columns.gather(1, safe_picks).masked_fill(
                    ~pick_valid, 2147483647
                )
                order = picked_cols.sort(dim=-1).indices
                safe_picks = safe_picks.gather(1, order)
                pick_valid = pick_valid.gather(1, order)
            selected = published.slots.gather(1, safe_picks).masked_fill(
                ~pick_valid, -1
            )
            inputs.out_page_indices[:batch, :k] = selected


class GaudiCompressedAttnBackend(DeepseekV4AttnBackend):
    """Length-orthogonal Gaudi2 48 MiB SRAM Sparse & SWA Attention Backend (1 graph/BS)."""

    def __init__(
        self,
        model_runner,
        skip_prefill: bool = False,
        speculative_step_id=0,
        topk=0,
        speculative_num_steps=0,
    ):
        super().__init__(
            model_runner=model_runner,
            skip_prefill=skip_prefill,
            speculative_step_id=speculative_step_id,
            topk=topk,
            speculative_num_steps=speculative_num_steps,
        )
        self.trtllm_attn = False
        self._eager_max_seq_len: Optional[int] = None
        self.max_context_len = int(model_runner.model_config.context_len)
        self.needs_cpu_seq_lens = False
        cfg = model_runner.model_config.hf_text_config
        self.full_topk_indexer = _GaudiFullTopKIndexer(
            token_to_kv_pool=self.token_to_kv_pool,
            req_to_token=self.req_to_token,
        )
        cand = _GaudiCandidateIndexer(
            token_to_kv_pool=self.token_to_kv_pool,
            req_to_token=self.req_to_token,
            candidate_topk_blocks=getattr(cfg, "candidate_topk_blocks", 0),
            candidate_block_size=getattr(cfg, "candidate_block_size", 0),
        )
        self.prefill_candidates = cand
        self.decode_candidates = cand

    def init_forward_metadata_indexer(
        self,
        core_attn_metadata: DSV4AttnMetadata,
        *,
        compress_ratio: int = 4,
        use_prefill_cuda_graph: bool = False,
        rows_per_request: int = 1,
    ):
        from sglang.srt.layers.attention.deepseek_v4_backend import (
            expand_index_page_table,
        )
        from sglang.srt.layers.attention.dsv4.metadata import PagedIndexerMetadata

        page_table = core_attn_metadata.page_table
        index_page_size = 0
        if compress_ratio == 4:
            c_seq_lens = core_attn_metadata.c4_topk_lengths_raw
        elif compress_ratio in (1, 2):
            c_seq_lens = (
                core_attn_metadata.c1_topk_lengths_clamp1
                if compress_ratio == 1
                else core_attn_metadata.c2_topk_lengths_clamp1
            )
            index_page_size = self.token_to_kv_pool.get_index_k_page_size(
                compress_ratio
            )
            page_table = expand_index_page_table(
                page_table,
                full_page_size=self.page_size,
                compress_ratio=compress_ratio,
                index_page_size=index_page_size,
            )
        else:
            raise ValueError(f"Unsupported indexer {compress_ratio = }")
        return PagedIndexerMetadata(
            page_size=self.page_size,
            compressed_page_size=index_page_size or self.page_size // compress_ratio,
            page_table=page_table,
            compressed_seq_lens=c_seq_lens,
            use_topk_v2=False,
            force_deep_gemm_metadata=False,
            use_prefill_cuda_graph=use_prefill_cuda_graph,
            compress_ratio=compress_ratio,
            rows_per_request=rows_per_request,
        )

    def init_forward_metadata(self, forward_batch: ForwardBatch) -> None:
        eager_bound: Optional[int] = None
        if not forward_batch.forward_mode.is_extend():
            lengths = getattr(forward_batch, "seq_lens_cpu", None)
            if lengths is not None and lengths.numel() > 0:
                raw_max = int(lengths.max().item())
                if (
                    forward_batch.forward_mode.is_target_verify()
                    and forward_batch.spec_info is not None
                ):
                    raw_max += int(
                        getattr(forward_batch.spec_info, "draft_token_num", 0) or 0
                    )
                aligned = (
                    (max(raw_max, 1) + self.page_size - 1) // self.page_size
                ) * self.page_size
                eager_bound = min(aligned, int(self.req_to_token.shape[1]))
        self._eager_max_seq_len = eager_bound
        try:
            super().init_forward_metadata(forward_batch)
        finally:
            self._eager_max_seq_len = None

    def on_after_cuda_graph_warmup(self):
        # Gaudi2 executes attention natively via `sparse_kv_attention_sram_out` without
        # FlashMLA metadata; only restore raw metadata so capture re-runs raw->full upgrade.
        current_raw = getattr(self, "_current_capture_raw", None)
        if current_raw is not None:
            self.forward_metadata = current_raw

    def _use_sparse_prefill(
        self, forward_batch: ForwardBatch, *, num_qo_tokens: int
    ) -> bool:
        # Gaudi2 executes both prefill and decode directly via `sparse_kv_attention_sram_out`
        # over the native BF16 paged KV pool; bypass CUDA FlashMLA sparse-prefill staging.
        return False

    def make_core_attn_metadata(
        self,
        req_to_token: torch.Tensor,
        req_pool_indices_repeated: torch.Tensor,
        seq_lens_casual: torch.Tensor,
        max_seq_len: int,
        out_loc: torch.Tensor,
        need_compress: bool = True,
        is_prefill: bool = False,
        dspark_block_size: Optional[int] = None,
        num_tokens: Optional[int] = None,
        swa_replay_start: Optional[torch.Tensor] = None,
        num_groups: Optional[int] = None,
        dspark_swa_buffers: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        request_window_live_rows: Optional[int] = None,
    ) -> DSV4AttnMetadata:
        # Single captured graph per BS spans full context [1..req_to_token.shape[1]] with
        # zero static KV buckets; eager decode clamps to the live batch's page-aligned bound.
        max_seq_len = min(int(max_seq_len), int(req_to_token.shape[1]))
        if not is_prefill and not get_is_capture_mode():
            eager_bound = getattr(self, "_eager_max_seq_len", None)
            if eager_bound is not None:
                max_seq_len = min(max_seq_len, eager_bound)
        prep = BuildPageTablePositions.torch(
            req_to_token=req_to_token,
            req_pool_indices_repeated=req_pool_indices_repeated,
            seq_lens_casual=seq_lens_casual,
            max_seq_len=max_seq_len,
            page_size=self.page_size,
            swa_window=SWA_WINDOW,
        )
        seq_lens_casual = prep.seq_lens_casual
        raw_positions = prep.positions_casual
        request_layout = None
        swa_out_cache_loc = None

        if self.token_to_kv_pool.request_window is not None:
            from sglang.srt.mem_cache.dsv41_request_window import window_layout

            live = request_window_live_rows
            request_layout = window_layout(
                req_pool_indices_repeated[:live],
                raw_positions[:live],
                zero_row=self.token_to_kv_pool.request_window.zero_row,
                capacity=self.token_to_kv_pool.request_window.capacity,
                floor=None if swa_replay_start is None else swa_replay_start[:live],
                num_groups=num_groups,
                padded_rows=None if live is None else raw_positions.numel(),
            )
            swa_page_indices = _pad_last_dim(request_layout.indices)
            swa_topk_lengths = request_layout.lengths
            swa_out_cache_loc = request_layout.write_loc
        elif dspark_block_size is not None:
            if dspark_swa_buffers is None:
                swa_page_indices, swa_topk_lengths = self.get_dspark_swa_page_indices(
                    seq_lens_casual=seq_lens_casual,
                    req_pool_indices_repeated=req_pool_indices_repeated,
                    out_loc=out_loc,
                    block_size=dspark_block_size,
                )
            else:
                swa_page_indices, swa_topk_lengths = dspark_swa_buffers
            if getattr(self.token_to_kv_pool, "swa_req_ring_size", None) is not None:
                swa_out_cache_loc = self._dspark_swa_ring_out_cache_loc(
                    seq_lens_casual=seq_lens_casual,
                    req_pool_indices_repeated=req_pool_indices_repeated,
                )
        else:
            swa_page_indices = BuildCausalSwaPageIndices.torch(
                req_to_token=self.req_to_token,
                full_to_swa_mapping=self.token_to_kv_pool.full_to_swa_index_mapping,
                req_pool_indices_repeated=req_pool_indices_repeated,
                seq_lens_casual=seq_lens_casual,
                swa_window=SWA_WINDOW,
                page_index_aligned_size=PAGE_INDEX_ALIGNED_SIZE,
                swa_replay_start=swa_replay_start,
            )
            swa_topk_lengths = prep.swa_topk_lengths
            if swa_replay_start is not None:
                floored = raw_positions - swa_replay_start.to(raw_positions.dtype) + 1
                swa_topk_lengths = torch.minimum(
                    swa_topk_lengths, floored.clamp_min(0).to(swa_topk_lengths.dtype)
                )

        core = DSV4AttnMetadata(
            page_size=self.page_size,
            raw_out_loc=out_loc,
            seq_lens_casual=seq_lens_casual,
            cuda_int32_kwargs=self.cuda_int32_kwargs,
            positions_casual=raw_positions,
            page_table=prep.page_table,
            swa_page_indices=swa_page_indices,
            swa_topk_lengths=swa_topk_lengths,
            index_topk=self.index_topk,
            present_ratios=self.present_ratios,
            low_ratios=self.low_ratios,
            request_window_layout=request_layout,
            swa_out_cache_loc=swa_out_cache_loc,
        )
        core._gaudi_has_swa_replay = swa_replay_start is not None
        core._gaudi_swa_plan = None
        if need_compress:
            core.init_compression_metadata(num_tokens, low_ratio_buffers=None)
            # Populate sparse buffers without calling CUDA FlashMLA get_mla_metadata().
            core.c4_sparse_topk_lengths = None
            core.c4_sparse_page_indices = None
            core.c4_sparse_raw_indices = None
            core.c0_flashmla_metadata = None
            core.c4_flashmla_metadata = None
            core.c128_flashmla_metadata = None
            if 1 in core.low_ratios:
                (
                    core.c1_sparse_topk_lengths,
                    core.c1_sparse_page_indices,
                    core.c1_sparse_raw_indices,
                ) = _low_ratio_sparse_buffers(
                    core.c1_topk_lengths_clamp1, core.index_topk, is_prefill
                )
                core.c1_flashmla_metadata = None
            if 2 in core.low_ratios:
                (
                    core.c2_sparse_topk_lengths,
                    core.c2_sparse_page_indices,
                    core.c2_sparse_raw_indices,
                ) = _low_ratio_sparse_buffers(
                    core.c2_topk_lengths_clamp1, core.index_topk, is_prefill
                )
                core.c2_flashmla_metadata = None
        else:
            core.c4_sparse_topk_lengths = None
            core.c4_sparse_page_indices = None
            core.c4_sparse_raw_indices = None
            core.c0_flashmla_metadata = None
            core.c4_flashmla_metadata = None
            core.c128_flashmla_metadata = None
        return core

    def _forward_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        compress_ratio: Literal[0, 1, 2, 4, 128],
        save_kv_cache: bool = True,
        attn_sink: Optional[torch.Tensor] = None,
        cos_sin_cache: Optional[torch.Tensor] = None,
        **_,
    ) -> torch.Tensor:
        if self.mtp_enabled and forward_batch.forward_mode.is_idle():
            return q.new_empty((q.shape[0], layer.tp_q_head_num, layer.v_head_dim))

        assert k is v, "GaudiCompressedAttnBackend expects shared k and v (k is v)"
        layer_id = layer.layer_id
        metadata = self.forward_metadata
        core = metadata.core_attn_metadata
        pool = self.token_to_kv_pool

        if save_kv_cache:
            with torch.gaudi.profiler.scope("dsv4.kv_store", category="tpc"):
                self.store_cache(layer_id, k, forward_batch)

        q_3d = q.squeeze(1) if q.ndim == 4 else q
        real_heads = int(layer.tp_q_head_num)
        if q_3d.shape[1] > real_heads:
            q_3d = q_3d[:, :real_heads, :]
        q_c = q_3d if (q_3d.dtype == torch.bfloat16 and q_3d.is_contiguous()) else q_3d.to(torch.bfloat16).contiguous()
        T = q_c.shape[0]

        def _match_q(x: Optional[torch.Tensor], fill: int) -> Optional[torch.Tensor]:
            if x is None:
                return None
            if x.shape[0] == T:
                return _to_i32_contig(x)
            if x.shape[0] > T:
                return _to_i32_contig(x[:T])
            return _to_i32_contig(_pad_tensor_to_size(x, T, value=fill))

        kv_format = getattr(pool, "kv_format", "bf16")
        get_swa_sc = getattr(pool, "get_swa_scale_buffer", None)
        swa_k_scale = get_swa_sc(layer_id) if get_swa_sc is not None else None
        if swa_k_scale is not None:
            if swa_k_scale.ndim > 2:
                swa_k_scale = swa_k_scale.reshape(-1, swa_k_scale.shape[-1])
            swa_k_scale = swa_k_scale.contiguous()

        swa_k_cache = pool.get_swa_key_buffer_radix(layer_id)
        if swa_k_cache.ndim > 2:
            swa_k_cache = swa_k_cache.reshape(-1, swa_k_cache.shape[-1])
        swa_k_cache = swa_k_cache.contiguous()
        swa_idx = _match_q(core.swa_page_indices, fill=-1)
        swa_len = _match_q(core.swa_topk_lengths, fill=0)

        extra_k_cache: Optional[torch.Tensor] = None
        extra_k_scale: Optional[torch.Tensor] = None
        extra_idx: Optional[torch.Tensor] = None
        extra_len: Optional[torch.Tensor] = None
        if compress_ratio != 0:
            extra_k_cache = pool.get_extra_key_buffer(layer_id)
            if extra_k_cache.ndim > 2:
                extra_k_cache = extra_k_cache.reshape(-1, extra_k_cache.shape[-1])
            extra_k_cache = extra_k_cache.contiguous()
            get_extra_sc = getattr(pool, "get_extra_scale_buffer", None)
            extra_k_scale = get_extra_sc(layer_id) if get_extra_sc is not None else None
            if extra_k_scale is not None:
                if extra_k_scale.ndim > 2:
                    extra_k_scale = extra_k_scale.reshape(-1, extra_k_scale.shape[-1])
                extra_k_scale = extra_k_scale.contiguous()
            extra_idx = _match_q(core.sparse_page_indices(compress_ratio), fill=-1)
            extra_len = _match_q(core.sparse_topk_lengths(compress_ratio), fill=0)

        sink_f32: Optional[torch.Tensor] = None
        if attn_sink is not None:
            s = attn_sink[:real_heads] if attn_sink.shape[0] > real_heads else attn_sink
            sink_f32 = s if (s.dtype == torch.float32 and s.is_contiguous()) else s.to(torch.float32).contiguous()

        out = torch.empty_like(q_c)
        attn_tag = "dsv4.attn_swa_only" if compress_ratio == 0 else "dsv4.attn_swa_ext"
        scale = float(self.softmax_scale)

        # B1.1 / B1.2 Prefill Q-block banded sliding-window MME attention (+ online LSE merge
        # with Ext512 sparse attention). Proven 4.4x faster on SWA-only and 1.23-1.35x faster than
        # optimized unified-640 (2.39-2.70x vs baseline) on Gaudi2 Mod 4 silicon.
        swa_plan = None
        if (
            forward_batch.forward_mode.is_extend()
            and not get_is_capture_mode()
            and T >= 64
            and not getattr(core, "_gaudi_has_swa_replay", False)
            and forward_batch.extend_seq_lens_cpu is not None
            and forward_batch.extend_prefix_lens_cpu is not None
            and swa_idx is not None
        ):
            cached = getattr(core, "_gaudi_swa_plan", None)
            if cached is not None and cached[0] == T:
                swa_plan = cached
            else:
                ext_lens = [int(x) for x in forward_batch.extend_seq_lens_cpu]
                pref_lens = [int(x) for x in forward_batch.extend_prefix_lens_cpu]
                if len(ext_lens) == len(pref_lens) and sum(ext_lens) == T and all(l > 0 for l in ext_lens):
                    cu_q = [0]
                    cu_kv = [0]
                    has_prefix = False
                    for ql, pl in zip(ext_lens, pref_lens):
                        pc = min(max(pl, 0), SWA_WINDOW - 1)
                        if pc > 0:
                            has_prefix = True
                        cu_q.append(cu_q[-1] + ql)
                        cu_kv.append(cu_kv[-1] + pc + ql)
                    if not has_prefix:
                        kv_slots = _to_i32_contig(swa_idx[:, 0])
                    else:
                        parts = []
                        q0 = 0
                        for ql, pl in zip(ext_lens, pref_lens):
                            pc = min(max(pl, 0), SWA_WINDOW - 1)
                            if pc > 0:
                                parts.append(swa_idx[q0, 1 : 1 + pc].flip(0))
                            parts.append(swa_idx[q0 : q0 + ql, 0])
                            q0 += ql
                        kv_slots = _to_i32_contig(torch.cat(parts, dim=0))
                    swa_plan = (T, cu_q, cu_kv, kv_slots)
                    core._gaudi_swa_plan = swa_plan

        with torch.gaudi.profiler.scope(attn_tag, category="mme"):
            if swa_plan is not None and compress_ratio == 0:
                _, cu_q, cu_kv, kv_slots = swa_plan
                torch.ops.gaudi.sliding_window_attention_sram_out(
                    q_c,
                    swa_k_cache,
                    kv_slots,
                    cu_q,
                    cu_kv,
                    SWA_WINDOW,
                    out,
                    sink_f32,
                    None,
                    scale,
                    kv_format,
                    swa_k_scale,
                )
            elif swa_plan is not None and compress_ratio != 0 and extra_k_cache is not None and extra_idx is not None:
                _, cu_q, cu_kv, kv_slots = swa_plan
                lse_swa = torch.empty((T, real_heads), dtype=torch.float32, device=q_c.device)
                out_ext = torch.empty_like(q_c)
                lse_ext = torch.empty((T, real_heads), dtype=torch.float32, device=q_c.device)
                torch.ops.gaudi.sliding_window_attention_sram_out(
                    q_c,
                    swa_k_cache,
                    kv_slots,
                    cu_q,
                    cu_kv,
                    SWA_WINDOW,
                    out,
                    sink_f32,
                    lse_swa,
                    scale,
                    kv_format,
                    swa_k_scale,
                )
                torch.ops.gaudi.sparse_kv_attention_sram_out(
                    q_c,
                    extra_k_cache,
                    extra_idx,
                    out_ext,
                    extra_len,
                    None,
                    None,
                    None,
                    None,
                    scale,
                    lse_ext,
                    kv_format,
                    extra_k_scale,
                    None,
                )
                torch.ops.gaudi.merge_attention_outputs_out(
                    out, lse_swa, out_ext, lse_ext, out
                )
            else:
                torch.ops.gaudi.sparse_kv_attention_sram_out(
                    q_c,
                    swa_k_cache,
                    swa_idx,
                    out,
                    swa_len,
                    extra_k_cache,
                    extra_idx,
                    extra_len,
                    sink_f32,
                    scale,
                    None,
                    kv_format,
                    swa_k_scale,
                    extra_k_scale,
                )
        return out
