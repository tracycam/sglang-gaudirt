# SPDX-License-Identifier: Apache-2.0
"""Gaudi2 native Qwen Sparse Attention (QSA) backend and OOT QSA indexer.

Maps QSA's compressed indexing (`indexer_compress_ratio=4`, `block_topk=512`,
`page_size=64`) directly onto GaudiRT's generic hardware primitives:
  - `torch.ops.gaudi.paged_weighted_score_topk_out`: single-op O(SRAM) decode
    scoring + top-k over `QSATokenToKVPool`'s compressed K buffer via indirect
    `req_to_token[req, col * ratio] >> shift`.
  - `torch.ops.gaudi.row_topk_dynamic_out`: zero-sync variable-length prefill
    top-k over MME-computed ReLU-reduced scores.
  - `torch.ops.gaudi.paged_attention_dynamic_out`:
      * Direct causal HND paged attention when `max_seq_len <= token_topk`
        (exact mathematical equivalence: every causal token is selected).
      * Packed sparse HND paged attention (`causal=False`) via
        `gather_strided_2d_out` + `kv_gather_rows_out` when `max_seq_len > token_topk`.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import os
from typing import TYPE_CHECKING, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.attention.qsa.config import parse_qsa_profile
from sglang.srt.layers.attention.qsa.metadata import (
    QSAIndexerMetadata,
    build_group_ring_slots,
    build_pending_ring_slots,
    build_rope_position_matrix,
    compressed_decode_view,
)
from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
    QSAMTPSharedSparseIndices,
)
from sglang.srt.model_executor.forward_mode import ForwardMode

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)

_QSA_PREFILL_SCORE_BUDGET_BYTES = 64 * 1024 * 1024
_QSA_SPARSE_ATTN_CHUNK_ROWS = 64


def _next_power_of_2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _bucket_kv_len(seq_len: int, page_size: int, max_context_len: int) -> int:
    aligned_max = ((max_context_len + page_size - 1) // page_size) * page_size
    if seq_len <= 0:
        return min(max(64, page_size), aligned_max)
    target = max(64, _next_power_of_2(seq_len))
    target = ((target + page_size - 1) // page_size) * page_size
    return min(target, aligned_max)


def expand_packed_qsa_block_indices(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
) -> torch.Tensor:
    """Expand packed `[M, block_topk]` block indices (valid entries before `-1`)
    into packed `[M, token_topk + compress_ratio - 1]` logical token indices
    with zero host syncs and zero `argsort`."""
    rows, block_topk = block_indices.shape
    final_topk = token_topk + compress_ratio - 1
    device = block_indices.device
    if rows == 0:
        return torch.empty((0, final_topk), dtype=torch.int32, device=device)

    blocks = block_indices.to(torch.int32)
    valid_block_count = (blocks >= 0).sum(dim=1, dtype=torch.int32)
    valid_token_count = (valid_block_count * compress_ratio).clamp_max(token_topk)

    offsets = torch.arange(compress_ratio, device=device, dtype=torch.int32)
    expanded = (blocks.unsqueeze(-1) * compress_ratio + offsets).reshape(
        rows, block_topk * compress_ratio
    )[:, :token_topk]
    if compress_ratio > 1:
        expanded_padded = F.pad(expanded, (0, compress_ratio - 1), value=-1)
    else:
        expanded_padded = expanded

    seq_lens = sequence_lengths.to(device=device, dtype=torch.int32)
    visible_tokens = query_positions.to(device=device, dtype=torch.int32) + 1
    tail_start = (
        torch.div(visible_tokens, compress_ratio, rounding_mode="floor")
        * compress_ratio
    )
    tail_count = visible_tokens - tail_start

    cols = torch.arange(final_topk, device=device, dtype=torch.int32).unsqueeze(0)
    in_exp = (
        (cols < valid_token_count.unsqueeze(1))
        & (expanded_padded >= 0)
        & (expanded_padded < seq_lens.unsqueeze(1))
    )
    tail_offset = cols - valid_token_count.unsqueeze(1)
    tail_val = tail_start.unsqueeze(1) + tail_offset
    in_tail = (
        (tail_offset >= 0)
        & (tail_offset < tail_count.unsqueeze(1))
        & (tail_val < seq_lens.unsqueeze(1))
    )
    neg_one = torch.full_like(expanded_padded, -1)
    return torch.where(in_exp, expanded_padded, torch.where(in_tail, tail_val, neg_one))


def _qsa_dense_token_limit(block_topk: int, compress_ratio: int) -> int:
    """Largest `seq_len` (and exclusive upper bound on logical `pos`) where every
    causal token is selected (`(pos + 1) // compress_ratio <= block_topk`)."""
    return block_topk * compress_ratio + compress_ratio - 1


def _resolve_prefill_seq_layout(
    token_to_batch_idx: torch.Tensor,
    sequence_lengths: torch.Tensor,
    extend_seq_lens_cpu: Optional[list[int]] = None,
    prefill_seq_lens_cpu: Optional[Tuple[int, ...]] = None,
) -> Tuple[list[int], list[int]]:
    """Return host `(q_lens, seq_lens)` per sequence (zero device sync when CPU lengths exist)."""
    if prefill_seq_lens_cpu is not None:
        seq_lens_list = [int(x) for x in prefill_seq_lens_cpu]
    else:
        seq_lens_list = [int(x) for x in sequence_lengths.cpu().tolist()]
    num_seqs = len(seq_lens_list)

    if extend_seq_lens_cpu is not None and len(extend_seq_lens_cpu) >= num_seqs:
        q_lens = [int(x) for x in extend_seq_lens_cpu[:num_seqs]]
    elif num_seqs == 0:
        q_lens = []
    elif num_seqs == 1:
        q_lens = [int(token_to_batch_idx.numel())]
    else:
        counts = torch.bincount(
            token_to_batch_idx.long(), minlength=num_seqs
        ).cpu().tolist()
        q_lens = [int(x) for x in counts]
    return q_lens, seq_lens_list


def _select_prefill_blocks_single_seq(
    q_s: torch.Tensor,
    k_s: torch.Tensor,
    visible_blocks_s: torch.Tensor,
    block_topk: int,
    *,
    skip_prefix_rows: int = 0,
) -> torch.Tensor:
    """Exact per-sequence QSA prefill block selection (`start == 0`, zero host sync).

    - Rows `[0, split)` (where every row is guaranteed `visible_blocks <= block_topk`)
      analytically emit `[0..vis-1, -1..]` with ZERO MME/TPC scoring work.
    - Rows `[split, q_len)` run MME BF16 GEMM + `weighted_relu_reduce_out` +
      `row_topk_dynamic_out` strictly over this sequence's `k_s` (`start == 0`),
      which handles both `vis <= block_topk` and `vis > block_topk` identically
      with all valid block indices packed before `-1`.
    """
    q_len = int(q_s.shape[0])
    k_len = int(k_s.shape[0])
    device = q_s.device
    if q_len == 0:
        return torch.empty((0, block_topk), dtype=torch.int32, device=device)

    vis = visible_blocks_s.to(device=device, dtype=torch.int32).clamp(0, k_len)
    col_k = torch.arange(block_topk, device=device, dtype=torch.int32).unsqueeze(0)
    out_blocks = torch.full((q_len, block_topk), -1, dtype=torch.int32, device=device)

    split = q_len if k_len <= block_topk else max(0, min(q_len, int(skip_prefix_rows)))
    if split > 0:
        vis_pre = vis[:split].unsqueeze(1)
        out_blocks[:split].copy_(
            torch.where(col_k < vis_pre, col_k.expand(split, -1), out_blocks[:split])
        )
    num_score = q_len - split
    if num_score == 0:
        return out_blocks

    heads = int(q_s.shape[1])
    head_dim = int(q_s.shape[2])
    scale = 1.0 / math.sqrt(head_dim)
    q_tail = q_s[split:]
    if q_tail.dtype != torch.bfloat16 or not q_tail.is_contiguous():
        q_tail = q_tail.to(torch.bfloat16).contiguous()
    k_flat = k_s[:, 0, :]
    if k_flat.dtype != torch.bfloat16 or not k_flat.is_contiguous():
        k_flat = k_flat.to(torch.bfloat16).contiguous()
    vis_tail = vis[split:].contiguous()

    k_t = k_flat.transpose(0, 1)  # [D, k_len]
    bytes_per_row = max(1, k_len * max(heads, 2) * 4)
    chunk_rows = max(1, min(num_score, _QSA_PREFILL_SCORE_BUDGET_BYTES // bytes_per_row))
    w_base = torch.full((chunk_rows, heads), scale, dtype=torch.float32, device=device)

    use_gaudi_ops = device.type == "gaudi"
    cols_k = (
        torch.arange(k_len, device=device, dtype=torch.int32).unsqueeze(0)
        if not use_gaudi_ops
        else None
    )
    for r0 in range(0, num_score, chunk_rows):
        r1 = min(r0 + chunk_rows, num_score)
        c = r1 - r0
        q_c = q_tail[r0:r1].reshape(c * heads, head_dim)
        scores = torch.matmul(q_c, k_t).reshape(c, heads, k_len)
        dst = out_blocks[split + r0 : split + r1]
        if use_gaudi_ops:
            logits = torch.empty((c, k_len), dtype=torch.float32, device=device)
            torch.ops.gaudi.weighted_relu_reduce_out(
                scores, w_base[:c].contiguous(), logits
            )
            top_vals = torch.empty((c, block_topk), dtype=torch.float32, device=device)
            top_idx = torch.empty((c, block_topk), dtype=torch.int32, device=device)
            torch.ops.gaudi.row_topk_dynamic_out(
                logits, vis_tail[r0:r1].contiguous(), top_vals, top_idx, False
            )
            dst.copy_(top_idx)
        else:
            logits = F.relu(scores.float()).sum(dim=1) * scale
            vis_c = vis_tail[r0:r1].unsqueeze(1)
            logits = logits.masked_fill(cols_k >= vis_c, -float("inf"))
            topk_idx = torch.topk(logits, block_topk, dim=1).indices.to(torch.int32)
            short_c = torch.where(
                col_k < vis_c,
                col_k.expand(c, -1),
                torch.full((c, block_topk), -1, dtype=torch.int32, device=device),
            )
            dst.copy_(torch.where(vis_c <= block_topk, short_c, topk_idx))

    return out_blocks


def _gaudi_qsa_prefill_select(
    indexer,
    q: torch.Tensor,
    compressed_keys: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    query_positions: torch.Tensor,
    row_sequence_lengths: torch.Tensor,
    *,
    q_lens_cpu: list[int],
    seq_lens_cpu: list[int],
    sequential_positions: bool = True,
) -> torch.Tensor:
    """Zero-waste per-sequence Gaudi2 prefill QSA block selection + expansion."""
    rows = int(q.shape[0])
    final_topk = indexer.token_topk + indexer.compress_ratio - 1
    device = q.device
    if rows == 0:
        return torch.empty((0, final_topk), dtype=torch.int32, device=device)

    block_indices_all = torch.full(
        (rows, indexer.block_topk), -1, dtype=torch.int32, device=device
    )
    visible_blocks_all = (row_ends - row_starts).to(device=device, dtype=torch.int32).clamp_min(0)
    dense_limit = _qsa_dense_token_limit(indexer.block_topk, indexer.compress_ratio)

    q_off = 0
    k_off = 0
    for q_len, seq_len in zip(q_lens_cpu, seq_lens_cpu):
        k_len = seq_len // indexer.compress_ratio
        if q_len > 0 and k_len > 0:
            prefix_len = max(0, seq_len - q_len)
            skip_rows = (
                max(0, min(q_len, dense_limit - prefix_len))
                if sequential_positions
                else 0
            )
            seq_blocks = _select_prefill_blocks_single_seq(
                q[q_off : q_off + q_len],
                compressed_keys[k_off : k_off + k_len],
                visible_blocks_all[q_off : q_off + q_len],
                indexer.block_topk,
                skip_prefix_rows=skip_rows,
            )
            block_indices_all[q_off : q_off + q_len].copy_(seq_blocks)
        q_off += q_len
        k_off += k_len

    return expand_packed_qsa_block_indices(
        block_indices_all,
        query_positions,
        row_sequence_lengths,
        indexer.compress_ratio,
        indexer.token_topk,
    )


def _gaudi_qsa_decode_select(
    indexer,
    q: torch.Tensor,
    indexer_metadata: QSAIndexerMetadata,
    logical_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    req_to_token: Optional[torch.Tensor],
) -> torch.Tensor:
    """Zero-sync, graph-capturable Gaudi2 decode QSA scoring + top-k using
    `torch.ops.gaudi.paged_weighted_score_topk_out`."""
    rows = int(q.shape[0])
    final_topk = indexer.token_topk + indexer.compress_ratio - 1
    device = q.device
    if rows == 0:
        return torch.empty((0, final_topk), dtype=torch.int32, device=device)

    pool = indexer_metadata.token_to_kv_pool
    ratio = indexer.compress_ratio
    shift = ratio.bit_length() - 1
    compressed_buf = pool.get_qsa_compressed_k_buffer(indexer.layer_id)
    k_pool = compressed_buf.reshape(-1, indexer.index_head_dim)
    if k_pool.dtype != torch.bfloat16 or not k_pool.is_contiguous():
        k_pool = k_pool.to(torch.bfloat16).contiguous()

    q_bf16 = q if (q.dtype == torch.bfloat16 and q.is_contiguous()) else q.to(torch.bfloat16).contiguous()
    heads = int(q_bf16.shape[1])
    head_dim = int(q_bf16.shape[2])
    scale = 1.0 / math.sqrt(head_dim)
    weights = torch.full((rows, heads), scale, dtype=torch.float32, device=device)

    if indexer_metadata.is_cuda_graph:
        compressed_lengths = indexer_metadata.graph_compressed_lengths
        assert compressed_lengths is not None
        assert req_to_token is not None
        max_cols = int(indexer_metadata.graph_compressed_page_table.shape[1]) * int(
            pool.qsa_compressed_page_size
        )
        req_rows = indexer_metadata.req_pool_indices.to(torch.int32).contiguous()
        slot_table = req_to_token
    else:
        compressed_lengths = torch.div(
            sequence_lengths.to(torch.int32), ratio, rounding_mode="floor"
        ).contiguous()
        slot_table = indexer_metadata.token_slot_table
        max_cols = int(slot_table.shape[1]) // ratio
        req_rows = torch.arange(rows, dtype=torch.int32, device=device)

    if max_cols <= 0:
        empty_blocks = torch.full(
            (rows, indexer.block_topk), -1, dtype=torch.int32, device=device
        )
        return expand_packed_qsa_block_indices(
            empty_blocks,
            logical_positions,
            sequence_lengths,
            ratio,
            indexer.token_topk,
        )

    k_out = min(indexer.block_topk, max_cols)
    out_idx = torch.empty((rows, k_out), dtype=torch.int32, device=device)
    torch.ops.gaudi.paged_weighted_score_topk_out(
        q_bf16,
        weights,
        k_pool,
        slot_table,
        None,  # omit out_topk_vals so hardware short-circuits when lens[b] <= k_out
        out_idx,
        req_rows,
        compressed_lengths,
        None,
        max_cols,
        ratio,
        shift,
        0,
        "bf16",
        None,
    )
    col_k = torch.arange(k_out, device=device, dtype=torch.int32).unsqueeze(0)
    out_idx = torch.where(
        col_k < compressed_lengths.unsqueeze(1), out_idx, torch.full_like(out_idx, -1)
    )
    if k_out < indexer.block_topk:
        block_indices = torch.full(
            (rows, indexer.block_topk), -1, dtype=torch.int32, device=device
        )
        block_indices[:, :k_out].copy_(out_idx)
    else:
        block_indices = out_idx

    return expand_packed_qsa_block_indices(
        block_indices,
        logical_positions,
        sequence_lengths,
        ratio,
        indexer.token_topk,
    )


def gaudi_qsa_indexer_forward(
    self,
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    forward_batch: "ForwardBatch",
    indexer_metadata: QSAIndexerMetadata,
    cp_global_rope_positions: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Official `MultiPlatformOp` OOT forward for `QSAIndexer` on Gaudi2."""
    if cp_global_rope_positions is not None:
        return self._forward_impl(
            hidden_states, positions, forward_batch, indexer_metadata, cp_global_rope_positions
        )

    forward_mode = forward_batch.forward_mode
    is_target_verify = getattr(forward_mode, "is_target_verify", lambda: False)()
    is_draft_extend = getattr(forward_mode, "is_draft_extend_v2", lambda: False)()
    is_decode_like = forward_mode.is_decode() or is_target_verify or is_draft_extend

    if is_decode_like:
        logical_positions = indexer_metadata.decode_logical_positions
        if logical_positions is None:
            logical_positions = indexer_metadata.get_seqlens_expanded() - 1
    else:
        logical_positions = getattr(forward_batch, "positions", None)
        if logical_positions is None:
            logical_positions = positions[0] if positions.ndim == 2 else positions
        logical_positions = logical_positions.flatten()

    num_valid_tokens = indexer_metadata.get_token_to_batch_idx().numel()
    logical_positions = logical_positions[:num_valid_tokens]
    hidden_states = hidden_states[:num_valid_tokens]
    positions = (
        positions[:, :num_valid_tokens]
        if positions.ndim == 2
        else positions[:num_valid_tokens]
    )

    state_slots = indexer_metadata.pending_ring_slots
    if state_slots is None:
        state_slots = self._pending_ring_slots(
            indexer_metadata,
            logical_positions,
            indexer_metadata.compress_member_rows is not None,
        )
    q, token_k, state_stored = self.project_qk(
        hidden_states,
        positions,
        pool=indexer_metadata.token_to_kv_pool,
        cache_loc=state_slots,
    )
    self.update_key_state_and_compress(
        token_k,
        logical_positions,
        positions,
        indexer_metadata,
        state_slots=state_slots,
        state_stored=state_stored,
    )

    if is_decode_like:
        req_to_token = None
        if indexer_metadata.is_cuda_graph:
            from sglang.srt.model_executor.forward_context import (
                get_req_to_token_pool,
            )

            req_to_token = get_req_to_token_pool().req_to_token
        return _gaudi_qsa_decode_select(
            self,
            q,
            indexer_metadata,
            logical_positions,
            indexer_metadata.get_seqlens_int32(),
            req_to_token,
        )

    compressed_keys, row_starts, row_ends, sequence_lengths = (
        indexer_metadata.get_prefill_mqa_inputs(self.layer_id, logical_positions)
    )
    query_sequence_ids = indexer_metadata.get_token_to_batch_idx()
    row_sequence_lengths = sequence_lengths.index_select(0, query_sequence_ids.long())
    q_lens_cpu, seq_lens_cpu = _resolve_prefill_seq_layout(
        query_sequence_ids,
        sequence_lengths,
        extend_seq_lens_cpu=getattr(forward_batch, "extend_seq_lens_cpu", None),
        prefill_seq_lens_cpu=indexer_metadata.prefill_sequence_lengths_cpu,
    )
    return _gaudi_qsa_prefill_select(
        self,
        q,
        compressed_keys,
        row_starts,
        row_ends,
        logical_positions,
        row_sequence_lengths,
        q_lens_cpu=q_lens_cpu,
        seq_lens_cpu=seq_lens_cpu,
    )


@dataclass(frozen=True)
class _GaudiQSAMetadata:
    """Per-forward metadata for `GaudiQwenSparseAttnBackend`."""

    sequence_lengths: torch.Tensor
    token_to_batch_idx: torch.Tensor
    token_slot_table: torch.Tensor
    indexer_metadata: QSAIndexerMetadata
    row_req_pool_indices: torch.Tensor
    block_table: torch.Tensor
    kv_bucket_len: int
    max_seq_len: int
    is_cuda_graph: bool = False
    req_to_token: Optional[torch.Tensor] = None
    extend_seq_lens_list: Optional[list[int]] = None
    seq_lens_list: Optional[list[int]] = None
    is_uniform_extend: bool = False
    uniform_q_len: int = 0


class GaudiQwenSparseAttnBackend(AttentionBackend):
    """Native Gaudi2 QSA full-attention backend over HND `GaudiMHATokenToKVPool`."""

    needs_cpu_seq_lens: bool = True

    def __init__(self, runner: "ModelRunner") -> None:
        super().__init__()
        self.runner = runner
        self.device = runner.device
        self.page_size = int(runner.page_size)
        if self.page_size <= 0 or (self.page_size & (self.page_size - 1)) != 0:
            raise ValueError(
                f"GaudiQwenSparseAttnBackend requires power-of-2 page_size, got {self.page_size}"
            )
        self.page_shift = self.page_size.bit_length() - 1
        self.token_to_kv_pool = runner.token_to_kv_pool
        self.req_to_token_pool = runner.req_to_token_pool
        self.req_to_token = self.req_to_token_pool.req_to_token
        self.data_type = runner.kv_cache_dtype

        model_config = runner.model_config
        config = getattr(model_config, "hf_text_config", None) or model_config.hf_config
        self.qsa_profile = parse_qsa_profile(config)
        if self.qsa_profile is None:
            raise ValueError("GaudiQwenSparseAttnBackend requires a QSA model config")
        self.compress_ratio = self.qsa_profile.compress_ratio
        self.token_topk = self.qsa_profile.budget
        self.block_topk = self.qsa_profile.block_topk
        self.dense_token_limit = _qsa_dense_token_limit(
            self.block_topk, self.compress_ratio
        )
        self.max_context_len = int(
            getattr(self.req_to_token_pool, "max_context_len", 0)
            or model_config.context_len
        )
        self.max_blocks_full = max(
            1, (self.max_context_len + self.page_size - 1) // self.page_size
        )

        # Graph capture bucket defaults to token_topk (2048) so graph decode stays
        # within exact dense HND equivalence; override via env var for larger buckets.
        env_bucket = os.environ.get("SGLANG_GAUDI_GRAPH_KV_BUCKET_LEN")
        raw_bucket = int(env_bucket) if env_bucket is not None else self.token_topk
        self.graph_kv_bucket_len = min(
            ((raw_bucket + self.page_size - 1) // self.page_size) * self.page_size,
            self.max_blocks_full * self.page_size,
        )
        self.graph_max_blocks = max(1, self.graph_kv_bucket_len // self.page_size)

        self.forward_metadata: Optional[_GaudiQSAMetadata] = None
        self._mtp_shared_sparse_indices: Optional[QSAMTPSharedSparseIndices] = None
        self._cuda_graph_metadata: Dict[Tuple[ForwardMode, int], _GaudiQSAMetadata] = {}
        self._sparse_block_table_cache: Dict[Tuple[int, int], torch.Tensor] = {}

        # Static graph-capture buffers (allocated in `init_cuda_graph_state`).
        self._cg_seq_lens: Optional[torch.Tensor] = None
        self._cg_req_pool_indices: Optional[torch.Tensor] = None
        self._cg_token_to_batch: Optional[torch.Tensor] = None
        self._cg_block_table: Optional[torch.Tensor] = None
        self._cg_write_locs: Optional[torch.Tensor] = None
        self._cg_compressed_lengths: Optional[torch.Tensor] = None
        self._cg_prefix_lengths: Optional[torch.Tensor] = None
        self._cg_logical_positions: Optional[torch.Tensor] = None
        self._cg_state_slots: Optional[torch.Tensor] = None
        self._cg_ring_group_locs: Optional[torch.Tensor] = None
        self._cg_dummy_slot_table: Optional[torch.Tensor] = None
        self._cg_dummy_out_loc: Optional[torch.Tensor] = None

    def support_triton(self) -> bool:
        return False

    def get_cuda_graph_seq_len_fill_value(self) -> int:
        return 1

    def can_run_graph_batch(self, forward_batch: "ForwardBatch", extra: int = 0) -> bool:
        mode = getattr(forward_batch, "forward_mode", None)
        if mode is not None and mode.is_idle():
            return True
        lengths = getattr(forward_batch, "seq_lens_cpu", None)
        if lengths is not None:
            return (
                lengths.numel() == 0
                or int(lengths.max()) + extra <= self.graph_kv_bucket_len
            )
        return False

    def _gather_block_table(
        self, req_pool_indices_i32: torch.Tensor, block_table_out: torch.Tensor
    ) -> None:
        torch.ops.gaudi.row_gather_out(
            self.req_to_token,
            req_pool_indices_i32,
            block_table_out,
            True,
            self.page_size,
            self.page_shift,
        )

    @staticmethod
    def _qsa_write_plan(
        *,
        token_slot_table: torch.Tensor,
        start_blocks: torch.Tensor,
        end_blocks: torch.Tensor,
        capacity: int,
        compress_ratio: int,
        row_token_starts: Optional[torch.Tensor] = None,
        prefix_lens: Optional[torch.Tensor] = None,
    ):
        device = token_slot_table.device
        counts = (end_blocks - start_blocks).clamp_min(0)
        ends = torch.cumsum(counts, 0)
        starts = ends - counts
        entries = torch.arange(capacity, dtype=torch.long, device=device)
        rows = torch.searchsorted(ends, entries, right=True)
        valid = entries < ends[-1] if counts.numel() else entries < 0
        rows = torch.where(valid, rows.clamp_max(max(counts.numel() - 1, 0)), 0)
        blocks = torch.where(valid, start_blocks[rows] + entries - starts[rows], 0)
        max_col = max(int(token_slot_table.shape[1]) - 1, 0)
        col_idx = (blocks * compress_ratio).clamp_max(max_col)
        write_locs = torch.where(
            valid,
            torch.div(
                token_slot_table[rows, col_idx].long(),
                compress_ratio,
                rounding_mode="floor",
            ),
            torch.zeros_like(blocks),
        ).to(torch.int32)
        group_end_positions = blocks * compress_ratio + (compress_ratio - 1)
        member_rows = None
        if row_token_starts is not None and prefix_lens is not None:
            member_rows = torch.where(
                valid,
                row_token_starts[rows] + blocks * compress_ratio - prefix_lens[rows],
                torch.zeros_like(blocks),
            )
        return write_locs, group_end_positions, rows, member_rows

    def _build_write_plan(
        self,
        forward_batch: "ForwardBatch",
        token_slot_table: torch.Tensor,
        sequence_lengths: torch.Tensor,
    ):
        ratio = self.compress_ratio
        lengths = sequence_lengths.long()
        end_blocks = torch.div(lengths, ratio, rounding_mode="floor")
        if forward_batch.forward_mode.is_decode():
            start_blocks = end_blocks - (lengths % ratio == 0).long()
            return self._qsa_write_plan(
                token_slot_table=token_slot_table,
                start_blocks=start_blocks,
                end_blocks=end_blocks,
                capacity=int(lengths.numel()),
                compress_ratio=ratio,
            )
        extend_lens = forward_batch.extend_seq_lens.long()[: lengths.numel()]
        prefix_lens = (lengths - extend_lens).clamp_min(0)
        capacity = int(forward_batch.input_ids.numel()) // ratio + int(lengths.numel())
        row_token_starts = torch.cumsum(extend_lens, 0) - extend_lens
        return self._qsa_write_plan(
            token_slot_table=token_slot_table,
            start_blocks=torch.div(prefix_lens, ratio, rounding_mode="floor"),
            end_blocks=end_blocks,
            capacity=capacity,
            compress_ratio=ratio,
            row_token_starts=row_token_starts,
            prefix_lens=prefix_lens,
        )

    def init_forward_metadata(self, forward_batch: "ForwardBatch") -> None:
        if forward_batch.forward_mode.is_idle() or forward_batch.seq_lens.numel() == 0:
            self.forward_metadata = None
            return

        sequence_lengths = forward_batch.seq_lens.to(torch.int32).contiguous()
        batch_size = int(sequence_lengths.numel())
        if forward_batch.seq_lens_cpu is not None:
            seq_list = [int(x) for x in forward_batch.seq_lens_cpu[:batch_size].tolist()]
        else:
            seq_list = [int(x) for x in sequence_lengths.cpu().tolist()]
        max_seq_len = max(seq_list, default=1)
        row_req_pool_indices = forward_batch.req_pool_indices[:batch_size].to(torch.int32).contiguous()

        # Dense HND block table (single source of truth for full attention and compressed pages).
        kv_bucket = _bucket_kv_len(max_seq_len, self.page_size, self.max_context_len)
        num_blocks = min(
            max(1, (kv_bucket + self.page_size - 1) // self.page_size),
            self.max_blocks_full,
        )
        block_table = torch.empty((batch_size, num_blocks), dtype=torch.int32, device=self.device)
        self._gather_block_table(row_req_pool_indices, block_table)

        token_slot_table = self.req_to_token[
            row_req_pool_indices.long(), :max_seq_len
        ].to(torch.int32).contiguous()

        extend_seq_lens_list = None
        is_uniform_extend = False
        uniform_q_len = 0
        prefill_sequence_lengths_cpu = None
        if forward_batch.forward_mode.is_decode():
            token_to_batch_idx = torch.arange(
                batch_size, device=self.device, dtype=torch.int32
            )
        else:
            extend_seq_lens = forward_batch.extend_seq_lens[:batch_size]
            token_to_batch_idx = torch.repeat_interleave(
                torch.arange(batch_size, device=self.device, dtype=torch.int32),
                extend_seq_lens.to(torch.long),
            )
            if forward_batch.extend_seq_lens_cpu is not None:
                extend_seq_lens_list = [int(x) for x in forward_batch.extend_seq_lens_cpu[:batch_size]]
            else:
                extend_seq_lens_list = [int(x) for x in extend_seq_lens.cpu().tolist()]
            if extend_seq_lens_list and len(set(extend_seq_lens_list)) == 1:
                is_uniform_extend = True
                uniform_q_len = extend_seq_lens_list[0]
            prefill_sequence_lengths_cpu = tuple(seq_list)

        write_locs, group_positions, group_sequence_ids, group_member_rows = (
            self._build_write_plan(forward_batch, token_slot_table, sequence_lengths)
        )
        is_decode = forward_batch.forward_mode.is_decode()
        decode_page_table = None
        decode_lengths = None
        decode_logical_positions = None
        compress_group_ring_locs = None
        extend_rope_matrix = None
        if is_decode:
            decode_logical_positions = (sequence_lengths - 1).clamp_min(0)
            ring_logical_positions = decode_logical_positions
            decode_page_table, decode_lengths = compressed_decode_view(
                compressed_page_size=self.token_to_kv_pool.qsa_compressed_page_size,
                compress_ratio=self.compress_ratio,
                sequence_lengths=sequence_lengths,
                token_slot_table=token_slot_table,
            )
        else:
            extend_positions = forward_batch.positions
            if extend_positions.ndim == 2:
                extend_positions = extend_positions[0]
            ring_logical_positions = extend_positions.flatten()[: token_to_batch_idx.numel()]

        pending_ring_slots = build_pending_ring_slots(
            token_to_batch_idx=token_to_batch_idx,
            req_pool_indices=row_req_pool_indices,
            sequence_lengths=sequence_lengths,
            logical_positions=ring_logical_positions,
            compress_ratio=self.compress_ratio,
            is_extend=group_member_rows is not None,
        )
        if write_locs.numel():
            if group_member_rows is not None:
                rope_source = (
                    forward_batch.mrope_positions
                    if forward_batch.mrope_positions is not None
                    else forward_batch.positions
                )
                extend_rope_matrix = build_rope_position_matrix(
                    rope_source, token_to_batch_idx.numel()
                )
            else:
                compress_group_ring_locs = build_group_ring_slots(
                    req_pool_indices=row_req_pool_indices,
                    group_end_positions=group_positions.long(),
                    sequence_ids=group_sequence_ids.long(),
                    compress_ratio=self.compress_ratio,
                )

        indexer_metadata = QSAIndexerMetadata(
            sequence_lengths=sequence_lengths,
            token_to_batch_idx=token_to_batch_idx,
            token_slot_table=token_slot_table,
            out_cache_loc=forward_batch.out_cache_loc,
            token_to_kv_pool=self.token_to_kv_pool,
            compress_ratio=self.compress_ratio,
            block_topk=self.block_topk,
            req_pool_indices=row_req_pool_indices,
            write_locs=write_locs,
            compress_group_positions=group_positions,
            compress_sequence_ids=group_sequence_ids,
            compress_member_rows=group_member_rows,
            decode_page_table=decode_page_table,
            decode_lengths=decode_lengths,
            decode_logical_positions=decode_logical_positions,
            pending_ring_slots=pending_ring_slots,
            compress_group_ring_locs=compress_group_ring_locs,
            extend_rope_matrix=extend_rope_matrix,
            defer_block_expansion=False,
            prefill_sequence_lengths_cpu=prefill_sequence_lengths_cpu,
        )
        self.forward_metadata = _GaudiQSAMetadata(
            sequence_lengths=sequence_lengths,
            token_to_batch_idx=token_to_batch_idx,
            token_slot_table=token_slot_table,
            indexer_metadata=indexer_metadata,
            row_req_pool_indices=row_req_pool_indices,
            block_table=block_table,
            kv_bucket_len=kv_bucket,
            max_seq_len=max_seq_len,
            is_cuda_graph=False,
            req_to_token=self.req_to_token,
            extend_seq_lens_list=extend_seq_lens_list,
            seq_lens_list=seq_list,
            is_uniform_extend=is_uniform_extend,
            uniform_q_len=uniform_q_len,
        )

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int) -> None:
        self._cg_seq_lens = torch.ones(max_num_tokens, dtype=torch.int32, device=self.device)
        self._cg_req_pool_indices = torch.zeros(max_num_tokens, dtype=torch.int32, device=self.device)
        self._cg_token_to_batch = torch.arange(max_num_tokens, dtype=torch.int32, device=self.device)
        self._cg_block_table = torch.zeros(
            (max_num_tokens, self.graph_max_blocks), dtype=torch.int32, device=self.device
        )
        self._cg_write_locs = torch.zeros(max_num_tokens, dtype=torch.int32, device=self.device)
        self._cg_compressed_lengths = torch.zeros(max_num_tokens, dtype=torch.int32, device=self.device)
        self._cg_prefix_lengths = torch.zeros(max_num_tokens, dtype=torch.int32, device=self.device)
        self._cg_logical_positions = torch.zeros(max_num_tokens, dtype=torch.int32, device=self.device)
        self._cg_state_slots = torch.zeros(max_num_tokens, dtype=torch.int64, device=self.device)
        self._cg_ring_group_locs = torch.zeros(
            (max_num_tokens, self.compress_ratio), dtype=torch.int32, device=self.device
        )
        self._cg_dummy_slot_table = torch.zeros(
            (max_num_tokens, 1), dtype=torch.int32, device=self.device
        )
        self._cg_dummy_out_loc = torch.zeros(
            max_num_tokens, dtype=torch.int64, device=self.device
        )

    def _refresh_graph_qsa_buffers_on_device(self, meta: _GaudiQSAMetadata) -> None:
        """Device-only graph metadata update (zero host syncs, Overlap-Scheduler safe)."""
        im = meta.indexer_metadata
        req_i32 = meta.row_req_pool_indices
        seq_i32 = meta.sequence_lengths
        ratio = self.compress_ratio

        # 1. Gather page table (shared by full attention and compressed QSA!).
        self._gather_block_table(req_i32, meta.block_table)

        # 2. Compressed lengths, logical positions, pending ring slots, group ring slots.
        pos_i32 = (seq_i32 - 1).clamp_min(0)
        im.decode_logical_positions.copy_(pos_i32)
        im.graph_prefix_lengths.copy_(pos_i32)
        im.graph_compressed_lengths.copy_(
            torch.div(seq_i32, ratio, rounding_mode="floor")
        )

        # Gather last token's physical slot: `req_to_token[req[b], pos[b]]` in 1 TPC op.
        last_loc = torch.empty((int(req_i32.shape[0]), 1), dtype=torch.int32, device=self.device)
        torch.ops.gaudi.gather_strided_2d_out(
            self.req_to_token,
            req_i32,
            pos_i32.unsqueeze(1).contiguous(),
            last_loc,
            None,
            1,
            0,
        )
        boundary = ((seq_i32 % ratio) == 0) & (seq_i32 > 0)
        write_locs = torch.where(
            boundary,
            torch.div(last_loc[:, 0], ratio, rounding_mode="floor"),
            torch.zeros_like(seq_i32),
        )
        im.graph_write_locs.copy_(write_locs)

        im.pending_ring_slots.copy_(
            build_pending_ring_slots(
                token_to_batch_idx=im.token_to_batch_idx,
                req_pool_indices=req_i32,
                sequence_lengths=seq_i32,
                logical_positions=pos_i32,
                compress_ratio=ratio,
                is_extend=False,
            )
        )
        im.graph_ring_group_locs.copy_(
            build_group_ring_slots(
                req_pool_indices=req_i32,
                group_end_positions=pos_i32.long(),
                sequence_ids=im.token_to_batch_idx.long(),
                compress_ratio=ratio,
            ).to(torch.int32)
        )

    def init_forward_metadata_out_graph(
        self, forward_batch: "ForwardBatch", in_capture: bool = False
    ) -> None:
        bs = int(forward_batch.batch_size)
        key = (forward_batch.forward_mode, bs)
        if in_capture or key not in self._cuda_graph_metadata:
            assert self._cg_seq_lens is not None
            seq_slice = self._cg_seq_lens[:bs]
            req_slice = self._cg_req_pool_indices[:bs]
            bt_slice = self._cg_block_table[:bs]
            seq_slice.copy_(forward_batch.seq_lens[:bs].to(torch.int32))
            req_slice.copy_(forward_batch.req_pool_indices[:bs].to(torch.int32))
            im = QSAIndexerMetadata(
                sequence_lengths=seq_slice,
                token_to_batch_idx=self._cg_token_to_batch[:bs],
                token_slot_table=self._cg_dummy_slot_table[:bs],
                out_cache_loc=self._cg_dummy_out_loc[:bs],
                token_to_kv_pool=self.token_to_kv_pool,
                compress_ratio=self.compress_ratio,
                block_topk=self.block_topk,
                req_pool_indices=req_slice,
                is_cuda_graph=True,
                graph_write_locs=self._cg_write_locs[:bs],
                graph_compressed_page_table=bt_slice,
                graph_compressed_lengths=self._cg_compressed_lengths[:bs],
                graph_prefix_lengths=self._cg_prefix_lengths[:bs],
                decode_logical_positions=self._cg_logical_positions[:bs],
                pending_ring_slots=self._cg_state_slots[:bs],
                graph_ring_group_locs=self._cg_ring_group_locs[:bs],
                defer_block_expansion=False,
            )
            meta = _GaudiQSAMetadata(
                sequence_lengths=seq_slice,
                token_to_batch_idx=self._cg_token_to_batch[:bs],
                token_slot_table=self._cg_dummy_slot_table[:bs],
                indexer_metadata=im,
                row_req_pool_indices=req_slice,
                block_table=bt_slice,
                kv_bucket_len=self.graph_kv_bucket_len,
                max_seq_len=self.graph_kv_bucket_len,
                is_cuda_graph=True,
                req_to_token=self.req_to_token,
            )
            self._cuda_graph_metadata[key] = meta
        else:
            meta = self._cuda_graph_metadata[key]
            meta.sequence_lengths.copy_(forward_batch.seq_lens[:bs].to(torch.int32))
            meta.row_req_pool_indices.copy_(forward_batch.req_pool_indices[:bs].to(torch.int32))
            num_padding = int(getattr(forward_batch, "num_padding", 0) or 0)
            if num_padding > 0:
                meta.sequence_lengths[bs - num_padding :].fill_(1)
                meta.row_req_pool_indices[bs - num_padding :].fill_(0)
        self.forward_metadata = meta

    def init_forward_metadata_in_graph(self, forward_batch: "ForwardBatch") -> None:
        if self.forward_metadata is not None and self.forward_metadata.is_cuda_graph:
            self._refresh_graph_qsa_buffers_on_device(self.forward_metadata)

    def get_indexer_metadata(self, layer_id: int, forward_batch: "ForwardBatch"):
        if self.forward_metadata is None:
            self.init_forward_metadata(forward_batch)
        assert self.forward_metadata is not None
        return self.forward_metadata.indexer_metadata

    def set_mtp_shared_sparse_indices(self, state) -> None:
        self._mtp_shared_sparse_indices = state

    def should_reuse_mtp_sparse_indices(self, forward_batch) -> bool:
        return False

    def should_capture_mtp_sparse_indices(self, forward_batch) -> bool:
        return False

    def _get_sparse_block_table(self, rows: int, pages_per_row: int) -> torch.Tensor:
        key = (rows, pages_per_row)
        cached = self._sparse_block_table_cache.get(key)
        if cached is None:
            cached = (
                torch.arange(rows * pages_per_row, dtype=torch.int32, device=self.device)
                .reshape(rows, pages_per_row)
                .contiguous()
            )
            self._sparse_block_table_cache[key] = cached
        return cached

    def _gather_hnd_kv_rows(
        self,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        k_sc: Optional[torch.Tensor],
        v_sc: Optional[torch.Tensor],
        kv_format: str,
        slots: torch.Tensor,
        k_aligned: int,
        scratch: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Gather physical HND slots `[C, K]` -> packed HND `[C * pages, H_kv, P, D]` BF16."""
        c, k_width = int(slots.shape[0]), int(slots.shape[1])
        h_kv = int(k_buf.shape[1])
        head_dim = int(k_buf.shape[3]) if kv_format == "bf16" else int(
            k_buf.shape[3] * (2 if kv_format == "mxfp4" else 1)
        )
        pages_per_row = k_aligned // self.page_size
        safe_slots = slots.clamp_min(0).to(torch.int32).contiguous()

        if h_kv == 1:
            # `[num_pages, 1, P, D]` is contiguously identical to `[num_pages * P, D]`.
            k_flat_src = k_buf.reshape(-1, k_buf.shape[3])
            v_flat_src = v_buf.reshape(-1, v_buf.shape[3])
            ks_flat = k_sc.reshape(-1, k_sc.shape[3]) if k_sc is not None else None
            vs_flat = v_sc.reshape(-1, v_sc.shape[3]) if v_sc is not None else None

            if scratch is not None:
                pk_buf, pv_buf, dk_buf, dv_buf = scratch
                packed_k = pk_buf[:c]
                packed_v = pv_buf[:c]
                dst_k = dk_buf[: c * k_width]
                dst_v = dv_buf[: c * k_width]
            else:
                packed_k = torch.zeros(
                    (c, k_aligned, head_dim), dtype=torch.bfloat16, device=self.device
                )
                packed_v = torch.zeros(
                    (c, k_aligned, head_dim), dtype=torch.bfloat16, device=self.device
                )
                dst_k = torch.empty((c * k_width, head_dim), dtype=torch.bfloat16, device=self.device)
                dst_v = torch.empty((c * k_width, head_dim), dtype=torch.bfloat16, device=self.device)
            flat_slots = safe_slots.reshape(-1)
            torch.ops.gaudi.kv_gather_rows_out(k_flat_src, ks_flat, flat_slots, dst_k, kv_format)
            torch.ops.gaudi.kv_gather_rows_out(v_flat_src, vs_flat, flat_slots, dst_v, kv_format)
            packed_k[:, :k_width, :].copy_(dst_k.reshape(c, k_width, head_dim))
            packed_v[:, :k_width, :].copy_(dst_v.reshape(c, k_width, head_dim))
            return (
                packed_k.reshape(c * pages_per_row, 1, self.page_size, head_dim),
                packed_v.reshape(c * pages_per_row, 1, self.page_size, head_dim),
            )

        # General multi-KV-head HND gather (`H_kv > 1`, e.g. TP1).
        if kv_format != "bf16":
            raise NotImplementedError(
                f"GaudiQwenSparseAttnBackend multi-KV-head sparse gather requires bf16, got {kv_format}"
            )
        p_idx = (safe_slots >> self.page_shift).long()
        o_idx = (safe_slots & (self.page_size - 1)).long()
        # k_buf[p_idx, :, o_idx, :] -> [c, k_width, h_kv, head_dim] -> [c, h_kv, k_width, head_dim]
        gk = k_buf[p_idx, :, o_idx, :].permute(0, 2, 1, 3)
        gv = v_buf[p_idx, :, o_idx, :].permute(0, 2, 1, 3)
        packed_k = torch.zeros(
            (c, h_kv, k_aligned, head_dim), dtype=torch.bfloat16, device=self.device
        )
        packed_v = torch.zeros(
            (c, h_kv, k_aligned, head_dim), dtype=torch.bfloat16, device=self.device
        )
        packed_k[:, :, :k_width, :].copy_(gk)
        packed_v[:, :, :k_width, :].copy_(gv)
        return (
            packed_k.reshape(c, h_kv, pages_per_row, self.page_size, head_dim)
            .permute(0, 2, 1, 3, 4)
            .reshape(c * pages_per_row, h_kv, self.page_size, head_dim)
            .contiguous(),
            packed_v.reshape(c, h_kv, pages_per_row, self.page_size, head_dim)
            .permute(0, 2, 1, 3, 4)
            .reshape(c * pages_per_row, h_kv, self.page_size, head_dim)
            .contiguous(),
        )

    def _forward_sparse_hnd(
        self,
        q: torch.Tensor,
        layer,
        meta: _GaudiQSAMetadata,
        topk_indices: torch.Tensor,
        *,
        seq_ids_override: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Exact sparse GQA over HND KV pool via packed `paged_attention_dynamic_out(causal=False)`."""
        num_rows = int(topk_indices.shape[0])
        k_width = int(topk_indices.shape[1])
        h_q = int(layer.tp_q_head_num)
        head_dim = int(layer.head_dim)
        if num_rows == 0:
            return q.new_empty((0, h_q * head_dim))

        full_pool = self.token_to_kv_pool.full_kv_pool
        mapped_idx = self.token_to_kv_pool._transfer_full_attention_id(layer.layer_id)
        k_buf = full_pool.k_buffer[mapped_idx]
        v_buf = full_pool.v_buffer[mapped_idx]
        kv_format = getattr(full_pool, "kv_format", "bf16")
        k_sc, v_sc = (
            (full_pool.k_scale_buffer[mapped_idx], full_pool.v_scale_buffer[mapped_idx])
            if getattr(full_pool, "k_scale_buffer", None) is not None
            else (None, None)
        )

        # Map logical topk_indices [num_rows, k_width] -> physical slots [num_rows, k_width].
        seq_ids = (
            seq_ids_override.to(torch.int32)
            if seq_ids_override is not None
            else meta.token_to_batch_idx[:num_rows].to(torch.int32)
        )
        row_lens = meta.sequence_lengths.index_select(0, seq_ids.long()).contiguous()
        logical_i32 = topk_indices.to(torch.int32).contiguous()
        slots = torch.empty((num_rows, k_width), dtype=torch.int32, device=self.device)
        if meta.is_cuda_graph:
            req_ids = meta.row_req_pool_indices.index_select(0, seq_ids.long()).to(torch.int32).contiguous()
            torch.ops.gaudi.gather_strided_2d_out(
                self.req_to_token, req_ids, logical_i32, slots, row_lens, 1, 0
            )
        else:
            torch.ops.gaudi.gather_strided_2d_out(
                meta.token_slot_table, seq_ids.contiguous(), logical_i32, slots, row_lens, 1, 0
            )
        valid_mask = (logical_i32 >= 0) & (logical_i32 < row_lens.unsqueeze(1)) & (slots >= 0)
        valid_counts = valid_mask.sum(dim=1, dtype=torch.int32)
        safe_counts = valid_counts.clamp_min(1)

        k_aligned = ((k_width + self.page_size - 1) // self.page_size) * self.page_size
        pages_per_row = k_aligned // self.page_size

        q_3d = q[:num_rows].reshape(num_rows, h_q, head_dim)
        if q_3d.dtype != torch.bfloat16 or not q_3d.is_contiguous():
            q_3d = q_3d.to(torch.bfloat16).contiguous()
        out_3d = torch.empty((num_rows, h_q, head_dim), dtype=torch.bfloat16, device=self.device)

        chunk = num_rows if meta.is_cuda_graph else min(num_rows, _QSA_SPARSE_ATTN_CHUNK_ROWS)
        scratch = None
        if int(k_buf.shape[1]) == 1:
            scratch = (
                torch.zeros((chunk, k_aligned, head_dim), dtype=torch.bfloat16, device=self.device),
                torch.zeros((chunk, k_aligned, head_dim), dtype=torch.bfloat16, device=self.device),
                torch.empty((chunk * k_width, head_dim), dtype=torch.bfloat16, device=self.device),
                torch.empty((chunk * k_width, head_dim), dtype=torch.bfloat16, device=self.device),
            )
        for r0 in range(0, num_rows, chunk):
            r1 = min(r0 + chunk, num_rows)
            c = r1 - r0
            pk, pv = self._gather_hnd_kv_rows(
                k_buf, v_buf, k_sc, v_sc, kv_format, slots[r0:r1], k_aligned, scratch=scratch
            )
            bt = self._get_sparse_block_table(c, pages_per_row)
            torch.ops.gaudi.paged_attention_dynamic_out(
                q_3d[r0:r1].contiguous(),
                pk,
                pv,
                bt,
                safe_counts[r0:r1].contiguous(),
                out_3d[r0:r1],
                k_aligned,
                "hnd",
                False,  # causal=False: attend to all `valid_counts[r]` packed tokens
                -1,
                0.0,
                float(layer.scaling),
                0,
                0,
                False,  # derive_q_start=False
                0,
                "bf16",
                None,
                None,
            )

        # Branchless zero-sync mask for degenerate zero-valid-token rows (unified eager + graph).
        out_3d = torch.where(
            (valid_counts > 0).view(num_rows, 1, 1),
            out_3d,
            torch.zeros_like(out_3d),
        )
        return out_3d.reshape(num_rows, h_q * head_dim).to(q.dtype)

    def _forward_dense_hnd(
        self,
        q: torch.Tensor,
        layer,
        meta: _GaudiQSAMetadata,
        is_decode: bool,
    ) -> torch.Tensor:
        """Exact dense causal HND paged attention when `max_seq_len <= token_topk`."""
        full_pool = self.token_to_kv_pool.full_kv_pool
        mapped_idx = self.token_to_kv_pool._transfer_full_attention_id(layer.layer_id)
        k_buf = full_pool.k_buffer[mapped_idx]
        v_buf = full_pool.v_buffer[mapped_idx]
        kv_format = getattr(full_pool, "kv_format", "bf16")
        k_sc, v_sc = (
            (full_pool.k_scale_buffer[mapped_idx], full_pool.v_scale_buffer[mapped_idx])
            if getattr(full_pool, "k_scale_buffer", None) is not None
            else (None, None)
        )
        h_q = int(layer.tp_q_head_num)
        head_dim = int(layer.head_dim)
        total_q = int(q.shape[0])
        q_3d = q.reshape(total_q, h_q, head_dim)
        if q_3d.dtype != torch.bfloat16 or not q_3d.is_contiguous():
            q_3d = q_3d.to(torch.bfloat16).contiguous()
        out = torch.empty((total_q, h_q, head_dim), dtype=torch.bfloat16, device=self.device)

        if is_decode or meta.is_uniform_extend:
            torch.ops.gaudi.paged_attention_dynamic_out(
                q_3d,
                k_buf,
                v_buf,
                meta.block_table,
                meta.sequence_lengths,
                out,
                meta.kv_bucket_len,
                "hnd",
                True,
                -1,
                0.0,
                float(layer.scaling),
                0,
                0,
                True,
                0,
                kv_format,
                k_sc,
                v_sc,
            )
            return out.reshape(total_q, h_q * head_dim).to(q.dtype)

        # Variable-length extend: run per sequence on its exact bucket.
        assert meta.extend_seq_lens_list is not None and meta.seq_lens_list is not None
        q_off = 0
        for i, (q_len, kv_len) in enumerate(
            zip(meta.extend_seq_lens_list, meta.seq_lens_list)
        ):
            if q_len <= 0:
                continue
            seq_bucket = _bucket_kv_len(kv_len, self.page_size, self.max_context_len)
            seq_blocks = max(1, (seq_bucket + self.page_size - 1) // self.page_size)
            torch.ops.gaudi.paged_attention_dynamic_out(
                q_3d[q_off : q_off + q_len].contiguous(),
                k_buf,
                v_buf,
                meta.block_table[i : i + 1, :seq_blocks].contiguous(),
                meta.sequence_lengths[i : i + 1].contiguous(),
                out[q_off : q_off + q_len],
                seq_bucket,
                "hnd",
                True,
                -1,
                0.0,
                float(layer.scaling),
                0,
                0,
                True,
                0,
                kv_format,
                k_sc,
                v_sc,
            )
            q_off += q_len
        return out.reshape(total_q, h_q * head_dim).to(q.dtype)

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer,
        forward_batch: "ForwardBatch",
        save_kv_cache: bool = True,
        topk_indices: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        if topk_indices is None:
            raise ValueError("GaudiQwenSparseAttnBackend requires topk_indices")
        if save_kv_cache:
            self.kv_layers.layer(layer.layer_id).store(
                layer, forward_batch.out_cache_loc, k, v
            )
        meta = self.forward_metadata
        assert meta is not None
        num_output_rows = int(q.shape[0])
        num_valid_rows = int(topk_indices.shape[0])
        dense_limit = self.dense_token_limit
        if meta.max_seq_len <= dense_limit and num_valid_rows == num_output_rows:
            return self._forward_dense_hnd(q, layer, meta, is_decode=False)

        # Per-sequence exact split: any tokens with `pos < dense_limit`
        # (`visible_blocks <= block_topk`) attend to every causal token and run
        # direct zero-gather causal HND attention; only `pos >= dense_limit`
        # requires sparse KV gather.
        if (
            meta.extend_seq_lens_list is not None
            and meta.seq_lens_list is not None
            and sum(meta.extend_seq_lens_list) == num_valid_rows
        ):
            has_dense = any(
                min(q_len, max(0, dense_limit - max(0, kv_len - q_len))) > 0
                for q_len, kv_len in zip(meta.extend_seq_lens_list, meta.seq_lens_list)
            )
            if has_dense:
                full_pool = self.token_to_kv_pool.full_kv_pool
                mapped_idx = self.token_to_kv_pool._transfer_full_attention_id(layer.layer_id)
                k_buf = full_pool.k_buffer[mapped_idx]
                v_buf = full_pool.v_buffer[mapped_idx]
                kv_format = getattr(full_pool, "kv_format", "bf16")
                k_sc, v_sc = (
                    (full_pool.k_scale_buffer[mapped_idx], full_pool.v_scale_buffer[mapped_idx])
                    if getattr(full_pool, "k_scale_buffer", None) is not None
                    else (None, None)
                )
                h_q = int(layer.tp_q_head_num)
                head_dim = int(layer.head_dim)
                out = q.new_zeros((num_output_rows, h_q * head_dim))
                q_3d = q[:num_valid_rows].reshape(num_valid_rows, h_q, head_dim)
                if q_3d.dtype != torch.bfloat16 or not q_3d.is_contiguous():
                    q_3d = q_3d.to(torch.bfloat16).contiguous()

                q_off = 0
                for i, (q_len, kv_len) in enumerate(
                    zip(meta.extend_seq_lens_list, meta.seq_lens_list)
                ):
                    if q_len <= 0:
                        continue
                    prefix_len = max(0, kv_len - q_len)
                    dense_q = max(0, min(q_len, dense_limit - prefix_len))
                    if dense_q > 0:
                        eff_kv = prefix_len + dense_q
                        seq_bucket = _bucket_kv_len(eff_kv, self.page_size, self.max_context_len)
                        seq_blocks = max(1, (seq_bucket + self.page_size - 1) // self.page_size)
                        dense_out = torch.empty(
                            (dense_q, h_q, head_dim), dtype=torch.bfloat16, device=self.device
                        )
                        eff_len_t = (
                            meta.sequence_lengths[i : i + 1].contiguous()
                            if eff_kv == kv_len
                            else torch.tensor([eff_kv], dtype=torch.int32, device=self.device)
                        )
                        torch.ops.gaudi.paged_attention_dynamic_out(
                            q_3d[q_off : q_off + dense_q].contiguous(),
                            k_buf,
                            v_buf,
                            meta.block_table[i : i + 1, :seq_blocks].contiguous(),
                            eff_len_t,
                            dense_out,
                            seq_bucket,
                            "hnd",
                            True,
                            -1,
                            0.0,
                            float(layer.scaling),
                            0,
                            0,
                            True,
                            0,
                            kv_format,
                            k_sc,
                            v_sc,
                        )
                        out[q_off : q_off + dense_q].copy_(
                            dense_out.reshape(dense_q, h_q * head_dim).to(q.dtype)
                        )
                    sparse_q = q_len - dense_q
                    if sparse_q > 0:
                        s0 = q_off + dense_q
                        s1 = q_off + q_len
                        sparse_out = self._forward_sparse_hnd(
                            q[s0:s1],
                            layer,
                            meta,
                            topk_indices[s0:s1],
                            seq_ids_override=meta.token_to_batch_idx[s0:s1],
                        )
                        out[s0:s1].copy_(sparse_out)
                    q_off += q_len
                return out

        out = self._forward_sparse_hnd(q[:num_valid_rows], layer, meta, topk_indices)
        if out.shape[0] < num_output_rows:
            padded = out.new_zeros((num_output_rows, out.shape[1]))
            padded[: out.shape[0]].copy_(out)
            return padded
        return out

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer,
        forward_batch: "ForwardBatch",
        save_kv_cache: bool = True,
        topk_indices: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        if topk_indices is None:
            raise ValueError("GaudiQwenSparseAttnBackend requires topk_indices")
        if save_kv_cache:
            self.kv_layers.layer(layer.layer_id).store(
                layer, forward_batch.out_cache_loc, k, v
            )
        meta = self.forward_metadata
        assert meta is not None
        if meta.max_seq_len <= self.dense_token_limit:
            return self._forward_dense_hnd(q, layer, meta, is_decode=True)
        return self._forward_sparse_hnd(q, layer, meta, topk_indices)
