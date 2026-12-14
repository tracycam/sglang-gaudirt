# SPDX-License-Identifier: Apache-2.0
"""BF16 paged KV, low-ratio indexing and dual-source sparse attention for Gaudi2."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Literal, Optional, Sequence, Tuple, Union

import torch

from sglang.kernels.ops.attention.dsv4.attn_metadata_kernels import (
    BuildCausalSwaPageIndices,
    BuildPageTablePositions,
)
from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
    select_candidate_block_ids,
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
    DenseBlocksBackend,
)
from sglang.srt.layers.attention.dsv4.v41_indexer.full_topk import FullTopKIndexer
from sglang.srt.layers.attention.dsv4.v41_indexer.types import CandidateMetadata, DecodeInputs
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
    DeepSeekV4IndexerPool,
    DeepSeekV4SingleKVPool,
    DeepSeekV4TokenToKVPool,
    _num_dsv4_physical_kv_pages,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.runner_utils.capture_mode import (
    get_capture_attention_variant,
    get_is_capture_mode,
)



def _to_i32_contig(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.int32 and t.is_contiguous():
        return t
    return t.to(torch.int32).contiguous()


def _gaudi_row_scatter(src: torch.Tensor, loc: torch.Tensor, dst: torch.Tensor) -> None:
    if loc.numel() == 0 or src.shape[0] == 0:
        return
    src_bf16 = src if (src.dtype == torch.bfloat16 and src.is_contiguous()) else src.to(torch.bfloat16).contiguous()
    loc_i32 = _to_i32_contig(loc.reshape(-1))
    torch.ops.gaudi.row_scatter_(src_bf16, loc_i32, dst, False)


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
    """Native flat BF16 KV pool `[num_pages * page_size, head_dim]` for Gaudi2 SRAM attention."""

    def get_bytes_per_token(self) -> int:
        return (self.qk_nope_head_dim + self.qk_rope_head_dim) * 2

    def create_buffer(self, *, num_pages: int) -> torch.Tensor:
        head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.kv_cache_total_dim = head_dim * 2
        self.bytes_per_page_padded = self.page_size * self.kv_cache_total_dim
        return torch.zeros(
            (num_pages * self.page_size, head_dim),
            dtype=torch.bfloat16,
            device=self.device,
        )

    def get_key_buffer(self, layer_id: int) -> torch.Tensor:
        return self.kv_buffer[layer_id]

    def set_key_buffer_fused(
        self,
        layer_id: int,
        loc: torch.Tensor,
        cache_k: torch.Tensor,
        freqs_cis: Optional[torch.Tensor] = None,
    ) -> None:
        k = cache_k if (cache_k.dtype == torch.bfloat16 and cache_k.is_contiguous()) else cache_k.to(torch.bfloat16).contiguous()
        if freqs_cis is not None and k.shape[0] > 0:
            pos = torch.arange(k.shape[0], dtype=torch.int32, device=k.device)
            k_rot = torch.empty_like(k)
            torch.ops.gaudi.rotary_pos_tail_out(k, freqs_cis.contiguous(), pos, k_rot, False)
            k = k_rot
        _gaudi_row_scatter(k, loc, self.kv_buffer[layer_id])


class GaudiIndexerBF16Pool(DeepSeekV4IndexerPool):
    """Native flat BF16 Index-K pool `[num_pages * page_size, index_head_dim]` for Gaudi2."""

    @property
    def index_key_bytes_per_token(self) -> int:
        return self.index_head_dim * torch.bfloat16.itemsize

    def get_bytes_per_token(self) -> int:
        return self.index_key_bytes_per_token

    def _create_buffer(self) -> None:
        num_pages = _num_dsv4_physical_kv_pages(
            self.size, self.page_size, self.global_page_size
        )
        self.uses_aiter_fp4_layout = False
        self.index_k_page8 = False
        self.index_k_with_scale_buffer = [
            torch.zeros(
                (num_pages * self.page_size, self.index_head_dim),
                dtype=torch.bfloat16,
                device=self.device,
            )
            for _ in range(self.layer_num)
        ]

    def set_index_fused(
        self, layer_id: int, loc: torch.Tensor, cache_k: torch.Tensor
    ) -> None:
        buf = self.index_k_with_scale_buffer[layer_id - self.start_layer]
        _gaudi_row_scatter(cache_k, loc, buf)

    def set_index_fp4(
        self, layer_id: int, loc: torch.Tensor, cache_k: torch.Tensor
    ) -> None:
        # The indexer has already rounded to FP4 and returned BF16 rows.
        self.set_index_fused(layer_id, loc, cache_k)

    def get_index_k_dequant(
        self, layer_id: int, slots: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        buf = self.index_k_with_scale_buffer[layer_id - self.start_layer]
        if slots is None:
            return buf[: self.size]
        return _gaudi_row_gather(buf, slots)


class GaudiCompressedKVPool(DeepSeekV4TokenToKVPool):
    """Gaudi2 native BF16 compressed KV pool (SWA + ratio-1/2 Extra KV + Index-K)."""

    @staticmethod
    def paged_token_bytes(head_dim: int, index_head_dim: int, dtype: torch.dtype) -> tuple[int, int]:
        """Main and index storage both use dense BF16 rows without page padding."""
        if dtype != torch.bfloat16:
            raise ValueError("Gaudi compressed KV requires bfloat16")
        return head_dim * dtype.itemsize, index_head_dim * dtype.itemsize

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
            torch.bfloat16,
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
            torch.bfloat16,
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

    def set_swa_key_buffer_radix_fused(
        self,
        layer_id: int,
        swa_loc: torch.Tensor,
        cache_k: torch.Tensor,
    ) -> None:
        buf = self.get_swa_raw_buffer(layer_id)
        _gaudi_row_scatter(cache_k, swa_loc, buf)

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
        _gaudi_row_scatter(kv_norm, swa_loc, buf)


@dataclass(frozen=True)
class _IndexRows(CandidateMetadata):
    """Request-local order and physical K slots shared by the consuming layers."""

    slots: torch.Tensor
    valid: torch.Tensor
    ratio: int
    columns: Optional[torch.Tensor] = None


def _index_rows(inputs: DecodeInputs, req_to_token: torch.Tensor, lens: torch.Tensor) -> _IndexRows:
    ratio = inputs.compress_ratio
    if ratio not in (1, 2):
        raise ValueError("Low-ratio index rows require compression ratio 1 or 2")
    width = min(inputs.paged_metadata.max_compressed_seq_len, req_to_token.shape[1] // ratio)
    col = torch.arange(width, dtype=torch.int32, device=lens.device)
    valid = col[None, :] < lens[:, None]
    slots = torch.empty_like(valid, dtype=torch.int32)
    torch.ops.gaudi.row_gather_out(
        req_to_token, inputs.req_rows.contiguous(), slots, False, ratio, ratio.bit_length() - 1
    )
    return _IndexRows(slots.masked_fill(~valid, 0), valid, ratio)


def _score_and_select(
    inputs: DecodeInputs,
    pool: DeepSeekV4TokenToKVPool,
    rows: _IndexRows,
    *,
    return_scores: bool = True,
):
    """Score only the supplied columns. Write slots in logical, never physical, order."""
    inputs.reset_outputs()
    batch, width = rows.slots.shape
    if batch == 0 or width == 0:
        return None
    indexer = inputs.indexer
    if not return_scores and width <= indexer.index_topk:
        if rows.columns is None:
            selected = rows.slots.masked_fill(~rows.valid, -1)
        else:
            order = rows.columns.sort(dim=-1).indices
            selected = rows.slots.gather(1, order).masked_fill(
                ~rows.valid.gather(1, order), -1
            )
        inputs.out_page_indices[:batch, :width] = selected
        return None
    q = indexer.queries(inputs.q_lora, inputs.freqs_cis, positions=inputs.positions)
    weights = indexer.head_weights(inputs.x)
    key = pool.get_low_ratio_index_k_dequant(inputs.layer_id, rows.slots.reshape(-1))
    key = key.view(batch, width, indexer.index_head_dim)
    logits = torch.bmm(q, key.transpose(1, 2))
    scores = torch.empty((batch, width), dtype=torch.float32, device=logits.device)
    torch.ops.gaudi.weighted_relu_reduce_out(logits, weights.contiguous(), scores)
    scores = scores.masked_fill(~rows.valid, -torch.inf)

    k = min(indexer.index_topk, width)
    picks = scores.topk(k, dim=-1, sorted=False).indices
    if rows.columns is None:
        picks = picks.sort(dim=-1).values
    else:
        # Keep the publisher's block order for score ties. Reorder only
        # the selected entries, placing the right-padding sentinel last.
        order = rows.columns.gather(1, picks).sort(dim=-1).indices
        picks = picks.gather(1, order)
    selected = rows.slots.gather(1, picks)
    inputs.out_page_indices[:batch, :k] = selected.masked_fill(~rows.valid.gather(1, picks), -1)
    return scores


class _GaudiFullTopKIndexer(FullTopKIndexer):
    def __init__(self, *, token_to_kv_pool, req_to_token):
        super().__init__(
            token_to_kv_pool=token_to_kv_pool,
            req_to_token=req_to_token,
            use_deep_gemm_prefill=False,
            use_deep_gemm_decode=False,
        )
        self.use_deep_select_decode = False

    def topk_decode(self, inputs: DecodeInputs) -> None:
        with torch.gaudi.profiler.scope("dsv4.indexer_decode_full", category="mme"):
            lens = (inputs.positions.int() + 1) // inputs.compress_ratio
            rows = _index_rows(inputs, self.req_to_token, lens)
            _score_and_select(inputs, self.token_to_kv_pool, rows, return_scores=False)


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

    def publish_decode(self, inputs: DecodeInputs) -> Optional[_IndexRows]:
        with torch.gaudi.profiler.scope("dsv4.indexer_decode_publish", category="mme"):
            lens = (inputs.positions.int() + 1) // inputs.compress_ratio
            rows = _index_rows(inputs, self.req_to_token, lens)
            width = rows.slots.shape[1]
            span = self.topk_blocks * self.block_size
            if (
                rows.slots.shape[0] > 0
                and 0 < width <= inputs.indexer.index_topk
                and (span <= 0 or width <= span)
            ):
                _score_and_select(
                    inputs, self.token_to_kv_pool, rows, return_scores=False
                )
                return rows
            scores = _score_and_select(
                inputs, self.token_to_kv_pool, rows, return_scores=True
            )
            if scores is None:
                return None
            blocks = select_candidate_block_ids(
                scores, lens[:, None], topk_blocks=self.topk_blocks, block_size=self.block_size
            )
            offsets = torch.arange(self.block_size, dtype=torch.int32, device=blocks.device)
            cols = (blocks[:, :, None] * self.block_size + offsets).flatten(1)
            valid = (cols >= 0) & (cols < lens[:, None]) & (cols < width)
            slots = rows.slots.gather(1, cols.masked_fill(~valid, 0).long())
            return _IndexRows(slots, valid, rows.ratio, cols.masked_fill(~valid, width))

    def consume_decode(self, inputs: DecodeInputs, published: Optional[_IndexRows]) -> None:
        with torch.gaudi.profiler.scope("dsv4.indexer_decode_consume", category="mme"):
            if inputs.req_rows.numel() == 0 or inputs.paged_metadata.max_compressed_seq_len == 0:
                inputs.reset_outputs()
                return
            if published is None or published.ratio != inputs.compress_ratio:
                raise ValueError("Candidate decode needs a publication at the same compression ratio")
            _score_and_select(inputs, self.token_to_kv_pool, published, return_scores=False)


_DEFAULT_GRAPH_KV_BUCKETS: tuple[int, ...] = (512, 2048, 8192)


def _parse_kv_buckets(page_size: int, max_cap: int) -> tuple[int, ...]:
    env_buckets = os.environ.get("SGLANG_GAUDI_GRAPH_KV_BUCKETS")
    if env_buckets is not None and env_buckets.strip():
        raw = [int(part.strip()) for part in env_buckets.split(",") if part.strip()]
        if not raw or any(v <= 0 for v in raw):
            raise ValueError("SGLANG_GAUDI_GRAPH_KV_BUCKETS must contain positive integers")
    else:
        env_single = os.environ.get("SGLANG_GAUDI_GRAPH_KV_BUCKET_LEN")
        if env_single is not None:
            single = int(env_single)
            if single <= 0:
                raise ValueError("SGLANG_GAUDI_GRAPH_KV_BUCKET_LEN must be positive")
            raw = [single]
        else:
            raw = list(_DEFAULT_GRAPH_KV_BUCKETS)
    aligned = sorted(
        {
            min(((v + page_size - 1) // page_size) * page_size, max_cap)
            for v in raw
        }
    )
    return tuple(aligned)


@dataclass(frozen=True)
class _GaudiKvBucketVariants:
    """Length-decoupled decode/verify KV bucket graphs (ascending `graph_limits`)."""

    graph_limits: tuple[tuple[str, int], ...]
    capture_labels: tuple[str, ...]
    verify_extra_tokens: int = 0

    def select(self, forward_batch: ForwardBatch) -> str:
        # Idle DP ranks execute dummy seq_len=1; take the smallest/fastest bucket.
        mode = getattr(forward_batch, "forward_mode", None)
        if mode is not None and mode.is_idle():
            return self.graph_limits[0][0]
        # Read host lengths only; never drain the device queue for variant dispatch.
        lengths = getattr(forward_batch, "seq_lens_cpu", None)
        max_seq_len: Optional[int] = None
        if lengths is not None and lengths.device.type == "cpu" and lengths.numel() > 0:
            max_seq_len = int(lengths.max())
        elif self.verify_extra_tokens:
            max_seq_len = getattr(
                getattr(forward_batch, "spec_info", None),
                "candidate_max_seq_len_upper_bound",
                None,
            )
        if max_seq_len is not None:
            max_seq_len += self.verify_extra_tokens
            for label, limit in self.graph_limits:
                if max_seq_len <= limit:
                    return label
        return self.graph_limits[-1][0]


def _active_capture_kv_bucket_len(backend) -> int:
    label = get_capture_attention_variant()
    by_label = getattr(backend, "_kv_bucket_by_label", None)
    if label is not None and by_label is not None and label in by_label:
        return by_label[label]
    return int(backend.graph_kv_bucket_len)


class GaudiCompressedAttnBackend(DeepseekV4AttnBackend):
    """Gaudi2 48 MiB SRAM Sparse & SWA Attention Backend for compressed MQA models."""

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
        max_cap = int(self.req_to_token.shape[1])
        self.graph_kv_buckets = _parse_kv_buckets(self.page_size, max_cap)
        self._kv_bucket_by_label = {f"kv_{b}": b for b in self.graph_kv_buckets}
        self.graph_kv_bucket_len = self.graph_kv_buckets[-1]
        self._eager_max_seq_len: Optional[int] = None
        self.max_context_len = int(model_runner.model_config.context_len)
        self.needs_cpu_seq_lens = (
            len(self.graph_kv_buckets) > 1
            or self.graph_kv_bucket_len < self.max_context_len
        )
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

    def get_decode_graph_variants(
        self, forward_mode, req_width: int = 1
    ) -> Optional[_GaudiKvBucketVariants]:
        from sglang.srt.model_executor.forward_mode import ForwardMode

        if len(self.graph_kv_buckets) <= 1 or self.is_dspark_draft:
            return None
        if forward_mode == ForwardMode.DECODE:
            verify_extra = 0
        elif forward_mode == ForwardMode.TARGET_VERIFY:
            verify_extra = max(int(req_width), 0)
        else:
            return None
        graph_limits = tuple((f"kv_{b}", b) for b in self.graph_kv_buckets)
        # Capture largest bucket first so PyTorch's caching allocator warms
        # peak workspace blocks once and reuses them for smaller buckets.
        capture_labels = tuple(label for label, _ in reversed(graph_limits))
        return _GaudiKvBucketVariants(
            graph_limits=graph_limits,
            capture_labels=capture_labels,
            verify_extra_tokens=verify_extra,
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
        # The model capture scope includes both eager warmups and recording.
        # Eager decode/verify clamps to the live batch's page-aligned max length.
        if not is_prefill:
            if get_is_capture_mode():
                max_seq_len = min(max_seq_len, _active_capture_kv_bucket_len(self))
            else:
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

        swa_k_cache = pool.get_swa_key_buffer_radix(layer_id)
        if swa_k_cache.ndim > 2:
            swa_k_cache = swa_k_cache.reshape(-1, swa_k_cache.shape[-1])
        swa_k_cache = swa_k_cache.contiguous()
        swa_idx = _match_q(core.swa_page_indices, fill=-1)
        swa_len = _match_q(core.swa_topk_lengths, fill=0)

        extra_k_cache: Optional[torch.Tensor] = None
        extra_idx: Optional[torch.Tensor] = None
        extra_len: Optional[torch.Tensor] = None
        if compress_ratio != 0:
            extra_k_cache = pool.get_extra_key_buffer(layer_id)
            if extra_k_cache.ndim > 2:
                extra_k_cache = extra_k_cache.reshape(-1, extra_k_cache.shape[-1])
            extra_k_cache = extra_k_cache.contiguous()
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
                )
        return out
