# SPDX-License-Identifier: Apache-2.0
"""Gaudi2 native paged attention backend (`@register_attention_backend("gaudi")`)."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.layers.attention.attention_registry import register_attention_backend
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)


def _next_power_of_2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _bucket_kv_len(seq_len: int, page_size: int, max_context_len: int) -> int:
    """Round KV length up to a clean Gaudi2 tile bucket aligned to `page_size`."""
    aligned_max = ((max_context_len + page_size - 1) // page_size) * page_size
    if seq_len <= 0:
        return min(max(64, page_size), aligned_max)
    target = max(64, _next_power_of_2(seq_len))
    target = ((target + page_size - 1) // page_size) * page_size
    return min(target, aligned_max)


@dataclass
class _GaudiForwardMetadata:
    batch_size: int
    req_pool_indices_i32: torch.Tensor
    seq_lens_i32: torch.Tensor
    block_table: torch.Tensor
    kv_bucket_len: int
    out_cache_loc_i32: Optional[torch.Tensor] = None
    extend_seq_lens_list: Optional[list[int]] = None
    seq_lens_list: Optional[list[int]] = None
    is_uniform_extend: bool = False
    uniform_q_len: int = 0


class GaudiAttnBackend(AttentionBackend):
    """Native Gaudi2 HND paged attention backend backed by `torch-gaudirt`.

    Implements SGLang 1.0+'s 3-method metadata contract:
      - `init_forward_metadata_out_graph`: host/per-iter prep outside graph capture.
      - `init_forward_metadata_in_graph`: device-only `row_gather_out` reading the
        live `req_to_token` table directly inside `torch.gaudi.graph()` (safe for
        Overlap Scheduler and zero-H2D decode replay).
      - `init_forward_metadata`: eager path (`_out_graph` + `_in_graph`).
    """

    needs_cpu_seq_lens: bool = True

    def __init__(self, model_runner: "ModelRunner"):
        super().__init__()
        self.model_runner = model_runner
        self.device = model_runner.device
        self.page_size = int(model_runner.page_size)
        if self.page_size <= 0 or (self.page_size & (self.page_size - 1)) != 0:
            raise ValueError(
                f"GaudiAttnBackend requires power-of-2 page_size, got {self.page_size}"
            )
        self.page_shift = self.page_size.bit_length() - 1
        self.req_to_token_pool = model_runner.req_to_token_pool
        self.token_to_kv_pool = model_runner.token_to_kv_pool
        self.max_context_len = int(model_runner.model_config.context_len)
        self.max_blocks_full = (
            self.max_context_len + self.page_size - 1
        ) // self.page_size
        self.data_type = model_runner.kv_cache_dtype

        # Default single-graph KV bucket length (override via env var).
        # Requests exceeding this bucket fall back cleanly to eager `forward_decode`
        # via `can_run_graph`.
        env_bucket = os.environ.get("SGLANG_GAUDI_GRAPH_KV_BUCKET_LEN")
        raw_bucket = int(env_bucket) if env_bucket is not None else 2048
        self.graph_kv_bucket_len = min(
            ((raw_bucket + self.page_size - 1) // self.page_size) * self.page_size,
            self.max_blocks_full * self.page_size,
        )
        self.graph_max_blocks = max(1, self.graph_kv_bucket_len // self.page_size)

        # Static graph-capture buffers (populated in `init_cuda_graph_state`).
        self._cg_max_bs: int = 0
        self._cg_req_pool_indices_i32: Optional[torch.Tensor] = None
        self._cg_seq_lens_i32: Optional[torch.Tensor] = None
        self._cg_out_cache_loc_i32: Optional[torch.Tensor] = None
        self._cg_block_table: Optional[torch.Tensor] = None

        self.forward_metadata: Optional[_GaudiForwardMetadata] = None

    def support_triton(self) -> bool:
        return False

    def get_cuda_graph_seq_len_fill_value(self) -> int:
        return 1

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int) -> None:
        self._cg_max_bs = int(max_bs)
        self._cg_req_pool_indices_i32 = torch.zeros(
            (max_bs,), dtype=torch.int32, device=self.device
        )
        self._cg_seq_lens_i32 = torch.ones(
            (max_bs,), dtype=torch.int32, device=self.device
        )
        self._cg_out_cache_loc_i32 = torch.zeros(
            (max_num_tokens,), dtype=torch.int32, device=self.device
        )
        self._cg_block_table = torch.zeros(
            (max_bs, self.graph_max_blocks), dtype=torch.int32, device=self.device
        )

    def _gather_block_table(
        self, req_pool_indices_i32: torch.Tensor, block_table_out: torch.Tensor
    ) -> None:
        """Device-only strided gather: `block_table[b, blk] = req_to_token[req[b], blk * P] >> shift`."""
        torch.ops.gaudi.row_gather_out(
            self.req_to_token_pool.req_to_token,
            req_pool_indices_i32,
            block_table_out,
            True,  # skip_negative
            self.page_size,
            self.page_shift,
        )

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ) -> None:
        bs = int(forward_batch.batch_size)
        assert self._cg_block_table is not None, (
            "init_cuda_graph_state must be called before init_forward_metadata_out_graph"
        )
        req_i32 = self._cg_req_pool_indices_i32[:bs]
        seq_i32 = self._cg_seq_lens_i32[:bs]
        bt = self._cg_block_table[:bs]

        # Direct int64 -> int32 zero-allocation 2D-EDMA narrowing inside gaudi::_copy_from.
        req_i32.copy_(forward_batch.req_pool_indices[:bs])
        seq_i32.copy_(forward_batch.seq_lens[:bs])

        out_loc = getattr(forward_batch, "out_cache_loc", None)
        out_loc_i32 = None
        if out_loc is not None:
            num_padding = (
                0
                if in_capture
                else int(getattr(forward_batch, "num_padding", 0) or 0)
            )
            valid_tok = min(int(out_loc.shape[0]), max(0, bs - num_padding))
            out_loc_i32 = self._cg_out_cache_loc_i32[:bs]
            if not in_capture and valid_tok > 0:
                if valid_tok < bs:
                    out_loc_i32.fill_(-1)
                out_loc_i32[:valid_tok].copy_(out_loc[:valid_tok])
            else:
                out_loc_i32.fill_(-1)

        self.forward_metadata = _GaudiForwardMetadata(
            batch_size=bs,
            req_pool_indices_i32=req_i32,
            seq_lens_i32=seq_i32,
            block_table=bt,
            kv_bucket_len=self.graph_kv_bucket_len,
            out_cache_loc_i32=out_loc_i32,
        )

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch) -> None:
        meta = self.forward_metadata
        assert meta is not None
        # Gather live page IDs from `req_to_token` on-device inside the captured graph.
        self._gather_block_table(meta.req_pool_indices_i32, meta.block_table)

    def init_forward_metadata(self, forward_batch: ForwardBatch) -> None:
        bs = int(forward_batch.batch_size)
        req_i32 = forward_batch.req_pool_indices.to(torch.int32).contiguous()
        seq_i32 = forward_batch.seq_lens.to(torch.int32).contiguous()

        if forward_batch.seq_lens_cpu is not None:
            seq_lens_list = [int(v) for v in forward_batch.seq_lens_cpu.tolist()]
        else:
            seq_lens_list = [int(v) for v in forward_batch.seq_lens.cpu().tolist()]
        max_seq = max(seq_lens_list) if seq_lens_list else 1
        kv_bucket = _bucket_kv_len(max_seq, self.page_size, self.max_context_len)
        num_blocks = min(
            max(1, (kv_bucket + self.page_size - 1) // self.page_size),
            self.max_blocks_full,
        )
        block_table = torch.empty(
            (bs, num_blocks), dtype=torch.int32, device=self.device
        )
        self._gather_block_table(req_i32, block_table)

        extend_seq_lens_list = None
        is_uniform_extend = False
        uniform_q_len = 0
        if forward_batch.forward_mode.is_extend():
            if forward_batch.extend_seq_lens_cpu is not None:
                extend_seq_lens_list = [
                    int(v) for v in forward_batch.extend_seq_lens_cpu
                ]
            elif forward_batch.extend_seq_lens is not None:
                extend_seq_lens_list = [
                    int(v) for v in forward_batch.extend_seq_lens.cpu().tolist()
                ]
            if extend_seq_lens_list:
                first_q = extend_seq_lens_list[0]
                is_uniform_extend = all(ql == first_q for ql in extend_seq_lens_list)
                uniform_q_len = first_q if is_uniform_extend else 0

        out_loc = getattr(forward_batch, "out_cache_loc", None)
        out_loc_i32 = (
            out_loc.to(torch.int32).contiguous() if out_loc is not None else None
        )

        self.forward_metadata = _GaudiForwardMetadata(
            batch_size=bs,
            req_pool_indices_i32=req_i32,
            seq_lens_i32=seq_i32,
            block_table=block_table,
            kv_bucket_len=kv_bucket,
            out_cache_loc_i32=out_loc_i32,
            extend_seq_lens_list=extend_seq_lens_list,
            seq_lens_list=seq_lens_list,
            is_uniform_extend=is_uniform_extend,
            uniform_q_len=uniform_q_len,
        )

    def _run_paged_attn(
        self,
        q_3d: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens_i32: torch.Tensor,
        kv_bucket_len: int,
        layer: "RadixAttention",
    ) -> torch.Tensor:
        out_3d = torch.empty_like(q_3d)
        window_left = (
            int(layer.sliding_window_size) - 1
            if getattr(layer, "sliding_window_size", -1) > 0
            else -1
        )
        softcap = float(getattr(layer, "logit_cap", 0.0) or 0.0)
        torch.ops.gaudi.paged_attention_dynamic_out(
            q_3d,
            k_cache,
            v_cache,
            block_table,
            seq_lens_i32,
            out_3d,
            int(kv_bucket_len),
            "hnd",
            True,  # causal
            window_left,
            softcap,
            float(layer.scaling),
            0,  # tile_q auto
            0,  # tile_k auto
            True,  # derive_q_start (q_start = seq_len - q_len = prefix_len)
            0,  # q_start_offset
        )
        return out_3d

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: "RadixAttention",
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        **kwargs,
    ) -> torch.Tensor:
        meta = self.forward_metadata
        assert meta is not None

        total_q = int(q.shape[0])
        num_q_heads = int(layer.tp_q_head_num)
        head_dim = int(layer.head_dim)
        if total_q == 0:
            return q.new_empty((0, num_q_heads * head_dim))

        if save_kv_cache:
            loc = (
                meta.out_cache_loc_i32
                if meta.out_cache_loc_i32 is not None
                else forward_batch.out_cache_loc
            )
            self.token_to_kv_pool.set_kv_buffer(layer, loc, k, v)

        k_cache, v_cache = self.token_to_kv_pool.get_kv_buffer(layer.layer_id)
        q_3d = q.contiguous().view(total_q, num_q_heads, head_dim)
        if q_3d.dtype != k_cache.dtype:
            q_3d = q_3d.to(k_cache.dtype)

        # Fast batched path when every request in the extend batch has equal q_len
        # (including all B=1 prefills with or without RadixAttention prefix cache hits).
        if (
            meta.is_uniform_extend
            and meta.uniform_q_len > 0
            and total_q == meta.batch_size * meta.uniform_q_len
        ):
            out_3d = self._run_paged_attn(
                q_3d,
                k_cache,
                v_cache,
                meta.block_table,
                meta.seq_lens_i32,
                meta.kv_bucket_len,
                layer,
            )
            return out_3d.view(total_q, num_q_heads * head_dim)

        # General ragged variable-length prefill batch: dispatch each request slice
        # with exact dynamic `seq_len[i]` and `derive_q_start=True` (q_start = prefix_len).
        assert meta.extend_seq_lens_list is not None
        out_3d = torch.empty_like(q_3d)
        tok_off = 0
        for i, q_len_i in enumerate(meta.extend_seq_lens_list):
            if q_len_i <= 0:
                continue
            seq_i = (
                meta.seq_lens_list[i]
                if meta.seq_lens_list is not None
                else meta.kv_bucket_len
            )
            bucket_i = _bucket_kv_len(seq_i, self.page_size, self.max_context_len)
            blocks_i = min(
                max(1, (bucket_i + self.page_size - 1) // self.page_size),
                int(meta.block_table.shape[1]),
            )
            q_slice = q_3d[tok_off : tok_off + q_len_i].contiguous()
            bt_slice = meta.block_table[i : i + 1, :blocks_i].contiguous()
            sl_slice = meta.seq_lens_i32[i : i + 1].contiguous()
            out_slice = self._run_paged_attn(
                q_slice, k_cache, v_cache, bt_slice, sl_slice, bucket_i, layer
            )
            out_3d[tok_off : tok_off + q_len_i].copy_(out_slice)
            tok_off += q_len_i

        return out_3d.view(total_q, num_q_heads * head_dim)

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: "RadixAttention",
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        **kwargs,
    ) -> torch.Tensor:
        meta = self.forward_metadata
        assert meta is not None

        bs = int(q.shape[0])
        num_q_heads = int(layer.tp_q_head_num)
        head_dim = int(layer.head_dim)
        if bs == 0:
            return q.new_empty((0, num_q_heads * head_dim))

        if save_kv_cache:
            loc = (
                meta.out_cache_loc_i32
                if meta.out_cache_loc_i32 is not None
                else forward_batch.out_cache_loc
            )
            self.token_to_kv_pool.set_kv_buffer(layer, loc, k, v)

        k_cache, v_cache = self.token_to_kv_pool.get_kv_buffer(layer.layer_id)
        q_3d = q.contiguous().view(bs, num_q_heads, head_dim)
        if q_3d.dtype != k_cache.dtype:
            q_3d = q_3d.to(k_cache.dtype)

        out_3d = self._run_paged_attn(
            q_3d,
            k_cache,
            v_cache,
            meta.block_table,
            meta.seq_lens_i32,
            meta.kv_bucket_len,
            layer,
        )
        return out_3d.view(bs, num_q_heads * head_dim)


@register_attention_backend("gaudi")
def create_gaudi_attn_backend(runner: "ModelRunner") -> GaudiAttnBackend:
    return GaudiAttnBackend(runner)
