"""GaudiRT compressed-attention KV pool and backend for DeepSeek-V4 / V4.1."""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import List, Optional, Sequence

import gaudirt
import torch

from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool


def _round_up_128(n: int) -> int:
    return ((max(128, int(n)) + 127) // 128) * 128


class GaudiRTDSV4TokenToKVPool(DeepSeekV4TokenToKVPool):
    """Flat ring-window + per-source compressed/index KV pool on GaudiRT HBM."""

    def __init__(
        self,
        max_num_reqs: int,
        num_req_slots: int,
        swa_size: int,
        c4_size: int,
        c128_size: int,
        c4_state_pool_size: int,
        c128_state_pool_size: int,
        page_size: int,
        swa_page_size: int,
        sliding_window: int,
        dtype: torch.dtype,
        c4_state_dtype: torch.dtype,
        c128_state_dtype: torch.dtype,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        indexer_head_dim: int,
        layer_num: int,
        device: str,
        enable_memory_saver: bool = False,
        compression_ratios: Optional[List[int]] = None,
        start_layer: int = 0,
        end_layer: Optional[int] = None,
        enable_hisparse: bool = False,
        online_mtp_max_draft_tokens: int = 0,
        unified_fp8: bool = False,
        kv_source_layers: Optional[List[int]] = None,
        full_size: int = 0,
        is_draft_worker: bool = False,
        **kwargs,
    ):
        del (
            c128_size,
            c4_state_pool_size,
            c128_state_pool_size,
            swa_page_size,
            c4_state_dtype,
            c128_state_dtype,
            enable_memory_saver,
            enable_hisparse,
            online_mtp_max_draft_tokens,
            unified_fp8,
            is_draft_worker,
            kwargs,
        )
        # Do NOT call DeepSeekV4TokenToKVPool.__init__ (which allocates CUDA/FP8
        # paged pools); initialize only the BaseSWAKVPool/KVCache fields needed
        # by SGLang's scheduler and PagedTokenToKVPoolAllocator.
        self.device = torch.device(device) if not isinstance(device, torch.device) else device
        self.dtype = torch.bfloat16
        self.store_dtype = torch.bfloat16
        self.page_size = int(page_size)
        self.size = int(max(full_size, swa_size, 1))
        self.swa_size = int(swa_size)
        self.full_size = int(full_size)
        self.layer_num = int(layer_num)
        self.start_layer = int(start_layer)
        self.end_layer = int(end_layer) if end_layer is not None else int(start_layer + layer_num)
        self.window_size = int(sliding_window)
        self.head_dim = int(qk_nope_head_dim) + int(qk_rope_head_dim)
        self.indexer_head_dim = int(indexer_head_dim)
        self.max_num_reqs = int(max_num_reqs)
        self.num_req_slots = int(max(num_req_slots, max_num_reqs, 1))
        self.compression_ratios = list(compression_ratios or [0] * self.end_layer)
        self.kv_source_layers = [
            int(l) for l in (kv_source_layers or []) if self.start_layer <= int(l) < self.end_layer
        ]
        self.needs_paged_swa_allocator = False
        # Register per-slot compressor state reset via req_to_token_pool.register_on_alloc_rows.
        self._unified_kv = True
        self.uniform_fp8 = False
        self.unified_fp8 = False
        self.swa_page_size = int(page_size)

        env_cap = os.environ.get("GAUDIRT_DSV4_SLOT_CAPACITY")
        if env_cap:
            self.slot_capacity = _round_up_128(int(env_cap))
        else:
            est = max(512, int(c4_size) // max(1, self.num_req_slots)) if c4_size > 0 else 2048
            self.slot_capacity = _round_up_128(min(est, 4096))

        max_bucket = int(gaudirt.MAX_BUCKET_ROWS)
        win_rows = self.num_req_slots * self.window_size + max_bucket
        comp_rows = self.num_req_slots * self.slot_capacity

        self.window_pools: dict[int, torch.Tensor] = {}
        for lid in range(self.start_layer, self.end_layer):
            t = torch.zeros((win_rows, self.head_dim), dtype=torch.bfloat16, device=self.device)
            self.window_pools[lid] = gaudirt.mark_static(t)

        self.compressed_caches: dict[int, torch.Tensor] = {}
        self.index_caches: dict[int, torch.Tensor] = {}
        self.comp_kv_states: dict[int, torch.Tensor] = {}
        self.comp_score_states: dict[int, torch.Tensor] = {}
        for src in self.kv_source_layers:
            ratio = int(self.compression_ratios[src]) if src < len(self.compression_ratios) else 1
            cc = torch.zeros((comp_rows, self.head_dim), dtype=torch.bfloat16, device=self.device)
            ic = torch.zeros((comp_rows, self.indexer_head_dim), dtype=torch.bfloat16, device=self.device)
            self.compressed_caches[src] = gaudirt.mark_static(cc)
            self.index_caches[src] = gaudirt.mark_static(ic)
            if ratio > 1:
                kv_st = torch.zeros(
                    (self.num_req_slots, ratio, self.head_dim),
                    dtype=torch.float32,
                    device=self.device,
                )
                sc_st = torch.full(
                    (self.num_req_slots, ratio, self.head_dim),
                    float("-inf"),
                    dtype=torch.float32,
                    device=self.device,
                )
                self.comp_kv_states[src] = gaudirt.mark_static(kv_st)
                self.comp_score_states[src] = gaudirt.mark_static(sc_st)

    def clear_c4_req_states(self, req_pool_indices: Sequence[int]) -> None:
        if not self.comp_kv_states:
            return
        if isinstance(req_pool_indices, torch.Tensor):
            slots = [int(x) for x in req_pool_indices.detach().cpu().tolist()]
        else:
            slots = [int(x) for x in req_pool_indices]
        if not slots:
            return
        for src in self.comp_kv_states:
            kv_st = self.comp_kv_states[src]
            sc_st = self.comp_score_states[src]
            for s in slots:
                if 0 <= s < self.num_req_slots:
                    kv_st[s].zero_()
                    sc_st[s].fill_(float("-inf"))

    def clear_request_scoped_state(self, req_pool_idx: int) -> None:
        self.clear_c4_req_states([int(req_pool_idx)])

    def clear(self) -> None:
        for t in self.window_pools.values():
            t.zero_()
        for t in self.compressed_caches.values():
            t.zero_()
        for t in self.index_caches.values():
            t.zero_()
        for t in self.comp_kv_states.values():
            t.zero_()
        for t in self.comp_score_states.values():
            t.fill_(float("-inf"))

    def get_memory_size_bytes(self) -> int:
        total = 0
        for d in (
            self.window_pools,
            self.compressed_caches,
            self.index_caches,
            self.comp_kv_states,
            self.comp_score_states,
        ):
            for t in d.values():
                total += t.numel() * t.element_size()
        return total


class GaudiRTDSV4AttnBackend(AttentionBackend):
    """Zero-spill compressed sparse attention backend backed by GaudiRT parts/."""

    fuses_swa_kv_write = True

    def __init__(self, model_runner):
        self.model_runner = model_runner
        self.token_to_kv_pool = model_runner.token_to_kv_pool
        self.req_to_token_pool = model_runner.req_to_token_pool
        self.device = torch.device(model_runner.device)
        self.vocabulary = int(model_runner.model_config.vocab_size)
        self.hf_config = model_runner.model_config.hf_config
        self.compress_ratios = list(getattr(self.hf_config, "compress_ratios", []))
        self.kv_source_layer_ids = sorted(int(x) for x in getattr(self.hf_config, "kv_source_layer_ids", []))
        self.index_source_layer_ids = sorted(int(x) for x in getattr(self.hf_config, "index_source_layer_ids", []))
        self.index_topk = int(getattr(self.hf_config, "index_topk", 512))
        self.window_size = int(getattr(self.hf_config, "sliding_window", getattr(self.hf_config, "window_size", 128)))

        self._kv_source_of: dict[int, int] = {}
        self._index_source_of: dict[int, int] = {}
        for lid, r in enumerate(self.compress_ratios):
            if r > 0:
                kv_cands = [s for s in self.kv_source_layer_ids if s <= lid and self.compress_ratios[s] == r]
                idx_cands = [s for s in self.index_source_layer_ids if s <= lid and self.compress_ratios[s] == r]
                if kv_cands:
                    self._kv_source_of[lid] = kv_cands[-1]
                if idx_cands:
                    self._index_source_of[lid] = idx_cands[-1]
        self._last_consumer_of_idx_src: dict[int, int] = {}
        for lid, idx_src in self._index_source_of.items():
            self._last_consumer_of_idx_src[idx_src] = max(
                self._last_consumer_of_idx_src.get(idx_src, -1), lid
            )

        self.tail_forward_metadata = SimpleNamespace(late_layer_tail=None)
        self.forward_metadata = SimpleNamespace(late_layer_tail=None)
        self._seq_slot: Optional[torch.Tensor] = None
        self._first_pos: Optional[torch.Tensor] = None
        max_bucket = int(gaudirt.MAX_BUCKET_ROWS)
        self._arange_buf = torch.arange(max_bucket, dtype=torch.int32, device=self.device)
        self._idle_seq_slot_i64 = torch.full((max_bucket,), -1, dtype=torch.int64, device=self.device)
        self._idle_first_pos_i64 = torch.zeros((max_bucket,), dtype=torch.int64, device=self.device)
        self._idle_seq_slot_i32 = torch.full((max_bucket,), -1, dtype=torch.int32, device=self.device)
        self._idle_first_pos_i32 = torch.zeros((max_bucket,), dtype=torch.int32, device=self.device)
        self._bucket_meta_by_ratio: dict[int, torch.Tensor] = {
            1: torch.tensor([128], dtype=torch.int32, device="cpu"),
            2: torch.tensor([128], dtype=torch.int32, device="cpu"),
        }
        self._selections: dict[int, torch.Tensor] = {}
        self.last_token_indices: Optional[torch.Tensor] = None

    def _pool(self) -> GaudiRTDSV4TokenToKVPool:
        return self.model_runner.token_to_kv_pool

    def init_forward_metadata(self, forward_batch):
        mm_inputs = getattr(forward_batch, "mm_inputs", None)
        if mm_inputs is not None and not any(m is not None for m in mm_inputs):
            forward_batch.mm_inputs = None
        mode = forward_batch.forward_mode
        req_pool_indices = forward_batch.req_pool_indices
        bs = int(req_pool_indices.shape[0])
        num_tokens = (
            int(forward_batch.input_ids.shape[0])
            if forward_batch.input_ids is not None
            else int(forward_batch.positions.shape[0])
        )
        orig_mode = getattr(forward_batch, "_original_forward_mode", None)
        is_idle = mode.is_idle() or (orig_mode is not None and orig_mode.is_idle())
        orig_num = getattr(forward_batch, "_original_num_tokens", None)
        real_tokens = 0 if is_idle else (min(int(orig_num), num_tokens) if orig_num is not None else num_tokens)

        if mode.is_idle():
            if req_pool_indices.dtype == torch.int64:
                self._seq_slot = self._idle_seq_slot_i64[:num_tokens]
            else:
                self._seq_slot = self._idle_seq_slot_i32[:num_tokens]
            if forward_batch.positions.dtype == torch.int64:
                self._first_pos = self._idle_first_pos_i64[:num_tokens]
            else:
                self._first_pos = self._idle_first_pos_i32[:num_tokens]
            self.last_token_indices = self._arange_buf[:num_tokens]
            max_pos = 1
        elif mode.is_decode():
            seq_slot = (
                req_pool_indices
                if req_pool_indices.device == self.device
                else req_pool_indices.to(device=self.device, non_blocking=True)
            )
            pos = forward_batch.positions
            first_pos = pos if pos.device == self.device else pos.to(device=self.device, non_blocking=True)
            if int(seq_slot.shape[0]) < num_tokens:
                pad_n = num_tokens - int(seq_slot.shape[0])
                idle_ss = self._idle_seq_slot_i64 if seq_slot.dtype == torch.int64 else self._idle_seq_slot_i32
                seq_slot = torch.cat((seq_slot, idle_ss[:pad_n]), dim=0)
            elif real_tokens < num_tokens:
                seq_slot = seq_slot.clone()
                seq_slot[real_tokens:] = -1
            if int(first_pos.shape[0]) < num_tokens:
                pad_n = num_tokens - int(first_pos.shape[0])
                idle_fp = self._idle_first_pos_i64 if first_pos.dtype == torch.int64 else self._idle_first_pos_i32
                first_pos = torch.cat((first_pos, idle_fp[:pad_n]), dim=0)
            elif real_tokens < num_tokens:
                first_pos = first_pos.clone()
                first_pos[real_tokens:] = 0
            self._seq_slot = seq_slot
            self._first_pos = first_pos
            seq_lens_cpu = getattr(forward_batch, "seq_lens_cpu", None)
            if seq_lens_cpu is not None and len(seq_lens_cpu) > 0:
                max_pos = int(max(seq_lens_cpu))
            else:
                max_pos = int(pos.detach().cpu().max().item()) + 1 if num_tokens > 0 else 1
            self.last_token_indices = self._arange_buf[:num_tokens]
        elif mode.is_target_verify():
            req_cpu = req_pool_indices.detach().to(device="cpu", dtype=torch.int32)
            block = int(forward_batch.spec_info.draft_token_num)
            seq_slot_cpu = req_cpu.repeat_interleave(block)
            seq_lens_cpu = getattr(forward_batch, "seq_lens_cpu", None)
            if seq_lens_cpu is not None and len(seq_lens_cpu) > 0:
                starts = torch.tensor([int(x) for x in seq_lens_cpu], dtype=torch.int32)
                max_pos = int(max(seq_lens_cpu)) + block
            else:
                starts = torch.zeros((bs,), dtype=torch.int32)
                max_pos = num_tokens
            first_pos_cpu = starts.repeat_interleave(block)
            if real_tokens < num_tokens:
                seq_slot_cpu[real_tokens:] = -1
                first_pos_cpu[real_tokens:] = 0
            self._seq_slot = seq_slot_cpu.to(device=self.device, non_blocking=True)
            self._first_pos = first_pos_cpu.to(device=self.device, non_blocking=True)
            self.last_token_indices = self._arange_buf[:num_tokens]
        else:
            req_cpu = req_pool_indices.detach().to(device="cpu", dtype=torch.int32)
            lens_list = forward_batch.extend_seq_lens_cpu
            if lens_list is not None:
                lens = torch.tensor(lens_list, dtype=torch.int64)
            else:
                lens = forward_batch.extend_seq_lens.detach().to(device="cpu", dtype=torch.int64)
            bs_eff = int(lens.shape[0])
            req_eff = req_cpu[:bs_eff]
            prefix_list = getattr(forward_batch, "extend_prefix_lens_cpu", None)
            if prefix_list is not None:
                prefixes = [int(p) for p in prefix_list[:bs_eff]]
                if not is_idle:
                    for p, ln in zip(prefixes, lens.tolist()):
                        if p > 0 and ln > 1:
                            raise RuntimeError(
                                f"GaudiRT DSV4: multi-token chunked prefill with non-zero prefix "
                                f"(prefix={p}, len={ln}) is unsupported; set --chunked-prefill-size -1"
                            )
                first_pos_real = torch.repeat_interleave(
                    torch.tensor(prefixes, dtype=torch.int32), lens
                )
            else:
                first_pos_real = torch.zeros((int(lens.sum().item()),), dtype=torch.int32)
            seq_slot_real = torch.repeat_interleave(req_eff, lens)
            active_len = int(seq_slot_real.shape[0])
            seq_slot_cpu = torch.full((num_tokens,), -1, dtype=torch.int32)
            first_pos_cpu = torch.zeros((num_tokens,), dtype=torch.int32)
            copy_n = min(real_tokens, active_len)
            if copy_n > 0:
                seq_slot_cpu[:copy_n] = seq_slot_real[:copy_n]
                first_pos_cpu[:copy_n] = first_pos_real[:copy_n]
            seq_lens_cpu = getattr(forward_batch, "seq_lens_cpu", None)
            if seq_lens_cpu is not None and len(seq_lens_cpu) > 0:
                max_pos = int(max(seq_lens_cpu))
            else:
                max_pos = int(lens.max().item()) if bs_eff > 0 else 1
            ends = (torch.cumsum(lens, dim=0) - 1).clamp(0, max(0, num_tokens - 1))
            self._seq_slot = seq_slot_cpu.to(device=self.device, non_blocking=True)
            self._first_pos = first_pos_cpu.to(device=self.device, non_blocking=True)
            self.last_token_indices = ends.to(dtype=torch.int32, device=self.device, non_blocking=True)

        self.last_token_indices._gaudirt_validated_rows = num_tokens
        if forward_batch.input_ids is not None:
            if forward_batch.input_ids.device.type == "cpu" and forward_batch.input_ids.numel() > 0:
                lo = int(forward_batch.input_ids.min().item())
                hi = int(forward_batch.input_ids.max().item())
                if lo < 0 or hi >= self.vocabulary:
                    raise ValueError(
                        f"GaudiRT DSV4: token id out of range [{lo}, {hi}] for vocab {self.vocabulary}"
                    )
            forward_batch.input_ids._gaudirt_validated_vocab = self.vocabulary

        pool = self._pool()
        for r in (1, 2):
            need_blocks = max(1, (max_pos + r - 1) // r + 1)
            ib = min(pool.slot_capacity, _round_up_128(need_blocks))
            self._bucket_meta_by_ratio[r][0] = ib
        self._selections = {}

    def mark_capture_inputs(self):
        if self._seq_slot is not None:
            torch._dynamo.mark_dynamic(self._seq_slot, 0)
        if self._first_pos is not None:
            torch._dynamo.mark_dynamic(self._first_pos, 0)
        if self.last_token_indices is not None:
            torch._dynamo.mark_dynamic(self.last_token_indices, 0)
        pool = self._pool()
        for d in (
            pool.window_pools,
            pool.compressed_caches,
            pool.index_caches,
            pool.comp_kv_states,
            pool.comp_score_states,
        ):
            for t in d.values():
                gaudirt.mark_static(t)

    def store_cache(self, layer_id: int, swa_k: torch.Tensor, forward_batch) -> None:
        # Ring write is fused inside dsv4_sparse_attn (fuses_swa_kv_write=True).
        del layer_id, swa_k, forward_batch

    def forward_low_ratio_sources(
        self,
        *,
        layer,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch,
    ) -> None:
        del forward_batch
        pool = self._pool()
        lid = int(layer.layer_id)
        ratio = int(layer.compress_ratio)
        kv_src = self._kv_source_of[lid]
        bucket_meta = self._bucket_meta_by_ratio[ratio]

        idx = layer.indexer
        if idx is None:
            raise RuntimeError(f"GaudiRT DSV4: layer {lid} forward_low_ratio_sources without indexer")
        rope_pairs = getattr(layer, "_gaudirt_rope_pairs", None)
        rope_table = getattr(layer, "_gaudirt_rope_table", None)
        if rope_pairs is None or rope_table is None:
            from .dsv4_ops import build_rope_tables_from_freqs_cis

            rope_table, rope_pairs = build_rope_tables_from_freqs_cis(layer.freqs_cis, x.device)
            layer._gaudirt_rope_table = rope_table
            layer._gaudirt_rope_pairs = rope_pairs

        comp = layer.compressor
        if comp is not None:
            wkv_comp = comp.wkv.weight
            wgate_comp = comp.wgate.weight if ratio > 1 else None
            comp_norm = comp.norm.weight
            idx_wk = idx.wk.weight
            idx_k_norm = idx.k_norm.weight
            comp_cache = pool.compressed_caches[kv_src]
            comp_kv_st = pool.comp_kv_states.get(kv_src) if ratio > 1 else None
            comp_sc_st = pool.comp_score_states.get(kv_src) if ratio > 1 else None
            rtbl = rope_table
        else:
            wkv_comp = None
            wgate_comp = None
            comp_norm = None
            idx_wk = None
            idx_k_norm = None
            comp_cache = None
            comp_kv_st = None
            comp_sc_st = None
            rtbl = None

        sel = torch.ops.gaudirt.dsv4_key_source_select(
            x,
            q_lora,
            self._seq_slot,
            positions,
            self._first_pos,
            bucket_meta,
            wkv_comp,
            wgate_comp,
            comp_norm,
            idx_wk,
            idx_k_norm,
            idx.wq_b.weight,
            idx.weights_proj.weight,
            rtbl,
            rope_pairs,
            comp_cache,
            pool.index_caches[kv_src],
            comp_kv_st,
            comp_sc_st,
            ratio,
            int(idx.index_topk),
            int(pool.num_req_slots),
            int(pool.slot_capacity),
            float(layer.eps),
        )
        self._selections[lid] = sel

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer,
        forward_batch,
        compress_ratio: int = 0,
        attn_sink: Optional[torch.Tensor] = None,
        save_kv_cache: bool = True,
        **kwargs,
    ) -> torch.Tensor:
        del v, save_kv_cache, kwargs
        pool = self._pool()
        lid = int(layer.layer_id)
        pos = forward_batch.positions
        kv_2d = k if k.ndim == 2 else k.reshape(-1, k.shape[-1])
        sink = attn_sink
        if sink is None:
            sink = torch.zeros((q.shape[1],), dtype=torch.float32, device=q.device)
        elif sink.dtype != torch.float32:
            sink = sink.to(dtype=torch.float32)

        if compress_ratio > 0:
            kv_src = self._kv_source_of[lid]
            idx_src = self._index_source_of[lid]
            comp_cache = pool.compressed_caches[kv_src]
            if lid == self._last_consumer_of_idx_src.get(idx_src):
                selection = self._selections.pop(idx_src)
            else:
                selection = self._selections[idx_src]
        else:
            comp_cache = None
            selection = None

        return torch.ops.gaudirt.dsv4_sparse_attn(
            q,
            kv_2d,
            self._seq_slot,
            pos,
            self._first_pos,
            sink,
            pool.window_pools[lid],
            comp_cache,
            selection,
            int(pool.num_req_slots),
            int(pool.window_size),
            float(layer.scaling),
        )

    def get_cuda_graph_seq_len_fill_value(self):
        return 0
