"""Generic compressed + sliding-window sparse attention backend and KV pool for GaudiRT.

Backed purely by model-agnostic GaudiRT v1.2 primitives:
  - ``torch.ops.gaudirt.compressed_kv_select``
  - ``torch.ops.gaudirt.window_sparse_attn``
"""

from __future__ import annotations

import logging
from typing import Optional

import gaudirt
import torch

from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

logger = logging.getLogger(__name__)

_WORKSPACE_RESERVE_BYTES = 3584 * (1 << 20)  # Reserve 3.5 GiB for Synapse BucketProgram & runtime


def _next_pow2(n: int, minimum: int = 128) -> int:
    val = max(int(n), int(minimum))
    return 1 << (val - 1).bit_length()


def _align_down(value: int, align: int) -> int:
    return (value // align) * align


class GaudiRTCompressedKVPool(DeepSeekV4TokenToKVPool):
    """Static-bound GaudiRT KV pool for sliding-window + compressed sparse attention.

    Inherits from ``DeepSeekV4TokenToKVPool`` solely to satisfy SGLang 1.0's
    ``isinstance(..., DeepSeekV4TokenToKVPool)`` checks in ``KVCacheConfigurator``,
    ``HybridPoolAssembler``, and ``static_kv_storage`` without any upstream patches.
    """

    def __init__(
        self,
        *,
        max_num_reqs: int,
        num_req_slots: int,
        page_size: int,
        sliding_window: int,
        dtype: torch.dtype,
        head_dim: int,
        indexer_head_dim: int,
        layer_num: int,
        device: str,
        compression_ratios: list[int],
        kv_source_layers: list[int],
        start_layer: int = 0,
        end_layer: Optional[int] = None,
        max_context_len: int = 16384,
        requested_max_tokens: Optional[int] = None,
    ):
        # Intentionally bypass DeepSeekV4TokenToKVPool.__init__ (CUDA/HIP-only buffers)
        # and initialize the base KVCache contract directly.
        self.page_size = max(1, int(page_size))
        self.dtype = torch.bfloat16
        self.store_dtype = torch.bfloat16
        self.device = device
        self.layer_num = int(layer_num)
        self.start_layer = int(start_layer)
        self.end_layer = int(end_layer) if end_layer is not None else self.start_layer + self.layer_num
        self.head_dim = int(head_dim)
        self.indexer_head_dim = int(indexer_head_dim)
        self.compression_ratios = [int(r) for r in compression_ratios[: self.layer_num]]
        self.kv_source_layers = sorted(int(l) for l in kv_source_layers if self.start_layer <= int(l) < self.end_layer)

        # Compatibility flags read by SGLang 1.0 configurator / model code
        self._unified_kv = False
        self.uniform_fp8 = False
        self.needs_paged_swa_allocator = False
        self.request_window_memory = None
        self.swa_valid_from = None
        self.swa_req_ring_size = None
        self.swa_kv_pool = None
        self.c4_kv_pool = None
        self.c128_kv_pool = None
        self.c4_indexer_kv_pool = None
        self.kv_pools = {}
        self.index_pools = {}
        self.layer_transfer_counter = None
        self.enable_memory_saver = False

        # Reserve one dedicated scratch slot at the end for IDLE / DP-padded rows so
        # padding tokens can never clobber any active request's KV state.
        self.num_req_slots = int(num_req_slots)
        self.pad_slot = self.num_req_slots
        self.sequences = self.num_req_slots + 1
        self.window_size = _next_pow2(sliding_window, minimum=128)
        self.max_step_tokens = max(int(getattr(gaudirt, "MAX_BUCKET_ROWS", 2048)), 2048)

        # Size per-sequence compressed KV capacity from live free HBM budget.
        free_bytes, _total_bytes = gaudirt.mem_get_info()
        window_rows = self.sequences * self.window_size + self.max_step_tokens
        window_total_bytes = self.layer_num * window_rows * self.head_dim * 2

        pooled_state_bytes = 0
        for s in self.kv_source_layers:
            r = self.compression_ratios[s - self.start_layer]
            if r > 1:
                pooled_state_bytes += 2 * self.sequences * r * self.head_dim * 4

        avail_for_comp = max(0, int(free_bytes) - _WORKSPACE_RESERVE_BYTES - window_total_bytes - pooled_state_bytes)

        # Per context token across all KV source layers (BF16 comp_cache + BF16 index_cache)
        ratio_weight_sum = sum(
            1.0 / max(1, self.compression_ratios[s - self.start_layer])
            for s in self.kv_source_layers
        )
        bytes_per_ctx_token = int(
            self.sequences * ratio_weight_sum * (self.head_dim + self.indexer_head_dim) * 2
        )

        max_ctx = int(max_context_len)
        if requested_max_tokens is not None and requested_max_tokens > 0 and max_num_reqs > 0:
            max_ctx = min(max_ctx, max(2048, int(requested_max_tokens) // max(1, int(max_num_reqs)) * 2))
        if bytes_per_ctx_token > 0:
            budget_ctx = avail_for_comp // bytes_per_ctx_token
            max_ctx = min(max_ctx, max(512, budget_ctx))
        # Ensure slot_capacity = max_ctx // ratio is aligned to 128 for all ratios in {1, 2}.
        max_ctx = max(512, _align_down(max_ctx, 256))
        self.max_seq_len = max_ctx

        # Allocate static-bound GaudiRT device pools.
        self.window_pools: list[torch.Tensor] = []
        for _ in range(self.layer_num):
            buf = torch.zeros((window_rows, self.head_dim), dtype=torch.bfloat16, device=device)
            self.window_pools.append(gaudirt.mark_static(buf))

        self.slot_capacities: dict[int, int] = {}
        self.comp_caches: dict[int, torch.Tensor] = {}
        self.index_caches: dict[int, torch.Tensor] = {}
        self.comp_kv_states: dict[int, torch.Tensor] = {}
        self.comp_score_states: dict[int, torch.Tensor] = {}

        for s in self.kv_source_layers:
            r = max(1, self.compression_ratios[s - self.start_layer])
            slot_cap = max(128, _align_down(max_ctx // r, 128))
            self.slot_capacities[s] = slot_cap
            rows = self.sequences * slot_cap
            c_buf = torch.zeros((rows, self.head_dim), dtype=torch.bfloat16, device=device)
            i_buf = torch.zeros((rows, self.indexer_head_dim), dtype=torch.bfloat16, device=device)
            self.comp_caches[s] = gaudirt.mark_static(c_buf)
            self.index_caches[s] = gaudirt.mark_static(i_buf)
            if r > 1:
                kv_st = torch.zeros((self.sequences, r, self.head_dim), dtype=torch.float32, device=device)
                sc_st = torch.zeros((self.sequences, r, self.head_dim), dtype=torch.float32, device=device)
                self.comp_kv_states[s] = gaudirt.mark_static(kv_st)
                self.comp_score_states[s] = gaudirt.mark_static(sc_st)

        # Report logical token capacity to SGLang's PagedTokenToKVPoolAllocator.
        logical_tokens = max(self.page_size, _align_down(max(1, int(max_num_reqs)) * max_ctx, self.page_size))
        self.size = logical_tokens
        self.swa_size = logical_tokens
        self.c4_size = 0
        self.c128_size = 0

        total_kv_gib = (
            window_total_bytes
            + pooled_state_bytes
            + sum(
                (self.comp_caches[s].numel() + self.index_caches[s].numel()) * 2
                for s in self.kv_source_layers
            )
        ) / (1 << 30)
        logger.info(
            "GaudiRTCompressedKVPool allocated %.2f GiB (sequences=%d, window=%d, "
            "max_seq_len=%d, kv_sources=%s, slot_caps=%s, logical_tokens=%d)",
            total_kv_gib,
            self.sequences,
            self.window_size,
            self.max_seq_len,
            self.kv_source_layers,
            self.slot_capacities,
            self.size,
        )

    def clear(self):
        for buf in self.window_pools:
            buf.zero_()
        for buf in self.comp_caches.values():
            buf.zero_()
        for buf in self.index_caches.values():
            buf.zero_()
        for buf in self.comp_kv_states.values():
            buf.zero_()
        for buf in self.comp_score_states.values():
            buf.zero_()

    def swa_layer_ids(self) -> list[int]:
        return list(range(self.start_layer, self.end_layer))

    def extra_host_regions(self):
        return []

    def get_key_buffer(self, layer_id: int) -> torch.Tensor:
        return self.window_pools[layer_id - self.start_layer]

    def get_value_buffer(self, layer_id: int) -> torch.Tensor:
        return self.window_pools[layer_id - self.start_layer]

    def get_kv_buffer(self, layer_id: int):
        buf = self.window_pools[layer_id - self.start_layer]
        return buf, buf


class GaudiRTCompressedAttnBackend(AttentionBackend):
    """GaudiRT attention backend for sliding-window + compressed sparse attention."""

    def __init__(self, model_runner):
        super().__init__()
        self.model_runner = model_runner
        self.device = model_runner.device
        self.kv_pool: GaudiRTCompressedKVPool = model_runner.token_to_kv_pool
        self.vocabulary = int(model_runner.model_config.vocab_size)

        hf_cfg = model_runner.model_config.hf_config
        num_layers = int(getattr(hf_cfg, "num_hidden_layers", self.kv_pool.layer_num))
        kv_sources = sorted(int(x) for x in getattr(hf_cfg, "kv_source_layer_ids", ()))
        idx_sources = sorted(int(x) for x in getattr(hf_cfg, "index_source_layer_ids", ()))
        ratios = list(getattr(hf_cfg, "compress_ratios", [0] * num_layers))

        self._kv_source_for_layer: dict[int, int] = {}
        self._idx_source_for_layer: dict[int, int] = {}
        cur_kv = -1
        cur_idx = -1
        kv_set = set(kv_sources)
        idx_set = set(idx_sources)
        for lid in range(num_layers):
            if lid in kv_set:
                cur_kv = lid
            if lid in idx_set:
                cur_idx = lid
            if ratios[lid] in (1, 2):
                self._kv_source_for_layer[lid] = cur_kv
                self._idx_source_for_layer[lid] = cur_idx

        # Step-scoped dynamic tensors & host metadata
        self.forward_metadata = None
        self.last_token_indices: Optional[torch.Tensor] = None
        self._seq_slot: Optional[torch.Tensor] = None
        self._positions: Optional[torch.Tensor] = None
        self._first_pos: Optional[torch.Tensor] = None
        self._bucket_meta_by_ratio: dict[int, torch.Tensor] = {
            1: torch.tensor([128, 0], dtype=torch.int32),
            2: torch.tensor([128, 0], dtype=torch.int32),
        }
        self._active_selections: dict[int, torch.Tensor] = {}

    def get_cuda_graph_seq_len_fill_value(self) -> int:
        return 1

    def mark_capture_inputs(self) -> None:
        """Mark step-varying per-token attention metadata tensors as dim-0 dynamic."""
        for tensor in (self._seq_slot, self._positions, self._first_pos, self.last_token_indices):
            if isinstance(tensor, torch.Tensor) and tensor.ndim >= 1:
                torch._dynamo.mark_dynamic(tensor, 0)

    def init_forward_metadata(self, forward_batch: ForwardBatch) -> None:
        pool = self.kv_pool
        pad_slot = pool.pad_slot
        mode = forward_batch.forward_mode
        orig_mode = getattr(forward_batch, "_original_forward_mode", None)
        is_idle = mode.is_idle() or (orig_mode is not None and orig_mode.is_idle())
        total_tokens = int(forward_batch.input_ids.shape[0])
        if forward_batch.input_ids is not None:
            forward_batch.input_ids._gaudirt_validated_vocab = self.vocabulary
        self._active_selections.clear()
        self.last_token_indices = None

        if total_tokens == 0 or is_idle:
            t = max(1, total_tokens)
            self._seq_slot = torch.full((t,), pad_slot, dtype=torch.int32, device=self.device)
            self._positions = torch.zeros((t,), dtype=torch.int32, device=self.device)
            self._first_pos = torch.zeros((t,), dtype=torch.int32, device=self.device)
            if mode.is_extend():
                self.last_token_indices = torch.zeros((1,), dtype=torch.int64, device=self.device)
                self.last_token_indices._gaudirt_validated_rows = t
            self._bucket_meta_by_ratio = {
                1: torch.tensor([128, 0], dtype=torch.int32),
                2: torch.tensor([128, 0], dtype=torch.int32),
            }
            return

        if mode.is_decode():
            req_slots_cpu = forward_batch.req_pool_indices.detach().to("cpu", dtype=torch.int32)
            pos_cpu = forward_batch.positions.detach().to("cpu", dtype=torch.int32)
            bs = int(req_slots_cpu.shape[0])
            seq_slot_cpu = torch.full((total_tokens,), pad_slot, dtype=torch.int32)
            positions_cpu = torch.zeros((total_tokens,), dtype=torch.int32)
            first_pos_cpu = torch.zeros((total_tokens,), dtype=torch.int32)

            active_bs = min(bs, total_tokens)
            if active_bs > 0:
                slots = req_slots_cpu[:active_bs]
                out_loc = forward_batch.out_cache_loc
                if out_loc is not None:
                    out_loc_cpu = out_loc[:active_bs].detach().to("cpu")
                    slots = torch.where(out_loc_cpu == 0, pad_slot, slots)
                seq_slot_cpu[:active_bs] = slots
                p = pos_cpu[:active_bs].clamp(min=0)
                positions_cpu[:active_bs] = p
                first_pos_cpu[:active_bs] = p
                max_pos = int(p.max().item()) + 1
            else:
                max_pos = 1

            self._seq_slot = seq_slot_cpu.to(device=self.device, non_blocking=True)
            self._positions = positions_cpu.to(device=self.device, non_blocking=True)
            self._first_pos = first_pos_cpu.to(device=self.device, non_blocking=True)
        else:
            # EXTEND (prefill / chunked prefill)
            req_slots_cpu = forward_batch.req_pool_indices.detach().to("cpu", dtype=torch.int32).tolist()
            ext_lens = forward_batch.extend_seq_lens_cpu
            if ext_lens is None:
                ext_lens = forward_batch.extend_seq_lens.detach().to("cpu").tolist()
            pref_lens = forward_batch.extend_prefix_lens_cpu
            if pref_lens is None:
                pref_lens = (
                    forward_batch.extend_prefix_lens.detach().to("cpu").tolist()
                    if forward_batch.extend_prefix_lens is not None
                    else [0] * len(ext_lens)
                )

            seq_slot_cpu = torch.full((total_tokens,), pad_slot, dtype=torch.int32)
            positions_cpu = torch.zeros((total_tokens,), dtype=torch.int32)
            first_pos_cpu = torch.zeros((total_tokens,), dtype=torch.int32)
            last_idx_list: list[int] = []
            offset = 0
            max_pos = 1
            for slot, length, prefix in zip(req_slots_cpu, ext_lens, pref_lens):
                length_i = int(length)
                prefix_i = int(prefix)
                if length_i <= 0:
                    last_idx_list.append(max(0, offset - 1))
                    continue
                end = min(offset + length_i, total_tokens)
                n_write = end - offset
                if n_write > 0:
                    seq_slot_cpu[offset:end] = int(slot)
                    positions_cpu[offset:end] = torch.arange(
                        prefix_i, prefix_i + n_write, dtype=torch.int32
                    )
                    first_pos_cpu[offset:end] = prefix_i
                    max_pos = max(max_pos, prefix_i + n_write)
                last_idx_list.append(max(0, end - 1))
                offset = end

            self._seq_slot = seq_slot_cpu.to(device=self.device, non_blocking=True)
            self._positions = positions_cpu.to(device=self.device, non_blocking=True)
            self._first_pos = first_pos_cpu.to(device=self.device, non_blocking=True)
            if last_idx_list:
                self.last_token_indices = torch.tensor(
                    last_idx_list, dtype=torch.int64, device=self.device
                )
                self.last_token_indices._gaudirt_validated_rows = total_tokens

        # Host scalar metadata [index_bucket, 0] selects the smallest power-of-2 (>= 128)
        # index bucket covering max_pos, clamped to the pool's per-ratio slot capacity.
        max_cap_r1 = max(
            (pool.slot_capacities[s] for s in pool.kv_source_layers
             if pool.compression_ratios[s - pool.start_layer] == 1),
            default=128,
        )
        max_cap_r2 = max(
            (pool.slot_capacities[s] for s in pool.kv_source_layers
             if pool.compression_ratios[s - pool.start_layer] == 2),
            default=128,
        )
        ib_r1 = min(max_cap_r1, _next_pow2(max(1, max_pos), minimum=128))
        ib_r2 = min(max_cap_r2, _next_pow2(max(1, (max_pos + 1) // 2), minimum=128))
        self._bucket_meta_by_ratio = {
            1: torch.tensor([ib_r1, 0], dtype=torch.int32),
            2: torch.tensor([ib_r2, 0], dtype=torch.int32),
        }

    def forward_low_ratio_sources(
        self,
        *,
        layer,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> None:
        del positions, forward_batch
        lid = int(layer.layer_id)
        ratio = int(layer.compress_ratio)
        kv_src = self._kv_source_for_layer[lid]
        pool = self.kv_pool
        slot_cap = pool.slot_capacities[kv_src]
        indexer = layer.indexer
        compressor = layer.compressor

        if indexer is None:
            return

        idx_wq = indexer.wq_b.weight
        idx_wproj = indexer.weights_proj.weight
        rope_pairs = layer._gaudirt_rope_pairs
        index_cache = pool.index_caches[kv_src]

        if compressor is not None:
            if getattr(compressor, "use_fused_gate", False):
                wkv_comp = compressor._gaudirt_wkv
                wgate_comp = compressor._gaudirt_wgate
            else:
                wkv_comp = compressor.wkv.weight
                wgate_comp = compressor.wgate.weight if ratio > 1 else None
            comp_norm = compressor.norm.weight
            idx_wk = indexer.wk.weight
            idx_k_norm = indexer.k_norm.weight
            rope_table = layer._gaudirt_rope_table
            comp_cache = pool.comp_caches[kv_src]
            comp_kv_state = pool.comp_kv_states.get(kv_src) if ratio > 1 else None
            comp_score_state = pool.comp_score_states.get(kv_src) if ratio > 1 else None
        else:
            wkv_comp = None
            wgate_comp = None
            comp_norm = None
            idx_wk = None
            idx_k_norm = None
            rope_table = None
            comp_cache = None
            comp_kv_state = None
            comp_score_state = None

        sel = torch.ops.gaudirt.compressed_kv_select(
            x,
            q_lora,
            self._seq_slot,
            self._positions,
            self._first_pos,
            self._bucket_meta_by_ratio[ratio],
            wkv_comp,
            wgate_comp,
            comp_norm,
            idx_wk,
            idx_k_norm,
            idx_wq,
            idx_wproj,
            rope_table,
            rope_pairs,
            comp_cache,
            index_cache,
            comp_kv_state,
            comp_score_state,
            ratio,
            int(indexer.index_topk),
            int(pool.sequences),
            int(slot_cap),
            float(layer.eps),
        )
        self._active_selections[lid] = sel

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        compress_ratio: int = 0,
        attn_sink: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        del v, forward_batch, save_kv_cache, kwargs
        lid = int(layer.layer_id)
        pool = self.kv_pool
        comp_cache = None
        selection = None
        if int(compress_ratio) in (1, 2):
            kv_src = self._kv_source_for_layer[lid]
            idx_src = self._idx_source_for_layer[lid]
            comp_cache = pool.comp_caches[kv_src]
            selection = self._active_selections[idx_src]
        return torch.ops.gaudirt.window_sparse_attn(
            q,
            k,
            self._seq_slot,
            self._positions,
            self._first_pos,
            attn_sink,
            pool.window_pools[lid - pool.start_layer],
            comp_cache,
            selection,
            int(pool.sequences),
            int(pool.window_size),
            float(layer.scaling),
        )

    def forward_extend(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
        return self.forward(q, k, v, layer, forward_batch, save_kv_cache=save_kv_cache, **kwargs)

    def forward_decode(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
        return self.forward(q, k, v, layer, forward_batch, save_kv_cache=save_kv_cache, **kwargs)
