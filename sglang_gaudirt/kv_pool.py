# SPDX-License-Identifier: Apache-2.0
"""Gaudi2 HND KV cache pool and zero-Triton paged KV pool allocator."""

from __future__ import annotations

from typing import Optional

import torch

from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, unwrap_write_loc
from sglang.srt.mem_cache.utils import get_num_new_pages


class GaudiMHATokenToKVPool(MHATokenToKVPool):
    """Paged HND KV cache pool `[num_pages, H_kv, page_size, D]` backed by `torch.ops.gaudi.kv_store_inplace_`."""

    def __init__(
        self,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        head_num: int,
        head_dim: int,
        layer_num: int,
        device: str,
        enable_memory_saver: bool = False,
        v_head_dim: Optional[int] = None,
        swa_head_num: Optional[int] = None,
        swa_head_dim: Optional[int] = None,
        swa_v_head_dim: Optional[int] = None,
        start_layer: Optional[int] = None,
        end_layer: Optional[int] = None,
        enable_alt_stream: bool = False,
        enable_kv_cache_copy: bool = False,
        kv_cache_layout: Optional[str] = None,
        quant_method=None,
        post_capture_active: bool = False,
        **kwargs,
    ):
        # Round size up to a multiple of page_size so (size + page_size) is exact.
        aligned_size = ((int(size) + int(page_size) - 1) // int(page_size)) * int(
            page_size
        )
        # Always allocate HND [num_pages, H_kv, page_size, D] matching GaudiRT natively.
        super().__init__(
            size=aligned_size,
            page_size=page_size,
            dtype=dtype,
            head_num=head_num,
            head_dim=head_dim,
            layer_num=layer_num,
            device=device,
            enable_memory_saver=enable_memory_saver,
            v_head_dim=v_head_dim,
            swa_head_num=swa_head_num,
            swa_head_dim=swa_head_dim,
            swa_v_head_dim=swa_v_head_dim,
            start_layer=start_layer,
            end_layer=end_layer,
            enable_alt_stream=False,
            enable_kv_cache_copy=False,
            kv_cache_layout=None,
            quant_method=quant_method,
            post_capture_active=post_capture_active,
        )

    def _kv_buffer_shapes(self):
        # Force HND regardless of SGLANG_USE_HND_KVCACHE env var.
        total_slots = self.size + self.page_size
        assert total_slots % self.page_size == 0
        self.use_hnd = True
        self.num_pages = total_slots // self.page_size
        self.kv_cache_layout = "hnd"
        return (
            (self.num_pages, self.head_num, self.page_size, self.head_dim),
            (self.num_pages, self.head_num, self.page_size, self.v_head_dim),
        )

    def set_kv_buffer(
        self,
        layer,
        loc_info,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        k_scale: Optional[float] = None,
        v_scale: Optional[float] = None,
        layer_id_override: Optional[int] = None,
        dcp_kv_mask: Optional[torch.Tensor] = None,
    ) -> None:
        if dcp_kv_mask is not None:
            raise NotImplementedError(
                "GaudiMHATokenToKVPool: dcp_kv_mask is not supported"
            )
        loc, _, _ = unwrap_write_loc(loc_info)
        layer_id = (
            layer_id_override if layer_id_override is not None else layer.layer_id
        )
        local_idx = layer_id - self.start_layer
        k_buf = self.k_buffer[local_idx]
        v_buf = self.v_buffer[local_idx]

        # Normalize K/V to [T, H_kv, D] BF16 (preserve zero-copy 3D token-strided views).
        if cache_k.dim() == 2:
            if cache_k.is_contiguous() or int(cache_k.shape[1]) <= 1 or cache_k.stride(1) == 1:
                cache_k = cache_k.view(-1, self.head_num, self.head_dim)
            else:
                cache_k = cache_k.contiguous().view(-1, self.head_num, self.head_dim)
        if cache_v.dim() == 2:
            if cache_v.is_contiguous() or int(cache_v.shape[1]) <= 1 or cache_v.stride(1) == 1:
                cache_v = cache_v.view(-1, self.head_num, self.v_head_dim)
            else:
                cache_v = cache_v.contiguous().view(-1, self.head_num, self.v_head_dim)
        if cache_k.dtype != k_buf.dtype:
            cache_k = cache_k.to(k_buf.dtype)
        if cache_v.dtype != v_buf.dtype:
            cache_v = cache_v.to(v_buf.dtype)

        def _ensure_3d_tok_strided(t: torch.Tensor) -> torch.Tensor:
            if t.is_contiguous():
                return t
            if t.dim() == 3:
                T, H, D = int(t.shape[0]), int(t.shape[1]), int(t.shape[2])
                if (D <= 1 or t.stride(2) == 1) and (H <= 1 or t.stride(1) == D) and (T <= 1 or t.stride(0) >= H * D):
                    return t
            return t.contiguous()

        cache_k = _ensure_3d_tok_strided(cache_k)
        cache_v = _ensure_3d_tok_strided(cache_v)

        slots_i32 = loc if loc.dtype == torch.int32 else loc.to(torch.int32)
        if not slots_i32.is_contiguous():
            slots_i32 = slots_i32.contiguous()

        torch.ops.gaudi.kv_store_inplace_(
            cache_k, cache_v, slots_i32, k_buf, v_buf, "hnd", True
        )

    def move_kv_cache(self, tgt_loc: torch.Tensor, src_loc: torch.Tensor) -> None:
        """Relocate KV slots in HND layout using pure PyTorch ops (zero Triton)."""
        if src_loc.numel() == 0:
            return
        ps = self.page_size
        src_p = src_loc // ps
        src_o = src_loc % ps
        tgt_p = tgt_loc // ps
        tgt_o = tgt_loc % ps
        for layer_idx in range(self.layer_num):
            kb = self.k_buffer[layer_idx]
            vb = self.v_buffer[layer_idx]
            # [num_pages, H, ps, D] -> permute(0, 2, 1, 3) isn't needed: index per head cleanly
            for h in range(self.head_num):
                kb[tgt_p, h, tgt_o] = kb[src_p, h, src_o]
                vb[tgt_p, h, tgt_o] = vb[src_p, h, src_o]


class GaudiPagedTokenToKVPoolAllocator(PagedTokenToKVPoolAllocator):
    """Paged KV allocator using pure device PyTorch ops (zero Triton kernels)."""

    def alloc_extend(
        self,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
        extend_num_tokens: int,
        num_new_pages: Optional[int] = None,
    ) -> Optional[torch.Tensor]:
        bs = len(prefix_lens_cpu)
        page_size = self.page_size

        if num_new_pages is None:
            num_new_pages = get_num_new_pages(
                seq_lens=seq_lens_cpu,
                page_size=page_size,
                prefix_lens=prefix_lens_cpu,
            )

        if self.need_sort and (
            num_new_pages > len(self.free_pages)
            or extend_num_tokens // page_size + bs + 1 > len(self.free_pages)
        ):
            self.merge_and_sort_free()

        if num_new_pages > len(self.free_pages):
            return None

        out_indices = torch.empty(
            (extend_num_tokens,), dtype=torch.int64, device=self.device
        )
        if extend_num_tokens == 0:
            return out_indices

        # Compute exact per-request page/token segments on CPU (zero device sync!)
        # and write directly into `out_indices` using vectorized device ops.
        pre_list = prefix_lens_cpu.tolist()
        seq_list = seq_lens_cpu.tolist()
        pos_in_page = torch.arange(page_size, device=self.device, dtype=torch.int64)

        out_off = 0
        page_off = 0
        for i in range(bs):
            pre = int(pre_list[i])
            seq = int(seq_list[i])
            if seq <= pre:
                continue

            # Part 1: fill remaining slots of the last partially-filled page.
            pre_aligned = ((pre + page_size - 1) // page_size) * page_size
            num1 = min(seq, pre_aligned) - pre
            if num1 > 0:
                out_indices[out_off : out_off + num1] = (
                    last_loc[i] + 1 + pos_in_page[:num1]
                )
                out_off += num1

            if pre + num1 >= seq:
                continue

            # Part 2: allocate whole new pages.
            full_pages = (seq // page_size) - (pre_aligned // page_size)
            if full_pages > 0:
                pages = self.free_pages[page_off : page_off + full_pages]
                num2 = full_pages * page_size
                out_indices[out_off : out_off + num2] = (
                    pages.unsqueeze(1) * page_size + pos_in_page.unsqueeze(0)
                ).reshape(-1)
                out_off += num2
                page_off += full_pages

            # Part 3: allocate trailing partial new page.
            num3 = seq - (seq // page_size) * page_size
            if num3 > 0:
                tail_page = self.free_pages[page_off]
                out_indices[out_off : out_off + num3] = (
                    tail_page * page_size + pos_in_page[:num3]
                )
                out_off += num3
                page_off += 1

        self.free_pages = self.free_pages[num_new_pages:]
        return out_indices

    def alloc_decode(
        self,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        bs = len(seq_lens_cpu)
        page_size = self.page_size

        num_new_pages = get_num_new_pages(
            seq_lens=seq_lens_cpu,
            page_size=page_size,
            decode=True,
        )
        if self.need_sort and (num_new_pages > len(self.free_pages) or bs > len(self.free_pages)):
            self.merge_and_sort_free()
        if num_new_pages > len(self.free_pages):
            return None

        if bs == 0:
            return torch.empty((0,), dtype=torch.int64, device=self.device)

        # Common fast path (63/64 decode steps at page_size=64): zero new pages needed.
        if num_new_pages == 0:
            return last_loc + 1

        # Fully vectorized on-device decode slot assignment (zero host sync, zero Triton):
        # A request needs a new page iff (seq_len - 1) % page_size == 0.
        need_new_mask = ((seq_lens - 1) % page_size) == 0

        new_page_pos = torch.cumsum(need_new_mask.to(torch.int32), dim=0) - 1
        safe_pos = new_page_pos.clamp(min=0)
        new_locs = self.free_pages[safe_pos] * page_size
        out_indices = torch.where(need_new_mask, new_locs, last_loc + 1)

        self.free_pages = self.free_pages[num_new_pages:]
        return out_indices
