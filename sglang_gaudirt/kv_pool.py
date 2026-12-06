"""SGLang MHA / MLA-as-MHA KV pools backed by GaudiRT's combined head-major storage."""

import torch
import gaudirt

from sglang.srt.mem_cache.memory_pool import (
    DSATokenToKVPool,
    MHATokenToKVPool,
    MLATokenToKVPool,
)


def _alloc_combined_head_major_kv(pool, head_num: int, head_dim: int):
    pool.kv_cache_layout = "gaudirt_head_major"
    pool.head_num = int(head_num)
    pool.head_dim = int(head_dim)
    pool.v_head_dim = int(head_dim)
    pool.k_scale_buffer = pool.v_scale_buffer = None
    pool.dq_k_buffer = pool.dq_v_buffer = None
    pool._combined_kv = gaudirt._C._allocate_paged_kv(
        pool.layer_num, pool.size + pool.page_size, pool.head_num, pool.head_dim
    )
    # The views preserve SGLang's [slot, head, dim] interface while their
    # backing storage is [layer, K/V, head, slot, dim].
    pool.k_buffer = [pool._combined_kv[i, 0].transpose(0, 1) for i in range(pool.layer_num)]
    pool.v_buffer = [pool._combined_kv[i, 1].transpose(0, 1) for i in range(pool.layer_num)]
    for tensor in (*pool.k_buffer, *pool.v_buffer):
        gaudirt.mark_static(tensor)
    pool.k_data_ptrs = torch.tensor(
        [t.data_ptr() for t in pool.k_buffer], dtype=torch.uint64, device=pool.device
    )
    pool.v_data_ptrs = torch.tensor(
        [t.data_ptr() for t in pool.v_buffer], dtype=torch.uint64, device=pool.device
    )
    pool._kv_buffer_descs = []


def _resolve_mla_mha_geometry(qk_rope_head_dim: int):
    from sglang.srt.runtime_context import get_parallel, process_model_config

    model_cfg = process_model_config()
    attn_tp = get_parallel().attn_tp_size
    head_num = model_cfg.get_num_attention_heads(attn_tp)
    qk_nope = int(getattr(model_cfg, "qk_nope_head_dim", 0))
    v_dim = int(getattr(model_cfg, "v_head_dim", qk_nope))
    qk_dim = qk_nope + int(qk_rope_head_dim)
    if qk_dim <= 0 or qk_dim != v_dim:
        raise ValueError(
            f"GaudiRT MLA-MHA KV pool requires matching qk_head_dim ({qk_dim}) and v_head_dim ({v_dim})"
        )
    return head_num, qk_dim


class GaudiRTMHATokenToKVPool(MHATokenToKVPool):
    def _create_buffers(self):
        if (self.is_quantized_kv_cache or self.post_capture_active or
                self.dtype != torch.bfloat16 or self.v_head_dim != self.head_dim or
                self.enable_custom_mem_pool):
            raise ValueError("GaudiRT requires an unquantized BF16 MHA pool")
        _alloc_combined_head_major_kv(self, self.head_num, self.head_dim)

    def get_kv_size_bytes(self):
        key_bytes = sum(t.numel() * t.element_size() for t in self.k_buffer)
        value_bytes = sum(t.numel() * t.element_size() for t in self.v_buffer)
        reserved_tail = self._combined_kv.untyped_storage().nbytes() - key_bytes - value_bytes
        return key_bytes + reserved_tail, value_bytes

    def _mha_buffers(self):
        from sglang.srt.mem_cache.device_pool_info import KVBufferLayout, KVBuffers

        return KVBuffers(
            k=tuple(self.k_buffer),
            v=tuple(self.v_buffer),
            k_data_ptrs=self.k_data_ptrs,
            v_data_ptrs=self.v_data_ptrs,
            layout=KVBufferLayout.NHD,
        )

    def _clear_buffers(self):
        super()._clear_buffers()
        self._combined_kv = None

    def _init_kv_copy_and_warmup(self):
        raise RuntimeError("GaudiRT KV slot moves are not implemented")

    def set_kv_buffer(self, *args, **kwargs):
        raise RuntimeError("GaudiRT KV writes must use paged attention")

    def move_kv_cache(self, *args, **kwargs):
        raise RuntimeError("GaudiRT KV slot moves are not implemented")

    def get_cpu_copy(self, *args, **kwargs):
        raise RuntimeError("GaudiRT KV offload is not implemented")

    def load_cpu_copy(self, *args, **kwargs):
        raise RuntimeError("GaudiRT KV offload is not implemented")

    def get_contiguous_buf_infos(self):
        raise RuntimeError("GaudiRT KV transfer is not implemented")


class GaudiRTMLAMHATokenToKVPool(MLATokenToKVPool):
    """MLA KV pool storing expanded BF16 K/V in GaudiRT head-major paged storage."""

    def _create_buffers(self):
        if self.dtype != torch.bfloat16:
            raise ValueError(f"GaudiRT MLA-MHA pool requires BF16 KV cache, got {self.dtype}")
        head_num, head_dim = _resolve_mla_mha_geometry(self.qk_rope_head_dim)
        _alloc_combined_head_major_kv(self, head_num, head_dim)
        # Keep MLATokenToKVPool.kv_buffer populated for base-class data_ptrs accounting.
        self.kv_buffer = self.k_buffer

    def get_key_buffer(self, layer_id: int):
        return self.k_buffer[layer_id - self.start_layer]

    def get_value_buffer(self, layer_id: int):
        return self.v_buffer[layer_id - self.start_layer]

    def get_kv_size_bytes(self):
        return self._combined_kv.untyped_storage().nbytes()

    def _clear_buffers(self):
        super()._clear_buffers()
        self.k_buffer = []
        self.v_buffer = []
        self._combined_kv = None

    def set_mla_kv_buffer(self, *args, **kwargs):
        raise RuntimeError("GaudiRT MLA-MHA KV writes must use paged attention")


class GaudiRTDSAMHATokenToKVPool(DSATokenToKVPool):
    """DSA+MLA KV pool backed by GaudiRT head-major BF16 paged storage (dense <= index_topk)."""

    def __init__(
        self,
        size: int,
        page_size: int,
        kv_lora_rank: int,
        dtype: torch.dtype,
        qk_rope_head_dim: int,
        layer_num: int,
        device: str,
        index_head_dim: int,
        enable_memory_saver: bool,
        kv_cache_dim: int,
        start_layer=None,
        end_layer=None,
        index_buf_size=None,
        index_kpool: int = 1,
        index_kpool_compress: bool = False,
        tail_extra_slots: int = 0,
        max_running_requests=None,
        skip_topk_layers=None,
        dcp_replicated: bool = False,
        **extra_kwargs,
    ):
        override_dim = (
            kv_cache_dim if kv_cache_dim != kv_lora_rank + qk_rope_head_dim else None
        )
        MLATokenToKVPool.__init__(
            self,
            size,
            page_size,
            dtype,
            kv_lora_rank,
            qk_rope_head_dim,
            layer_num,
            device,
            enable_memory_saver,
            start_layer,
            end_layer,
            use_dsa=True,
            override_kv_cache_dim=override_dim,
            dcp_replicated=dcp_replicated,
            **extra_kwargs,
        )
        self.index_head_dim = index_head_dim
        self.index_kpool = index_kpool
        self.index_kpool_compress = index_kpool_compress
        self.tail_extra_slots = tail_extra_slots
        self.index_page_size = self.page_size
        self.index_buf_size = index_buf_size if index_buf_size is not None else size
        self.skip_topk_layers = (
            list(skip_topk_layers) if skip_topk_layers is not None else [False] * layer_num
        )
        self.index_key_cache = None
        self._finalize_allocation_log(size)

    def _create_buffers(self):
        if self.dtype != torch.bfloat16:
            raise ValueError(f"GaudiRT DSA-MHA pool requires BF16 KV cache, got {self.dtype}")
        head_num, head_dim = _resolve_mla_mha_geometry(self.qk_rope_head_dim)
        _alloc_combined_head_major_kv(self, head_num, head_dim)
        self.kv_buffer = self.k_buffer

    def get_key_buffer(self, layer_id: int):
        return self.k_buffer[layer_id - self.start_layer]

    def get_value_buffer(self, layer_id: int):
        return self.v_buffer[layer_id - self.start_layer]

    def get_kv_size_bytes(self):
        return self._combined_kv.untyped_storage().nbytes()

    def _clear_buffers(self):
        MLATokenToKVPool._clear_buffers(self)
        self.k_buffer = []
        self.v_buffer = []
        self._combined_kv = None

    def set_mla_kv_buffer(self, *args, **kwargs):
        raise RuntimeError("GaudiRT DSA-MHA KV writes must use paged attention")
