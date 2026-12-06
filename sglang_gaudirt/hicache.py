"""GaudiRT L2 Host RAM HiCache allocator and coalesced DMA transfer backend."""

from __future__ import annotations

import torch

_HICACHE_REGISTERED = False


def _alloc_gaudirt_host_memory(
    dims,
    *,
    dtype,
    device,
    pin_memory=False,
    allocator=None,
    registration_granularity_bytes=None,
):
    """Allocate unpinned CPU host memory for GaudiRT L2 HiCache pools.

    GaudiRT's eager_copy streams H2D/D2H transfers between unpinned host tensors
    and HBM through its bounded PinnedHostPool staging arena, avoiding
    cudaHostRegister calls and supporting large (e.g. 60+ GiB) host RAM caches.
    """
    del pin_memory, registration_granularity_bytes
    if allocator is not None:
        return allocator.allocate(dims, dtype=dtype, device=device)
    return torch.empty(dims, dtype=dtype, device=device)


def _coalesce_runs(indices_cpu: torch.Tensor) -> list[tuple[int, int, int, int]]:
    """Group a 1D CPU index tensor into contiguous ``[d0, d1)`` device runs."""
    n = int(indices_cpu.numel())
    if n == 0:
        return []
    if n == 1:
        v = int(indices_cpu[0].item())
        return [(v, v + 1, 0, 1)]
    diffs = indices_cpu[1:] - indices_cpu[:-1]
    breaks = torch.nonzero(diffs != 1, as_tuple=False).flatten().tolist()
    vals = indices_cpu.tolist()
    runs: list[tuple[int, int, int, int]] = []
    pos = 0
    for brk in breaks:
        end = brk + 1
        d0 = int(vals[pos])
        runs.append((d0, d0 + (end - pos), pos, end))
        pos = end
    d0 = int(vals[pos])
    runs.append((d0, d0 + (n - pos), pos, n))
    return runs


def _host_layer_gather(
    host_buf: torch.Tensor,
    layout: str,
    layer_id: int,
    page_size: int,
    h_cpu: torch.Tensor,
) -> torch.Tensor:
    if layout == "layer_first":
        return host_buf[layer_id].index_select(0, h_cpu)
    if layout == "page_first":
        return host_buf[:, layer_id].index_select(0, h_cpu)
    if layout == "page_first_direct":
        if page_size == 1:
            return host_buf[:, layer_id, 0].index_select(0, h_cpu)
        pages = torch.div(h_cpu, page_size, rounding_mode="floor")
        offsets = h_cpu.remainder(page_size)
        return host_buf[:, layer_id][pages, offsets].contiguous()
    raise ValueError(f"GaudiRT HiCache: unsupported MHA host layout {layout!r}")


def _host_layer_scatter(
    host_buf: torch.Tensor,
    layout: str,
    layer_id: int,
    page_size: int,
    h_cpu: torch.Tensor,
    src_cpu: torch.Tensor,
) -> None:
    if layout == "layer_first":
        host_buf[layer_id].index_copy_(0, h_cpu, src_cpu)
        return
    if layout == "page_first":
        host_buf[:, layer_id].index_copy_(0, h_cpu, src_cpu)
        return
    if layout == "page_first_direct":
        if page_size == 1:
            host_buf[:, layer_id, 0].index_copy_(0, h_cpu, src_cpu)
            return
        pages = torch.div(h_cpu, page_size, rounding_mode="floor")
        offsets = h_cpu.remainder(page_size)
        host_buf[:, layer_id][pages, offsets] = src_cpu
        return
    raise ValueError(f"GaudiRT HiCache: unsupported MHA host layout {layout!r}")


def _is_head_major_view(dev_buf: torch.Tensor) -> bool:
    return (
        dev_buf.ndim == 3
        and not dev_buf.is_contiguous()
        and dev_buf.transpose(0, 1).is_contiguous()
    )


def _h2d_copy_kv_buffer(
    dev_buf: torch.Tensor,
    gathered_cpu: torch.Tensor,
    d_cpu: torch.Tensor,
    runs: list[tuple[int, int, int, int]],
) -> None:
    n = int(d_cpu.numel())
    fragmented = len(runs) > 64 and n < len(runs) * 16
    if _is_head_major_view(dev_buf):
        dev_hm = dev_buf.transpose(0, 1)  # [head_num, slots, head_dim], contiguous
        cpu_hm = gathered_cpu.transpose(0, 1).contiguous()
        num_heads = int(dev_hm.shape[0])
        if fragmented:
            d_dev = d_cpu.to(device=dev_buf.device, dtype=torch.int64, non_blocking=False)
            tmp_dev = cpu_hm.to(device=dev_buf.device, non_blocking=False)
            for h in range(num_heads):
                dev_hm[h].index_copy_(0, d_dev, tmp_dev[h])
            return
        for d0, d1, s0, s1 in runs:
            for h in range(num_heads):
                dev_hm[h, d0:d1].copy_(cpu_hm[h, s0:s1], non_blocking=False)
        return

    cpu_contig = gathered_cpu.contiguous()
    if fragmented:
        d_dev = d_cpu.to(device=dev_buf.device, dtype=torch.int64, non_blocking=False)
        tmp_dev = cpu_contig.to(device=dev_buf.device, non_blocking=False)
        dev_buf.index_copy_(0, d_dev, tmp_dev)
        return
    for d0, d1, s0, s1 in runs:
        dev_buf[d0:d1].copy_(cpu_contig[s0:s1], non_blocking=False)


def _d2h_copy_kv_buffer(
    dev_buf: torch.Tensor,
    d_cpu: torch.Tensor,
    runs: list[tuple[int, int, int, int]],
) -> torch.Tensor:
    n = int(d_cpu.numel())
    fragmented = len(runs) > 64 and n < len(runs) * 16
    if _is_head_major_view(dev_buf):
        dev_hm = dev_buf.transpose(0, 1)  # [head_num, slots, head_dim], contiguous
        num_heads = int(dev_hm.shape[0])
        head_dim = int(dev_hm.shape[2])
        if fragmented:
            d_dev = d_cpu.to(device=dev_buf.device, dtype=torch.int64, non_blocking=False)
            cpu_hm = torch.empty((num_heads, n, head_dim), dtype=dev_hm.dtype, device="cpu")
            for h in range(num_heads):
                gathered = torch.ops.gaudirt._index_select_validated(dev_hm[h], 0, d_dev)
                cpu_hm[h].copy_(gathered, non_blocking=False)
            return cpu_hm.transpose(0, 1).contiguous()
        cpu_hm = torch.empty((num_heads, n, head_dim), dtype=dev_hm.dtype, device="cpu")
        for d0, d1, s0, s1 in runs:
            for h in range(num_heads):
                cpu_hm[h, s0:s1].copy_(dev_hm[h, d0:d1], non_blocking=False)
        return cpu_hm.transpose(0, 1).contiguous()

    if fragmented:
        d_dev = d_cpu.to(device=dev_buf.device, dtype=torch.int64, non_blocking=False)
        gathered = torch.ops.gaudirt._index_select_validated(dev_buf, 0, d_dev)
        return gathered.to(device="cpu", non_blocking=False)
    cpu_out = torch.empty((n, *dev_buf.shape[1:]), dtype=dev_buf.dtype, device="cpu")
    for d0, d1, s0, s1 in runs:
        cpu_out[s0:s1].copy_(dev_buf[d0:d1], non_blocking=False)
    return cpu_out


def _to_cpu_i64(indices: torch.Tensor) -> torch.Tensor:
    if indices.device.type == "cpu" and indices.dtype == torch.int64:
        return indices
    return indices.detach().to(device="cpu", dtype=torch.int64, non_blocking=False)


def _mamba_host_slot(buf: torch.Tensor, layout: str, layer_id: int, slot: int) -> torch.Tensor:
    if layout in ("page_first", "page_first_direct"):
        return buf[slot, layer_id, 0]
    return buf[layer_id, slot]


# ------------------------------------------------------------------
# HookRegistry AROUND handlers (registered centrally in plugins.py)
# ------------------------------------------------------------------


def around_mha_host_dummy_page(original_fn, self):
    k_bufs = getattr(self, "device_k_buffers", ())
    if not k_bufs or k_bufs[0].device.type != "gaudirt":
        return original_fn(self)
    return torch.zeros(
        (2, self.layer_num, self.page_size, self.head_num, self.head_dim),
        dtype=self.dtype,
        device=self.device,
        pin_memory=False,
    ).flatten()


def around_mha_host_load(
    original_fn,
    self,
    device_pool,
    host_indices,
    device_indices,
    layer_id,
    io_backend,
    *,
    is_draft: bool = False,
):
    if self._transfer_device.type != "gaudirt":
        return original_fn(
            self,
            device_pool,
            host_indices,
            device_indices,
            layer_id,
            io_backend,
            is_draft=is_draft,
        )
    if not is_draft and not 0 <= layer_id < self.target_layer_num:
        return None
    if host_indices.numel() == 0:
        return None
    h_cpu = _to_cpu_i64(host_indices)
    d_cpu = _to_cpu_i64(device_indices)
    runs = _coalesce_runs(d_cpu)
    k_cpu = _host_layer_gather(self.k_buffer, self.layout, layer_id, self.page_size, h_cpu)
    v_cpu = _host_layer_gather(self.v_buffer, self.layout, layer_id, self.page_size, h_cpu)
    _h2d_copy_kv_buffer(self.device_k_buffers[layer_id], k_cpu, d_cpu, runs)
    _h2d_copy_kv_buffer(self.device_v_buffers[layer_id], v_cpu, d_cpu, runs)
    return None


def around_mha_host_backup(original_fn, self, device_pool, host_indices, device_indices, io_backend):
    if self._transfer_device.type != "gaudirt":
        return original_fn(self, device_pool, host_indices, device_indices, io_backend)
    if host_indices.numel() == 0:
        return None
    h_cpu = _to_cpu_i64(host_indices)
    d_cpu = _to_cpu_i64(device_indices)
    runs = _coalesce_runs(d_cpu)
    for layer_id in range(self.layer_num):
        k_cpu = _d2h_copy_kv_buffer(self.device_k_buffers[layer_id], d_cpu, runs)
        v_cpu = _d2h_copy_kv_buffer(self.device_v_buffers[layer_id], d_cpu, runs)
        _host_layer_scatter(self.k_buffer, self.layout, layer_id, self.page_size, h_cpu, k_cpu)
        _host_layer_scatter(self.v_buffer, self.layout, layer_id, self.page_size, h_cpu, v_cpu)
    return None


def around_mamba_host_dummy_page(original_fn, self):
    if self._buffer_device.type != "gaudirt":
        return original_fn(self)
    return torch.zeros(
        self.page_size * self.size_per_token,
        dtype=torch.uint8,
        device=self.device,
        pin_memory=False,
    )


def _mamba_device_layers(host_pool):
    temporal_layers = (
        host_pool.temporal_device_layers
        if getattr(host_pool, "mtp_draft_buffer_infos", None)
        else host_pool.buffer_info.temporal
    )
    conv_layers = (
        host_pool.conv_device_layers
        if getattr(host_pool, "mtp_draft_buffer_infos", None)
        else host_pool.buffer_info.conv
    )
    return temporal_layers, conv_layers


def around_mamba_host_load(
    original_fn,
    self,
    device_pool,
    host_indices,
    device_indices,
    layer_id,
    io_backend="kernel",
    *,
    is_draft: bool = False,
):
    if self._buffer_device.type != "gaudirt":
        return original_fn(
            self,
            device_pool,
            host_indices,
            device_indices,
            layer_id,
            io_backend=io_backend,
            is_draft=is_draft,
        )
    if host_indices.numel() == 0:
        return None
    if layer_id == 0:
        self._transfer_slot_states(host_indices, device_indices, to_device=True)
    h_list = _to_cpu_i64(host_indices).tolist()
    d_list = _to_cpu_i64(device_indices).tolist()
    temporal_layers, conv_layers = _mamba_device_layers(self)
    if self.temporal_state_elem_size > 0:
        dev_t = temporal_layers[layer_id]
        for h, d in zip(h_list, d_list):
            dev_t[d].copy_(
                _mamba_host_slot(self.temporal_buffer, self.layout, layer_id, h),
                non_blocking=False,
            )
    for conv_idx in range(len(self.conv_buffer)):
        dev_c = conv_layers[conv_idx][layer_id]
        host_c = self.conv_buffer[conv_idx]
        for h, d in zip(h_list, d_list):
            dev_c[d].copy_(
                _mamba_host_slot(host_c, self.layout, layer_id, h),
                non_blocking=False,
            )
    return None


def around_mamba_host_backup(
    original_fn, self, device_pool, host_indices, device_indices, io_backend="kernel"
):
    if self._buffer_device.type != "gaudirt":
        return original_fn(self, device_pool, host_indices, device_indices, io_backend=io_backend)
    if host_indices.numel() == 0:
        return None
    self._transfer_slot_states(host_indices, device_indices, to_device=False)
    h_list = _to_cpu_i64(host_indices).tolist()
    d_list = _to_cpu_i64(device_indices).tolist()
    temporal_layers, conv_layers = _mamba_device_layers(self)
    for layer_id in range(self.num_mamba_layers):
        if self.temporal_state_elem_size > 0:
            dev_t = temporal_layers[layer_id]
            for h, d in zip(h_list, d_list):
                _mamba_host_slot(self.temporal_buffer, self.layout, layer_id, h).copy_(
                    dev_t[d], non_blocking=False
                )
        for conv_idx in range(len(self.conv_buffer)):
            dev_c = conv_layers[conv_idx][layer_id]
            host_c = self.conv_buffer[conv_idx]
            for h, d in zip(h_list, d_list):
                _mamba_host_slot(host_c, self.layout, layer_id, h).copy_(
                    dev_c[d], non_blocking=False
                )
    return None


def register_hicache() -> None:
    """Register GaudiRT host memory allocator in SGLang's official ALLOC_MEMORY_FUNCS table."""
    global _HICACHE_REGISTERED
    if _HICACHE_REGISTERED:
        return
    from sglang.srt.mem_cache.pool_host.common import ALLOC_MEMORY_FUNCS

    ALLOC_MEMORY_FUNCS["gaudirt"] = _alloc_gaudirt_host_memory
    _HICACHE_REGISTERED = True
