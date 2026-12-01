"""GaudiRT OOT HiCache (L2 Host RAM) memory allocation and bulk DMA transfer backend."""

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

    GaudiRT's eager_copy automatically streams H2D/D2H transfers between
    unpinned host tensors and HBM through its bounded PinnedHostPool staging
    arena, avoiding cudaHostRegister calls and allowing arbitrarily large
    (e.g. 60+ GB) host RAM caches.
    """
    del pin_memory, registration_granularity_bytes
    if allocator is not None:
        return allocator.allocate(dims, dtype=dtype, device=device)
    return torch.empty(dims, dtype=dtype, device=device)


def _coalesce_runs(indices_cpu: torch.Tensor) -> list[tuple[int, int, int, int]]:
    """Group a 1D CPU index tensor into contiguous [d0, d1) device runs.

    Returns a list of ``(d_start, d_end, pos_start, pos_end)`` tuples where
    ``indices_cpu[pos_start:pos_end] == range(d_start, d_end)``.
    """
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


def _install_mha_host_pool_hooks() -> None:
    from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost

    orig_load = MHATokenToKVPoolHost.load_to_device_per_layer
    if getattr(orig_load, "_gaudirt_oot", False):
        return
    orig_backup = MHATokenToKVPoolHost.backup_from_device_all_layer
    orig_dummy = MHATokenToKVPoolHost.get_dummy_flat_data_page

    def _gaudirt_mha_dummy_page(self):
        k_bufs = getattr(self, "device_k_buffers", ())
        if not k_bufs or k_bufs[0].device.type != "gaudirt":
            return orig_dummy(self)
        return torch.zeros(
            (2, self.layer_num, self.page_size, self.head_num, self.head_dim),
            dtype=self.dtype,
            device=self.device,
            pin_memory=False,
        ).flatten()

    def _gaudirt_mha_load_per_layer(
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
            return orig_load(
                self,
                device_pool,
                host_indices,
                device_indices,
                layer_id,
                io_backend,
                is_draft=is_draft,
            )
        if not is_draft and not 0 <= layer_id < self.target_layer_num:
            return
        if host_indices.numel() == 0:
            return
        h_cpu = _to_cpu_i64(host_indices)
        d_cpu = _to_cpu_i64(device_indices)
        runs = _coalesce_runs(d_cpu)
        k_cpu = _host_layer_gather(self.k_buffer, self.layout, layer_id, self.page_size, h_cpu)
        v_cpu = _host_layer_gather(self.v_buffer, self.layout, layer_id, self.page_size, h_cpu)
        _h2d_copy_kv_buffer(self.device_k_buffers[layer_id], k_cpu, d_cpu, runs)
        _h2d_copy_kv_buffer(self.device_v_buffers[layer_id], v_cpu, d_cpu, runs)

    def _gaudirt_mha_backup_all_layer(
        self, device_pool, host_indices, device_indices, io_backend
    ):
        if self._transfer_device.type != "gaudirt":
            return orig_backup(self, device_pool, host_indices, device_indices, io_backend)
        if host_indices.numel() == 0:
            return
        h_cpu = _to_cpu_i64(host_indices)
        d_cpu = _to_cpu_i64(device_indices)
        runs = _coalesce_runs(d_cpu)
        for layer_id in range(self.layer_num):
            k_cpu = _d2h_copy_kv_buffer(self.device_k_buffers[layer_id], d_cpu, runs)
            v_cpu = _d2h_copy_kv_buffer(self.device_v_buffers[layer_id], d_cpu, runs)
            _host_layer_scatter(self.k_buffer, self.layout, layer_id, self.page_size, h_cpu, k_cpu)
            _host_layer_scatter(self.v_buffer, self.layout, layer_id, self.page_size, h_cpu, v_cpu)

    _gaudirt_mha_load_per_layer._gaudirt_oot = True
    _gaudirt_mha_backup_all_layer._gaudirt_oot = True
    _gaudirt_mha_dummy_page._gaudirt_oot = True
    MHATokenToKVPoolHost.load_to_device_per_layer = _gaudirt_mha_load_per_layer
    MHATokenToKVPoolHost.backup_from_device_all_layer = _gaudirt_mha_backup_all_layer
    MHATokenToKVPoolHost.get_dummy_flat_data_page = _gaudirt_mha_dummy_page


def _mamba_host_slot(buf: torch.Tensor, layout: str, layer_id: int, slot: int) -> torch.Tensor:
    if layout in ("page_first", "page_first_direct"):
        return buf[slot, layer_id, 0]
    return buf[layer_id, slot]


def _install_mamba_host_pool_hooks() -> None:
    from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost

    orig_load = MambaPoolHost.load_to_device_per_layer
    if getattr(orig_load, "_gaudirt_oot", False):
        return
    orig_backup = MambaPoolHost.backup_from_device_all_layer
    orig_dummy = MambaPoolHost.get_dummy_flat_data_page

    def _gaudirt_mamba_dummy_page(self):
        if self._buffer_device.type != "gaudirt":
            return orig_dummy(self)
        return torch.zeros(
            self.page_size * self.size_per_token,
            dtype=torch.uint8,
            device=self.device,
            pin_memory=False,
        )

    def _gaudirt_mamba_load_per_layer(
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
            return orig_load(
                self,
                device_pool,
                host_indices,
                device_indices,
                layer_id,
                io_backend=io_backend,
                is_draft=is_draft,
            )
        if host_indices.numel() == 0:
            return
        if layer_id == 0:
            self._transfer_slot_states(host_indices, device_indices, to_device=True)
        h_list = _to_cpu_i64(host_indices).tolist()
        d_list = _to_cpu_i64(device_indices).tolist()
        if self.temporal_state_elem_size > 0:
            dev_t = self.temporal_device_layers[layer_id]
            for h, d in zip(h_list, d_list):
                dev_t[d].copy_(
                    _mamba_host_slot(self.temporal_buffer, self.layout, layer_id, h),
                    non_blocking=False,
                )
        for conv_idx in range(len(self.conv_buffer)):
            dev_c = self.conv_device_layers[conv_idx][layer_id]
            host_c = self.conv_buffer[conv_idx]
            for h, d in zip(h_list, d_list):
                dev_c[d].copy_(
                    _mamba_host_slot(host_c, self.layout, layer_id, h),
                    non_blocking=False,
                )

    def _gaudirt_mamba_backup_all_layer(
        self, device_pool, host_indices, device_indices, io_backend="kernel"
    ):
        if self._buffer_device.type != "gaudirt":
            return orig_backup(
                self, device_pool, host_indices, device_indices, io_backend=io_backend
            )
        if host_indices.numel() == 0:
            return
        self._transfer_slot_states(host_indices, device_indices, to_device=False)
        h_list = _to_cpu_i64(host_indices).tolist()
        d_list = _to_cpu_i64(device_indices).tolist()
        for layer_id in range(self.num_mamba_layers):
            if self.temporal_state_elem_size > 0:
                dev_t = self.temporal_device_layers[layer_id]
                for h, d in zip(h_list, d_list):
                    _mamba_host_slot(self.temporal_buffer, self.layout, layer_id, h).copy_(
                        dev_t[d], non_blocking=False
                    )
            for conv_idx in range(len(self.conv_buffer)):
                dev_c = self.conv_device_layers[conv_idx][layer_id]
                host_c = self.conv_buffer[conv_idx]
                for h, d in zip(h_list, d_list):
                    _mamba_host_slot(host_c, self.layout, layer_id, h).copy_(
                        dev_c[d], non_blocking=False
                    )

    _gaudirt_mamba_load_per_layer._gaudirt_oot = True
    _gaudirt_mamba_backup_all_layer._gaudirt_oot = True
    _gaudirt_mamba_dummy_page._gaudirt_oot = True
    MambaPoolHost.load_to_device_per_layer = _gaudirt_mamba_load_per_layer
    MambaPoolHost.backup_from_device_all_layer = _gaudirt_mamba_backup_all_layer
    MambaPoolHost.get_dummy_flat_data_page = _gaudirt_mamba_dummy_page


def register_hicache() -> None:
    """Register GaudiRT host memory allocator and L2 DMA transfer hooks for SGLang HiCache."""
    global _HICACHE_REGISTERED
    if _HICACHE_REGISTERED:
        return
    from sglang.srt.mem_cache.pool_host.common import ALLOC_MEMORY_FUNCS

    ALLOC_MEMORY_FUNCS["gaudirt"] = _alloc_gaudirt_host_memory
    _install_mha_host_pool_hooks()
    _install_mamba_host_pool_hooks()
    _HICACHE_REGISTERED = True
