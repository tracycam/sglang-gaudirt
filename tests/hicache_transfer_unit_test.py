"""Unit tests for GaudiRT HiCache run coalescing and MHA/Mamba host-pool layouts."""

import torch

from sglang_gaudirt.hicache import (
    _alloc_gaudirt_host_memory,
    _coalesce_runs,
    _d2h_copy_kv_buffer,
    _h2d_copy_kv_buffer,
    _host_layer_gather,
    _host_layer_scatter,
    _is_head_major_view,
)


def test_coalesce_runs():
    assert _coalesce_runs(torch.tensor([], dtype=torch.int64)) == []
    assert _coalesce_runs(torch.tensor([7], dtype=torch.int64)) == [(7, 8, 0, 1)]
    assert _coalesce_runs(torch.tensor([4, 5, 6, 7], dtype=torch.int64)) == [(4, 8, 0, 4)]
    assert _coalesce_runs(torch.tensor([2, 3, 9, 10, 11, 1], dtype=torch.int64)) == [
        (2, 4, 0, 2),
        (9, 12, 2, 5),
        (1, 2, 5, 6),
    ]


def test_host_gather_scatter_all_layouts():
    layers, slots, heads, dim = 4, 16, 2, 8
    idx = torch.tensor([1, 2, 7, 12, 13], dtype=torch.int64)
    src = torch.arange(idx.numel() * heads * dim, dtype=torch.bfloat16).reshape(
        idx.numel(), heads, dim
    )

    # page_first_direct (page_size=1)
    pfd = torch.zeros((slots, layers, 1, heads, dim), dtype=torch.bfloat16)
    _host_layer_scatter(pfd, "page_first_direct", 2, 1, idx, src)
    assert torch.equal(_host_layer_gather(pfd, "page_first_direct", 2, 1, idx), src)

    # page_first_direct (page_size=4)
    pfd4 = torch.zeros((slots // 4, layers, 4, heads, dim), dtype=torch.bfloat16)
    _host_layer_scatter(pfd4, "page_first_direct", 1, 4, idx, src)
    assert torch.equal(_host_layer_gather(pfd4, "page_first_direct", 1, 4, idx), src)

    # page_first
    pf = torch.zeros((slots, layers, heads, dim), dtype=torch.bfloat16)
    _host_layer_scatter(pf, "page_first", 3, 1, idx, src)
    assert torch.equal(_host_layer_gather(pf, "page_first", 3, 1, idx), src)

    # layer_first
    lf = torch.zeros((layers, slots, heads, dim), dtype=torch.bfloat16)
    _host_layer_scatter(lf, "layer_first", 0, 1, idx, src)
    assert torch.equal(_host_layer_gather(lf, "layer_first", 0, 1, idx), src)


def test_head_major_roundtrip():
    slots, heads, dim = 32, 4, 16
    backing = torch.zeros((heads, slots, dim), dtype=torch.bfloat16)
    dev_view = backing.transpose(0, 1)  # [slots, heads, dim], head-major non-contiguous
    assert _is_head_major_view(dev_view)

    d_idx = torch.tensor([3, 4, 5, 10, 11, 20], dtype=torch.int64)
    runs = _coalesce_runs(d_idx)
    payload = torch.arange(d_idx.numel() * heads * dim, dtype=torch.bfloat16).reshape(
        d_idx.numel(), heads, dim
    )
    _h2d_copy_kv_buffer(dev_view, payload, d_idx, runs)
    recovered = _d2h_copy_kv_buffer(dev_view, d_idx, runs)
    assert torch.equal(recovered, payload)

    # Allocator helper
    t = _alloc_gaudirt_host_memory((2, 4), dtype=torch.bfloat16, device="cpu")
    assert t.shape == (2, 4) and t.dtype == torch.bfloat16 and t.device.type == "cpu"


def main():
    test_coalesce_runs()
    test_host_gather_scatter_all_layouts()
    test_head_major_roundtrip()
    print("hicache_transfer_unit_test passed", flush=True)


if __name__ == "__main__":
    main()
