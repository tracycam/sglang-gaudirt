# SPDX-License-Identifier: Apache-2.0
"""Exercise the release entry points, including imported kernel aliases."""
import os

import pytest
import torch


@pytest.fixture(scope="module")
def gaudi():
    selected = os.environ.get("GAUDI_TEST_MODULE_ID")
    if selected is None:
        pytest.skip("select a free Gaudi with GAUDI_TEST_MODULE_ID")
    pytest.importorskip("torch_gaudirt")
    pytest.importorskip("sglang.srt.plugins.hook_registry")
    if not torch.gaudi.is_available():
        pytest.skip("no Gaudi device available")
    from sglang.srt.platforms import current_platform
    from sglang.srt.plugins.hook_registry import HookRegistry
    from sglang_gaudirt import register_plugins
    from sglang_gaudirt.ops import register_gaudi_ops

    torch.gaudi.set_device(int(selected))
    cuda = (torch.cuda.empty_cache, torch.cuda.synchronize)
    register_plugins()
    register_gaudi_ops()
    HookRegistry.apply_hooks()
    assert cuda == (torch.cuda.empty_cache, torch.cuda.synchronize)
    assert current_platform.get_dispatch_key_name() == "gaudi"
    return f"gaudi:{selected}"


def test_release_draft_factories(gaudi):
    from sglang.srt.platforms import current_platform
    from sglang.srt.speculative import eagle_worker_common
    from sglang.kernels.ops.speculative import cache_locs

    assert eagle_worker_common.assign_draft_cache_locs_contiguous_func is (
        cache_locs.assign_draft_cache_locs_contiguous_func
    )
    for phase in ("draft_decode", "draft_extend"):
        cls = current_platform.get_speculative_graph_runner_cls("EAGLE", phase)
        assert cls.__module__ == "sglang_gaudirt.graph_runner"
    ids = torch.tensor([1, 0], dtype=torch.int64).to(gaudi)
    start = torch.tensor([3, 1], dtype=torch.int32).to(gaudi)
    table = torch.arange(32, dtype=torch.int32).view(2, 16).to(gaudi)
    out = torch.empty(6, dtype=torch.int64, device=gaudi)
    cache_locs.assign_draft_cache_locs_contiguous_func(ids, table, start, out, 1, 3)
    expected = torch.tensor([19, 20, 21, 1, 2, 3])
    assert torch.equal(out.cpu(), expected)
    extended = cache_locs.assign_extend_cache_locs_func(ids, table, start, start + 3, 2, 3, gaudi)
    assert torch.equal(extended.cpu(), expected)


def test_tree_links(gaudi):
    from sglang.kernels.ops.speculative.reconstruct_tree import (
        reconstruct_indices_from_tree_mask_func,
    )
    from sglang_gaudirt.speculative import gaudi_reconstruct_indices_from_tree_mask

    mask = torch.tensor([[[1, 0, 0, 0], [1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 1]]],
                        dtype=torch.bool).to(gaudi)
    pos, ids, child, sibling = [
        torch.empty((1, 4), dtype=torch.int64, device=gaudi) for _ in range(4)
    ]
    start = torch.tensor([31], dtype=torch.int32).to(gaudi)
    for fn in (gaudi_reconstruct_indices_from_tree_mask, reconstruct_indices_from_tree_mask_func):
        fn(mask, start, pos.view(-1), ids, child, sibling, 1, 4)
        assert pos.cpu().tolist() == [[31, 32, 32, 33]]
        assert ids.cpu().tolist() == [[0, 1, 2, 3]]
        assert child.cpu().tolist() == [[1, 3, -1, -1]]
        assert sibling.cpu().tolist() == [[-1, 2, -1, -1]]

    # Padding node (empty row at idx=1) must not shift positions or attach false links.
    pad_mask = torch.tensor([[[1, 0, 0], [0, 0, 0], [1, 0, 1]]], dtype=torch.bool).to(gaudi)
    pos3, ids3, child3, sib3 = [
        torch.empty((1, 3), dtype=torch.int64, device=gaudi) for _ in range(4)
    ]
    for fn in (gaudi_reconstruct_indices_from_tree_mask, reconstruct_indices_from_tree_mask_func):
        fn(pad_mask, start, pos3.view(-1), ids3, child3, sib3, 1, 3)
        assert pos3.cpu().tolist() == [[31, 31, 32]]
        assert ids3.cpu().tolist() == [[0, 1, 2]]
        assert child3.cpu().tolist() == [[2, -1, -1]]
        assert sib3.cpu().tolist() == [[-1, -1, -1]]


def test_fused_gate_returns_linear_input(gaudi):
    from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul

    x = torch.ones(4, 256, dtype=torch.bfloat16, device=gaudi)
    g = torch.zeros_like(x)
    q, s = fused_sigmoid_mul(x, g, quant=True)
    assert s.shape == (4, 1)
    assert torch.equal((q.cpu().float() * s.cpu()).bfloat16(), torch.full_like(x.cpu(), 0.5))
    assert fused_sigmoid_mul(x, g, inplace=True, round_sigmoid=True) is x
    assert torch.equal(x.cpu(), torch.full_like(x.cpu(), 0.5))


def test_packed_request_table_update(gaudi):
    from sglang.srt.mem_cache.allocation import assign_req_to_token_pool_func

    table = torch.full((3, 128), -1, dtype=torch.int32, device=gaudi)
    ids = torch.tensor([2, 1, 0], dtype=torch.int64).to(gaudi)
    starts = torch.tensor([63, 0, 126], dtype=torch.int32).to(gaudi)
    ends = torch.tensor([66, 0, 128], dtype=torch.int32).to(gaudi)
    slots = torch.arange(5, dtype=torch.int64).to(gaudi)
    assign_req_to_token_pool_func(ids, table, starts, ends, slots, 3)
    ref = torch.full((3, 128), -1, dtype=torch.int32)
    ref[2, 63:66] = torch.arange(3)
    ref[0, 126:] = torch.arange(3, 5)
    assert torch.equal(table.cpu(), ref)
