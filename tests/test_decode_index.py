# SPDX-License-Identifier: Apache-2.0
"""Selection is stable in score order, output is in logical token order."""
import os
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture(scope="module")
def module():
    selected = os.environ.get("GAUDI_TEST_MODULE_ID")
    if selected is None:
        pytest.skip("select a free Gaudi with GAUDI_TEST_MODULE_ID")
    pytest.importorskip("torch_gaudirt")
    if not torch.gaudi.is_available():
        pytest.skip("no Gaudi device available")
    idx = int(selected)
    torch.gaudi.set_device(idx)
    return idx


def test_construct_indexers():
    pytest.importorskip("sglang.kernels.ops.attention.dsv4.candidate_blocks")
    from sglang_gaudirt.compressed_attention import _GaudiCandidateIndexer, _GaudiFullTopKIndexer

    args = dict(req_to_token=torch.zeros(1, 256, dtype=torch.int), token_to_kv_pool=None)
    full = _GaudiFullTopKIndexer(**args)
    cand = _GaudiCandidateIndexer(**args, candidate_topk_blocks=2048, candidate_block_size=8)
    assert not full.use_deep_gemm_decode
    assert not cand.use_deep_gemm_publish and not cand.use_deep_gemm_consume


@pytest.mark.parametrize("ratio", [1, 2])
def test_candidate_replay(module, ratio):
    from sglang_gaudirt.compressed_attention import (
        DecodeInputs, GaudiIndexerBF16Pool, _GaudiCandidateIndexer, _GaudiFullTopKIndexer,
    )

    device = f"gaudi:{module}"
    # Integer logits make the reference insensitive to the reduction tree.
    length = 32768
    rng = torch.Generator().manual_seed(41)
    pages = torch.stack([torch.randperm(length // 256, generator=rng) for _ in range(2)])
    table = (pages[:, :, None] * 256 + torch.arange(256)).reshape(2, -1).int()
    key = torch.randint(1, 120, (length, 128), generator=rng).bfloat16()
    resident = GaudiIndexerBF16Pool(
        length, 256, torch.bfloat16, 128, 1, device, False, use_fp4_indexer=False
    )
    assert resident.index_key_bytes_per_token == resident.get_bytes_per_token() == 256
    resident.set_index_fused(0, torch.arange(length, device=device, dtype=torch.int), key.to(device))
    assert torch.equal(resident.get_index_k_dequant(0).cpu(), key)
    query = torch.zeros((2, 32, 128), dtype=torch.bfloat16)
    query[:, 0, 0] = 1
    q = query.to(device)
    weights = torch.ones((2, 32), dtype=torch.bfloat16, device=device)
    projection = SimpleNamespace(
        index_head_dim=128, index_topk=512,
        queries=lambda *args, **kwargs: q, head_weights=lambda _: weights,
    )
    pool = SimpleNamespace(
        get_low_ratio_index_k_dequant=lambda layer, slots: resident.get_index_k_dequant(0, slots)
    )
    args = dict(token_to_kv_pool=pool, req_to_token=table.to(device))
    full = _GaudiFullTopKIndexer(**args)
    cand = _GaudiCandidateIndexer(**args, candidate_topk_blocks=2048, candidate_block_size=8)
    positions = torch.zeros(2, device=device, dtype=torch.long)
    common = dict(
        indexer=projection, compress_ratio=ratio, freqs_cis=None, x=None, q_lora=None,
        positions=positions, req_rows=torch.arange(2, dtype=torch.int, device=device),
        paged_metadata=SimpleNamespace(max_compressed_seq_len=length // ratio), is_verify=False,
    )
    outputs = [torch.empty((2, 512), device=device, dtype=torch.int) for _ in range(3)]
    a, b, c = [DecodeInputs(**common, layer_id=i, out_page_indices=o)
               for i, o in zip((20, 20, 24), outputs)]
    with torch.gaudi.graph(module) as graph:
        full.topk_decode(a)
        published = cand.publish_decode(b)
        cand.consume_decode(c, published)
    assert published.slots.shape == (2, 16384)
    for lens in ([length - 38, 117], [511, length], [1, 259]):
        positions.copy_((torch.tensor(lens) - 1).to(device))
        graph.replay()
        got = [x.cpu() for x in outputs]
        for r, size in enumerate(lens):
            n = size // ratio
            slots = table[r, :n * ratio:ratio] // ratio
            scores = key[slots.long(), 0].float()
            ids = scores.argsort(descending=True, stable=True)[:512]
            expected = torch.full((512,), -1, dtype=torch.int)
            expected[:ids.numel()] = slots[ids.sort().values]
            assert torch.equal(got[0][r], expected)
            assert torch.equal(got[1][r], expected)
            if n:
                padded = torch.nn.functional.pad(scores, (0, -n % 8), value=-torch.inf)
                maxima = padded.view(-1, 8).amax(-1)
                maxima[-1] = torch.inf
                blocks = maxima.argsort(descending=True, stable=True)[:2048]
                cols = (blocks[:, None] * 8 + torch.arange(8)).flatten()
                cols = cols[cols < n]
                selected = cols[scores[cols].argsort(descending=True, stable=True)[:512]]
                expected[:selected.numel()] = slots[selected.sort().values]
            assert torch.equal(got[2][r], expected)
    graph.close()


@pytest.mark.parametrize("fold", [False, True])
def test_moe_routing_padding_and_scale(module, fold, router_context):
    from sglang.srt.layers.moe.topk import TopK
    from sglang_gaudirt.ops import _topk_gaudi

    device = f"gaudi:{module}"
    router = TopK(
        top_k=6, layer_id=20, is_draft=True,
        scoring_func="sqrtsoftplus", routed_scaling_factor=1.5,
        apply_routed_scaling_factor_on_output=fold,
    )
    logits = torch.randn(16, 384, generator=torch.Generator().manual_seed(7))
    x = logits.to(device)
    bound = torch.tensor([15], dtype=torch.int, device=device)
    with torch.gaudi.graph(module) as graph:
        result = _topk_gaudi(router, x, x, num_token_non_padded=bound)
    graph.replay()
    ids, weights = result.topk_ids.cpu(), result.topk_weights.cpu()
    assert (ids[-1] == -1).all() and (weights[-1] == 0).all()
    v, ref_ids = torch.nn.functional.softplus(logits[:-1]).sqrt().topk(6)
    assert torch.equal(ids[:-1], ref_ids)
    ref = v / v.sum(1, keepdim=True) * (1.5 if fold else 1.0)
    torch.testing.assert_close(weights[:-1], ref, atol=1e-6, rtol=0)
    graph.close()


def test_capture_bounds_page_table(module):
    from sglang.srt.environ import envs
    from sglang.srt.model_executor.runner_utils.capture_mode import model_capture_mode
    from sglang_gaudirt.graph_runner import GaudiFullGraphBackend
    from sglang_gaudirt.compressed_attention import GaudiCompressedAttnBackend

    device = f"gaudi:{module}"
    table = torch.arange(8192, dtype=torch.int32, device=device).reshape(1, -1)
    pool = SimpleNamespace(
        request_window=None, full_to_swa_index_mapping=table.flatten(),
        get_index_k_page_size=lambda ratio: 64,
    )
    layout = SimpleNamespace(
        page_size=256, req_to_token=table, token_to_kv_pool=pool,
        cuda_int32_kwargs={"device": device, "dtype": torch.int32}, index_topk=512,
        present_ratios=(0, 1, 2), low_ratios=(1, 2),
    )
    lens = torch.tensor([2010], dtype=torch.int32, device=device)
    row = torch.zeros_like(lens)

    def metadata():
        return GaudiCompressedAttnBackend.make_core_attn_metadata(
            layout, table, row, lens, table.shape[1], lens - 1
        )

    with envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.override(True):
        assert metadata().page_table.shape == (1, 32)
        runner = SimpleNamespace(model_runner=SimpleNamespace(tp_group=SimpleNamespace(barrier=lambda: None)))
        backend = GaudiFullGraphBackend(runner)
        widths = []

        def forward():
            core = metadata()
            idx = GaudiCompressedAttnBackend.init_forward_metadata_indexer(
                layout, core, compress_ratio=1
            )
            widths.append((torch.gaudi.is_capturing(), idx.max_compressed_seq_len))
            return core

        with model_capture_mode():
            backend.capture_one("decode", forward)
        assert widths == [(False, 8192), (False, 8192), (True, 8192)]
        assert metadata().page_table.shape == (1, 32)
        for n in (2010, 1200, 8192):
            lens.copy_(torch.tensor([n], dtype=torch.int32, device=device))
            core = backend.replay("decode", None)
            assert torch.equal(core.page_table.cpu()[0], torch.arange(32))
            assert torch.equal(core.swa_page_indices.cpu()[0, :128], torch.arange(n-1, n-129, -1))
        backend.cleanup()


@pytest.mark.parametrize("biased", [False, True])
def test_grouped_router(module, router_context, biased):
    from sglang.srt.layers.moe.topk import TopK
    from sglang.srt.platforms import current_platform
    from sglang_gaudirt.ops import _topk_gaudi

    device = f"gaudi:{module}"
    current_platform.init_backend()
    rng = torch.Generator().manual_seed(123)
    logits = torch.randn(3, 256, generator=rng)
    bias = torch.randn(256, generator=rng) * 0.1 if biased else None
    router = TopK(
        6, layer_id=3, is_draft=True, use_grouped_topk=True, num_expert_group=8,
        topk_group=4, correction_bias=bias.to(device) if biased else None, scoring_func="sigmoid",
    )
    x = logits.to(device)
    result = _topk_gaudi(router, x, x)
    scores = logits.sigmoid()
    ranked = scores + bias if biased else scores
    groups = ranked.reshape(3, 8, 32).topk(2 if biased else 1).values.sum(-1)
    keep = torch.zeros_like(groups, dtype=torch.bool).scatter_(1, groups.topk(4).indices, True)
    expected = ranked.masked_fill(~keep.repeat_interleave(32, dim=1), -torch.inf).topk(6).indices
    ids, weights = result.topk_ids.cpu().long(), result.topk_weights.cpu()
    assert torch.equal(ids.sort(-1).values, expected.sort(-1).values)
    selected = scores.gather(1, ids)
    torch.testing.assert_close(weights, selected / selected.sum(-1, keepdim=True), atol=1e-6, rtol=0)


def test_compressed_backend_is_length_orthogonal():
    pytest.importorskip("sglang.kernels.ops.attention.dsv4.candidate_blocks")
    try:
        import sglang_gaudirt.compressed_attention as ca
        import sglang_gaudirt.graph_runner as gr
    except ModuleNotFoundError as exc:
        pytest.skip(f"sglang runtime dependency unavailable on host: {exc}")

    assert not hasattr(ca, "_parse_kv_buckets")
    assert not hasattr(ca, "_GaudiKvBucketVariants")
    assert "get_decode_graph_variants" not in ca.GaudiCompressedAttnBackend.__dict__
    assert not hasattr(ca.GaudiCompressedAttnBackend, "can_run_graph_batch")
    assert not hasattr(gr, "_fits_kv_bucket")


def test_short_context_indexer_fastpath_and_single_graph_full_width(module):
    from sglang.srt.environ import envs
    from sglang.srt.model_executor.runner_utils.capture_mode import model_capture_mode
    from sglang_gaudirt.compressed_attention import (
        DecodeInputs,
        GaudiCompressedAttnBackend,
        GaudiIndexerBF16Pool,
        _GaudiCandidateIndexer,
        _GaudiFullTopKIndexer,
        _IndexRows,
    )

    device = f"gaudi:{module}"
    # 1. Verify short-context fastpath skips scoring and matches expected logical slots bit-for-bit.
    rng = torch.Generator().manual_seed(99)
    length = 1024
    pages = torch.stack([torch.randperm(length // 256, generator=rng) for _ in range(2)])
    table = (pages[:, :, None] * 256 + torch.arange(256)).reshape(2, -1).int()
    key = torch.randint(1, 100, (length, 128), generator=rng).bfloat16()
    resident = GaudiIndexerBF16Pool(
        length, 256, torch.bfloat16, 128, 1, device, False, use_fp4_indexer=False
    )
    resident.set_index_fused(
        0, torch.arange(length, device=device, dtype=torch.int), key.to(device)
    )
    calls = {"q": 0, "w": 0}
    q_fixed = torch.zeros((2, 32, 128), dtype=torch.bfloat16, device=device)
    q_fixed[:, 0, 0] = 1
    w_fixed = torch.ones((2, 32), dtype=torch.bfloat16, device=device)

    def _q(*args, **kwargs):
        calls["q"] += 1
        return q_fixed

    def _w(*args, **kwargs):
        calls["w"] += 1
        return w_fixed

    proj = SimpleNamespace(
        index_head_dim=128, index_topk=512, queries=_q, head_weights=_w
    )
    pool = SimpleNamespace(
        get_low_ratio_index_k_dequant=lambda layer, slots: resident.get_index_k_dequant(
            0, slots
        )
    )
    positions = torch.tensor([511, 137], dtype=torch.long, device=device)
    common = dict(
        indexer=proj,
        compress_ratio=2,
        freqs_cis=None,
        x=None,
        q_lora=None,
        positions=positions,
        req_rows=torch.arange(2, dtype=torch.int, device=device),
        paged_metadata=SimpleNamespace(max_compressed_seq_len=256),
        is_verify=False,
        layer_id=20,
    )
    out_fast = torch.empty((2, 512), dtype=torch.int32, device=device)
    out_pub = torch.empty((2, 512), dtype=torch.int32, device=device)
    out_con = torch.empty((2, 512), dtype=torch.int32, device=device)

    full = _GaudiFullTopKIndexer(token_to_kv_pool=pool, req_to_token=table.to(device))
    cand = _GaudiCandidateIndexer(
        token_to_kv_pool=pool,
        req_to_token=table.to(device),
        candidate_topk_blocks=2048,
        candidate_block_size=8,
    )
    full.topk_decode(DecodeInputs(**common, out_page_indices=out_fast))
    published = cand.publish_decode(DecodeInputs(**common, out_page_indices=out_pub))
    cand.consume_decode(DecodeInputs(**common, out_page_indices=out_con), published)
    assert calls == {"q": 0, "w": 0}
    expected = torch.full((2, 512), -1, dtype=torch.int32)
    for r, pos in enumerate((511, 137)):
        n = (pos + 1) // 2
        expected[r, :n] = table[r, : n * 2 : 2] // 2
    assert torch.equal(out_fast.cpu(), expected)
    assert torch.equal(out_pub.cpu(), expected)
    assert torch.equal(out_con.cpu(), expected)

    # Permuted columns in consume_decode fastpath must restore logical order bit-exact.
    perm = torch.randperm(256, generator=rng).to(device)
    cols_perm = perm.unsqueeze(0).expand(2, -1).to(torch.int32)
    permuted_rows = _IndexRows(
        slots=published.slots.gather(1, perm.unsqueeze(0).expand(2, -1)),
        valid=published.valid.gather(1, perm.unsqueeze(0).expand(2, -1)),
        ratio=2,
        columns=cols_perm.masked_fill(
            ~published.valid.gather(1, perm.unsqueeze(0).expand(2, -1)), 256
        ),
    )
    out_perm = torch.empty((2, 512), dtype=torch.int32, device=device)
    cand.consume_decode(DecodeInputs(**common, out_page_indices=out_perm), permuted_rows)
    assert calls == {"q": 0, "w": 0}
    assert torch.equal(out_perm.cpu(), expected)

    # 2. Verify capture spans full table width without static buckets + eager clamping.
    big_table = torch.arange(16384, dtype=torch.int32, device=device).reshape(1, -1)
    big_pool = SimpleNamespace(
        request_window=None,
        full_to_swa_index_mapping=big_table.flatten(),
        get_index_k_page_size=lambda ratio: 64,
    )
    layout = SimpleNamespace(
        page_size=256,
        req_to_token=big_table,
        token_to_kv_pool=big_pool,
        cuda_int32_kwargs={"device": device, "dtype": torch.int32},
        index_topk=512,
        present_ratios=(0, 1, 2),
        low_ratios=(1, 2),
        _eager_max_seq_len=None,
    )
    lens = torch.tensor([400], dtype=torch.int32, device=device)
    row = torch.zeros_like(lens)
    with envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.override(True):
        with model_capture_mode():
            core = GaudiCompressedAttnBackend.make_core_attn_metadata(
                layout, big_table, row, lens, big_table.shape[1], lens - 1
            )
            assert core.page_table.shape == (1, 64)
        layout._eager_max_seq_len = 1024
        core_eager = GaudiCompressedAttnBackend.make_core_attn_metadata(
            layout, big_table, row, lens, big_table.shape[1], lens - 1
        )
        assert core_eager.page_table.shape == (1, 4)
