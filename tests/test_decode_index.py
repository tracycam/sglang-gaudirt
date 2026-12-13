# SPDX-License-Identifier: Apache-2.0
"""Selection is stable in score order, output is in logical token order."""
import os
from types import SimpleNamespace

import pytest
import torch


def test_construct_indexers():
    pytest.importorskip("sglang")
    from sglang_gaudirt.compressed_attention import _GaudiCandidateIndexer, _GaudiFullTopKIndexer

    args = dict(req_to_token=torch.zeros(1, 256, dtype=torch.int), token_to_kv_pool=None)
    full = _GaudiFullTopKIndexer(**args)
    cand = _GaudiCandidateIndexer(**args, candidate_topk_blocks=2048, candidate_block_size=8)
    assert not full.use_deep_gemm_decode
    assert not cand.use_deep_gemm_publish and not cand.use_deep_gemm_consume


@pytest.mark.skipif("FLASHINFER_GAUDI_MODULE_ID" not in os.environ, reason="requires a free Gaudi2")
@pytest.mark.parametrize("ratio", [1, 2])
def test_candidate_replay(ratio):
    import torch_gaudirt  # noqa: F401
    from sglang_gaudirt.compressed_attention import (
        DecodeInputs, GaudiIndexerBF16Pool, _GaudiCandidateIndexer, _GaudiFullTopKIndexer,
    )

    module = int(os.environ["FLASHINFER_GAUDI_MODULE_ID"])
    torch.gaudi.set_device(module)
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


@pytest.mark.skipif("FLASHINFER_GAUDI_MODULE_ID" not in os.environ, reason="requires a free Gaudi2")
@pytest.mark.parametrize("fold", [False, True])
def test_moe_routing_padding_and_scale(fold):
    import torch_gaudirt  # noqa: F401
    from sglang.srt.layers.moe.topk import SharedExpertsConfig, TopK
    from sglang_gaudirt.ops import _topk_gaudi

    module = int(os.environ["FLASHINFER_GAUDI_MODULE_ID"])
    torch.gaudi.set_device(module)
    device = f"gaudi:{module}"
    router = TopK(
        top_k=6, layer_id=20, is_draft=True, shared_experts=SharedExpertsConfig(),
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


@pytest.mark.skipif("FLASHINFER_GAUDI_MODULE_ID" not in os.environ, reason="requires a free Gaudi2")
def test_capture_bounds_page_table():
    import torch_gaudirt  # noqa: F401
    from sglang.srt.environ import envs
    from sglang_gaudirt.compressed_attention import GaudiCompressedAttnBackend

    module = int(os.environ["FLASHINFER_GAUDI_MODULE_ID"])
    torch.gaudi.set_device(module)
    device = f"gaudi:{module}"
    table = torch.arange(8192, dtype=torch.int32, device=device).reshape(1, -1)
    pool = SimpleNamespace(
        request_window=None, full_to_swa_index_mapping=table.flatten(),
        get_index_k_page_size=lambda ratio: 64,
    )
    layout = SimpleNamespace(
        page_size=256, req_to_token=table, token_to_kv_pool=pool,
        cuda_int32_kwargs={"device": device, "dtype": torch.int32}, index_topk=512,
        present_ratios=(0, 1, 2), low_ratios=(1, 2), graph_kv_bucket_len=2048,
    )
    lens = torch.tensor([2010], dtype=torch.int32, device=device)
    row = torch.zeros_like(lens)

    def metadata():
        return GaudiCompressedAttnBackend.make_core_attn_metadata(
            layout, table, row, lens, table.shape[1], lens - 1
        )

    with envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.override(True):
        assert metadata().page_table.shape == (1, 32)
        with torch.gaudi.graph(module) as graph:
            core = metadata()
            idx = GaudiCompressedAttnBackend.init_forward_metadata_indexer(
                layout, core, compress_ratio=1
            )
        assert idx.max_compressed_seq_len == 2048
        for n in (2010, 1200, 2048):
            lens.copy_(torch.tensor([n], dtype=torch.int32, device=device))
            graph.replay()
            assert torch.equal(core.page_table.cpu()[0], torch.arange(8))
            assert torch.equal(core.swa_page_indices.cpu()[0, :128], torch.arange(n-1, n-129, -1))
        graph.close()
