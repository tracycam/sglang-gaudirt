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
    assert sum(len(v) for v in HookRegistry._hooks.values()) == 0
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


def test_official_oot_seams_on_silicon(gaudi, router_context):
    """Exercise all migrated BaseFusedOp / PlatformCapabilities seams on Gaudi2 with 0 hooks."""
    from sglang.kernels.ops.attention.fla.fused_norm_gate import FusedRMSNormGated
    from sglang.kernels.ops.attention.triton_gdn_fused_proj import (
        fused_qkvzba_split_reshape_cat,
        fused_qkvzba_split_reshape_cat_contiguous,
    )
    from sglang.kernels.ops.speculative.eagle import (
        fill_accept_out_cache_loc_func,
        fill_bonus_tokens_func,
    )
    from sglang.kernels.ops.speculative.gather_spec_extras import gather_spec_extras
    from sglang.kernels.ops.speculative.reject_sampling import (
        chain_speculative_sampling_triton,
    )
    from sglang.kernels.ops.speculative.spec_tree import verify_tree_greedy_func
    from sglang.kernels.ops.speculative.verify_sampling import (
        tree_speculative_sampling_target_only,
    )
    from sglang.srt.layers.sampling_renorm import top_k_renorm_prob, top_p_renorm_prob
    from sglang.srt.mem_cache.allocation import get_last_loc
    from sglang.srt.speculative.eagle_utils import build_tree_kernel_efficient

    # 1. get_last_loc via PlatformCapabilities.supports_triton == False
    table = torch.arange(32, dtype=torch.int32).view(2, 16).to(gaudi)
    req_ids = torch.tensor([1, 0], dtype=torch.int64, device=gaudi)
    prefix_lens = torch.tensor([4, 0], dtype=torch.int64, device=gaudi)
    last_loc = get_last_loc(table, req_ids, prefix_lens)
    assert last_loc.cpu().tolist() == [19, -1]

    # 2. FusedRMSNormGated via BaseFusedOp
    norm = FusedRMSNormGated(64, eps=1e-6, activation="swish", device=gaudi, dtype=torch.bfloat16)
    torch.nn.init.ones_(norm.weight)
    x = torch.ones((4, 64), dtype=torch.bfloat16, device=gaudi)
    g = torch.zeros((4, 64), dtype=torch.bfloat16, device=gaudi)
    y = norm(x, g)
    assert y.shape == (4, 64)
    assert torch.allclose(y.cpu().float(), torch.zeros(4, 64), atol=1e-2)

    # 3. GDN QKVZ/BA split ops via BaseFusedOp
    T, Hk, Hv, Dk, Dv = 2, 2, 4, 8, 8
    qkvz = torch.arange(T * (Hk * Dk * 2 + Hv * Dv * 2), dtype=torch.bfloat16, device=gaudi).view(T, -1)
    ba = torch.arange(T * Hv * 2, dtype=torch.bfloat16, device=gaudi).view(T, -1)
    mq_c, z_c, b_c, a_c = fused_qkvzba_split_reshape_cat_contiguous(qkvz, ba, Hk, Hv, Dk, Dv)
    assert mq_c.shape == (T, Hk * Dk * 2 + Hv * Dv) and z_c.shape == (T, Hv, Dv)
    mq_i, z_i, b_i, a_i = fused_qkvzba_split_reshape_cat(qkvz, ba, Hk, Hv, Dk, Dv)
    assert mq_i.shape == mq_c.shape and z_i.shape == z_c.shape and b_i.shape == (T, Hv) and a_i.shape == (T, Hv)

    # 4. fill_bonus_tokens_func, fill_accept_out_cache_loc_func, gather_spec_extras
    #    run directly via upstream zero-sync forward_native (no redundant OOT wrapper).
    acc_tok = torch.tensor([[10, 11, 12], [20, 21, 22]], dtype=torch.int32, device=gaudi)
    acc_len = torch.tensor([2, 3], dtype=torch.int32, device=gaudi)
    bonus = torch.zeros((2,), dtype=torch.int32, device=gaudi)
    acc_idx = torch.tensor([[0, 1, -1], [3, -1, -1]], dtype=torch.int32, device=gaudi)
    out_loc = torch.tensor([100, 101, 102, 103, 104, 105], dtype=torch.int64, device=gaudi)
    compact = torch.zeros((6,), dtype=torch.int64, device=gaudi)
    idx = torch.tensor([1, 0], dtype=torch.int32, device=gaudi)
    tp_b = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, device=gaudi)
    ti_b = torch.tensor([[5, 6], [7, 8]], dtype=torch.int64, device=gaudi)
    ot_b = torch.tensor([9, 10], dtype=torch.int64, device=gaudi)

    with torch.gaudi.forbid_sync():
        fill_bonus_tokens_func(acc_tok, acc_len, bonus, 3, 2)
        fill_accept_out_cache_loc_func(acc_idx, out_loc, compact, 6)
        tp_g, ti_g, ot_g, hs_g = gather_spec_extras(idx, tp_b, ti_b, ot_b, None)

    assert bonus.cpu().tolist() == [11, 22]
    assert compact[:3].cpu().tolist() == [100, 101, 103]
    assert ot_g.cpu().tolist() == [10, 9] and hs_g is None and ti_g.cpu().tolist() == [[7, 8], [5, 6]]

    # 5. build_tree_kernel_efficient & verify_tree_greedy_func (zero-sync linear chain via tree_topk=1)
    bonus_t = torch.tensor([5, 1], dtype=torch.int64, device=gaudi)
    draft_t = torch.tensor([[6, 7], [2, 3]], dtype=torch.int64, device=gaudi)
    seq_t = torch.tensor([10, 20], dtype=torch.int64, device=gaudi)
    parent_l = torch.empty((2, 0), dtype=torch.int64, device=gaudi)
    top_idx = torch.tensor([[0, 1], [0, 1]], dtype=torch.int64, device=gaudi)
    pred = torch.zeros((6,), dtype=torch.int32, device=gaudi)
    acc_i = torch.full((2, 3), -1, dtype=torch.int32, device=gaudi)
    acc_n = torch.zeros((2,), dtype=torch.int32, device=gaudi)
    tgt = torch.tensor([[6, 99, 0], [42, 0, 0]], dtype=torch.int64, device=gaudi)
    with torch.gaudi.forbid_sync():
        _, pos_t, r_idx, r_nxt, r_sib, d_out = build_tree_kernel_efficient(
            bonus_t, parent_l, top_idx, draft_t, seq_t, 30, 1, 2, 3
        )
        verify_tree_greedy_func(
            pred, acc_i, acc_n, d_out.view(2, 3), r_idx, r_nxt, r_sib, tgt, tree_topk=1
        )
    assert pos_t.cpu().tolist() == [10, 11, 12, 20, 21, 22]
    assert d_out.cpu().tolist() == [5, 6, 7, 1, 2, 3]
    assert acc_n.cpu().tolist() == [1, 0]

    # 6. top_k_renorm_prob, top_p_renorm_prob, tree/chain speculative sampling
    assert top_k_renorm_prob is not None and top_p_renorm_prob is not None
    assert tree_speculative_sampling_target_only is not None
    probs = torch.tensor([[0.5, 0.3, 0.15, 0.05]], dtype=torch.float32, device=gaudi)
    pk = top_k_renorm_prob(probs, torch.tensor([2], device=gaudi))
    pp = top_p_renorm_prob(probs, torch.tensor([0.75], device=gaudi))
    assert torch.allclose(pk.cpu(), torch.tensor([[0.625, 0.375, 0.0, 0.0]]), atol=1e-5)
    assert torch.allclose(pp.cpu(), torch.tensor([[0.625, 0.375, 0.0, 0.0]]), atol=1e-5)

    tp_s = torch.zeros((1, 3, 4), dtype=torch.float32, device=gaudi)
    tp_s[0, 0, 1] = 1.0
    tp_s[0, 1, 2] = 1.0
    tp_s[0, 2, 3] = 1.0
    dp_s = torch.zeros_like(tp_s)
    sp = torch.zeros((3,), dtype=torch.int32, device=gaudi)
    sa = torch.full((1, 3), -1, dtype=torch.int32, device=gaudi)
    sn = torch.zeros((1,), dtype=torch.int32, device=gaudi)
    tree_speculative_sampling_target_only(
        predicts=sp,
        accept_index=sa,
        accept_token_num=sn,
        candidates=torch.tensor([[0, 1, 2]], dtype=torch.int64, device=gaudi),
        retrive_index=r_idx[:1],
        retrive_next_token=r_nxt[:1],
        retrive_next_sibling=r_sib[:1],
        uniform_samples=torch.full((1, 3), 0.5, dtype=torch.float32, device=gaudi),
        uniform_samples_for_final_sampling=torch.tensor([0.5], dtype=torch.float32, device=gaudi),
        target_probs=tp_s,
        draft_probs=dp_s,
        threshold_single=1.0,
        threshold_acc=1.0,
        deterministic=True,
    )
    assert sn.cpu().tolist() == [2]
    assert sp[sa[0, :3].to(torch.int64)].cpu().tolist() == [1, 2, 3]

    # Chain rejection sampling via ChainSpeculativeSampling BaseFusedOp
    dp_chain = tp_s[:, :2, :].clone()
    sp2 = torch.zeros((3,), dtype=torch.int32, device=gaudi)
    sa2 = torch.full((1, 3), -1, dtype=torch.int32, device=gaudi)
    sn2 = torch.zeros((1,), dtype=torch.int32, device=gaudi)
    chain_speculative_sampling_triton(
        sp2,
        sa2,
        sn2,
        torch.tensor([[0, 1, 2]], dtype=torch.int64, device=gaudi),
        r_idx[:1],
        r_nxt[:1],
        r_sib[:1],
        torch.full((1, 3), 0.5, dtype=torch.float32, device=gaudi),
        torch.tensor([0.5], dtype=torch.float32, device=gaudi),
        tp_s,
        dp_chain,
        1.0,
        1.0,
        True,
    )
    assert sn2.cpu().tolist() == [2]
    assert sp2[sa2[0, :3].to(torch.int64)].cpu().tolist() == [1, 2, 3]


def test_draft_factory_wrapper_and_move_accept_seams(gaudi, router_context):
    """Exercise DraftBackendFactory, attn_backend_wrapper, and MoveAcceptTokensToTargetKVCache."""
    from types import SimpleNamespace
    from sglang.srt.layers.attention.attention_registry import attn_backend_wrapper
    from sglang.srt.speculative.draft_utils import DraftBackendFactory
    from sglang.srt.speculative.spec_utils import move_accept_tokens_to_target_kvcache
    from sglang_gaudirt.attention import GaudiAttnBackend, GaudiMultiStepDraftBackend

    # 1. DraftBackendFactory via register_oot_draft_attention_backend (no HookRegistry)
    fake_runner = SimpleNamespace(
        device=gaudi,
        draft_attention_backend="gaudi",
        server_args=SimpleNamespace(
            page_size=16,
            context_length=256,
            max_running_requests=8,
            speculative_num_draft_tokens=4,
            speculative_eagle_topk=1,
            speculative_num_steps=3,
        ),
        model_config=SimpleNamespace(
            context_len=256,
            hf_config=SimpleNamespace(),
            hf_text_config=SimpleNamespace(),
            get_num_kv_heads=lambda _tp: 4,
            head_dim=128,
            num_attention_heads=16,
            sliding_window_size=None,
            is_encoder_decoder=False,
        ),
        tp_size=1,
        page_size=16,
        kv_cache_dtype=torch.bfloat16,
        req_to_token_pool=SimpleNamespace(
            size=8,
            max_context_len=256,
            req_to_token=torch.zeros((8, 256), dtype=torch.int32, device=gaudi),
            mamba_pool=None,
        ),
        token_to_kv_pool=SimpleNamespace(page_size=16),
        is_draft_worker=True,
    )
    factory = DraftBackendFactory(fake_runner, topk=1, speculative_num_steps=3)
    dec_be = factory.create_decode_backend()
    assert isinstance(dec_be, GaudiMultiStepDraftBackend)
    ext_be = factory.create_draft_extend_backend()
    assert isinstance(ext_be, GaudiAttnBackend)

    # 2. attn_backend_wrapper via register_oot_attention_wrapper for hybrid GDN draft worker
    from sglang.srt.configs.qwen3_next import Qwen3NextConfig

    gdn_cfg = Qwen3NextConfig(
        num_hidden_layers=2,
        hidden_size=256,
        intermediate_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    fake_runner.model_config.hf_config = gdn_cfg
    fake_runner.model_config.hf_text_config = gdn_cfg
    wrapped = attn_backend_wrapper(fake_runner, ext_be)
    assert wrapped is ext_be

    # 3. MambaPool conv-window dedup capability is declaratively disabled for OOT Gaudi
    from sglang.srt.platforms import current_platform

    assert current_platform.is_out_of_tree()
    assert current_platform.capabilities.mamba_conv_window_dedup is False

    # 4. Upstream eagle_sample runs natively on Gaudi (greedy + stochastic target-only)
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.speculative.eagle_utils import eagle_sample

    logits = torch.tensor(
        [[0.0, 10.0, 0.0, 0.0], [0.0, 0.0, 10.0, 0.0], [0.0, 0.0, 0.0, 10.0]],
        dtype=torch.float32,
        device=gaudi,
    )
    verify_in = SimpleNamespace(
        draft_token=torch.tensor([0, 1, 2], dtype=torch.int64, device=gaudi),
        draft_token_num=3,
        max_tree_depth=3,
        tree_topk=1,
        retrieve_index=torch.tensor([[0, 1, 2]], dtype=torch.int64, device=gaudi),
        retrieve_next_token=torch.tensor([[1, 2, -1]], dtype=torch.int64, device=gaudi),
        retrieve_next_sibling=torch.tensor([[-1, -1, -1]], dtype=torch.int64, device=gaudi),
        draft_probs=None,
    )
    logits_out = SimpleNamespace(next_token_logits=logits, next_token_logits_vocab_shard=None)
    with get_parallel().override(tp_group=SimpleNamespace(world_size=1)):
        for is_greedy in (True, False):
            s_info = SimpleNamespace(
                is_all_greedy=is_greedy,
                acc_additive_penalties=None,
                acc_scaling_penalties=None,
                logit_bias=None,
                has_watermark_candidates=False,
                sampling_seed=None,
                need_min_p_sampling=False,
                need_top_k_sampling=not is_greedy,
                need_top_p_sampling=not is_greedy,
                temperatures=torch.tensor([[1.0]], dtype=torch.float32, device=gaudi),
                top_ks=torch.tensor([2], dtype=torch.int32, device=gaudi),
                top_ps=torch.tensor([0.95], dtype=torch.float32, device=gaudi),
            )
            b_sample = SimpleNamespace(
                device=gaudi,
                is_idle=False,
                forward_mode=ForwardMode.TARGET_VERIFY,
                seq_lens=torch.tensor([10], dtype=torch.int32, device=gaudi),
                sampling_info=s_info,
                return_logprob=False,
            )
            pred_s, acc_len_s, acc_idx_s = eagle_sample(verify_in, b_sample, logits_out)
            assert acc_len_s.cpu().tolist() == [3]
            assert pred_s[acc_idx_s[0].to(torch.int64)].cpu().tolist() == [1, 2, 3]

    # 5. move_accept_tokens_to_target_kvcache via MoveAcceptTokensToTargetKVCache BaseFusedOp
    moved = []

    class _FakeKV:
        def move_kv_cache(self, tgt, src):
            moved.append((tgt.clone(), src.clone()))

    class _FakeAlloc:
        def get_kvcache(self):
            return _FakeKV()

    batch = SimpleNamespace(
        device=gaudi,
        seq_lens=torch.tensor([4], dtype=torch.int32, device=gaudi),
        req_pool_indices=torch.tensor([0], dtype=torch.int64, device=gaudi),
        out_cache_loc=torch.tensor([10, 11, 12], dtype=torch.int64, device=gaudi),
        req_to_token_pool=SimpleNamespace(
            req_to_token=torch.arange(16, dtype=torch.int32, device=gaudi).view(1, 16)
        ),
        spec_info=SimpleNamespace(tree_topk=1),
    )
    # Linear chain fast path: 0-copy no-op
    move_accept_tokens_to_target_kvcache(
        batch,
        torch.tensor([[0, 1, -1]], dtype=torch.int32, device=gaudi),
        torch.tensor([1], dtype=torch.int32, device=gaudi),
        _FakeAlloc(),
    )
    assert moved == []

    # General tree (topk > 1): fixed-shape zero-padded slot relocation under forbid_sync()
    batch.spec_info = SimpleNamespace(tree_topk=2)
    with torch.gaudi.forbid_sync():
        move_accept_tokens_to_target_kvcache(
            batch,
            torch.tensor([[0, 2, -1]], dtype=torch.int32, device=gaudi),
            torch.tensor([1], dtype=torch.int32, device=gaudi),
            _FakeAlloc(),
        )
    assert [(t.cpu().tolist(), s.cpu().tolist()) for t, s in moved] == [([4, 5, 0], [10, 12, 0])]

    # 6. D2.3 zero-sync gate: GaudiSampler 12B scalar logprobs + all device speculative ops
    from sglang_gaudirt.sampler import GaudiSampler
    from sglang_gaudirt.speculative import (
        gaudi_build_tree_kernel_efficient,
        gaudi_speculative_sampling,
        gaudi_top_k_renorm_prob,
        gaudi_top_p_renorm_prob,
        gaudi_verify_tree_greedy,
    )

    rng = torch.Generator().manual_seed(314)
    logits_lp = (torch.randn((2, 4099), generator=rng, dtype=torch.float32) * 2.0).to(torch.bfloat16)
    logits_lp_d = logits_lp.to(gaudi)
    temps_d = torch.tensor([0.8, 0.8], dtype=torch.float32, device=gaudi)
    top_ps_d = torch.tensor([0.95, 1.0], dtype=torch.float32, device=gaudi)
    top_ks_d = torch.tensor([16, -1], dtype=torch.int32, device=gaudi)
    pos_s = torch.tensor([10, 20], dtype=torch.int32, device=gaudi)
    seeds_s = torch.tensor([77, 88], dtype=torch.int32, device=gaudi)
    with get_parallel().override(tp_group=SimpleNamespace(world_size=1, device_group=None)):
        sampler = GaudiSampler()
        for greedy_flag in (True, False):
            lout = SimpleNamespace(
                next_token_logits=logits_lp_d.clone(),
                next_token_logprobs=None,
            )
            sinfo = SimpleNamespace(
                is_all_greedy=greedy_flag,
                temperatures=temps_d,
                top_ps=top_ps_d,
                top_ks=top_ks_d,
                min_ps=None,
                need_min_p_sampling=False,
                sampling_seed=seeds_s,
                has_custom_logit_processor=False,
                custom_logit_processor=None,
                penalizer_orchestrator=None,
                grammar_masks=None,
                grammars=None,
            )
            with torch.gaudi.forbid_sync():
                tok_ids = sampler.forward(
                    lout,
                    sinfo,
                    return_logprob=True,
                    top_logprobs_nums=[0, 0],
                    token_ids_logprobs=[None, None],
                    positions=pos_s,
                )
            torch.gaudi.synchronize(torch.device(gaudi).index)
            assert lout.next_token_logprobs is not None
            got_ids = tok_ids.cpu().long()
            got_lp = lout.next_token_logprobs.cpu().float()
            scale = 1.0 if greedy_flag else (1.0 / 0.8)
            ref_lsm = torch.nn.functional.log_softmax(logits_lp.float() * scale, dim=-1)
            ref_lp = ref_lsm[torch.arange(2), got_ids]
            torch.testing.assert_close(got_lp, ref_lp, rtol=1e-2, atol=1e-2)

    # All speculative tree / renorm ops execute with 0 host syncs under forbid_sync()
    bs_t, topk_t, steps_t, k_t = 2, 2, 3, 6
    bonus_d = torch.tensor([10, 10], dtype=torch.int64, device=gaudi)
    draft_d = torch.tensor([[15, 20, 30, 40, 50], [11, 22, 33, 44, 55]], dtype=torch.int64, device=gaudi)
    sel_d = torch.tensor([[0, 1, 2, 3, 5], [0, 1, 2, 4, 6]], dtype=torch.int64, device=gaudi)
    par_d = torch.tensor([[-1, 0, 1, 2], [-1, 0, 1, 2]], dtype=torch.int64, device=gaudi)
    sl_t = torch.tensor([10, 25], dtype=torch.int32, device=gaudi)
    p_ren = torch.softmax(torch.randn((2, 4099), generator=rng), dim=-1).to(gaudi)
    tk_r = torch.tensor([5, 16], dtype=torch.int32, device=gaudi)
    tp_r = torch.tensor([0.7, 0.9], dtype=torch.float32, device=gaudi)
    tpred_t = torch.tensor([[20, 99, 50, 99, 99, 99], [11, 33, 88, 55, 88, 77]], dtype=torch.int64, device=gaudi)
    op_g = torch.empty((bs_t * k_t,), dtype=torch.int32, device=gaudi)
    ai_g = torch.empty((bs_t, 4), dtype=torch.int32, device=gaudi)
    an_g = torch.empty((bs_t,), dtype=torch.int32, device=gaudi)
    tp_s = torch.zeros((bs_t, k_t, 64), dtype=torch.float32, device=gaudi)
    tp_s[0, 0, 20] = 1.0
    tp_s[0, 2, 50] = 1.0
    tp_s[0, 5, 63] = 1.0
    tp_s[1, 0, 62] = 1.0
    us_s = torch.full((bs_t, k_t), 0.5, dtype=torch.float32, device=gaudi)
    uf_s = torch.tensor([0.5, 0.5], dtype=torch.float32, device=gaudi)
    op_s = torch.empty((bs_t * k_t,), dtype=torch.int32, device=gaudi)
    ai_s = torch.empty((bs_t, 4), dtype=torch.int32, device=gaudi)
    an_s = torch.empty((bs_t,), dtype=torch.int32, device=gaudi)
    with torch.gaudi.forbid_sync():
        tmask, tpos, tridx, trnxt, trsib, tcands = gaudi_build_tree_kernel_efficient(
            bonus_d, par_d, sel_d, draft_d, sl_t, 35, topk_t, steps_t, k_t
        )
        pk_out = gaudi_top_k_renorm_prob(p_ren, tk_r)
        pp_out = gaudi_top_p_renorm_prob(p_ren, tp_r)
        gaudi_verify_tree_greedy(
            op_g, ai_g, an_g, tcands.view(bs_t, k_t), tridx, trnxt, trsib, tpred_t, topk=topk_t
        )
        gaudi_speculative_sampling(
            op_s, ai_s, an_s, tcands.view(bs_t, k_t), tridx, trnxt, trsib,
            us_s, uf_s, tp_s, None, 1.0, 1.0, True, False
        )
    torch.gaudi.synchronize(torch.device(gaudi).index)
    assert tpos.cpu().tolist() == [10, 11, 11, 12, 12, 12, 25, 26, 26, 27, 27, 28]
    assert an_g.cpu().tolist() == [2, 3]
    assert an_s.cpu().tolist() == [2, 0]
    assert op_s.cpu()[5].item() == 63 and op_s.cpu()[6].item() == 62
    torch.testing.assert_close(pk_out.cpu().sum(dim=-1), torch.ones(2), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(pp_out.cpu().sum(dim=-1), torch.ones(2), rtol=1e-4, atol=1e-4)


def test_d3_yoco_engram_eplb_ragged_verify_and_graph_guards(gaudi, router_context, tmp_path) -> None:
    """D3 gates: YoCo capability/defaults, hot-path forbid_sync + GC freeze,
    async Engram lookup, ragged verify cache locs & kernels, and EPLB 2x shadow replicas."""
    from types import SimpleNamespace

    from sglang.kernels.ops.attention.dsv4.attn_metadata_kernels import (
        ExpandPrefillCausally,
    )
    from sglang.kernels.ops.moe.eplb_map_record import (
        eplb_map_and_record,
        record_physical_counts,
    )
    from sglang.kernels.ops.speculative.dspark.dspark_schedule import (
        ScheduleVerifyLensTopk,
    )
    from sglang.kernels.ops.speculative.dspark.dspark_verify_window import (
        ScatterCompactToStrided,
    )
    from sglang.srt.eplb.expert_location_dispatch import ExpertLocationDispatchInfo
    from sglang.srt.layers.engram import EngramEmbedding, EngramLookup, PendingEngramLookup
    from sglang.srt.layers.moe.topk import TopK
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.speculative.dspark_components.dspark_planner import (
        DSparkScheduleConfig,
    )
    from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout
    from sglang_gaudirt.graph_runner import GaudiFullGraphBackend
    from sglang_gaudirt.ops import _topk_gaudi
    from sglang_gaudirt.platform import GaudiSRTPlatform
    from sglang_gaudirt.speculative import gaudi_assign_extend_cache_locs

    # 1. Platform capabilities & GC freeze defaults
    plat = GaudiSRTPlatform()
    assert plat.capabilities.graph_capture is True
    assert plat.capabilities.decoder_swa_bounded_replay is True

    # 2. GaudiFullGraphBackend.replay() enforces torch.gaudi.forbid_sync()
    backend = object.__new__(GaudiFullGraphBackend)
    sync_forbidden_inside = []

    class _FakeGraph:
        def replay(self):
            sync_forbidden_inside.append(torch.gaudi.is_sync_forbidden())
            with pytest.raises(RuntimeError, match="forbid_sync"):
                torch.gaudi.synchronize(torch.device(gaudi).index)

    backend._graphs = {"k": _FakeGraph()}
    backend._outputs = {"k": "ok"}
    assert backend.replay("k", None) == "ok"
    assert sync_forbidden_inside == [True]

    # 3. Ragged gaudi_assign_extend_cache_locs + DSpark ragged verify ops under forbid_sync()
    bs = 4
    width = 6
    pool_len = 64
    req_to_token = torch.arange(bs * pool_len, dtype=torch.int32, device=gaudi).view(bs, pool_len)
    req_pool_indices = torch.tensor([2, 0, 3, 1], dtype=torch.int32, device=gaudi)
    start_off = torch.tensor([5, 10, 2, 20], dtype=torch.int32, device=gaudi)
    verify_lens = torch.tensor([1, 6, 0, 3], dtype=torch.int32, device=gaudi)
    end_off = start_off + verify_lens
    with torch.gaudi.forbid_sync():
        packed_locs = gaudi_assign_extend_cache_locs(
            req_pool_indices, req_to_token, start_off, end_off, bs, width, gaudi
        )
    torch.gaudi.synchronize(torch.device(gaudi).index)
    expected_locs = []
    req_cpu = req_pool_indices.cpu().tolist()
    s_cpu = start_off.cpu().tolist()
    l_cpu = verify_lens.cpu().tolist()
    for b in range(bs):
        for j in range(l_cpu[b]):
            expected_locs.append(req_cpu[b] * pool_len + s_cpu[b] + j)
    expected_locs += [0] * (bs * width - len(expected_locs))
    assert packed_locs.shape == (bs * width,)
    assert packed_locs.cpu().tolist() == expected_locs

    # Ragged ExpandPrefillCausally + ScheduleVerifyLensTopk + ScatterCompactToStrided (0 sync)
    v_lens = torch.tensor([2, 5, 1, 4], dtype=torch.int32, device=gaudi)
    layout = RaggedVerifyLayout.from_verify_lens(
        verify_lens_cpu=[2, 5, 1, 4], device=gaudi, grid=[16]
    )
    seq_lens = torch.tensor([10, 20, 8, 15], dtype=torch.int32, device=gaudi) + v_lens
    conf = torch.tensor(
        [[0.9, 0.2, 0.1, 0.1, 0.1], [0.95, 0.9, 0.85, 0.8, 0.1], [0.1, 0.1, 0.1, 0.1, 0.1], [0.8, 0.7, 0.6, 0.1, 0.1]],
        dtype=torch.float32,
        device=gaudi,
    )
    compact_logits = torch.arange(16 * 8, dtype=torch.float32, device=gaudi).view(16, 8)
    with torch.gaudi.forbid_sync():
        exp = ExpandPrefillCausally.execute(
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            extend_seq_lens=layout.verify_lens,
            extend_start_loc=layout.extend_start_loc,
            seq_lens_cpu=None,
            extend_seq_lens_cpu=None,
            num_tokens=layout.graph_num_tokens,
            padded_num_tokens=layout.graph_num_tokens,
        )
        sched_lens = ScheduleVerifyLensTopk.execute(
            confidence=conf,
            budget=8,
            cfg=DSparkScheduleConfig(gamma=5),
        )
        strided = ScatterCompactToStrided.execute(
            compact=compact_logits,
            layout=layout,
            fill_value=-1.0e4,
            point_mass_fill=True,
            verify_num_draft_tokens=6,
        )
    torch.gaudi.synchronize(torch.device(gaudi).index)
    assert exp.seq_lens_casual.shape == (16,)
    assert int(sched_lens.cpu().sum().item()) == 4 + 8
    assert strided.shape == (4 * 6, 8)
    # Row 0 (len 2) takes compact rows 0, 1; padded row 2 gets fill_value
    torch.testing.assert_close(strided[0].cpu(), compact_logits[0].cpu())
    torch.testing.assert_close(strided[1].cpu(), compact_logits[1].cpu())

    # 4. EPLB 2x shadow replicas in _topk_gaudi + non-CUDA eplb_map_and_record (0 sync)
    num_logical = 16
    num_physical = 20  # 4 hot experts replicated 2x
    all_phys = torch.full((num_logical, 2), -1, dtype=torch.int32, device=gaudi)
    num_valid = torch.ones((num_logical,), dtype=torch.int32, device=gaudi)
    for e in range(num_logical):
        all_phys[e, 0] = e
    for idx, hot in enumerate((0, 3, 7, 11)):
        all_phys[hot, 1] = num_logical + idx
        num_valid[hot] = 2
    rank_dispatch = torch.arange(num_logical, dtype=torch.int32, device=gaudi)
    rank_dispatch[0] = 16
    dyn_info = ExpertLocationDispatchInfo(
        ep_dispatch_algorithm="dynamic",
        partial_logical_to_rank_dispatch_physical_map=rank_dispatch,
        partial_logical_to_all_physical_map=all_phys,
        partial_logical_to_all_physical_map_num_valid=num_valid,
        num_physical_experts=num_physical,
        rank_invariant=True,
    )
    router = TopK(top_k=2, layer_id=0, is_draft=False)
    r_logits = torch.zeros((4, num_logical), dtype=torch.bfloat16, device=gaudi)
    r_logits[:, 0] = 5.0
    r_logits[:, 3] = 4.0
    load_buf = torch.zeros((num_physical,), dtype=torch.int32, device=gaudi)
    valid_tok = torch.tensor(3, dtype=torch.int32, device=gaudi)
    with torch.gaudi.forbid_sync():
        out_dyn = _topk_gaudi(
            router, r_logits, r_logits, expert_location_dispatch_info=dyn_info
        )
        mapped = eplb_map_and_record(
            out_dyn.topk_ids, None, load_buf, valid_tok
        )
        record_physical_counts(mapped[:2], load_buf)
    torch.gaudi.synchronize(torch.device(gaudi).index)
    # Row-parity rank_invariant dynamic dispatch splits logical expert 0 across [0, 16]
    # and logical expert 3 across [3, 17] deterministically by row index % 2!
    got_ids = out_dyn.topk_ids.cpu().tolist()
    assert got_ids == [[0, 3], [16, 17], [0, 3], [16, 17]]
    # First 3 rows counted once + first 2 rows counted again -> 0:3, 3:3, 16:2, 17:2
    counts = load_buf.cpu().tolist()
    assert counts[0] == 3 and counts[3] == 3 and counts[16] == 2 and counts[17] == 2

    # 5. Async Engram lookup Fork/Join path (verifies PendingEngramLookup lifecycle)
    emb_mod = object.__new__(EngramEmbedding)
    emb_mod.tp_size = 2
    emb_mod.peer = None
    emb_mod.host_table = None
    emb_mod.staged_by_scheduler = False
    emb_mod.dim = 4
    emb_mod.lookup = EngramLookup.ALL_REDUCE
    emb_mod._owned_rows = lambda idx: torch.ones((*idx.shape, 4), dtype=torch.bfloat16, device=idx.device)
    waited = []

    class _FakeWork:
        def wait(self):
            waited.append(True)
            return True

    class _FakeComm:
        disabled = False
        supports_async_fork_join = True

        def all_reduce_async(self, t):
            t.mul_(2.0)
            return _FakeWork()

    fake_comm = _FakeComm()
    fake_tp = SimpleNamespace(world_size=2, get_available_device_comm=lambda: fake_comm)
    with get_parallel().override(
        tp_group=fake_tp, tp_size=2, attn_tp_size=2, attn_dp_size=1, moe_tp_size=2
    ):
        pending = emb_mod.start_async_lookup(torch.zeros((3, 2), dtype=torch.int64, device=gaudi))
        assert isinstance(pending, PendingEngramLookup)
        assert waited == []
        res = pending.wait()
        assert waited == [True]
        assert res.shape == (3, 2, 4)
        torch.testing.assert_close(res.cpu().float(), torch.full((3, 2, 4), 2.0))


def test_platform_compile_backend_and_oot_decoration():
    """Verify GaudiPlatform advertises `gaudi` compile backend and OOT `patch_model` routes through it."""
    import torch_gaudirt  # noqa: F401
    from sglang.srt.compilation import torch_compile_decoration
    from sglang.srt.platforms import current_platform
    from sglang.srt.utils.device import get_compiler_backend
    from sglang_gaudirt.platform import GaudiSRTPlatform

    plat = GaudiSRTPlatform()
    assert plat.get_compile_backend() == "gaudi"
    assert plat.get_compile_backend("default") == "gaudi"
    if current_platform.is_out_of_tree():
        assert get_compiler_backend() == "gaudi"
        # set_torch_compile_config() must succeed cleanly without touching Inductor config.
        torch_compile_decoration.set_torch_compile_config()
    assert "gaudi" in torch._dynamo.list_backends()

