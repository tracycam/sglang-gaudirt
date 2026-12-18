# SPDX-License-Identifier: Apache-2.0
"""Host-side architectural boundary & unit tests for `sglang-gaudirt` v2.0.

Dependency tiers:
  1. Pure-stdlib boundary & AST syntax guards (always run, zero torch/sglang needed).
  2. Pure-PyTorch speculative & helper math tests (run whenever `torch` + `numpy` are installed).
  3. SGLang OOT contract tests (run whenever upstream `sglang` with `SRTPlatform`
     and `BaseFusedOp` is installed; cleanly skipped in minimal host CI without SGLang).
"""

from __future__ import annotations

import ast
import importlib
import pathlib
import re
from types import SimpleNamespace

import pytest

PKG_ROOT = pathlib.Path(__file__).resolve().parents[1] / "sglang_gaudirt"


def _require_torch():
    return pytest.importorskip("torch", reason="requires PyTorch")


def _require_sglang_oot():
    _require_torch()
    try:
        importlib.import_module("sglang.srt.platforms.interface")
        importlib.import_module("sglang.kernels.fused_op")
        importlib.import_module("sglang.srt.model_executor.forward_batch_info")
    except Exception as exc:
        pytest.skip(
            f"requires a compatible SGLang runtime environment with OOT SRTPlatform ({exc})"
        )


def test_zero_legacy_debt_boundaries() -> None:
    """Enforce zero Synapse, HCL, Dynamo/FX, direct `gaudirt`, `sys.modules` or `sgl_kernel` hacks."""
    forbidden_patterns = [
        r"\bimport\s+gaudirt\b",
        r"\bfrom\s+gaudirt\b",
        r"\bsynapse\b",
        r"\bhabana\b",
        r"\btorch\._dynamo\b",
        r"\btorch\.compile\b",
        r"\bmsgspec\b",
        r"\bdeepseek_v4\b",
        r"\bDeepseekV4\b",
        r"\bsys\.modules\b",
        r"\bHookRegistry\b",
        r"\bimport\s+sgl_kernel\b",
        r"\bfrom\s+sgl_kernel\b",
        r"_gaudi_is_linear_chain",
        r"_MROPE_UNIFORM_HINT",
        r"note_forward_batch_mrope",
    ]
    py_files = sorted(PKG_ROOT.glob("*.py"))
    assert len(py_files) >= 8, f"Expected v2.0 package modules, got {py_files}"
    for path in py_files:
        text = path.read_text(encoding="utf-8")
        # Syntax validity check across every plugin module (zero runtime deps).
        ast.parse(text, filename=str(path))
        for pat in forbidden_patterns:
            assert not re.search(pat, text), (
                f"Forbidden legacy pattern {pat!r} found in {path.name}"
            )


def test_speculative_pure_pytorch_kernels() -> None:
    """Verify tree-mask reconstruction on CPU and zero-sync speculative ops on Gaudi."""
    torch = _require_torch()
    from sglang_gaudirt.speculative import (
        gaudi_reconstruct_indices_from_tree_mask,
        gaudi_speculative_sampling,
        gaudi_top_k_renorm_prob,
        gaudi_top_p_renorm_prob,
        gaudi_verify_tree_greedy,
    )

    # 1. Tree reconstruction for a linear chain of length K=4 (pure PyTorch, works on CPU & Gaudi)
    bs, k = 2, 4
    tril = torch.tril(torch.ones((k, k), dtype=torch.bool)).unsqueeze(0).expand(bs, k, k).reshape(-1)
    seq_lens = torch.tensor([10, 20], dtype=torch.int64)
    positions = torch.empty((bs * k,), dtype=torch.int64)
    r_idx = torch.empty((bs, k), dtype=torch.int64)
    r_nxt = torch.empty((bs, k), dtype=torch.int64)
    r_sib = torch.empty((bs, k), dtype=torch.int64)
    gaudi_reconstruct_indices_from_tree_mask(
        tril, seq_lens, positions, r_idx, r_nxt, r_sib, bs, k
    )
    assert positions.tolist() == [10, 11, 12, 13, 20, 21, 22, 23]
    assert r_nxt[0].tolist() == [1, 2, 3, -1]
    assert r_sib[0].tolist() == [-1, -1, -1, -1]

    # 2. Device-native verify & renorm kernels require a Gaudi device (zero CPU fallback).
    import os

    selected = os.environ.get("GAUDI_TEST_MODULE_ID")
    if selected is None or not hasattr(torch, "gaudi") or not torch.gaudi.is_available():
        return
    dev = f"gaudi:{int(selected)}"
    r_idx_d, r_nxt_d, r_sib_d = r_idx.to(dev), r_nxt.to(dev), r_sib.to(dev)
    candidates = torch.tensor([[5, 6, 7, 8], [1, 2, 3, 4]], dtype=torch.int64, device=dev)
    target_pred = torch.tensor([[6, 7, 99, 0], [42, 0, 0, 0]], dtype=torch.int64, device=dev)
    predicts = torch.zeros((bs * k,), dtype=torch.int32, device=dev)
    acc_idx = torch.full((bs, k), -1, dtype=torch.int32, device=dev)
    acc_num = torch.zeros((bs,), dtype=torch.int32, device=dev)

    probs = torch.tensor([[0.5, 0.3, 0.15, 0.05]], dtype=torch.float32, device=dev)
    tk2 = torch.tensor([2], dtype=torch.int32, device=dev)
    tp75 = torch.tensor([0.75], dtype=torch.float32, device=dev)
    tp = torch.zeros((1, 4, 4), dtype=torch.float32, device=dev)
    tp[0, 0, 1] = 1.0  # accepts cand[0,1]=1
    tp[0, 1, 2] = 1.0  # accepts cand[0,2]=2
    tp[0, 2, 3] = 1.0  # rejects cand[0,3]=0 -> final samples 3
    dp = torch.zeros_like(tp)
    s_pred = torch.zeros((4,), dtype=torch.int32, device=dev)
    s_acc = torch.full((1, 4), -1, dtype=torch.int32, device=dev)
    s_num = torch.zeros((1,), dtype=torch.int32, device=dev)
    s_cands = torch.tensor([[0, 1, 2, 0]], dtype=torch.int64, device=dev)
    s_u = torch.full((1, 4), 0.5, dtype=torch.float32, device=dev)
    s_uf = torch.tensor([0.5], dtype=torch.float32, device=dev)

    with torch.gaudi.forbid_sync():
        gaudi_verify_tree_greedy(
            predicts, acc_idx, acc_num, candidates, r_idx_d, r_nxt_d, r_sib_d, target_pred, topk=1
        )
        pk = gaudi_top_k_renorm_prob(probs, tk2)
        pp = gaudi_top_p_renorm_prob(probs, tp75)
        gaudi_speculative_sampling(
            predicts=s_pred,
            accept_index=s_acc,
            accept_token_num=s_num,
            candidates=s_cands,
            retrive_index=r_idx_d[:1],
            retrive_next_token=r_nxt_d[:1],
            retrive_next_sibling=r_sib_d[:1],
            uniform_samples=s_u,
            uniform_samples_for_final_sampling=s_uf,
            target_probs=tp,
            draft_probs=dp,
            use_rejection_sampling=False,
        )
    torch.gaudi.synchronize(int(selected))

    assert acc_num.cpu().tolist() == [2, 0]
    assert acc_idx.cpu()[0, :3].tolist() == [0, 1, 2]
    assert predicts.cpu()[acc_idx.cpu()[0, :3].long()].tolist() == [6, 7, 99]
    assert acc_idx.cpu()[1, :1].tolist() == [4]
    assert predicts.cpu()[4].item() == 42
    assert torch.allclose(pk.cpu(), torch.tensor([[0.625, 0.375, 0.0, 0.0]]), atol=1e-5)
    assert torch.allclose(pp.cpu(), torch.tensor([[0.625, 0.375, 0.0, 0.0]]), atol=1e-5)
    assert s_num.cpu().tolist() == [2]
    assert s_pred.cpu()[s_acc.cpu()[0, :3].long()].tolist() == [1, 2, 3]

    # E2 P0-4 Gate: Verify sibling prob_acc + parent-shared coin + threshold_acc + threshold_single
    # + block_verification fail-fast rejection!
    t_ridx = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=dev)
    t_rnxt = torch.tensor([[1, -1, -1, -1]], dtype=torch.int32, device=dev)
    t_rsib = torch.tensor([[-1, 2, -1, -1]], dtype=torch.int32, device=dev)
    t_cand = torch.tensor([[0, 1, 2, 0]], dtype=torch.int64, device=dev)
    t_tp = torch.zeros((1, 4, 4), dtype=torch.float32, device=dev)
    t_tp[0, 0, 1] = 0.2
    t_tp[0, 0, 2] = 0.25  # cumulative prob_acc at sibling 2 = 0.45
    t_tp[0, 0, 3] = 0.55
    t_tp[0, 2, 0] = 1.0
    # Parent coin=0.35 -> sibling1(0.2) rejected, sibling2(prob_acc=0.45 > 0.35) ACCEPTED!
    t_u = torch.tensor([[0.35, 0.99, 0.99, 0.99]], dtype=torch.float32, device=dev)
    t_uf = torch.tensor([0.0], dtype=torch.float32, device=dev)
    t_pred = torch.zeros((4,), dtype=torch.int32, device=dev)
    t_acc = torch.full((1, 4), -1, dtype=torch.int32, device=dev)
    t_num = torch.zeros((1,), dtype=torch.int32, device=dev)
    gaudi_speculative_sampling(
        t_pred, t_acc, t_num, t_cand, t_ridx, t_rnxt, t_rsib,
        t_u, t_uf, t_tp, None, threshold_single=1.0, threshold_acc=1.0,
        use_rejection_sampling=False,
    )
    torch.gaudi.synchronize(int(selected))
    assert t_num.cpu().tolist() == [1] and t_acc.cpu()[0, :2].tolist() == [0, 2]
    assert t_pred.cpu()[0].item() == 2 and t_pred.cpu()[2].item() == 0

    # With coin=0.6, threshold_acc=1.0 rejects both (0.45 < 0.6) -> samples 3;
    # with threshold_acc=0.5, 0.6 * 0.5 = 0.30 < 0.45 -> accepts sibling 2!
    t_u2 = torch.tensor([[0.60, 0.99, 0.99, 0.99]], dtype=torch.float32, device=dev)
    gaudi_speculative_sampling(
        t_pred, t_acc, t_num, t_cand, t_ridx, t_rnxt, t_rsib,
        t_u2, t_uf, t_tp, None, threshold_single=1.0, threshold_acc=1.0,
        use_rejection_sampling=False,
    )
    torch.gaudi.synchronize(int(selected))
    assert t_num.cpu().tolist() == [0] and t_pred.cpu()[0].item() == 3

    gaudi_speculative_sampling(
        t_pred, t_acc, t_num, t_cand, t_ridx, t_rnxt, t_rsib,
        t_u2, t_uf, t_tp, None, threshold_single=1.0, threshold_acc=0.5,
        use_rejection_sampling=False,
    )
    torch.gaudi.synchronize(int(selected))
    assert t_num.cpu().tolist() == [1] and t_pred.cpu()[0].item() == 2

    with pytest.raises(NotImplementedError):
        gaudi_speculative_sampling(
            t_pred, t_acc, t_num, t_cand, t_ridx, t_rnxt, t_rsib,
            t_u2, t_uf, t_tp, torch.zeros_like(t_tp),
            use_rejection_sampling=True, block_verification=True,
        )

    # Chain rejection with compact upstream uniform_samples=[bs, gamma=k-1] and draft_probs=[bs, gamma, V]
    cb, ck, cv = 3, 6, 16
    cg = ck - 1
    c_cand = torch.tensor(
        [[0, 1, 2, 3, 4, 5], [0, 6, 7, 8, 9, 10], [0, 2, 4, 6, 8, 10]],
        dtype=torch.int64, device=dev,
    )
    c_ridx = torch.arange(cb * ck, dtype=torch.int64, device=dev).view(cb, ck)
    c_rnxt = torch.tensor([[1, 2, 3, 4, 5, -1]] * cb, dtype=torch.int64, device=dev)
    c_rsib = torch.full((cb, ck), -1, dtype=torch.int64, device=dev)
    c_u = torch.tensor(
        [
            [0.1, 0.9, 0.1, 0.1, 0.1],  # b=0: acc step1 (1), rej step2 -> sample row1 residual
            [0.9, 0.1, 0.1, 0.1, 0.1],  # b=1: rej step1 -> sample row0 residual
            [0.1, 0.1, 0.1, 0.1, 0.1],  # b=2: acc all 5 -> bonus from row5 pure target
        ],
        dtype=torch.float32, device=dev,
    )
    c_uf = torch.tensor([0.5, 0.5, 0.5], dtype=torch.float32, device=dev)
    c_tp = torch.zeros((cb, ck, cv), dtype=torch.float32)
    c_dp = torch.zeros((cb, cg, cv), dtype=torch.float32)
    c_tp[0, 0, 1], c_dp[0, 0, 1] = 0.8, 0.5
    c_tp[0, 1, 2], c_dp[0, 1, 2] = 0.1, 0.5
    c_tp[0, 1, 13], c_dp[0, 1, 13] = 0.9, 0.1
    c_tp[1, 0, 6], c_dp[1, 0, 6] = 0.1, 0.5
    c_tp[1, 0, 14], c_dp[1, 0, 14] = 0.9, 0.1
    for s in range(cg):
        tok = int(c_cand[2, s + 1].item())
        c_tp[2, s, tok], c_dp[2, s, tok] = 0.9, 0.5
    c_tp[2, cg, 15] = 1.0
    c_pred = torch.zeros((cb * ck,), dtype=torch.int32, device=dev)
    c_acc = torch.full((cb, ck), -1, dtype=torch.int32, device=dev)
    c_num = torch.zeros((cb,), dtype=torch.int32, device=dev)
    gaudi_speculative_sampling(
        c_pred, c_acc, c_num, c_cand, c_ridx, c_rnxt, c_rsib,
        c_u, c_uf, c_tp.to(dev), c_dp.to(dev),
        threshold_single=1.0, threshold_acc=1.0, use_rejection_sampling=True,
    )
    torch.gaudi.synchronize(int(selected))
    assert c_num.cpu().tolist() == [1, 0, 5]
    assert c_pred.cpu()[0].item() == 1 and c_pred.cpu()[1].item() == 13
    assert c_pred.cpu()[6].item() == 14
    assert c_pred.cpu()[12:18].tolist() == [2, 4, 6, 8, 10, 15]


def test_kv_bucket_len_alignment_and_clamping() -> None:
    _require_sglang_oot()
    from sglang_gaudirt.attention import _bucket_kv_len

    assert _bucket_kv_len(1, 16, 4096) == 64
    assert _bucket_kv_len(64, 16, 4096) == 64
    assert _bucket_kv_len(65, 16, 4096) == 128
    assert _bucket_kv_len(1024, 16, 4096) == 1024
    assert _bucket_kv_len(1025, 16, 4096) == 2048
    assert _bucket_kv_len(5000, 16, 4096) == 4096
    assert _bucket_kv_len(10, 16, 32) == 32


def test_paged_allocator_extend_and_decode_exact_on_cpu() -> None:
    _require_sglang_oot()
    torch = _require_torch()
    from sglang_gaudirt.kv_pool import GaudiPagedTokenToKVPoolAllocator

    class _DummyKV:
        pass

    page_size = 16
    alloc = GaudiPagedTokenToKVPoolAllocator(
        size=160,  # 10 usable pages (page ids 1..10; page 0 is reserved padding)
        page_size=page_size,
        dtype=torch.bfloat16,
        device="cpu",
        kvcache=_DummyKV(),
        need_sort=False,
    )

    # Extend 2 requests from prefix=0: lens 20 (2 pages) and 16 (1 page).
    pre = torch.tensor([0, 0], dtype=torch.int64)
    seq = torch.tensor([20, 16], dtype=torch.int64)
    last_loc = torch.tensor([-1, -1], dtype=torch.int64)
    out = alloc.alloc_extend(pre, pre, seq, seq, last_loc, extend_num_tokens=36)
    assert out is not None and out.shape == (36,)
    # Req 0 gets page 1 (16..31) + first 4 slots of page 2 (32..35)
    assert out[:20].tolist() == list(range(16, 36))
    # Req 1 gets page 3 (48..63)
    assert out[20:].tolist() == list(range(48, 64))
    assert len(alloc.free_pages) == 7  # pages 4..10 remain

    # Decode step 1: req 0 goes 20->21 (in-page: last_loc=35 -> 36),
    # req 1 goes 16->17 (new page 4 -> 64).
    dec_seq = torch.tensor([21, 17], dtype=torch.int64)
    dec_last = torch.tensor([35, 63], dtype=torch.int64)
    dec_out = alloc.alloc_decode(dec_seq, dec_seq, dec_last)
    assert dec_out is not None and dec_out.tolist() == [36, 64]
    assert len(alloc.free_pages) == 6  # pages 5..10 remain

    # Pure in-page decode fast path (num_new_pages == 0): req 0 goes 21->22, req 1 goes 17->18.
    dec_seq2 = torch.tensor([22, 18], dtype=torch.int64)
    dec_last2 = torch.tensor([36, 64], dtype=torch.int64)
    dec_out2 = alloc.alloc_decode(dec_seq2, dec_seq2, dec_last2)
    assert dec_out2 is not None and dec_out2.tolist() == [37, 65]
    assert len(alloc.free_pages) == 6

    # Extend continuation on partial page: req 0 goes 22->35 (10 slots in page 2 + 3 slots in page 5).
    pre2 = torch.tensor([22], dtype=torch.int64)
    seq2 = torch.tensor([35], dtype=torch.int64)
    last2 = torch.tensor([37], dtype=torch.int64)
    out2 = alloc.alloc_extend(pre2, pre2, seq2, seq2, last2, extend_num_tokens=13)
    assert out2 is not None
    assert out2.tolist() == list(range(38, 48)) + [80, 81, 82]
    assert len(alloc.free_pages) == 5

    # OOM check: requesting more pages than free returns None cleanly.
    oom_pre = torch.tensor([0], dtype=torch.int64)
    oom_seq = torch.tensor([160], dtype=torch.int64)
    assert alloc.alloc_extend(oom_pre, oom_pre, oom_seq, oom_seq, torch.tensor([-1]), 160) is None


def test_gdn_qkvzba_split_oot_math() -> None:
    _require_sglang_oot()
    torch = _require_torch()
    from sglang.kernels.ops.attention.triton_gdn_fused_proj import (
        fused_qkvzba_split_reshape_cat,
        fused_qkvzba_split_reshape_cat_contiguous,
    )
    from sglang_gaudirt.ops import _gaudi_fused_qkvzba_split_contiguous

    T, Hk, Hv, Dk, Dv = 5, 4, 8, 16, 16
    q = torch.randn(T, Hk * Dk)
    k = torch.randn(T, Hk * Dk)
    v = torch.randn(T, Hv * Dv)
    z = torch.randn(T, Hv * Dv)
    b = torch.randn(T, Hv)
    a = torch.randn(T, Hv)

    # Contiguous format: [all_q | all_k | all_v | all_z], [all_b | all_a]
    mixed_qkvz_c = torch.cat([q, k, v, z], dim=-1)
    mixed_ba_c = torch.cat([b, a], dim=-1)
    mq_ref, z_ref, b_ref, a_ref = fused_qkvzba_split_reshape_cat_contiguous(
        mixed_qkvz_c, mixed_ba_c, Hk, Hv, Dk, Dv
    )
    mq_g, z_g, b_g, a_g = _gaudi_fused_qkvzba_split_contiguous(
        None, mixed_qkvz_c, mixed_ba_c, Hk, Hv, Dk, Dv
    )
    assert torch.equal(mq_ref, torch.cat([q, k, v], dim=-1))
    assert torch.equal(mq_g, mq_ref)
    assert torch.equal(z_g, z_ref)
    assert torch.equal(b_g, b_ref)
    assert torch.equal(a_g, a_ref)

    # Interleaved format: per-qk-group [q_g, k_g, v_g, z_g]
    v_per_g = Hv // Hk
    q_g = q.view(T, Hk, Dk)
    k_g = k.view(T, Hk, Dk)
    v_g = v.view(T, Hk, v_per_g * Dv)
    z_g_in = z.view(T, Hk, v_per_g * Dv)
    mixed_qkvz_i = torch.cat([q_g, k_g, v_g, z_g_in], dim=-1).reshape(T, -1)
    b_g_in = b.view(T, Hk, v_per_g)
    a_g_in = a.view(T, Hk, v_per_g)
    mixed_ba_i = torch.cat([b_g_in, a_g_in], dim=-1).reshape(T, -1)
    mq_i, z_i, b_i, a_i = fused_qkvzba_split_reshape_cat(
        mixed_qkvz_i, mixed_ba_i, Hk, Hv, Dk, Dv
    )
    assert torch.equal(mq_i, mq_ref)
    assert torch.equal(z_i, z_ref)
    assert torch.equal(b_i, b_ref)
    assert torch.equal(a_i, a_ref)


def test_zero_hook_registry_and_official_oot_registrations() -> None:
    """Assert 0 runtime HookRegistry entries and full official OOT registration coverage."""
    _require_sglang_oot()
    from sglang.kernels.fused_op import BaseFusedOp
    from sglang.kernels.ops.attention.fla.fused_norm_gate import FusedRMSNormGated
    from sglang.kernels.ops.attention.fla.layernorm_gated import RMSNorm as GatedRMSNorm
    from sglang.kernels.ops.attention.triton_gdn_fused_proj import (
        FusedQkvzbaSplitReshapeCat,
        FusedQkvzbaSplitReshapeCatContiguous,
    )
    from sglang.kernels.ops.elementwise.elementwise import FusedSigmoidMul
    from sglang.kernels.ops.sampling.renorm import TopKRenormProb, TopPRenormProb
    from sglang.kernels.ops.speculative.cache_locs import (
        AssignDraftCacheLocsContiguous,
    )
    from sglang.kernels.ops.speculative.eagle import (
        FillAcceptOutCacheLoc,
        FillBonusTokens,
    )
    from sglang.kernels.ops.speculative.gather_spec_extras import GatherSpecExtras
    from sglang.kernels.ops.speculative.reject_sampling import ChainSpeculativeSampling
    from sglang.kernels.ops.speculative.spec_tree import VerifyTreeGreedy
    from sglang.kernels.ops.speculative.verify_sampling import (
        TreeSpeculativeSamplingTargetOnly,
    )
    from sglang.srt.layers.attention.attention_registry import (
        OOT_ATTENTION_BACKENDS,
        OOT_ATTENTION_WRAPPERS,
        OOT_DRAFT_ATTENTION_BACKENDS,
    )
    from sglang.srt.mem_cache.allocation import AssignReqToTokenPool
    from sglang.srt.plugins.hook_registry import HookRegistry
    from sglang.srt.speculative.eagle_utils import BuildTreeKernelEfficient
    from sglang.srt.speculative.spec_utils import MoveAcceptTokensToTargetKVCache
    from sglang_gaudirt import register_plugins
    from sglang_gaudirt.ops import register_gaudi_ops
    from sglang_gaudirt.platform import GaudiSRTPlatform

    register_plugins()
    register_gaudi_ops()

    # Zero runtime HookRegistry monkey-patches are allowed in sglang-gaudirt.
    assert sum(len(v) for v in HookRegistry._hooks.values()) == 0

    plat = GaudiSRTPlatform()
    assert plat.capabilities.supports_triton is False
    assert plat.capabilities.mamba_conv_window_dedup is False

    assert "dsv4" in OOT_ATTENTION_BACKENDS.get("gaudi", {})
    assert "gaudi" in OOT_ATTENTION_WRAPPERS
    for name in ("gaudi", "dsv4"):
        entry = OOT_DRAFT_ATTENTION_BACKENDS.get("gaudi", {}).get(name, {})
        assert "decode" in entry and "extend" in entry

    from sglang.srt.layers.activation import GeluAndMul
    from sglang.srt.layers.utils.multi_platform import MultiPlatformOp
    gaudi_ops = BaseFusedOp._oot_forward_registry.get("gaudi", {})
    for op_cls in (
        GatedRMSNorm,
        FusedRMSNormGated,
        FusedSigmoidMul,
        FusedQkvzbaSplitReshapeCatContiguous,
        AssignReqToTokenPool,
        VerifyTreeGreedy,
        BuildTreeKernelEfficient,
        MoveAcceptTokensToTargetKVCache,
        ChainSpeculativeSampling,
        TreeSpeculativeSamplingTargetOnly,
        TopKRenormProb,
        TopPRenormProb,
    ):
        assert op_cls in gaudi_ops, f"Missing BaseFusedOp OOT registration for {op_cls.__name__}"
    # Pure-PyTorch zero-sync micro-ops must dispatch directly to upstream forward_native,
    # NOT carry redundant OOT wrapper registrations in sglang-gaudirt.
    for redundant_cls in (
        FusedQkvzbaSplitReshapeCat,
        AssignDraftCacheLocsContiguous,
        FillBonusTokens,
        FillAcceptOutCacheLoc,
        GatherSpecExtras,
    ):
        assert redundant_cls not in gaudi_ops, (
            f"Redundant BaseFusedOp OOT wrapper must stay deleted for {redundant_cls.__name__}"
        )
    assert GeluAndMul not in MultiPlatformOp._oot_forward_registry.get("gaudi", {})


def test_platform_contract_metadata() -> None:
    _require_sglang_oot()
    from sglang.srt.platforms.interface import PlatformEnum
    from sglang_gaudirt.graph_runner import GaudiFullGraphBackend, GaudiGraphRunner
    from sglang_gaudirt.kv_pool import (
        GaudiMHATokenToKVPool,
        GaudiPagedTokenToKVPoolAllocator,
    )
    from sglang_gaudirt.platform import GaudiSRTPlatform

    plat = GaudiSRTPlatform()
    assert plat._enum == PlatformEnum.OOT
    assert plat.device_type == "gaudi"
    assert plat.device_name == "gaudi"
    assert plat.get_device() == "gaudi"
    assert plat.get_device(2) == "gaudi:2"
    assert plat.get_dispatch_key_name() == "gaudi"
    assert plat.get_torch_distributed_backend_str() == "gaudi"
    assert plat.get_default_attention_backend() == "gaudi"
    assert plat.capabilities.graph_capture is True
    assert plat.support_cuda_graph() is True
    assert plat.support_mamba_cache_extra_buffer() is True
    assert plat.support_piecewise_cuda_graph() is False
    assert plat.get_graph_runner_cls() is GaudiGraphRunner
    assert plat.get_full_graph_backend_cls() is GaudiFullGraphBackend
    assert plat.get_kv_pool_cls(kind="mha") is GaudiMHATokenToKVPool
    assert plat.get_paged_allocator_cls() is GaudiPagedTokenToKVPoolAllocator


def test_graph_runner_bucket_admission() -> None:
    _require_sglang_oot()
    torch = _require_torch()
    from sglang_gaudirt.attention import GaudiAttnBackend
    from sglang_gaudirt.graph_runner import _backend_can_run_graph

    # Dense MHA backend checks its own graph_kv_bucket_len via can_run_graph_batch.
    dense_be = SimpleNamespace(graph_kv_bucket_len=1024, max_context_len=8192)
    dense_be.can_run_graph_batch = lambda b, extra=0: GaudiAttnBackend.can_run_graph_batch(
        dense_be, b, extra
    )
    batch = SimpleNamespace(seq_lens_cpu=torch.tensor([128, 1024]), max_seq_len_override=None)
    assert _backend_can_run_graph(dense_be, batch)
    assert not _backend_can_run_graph(dense_be, batch, extra=1)
    batch.seq_lens_cpu = None
    assert not _backend_can_run_graph(dense_be, batch)
    batch.max_seq_len_override = 1020
    assert _backend_can_run_graph(dense_be, batch, extra=4)
    assert not _backend_can_run_graph(dense_be, batch, extra=5)

    # Length-orthogonal backend (no can_run_graph_batch, e.g. GaudiCompressedAttnBackend)
    # is always admitted across 1..128K with zero bucket checks in graph_runner.
    ortho_be = SimpleNamespace(max_context_len=131072)
    assert _backend_can_run_graph(ortho_be, batch, extra=128)


def test_ue8m0_normalization_and_mxfp4_repack_and_oot_hooks() -> None:
    _require_sglang_oot()
    torch = _require_torch()
    from sglang_gaudirt.platform import GaudiSRTPlatform
    from sglang_gaudirt.quantization import (
        pack_ue8m0_linear,
        repack_mxfp4_nk_to_gaudirt_kn,
    )

    # Two rows in one checkpoint block can require different exponents.
    w = torch.ones(32, 64)
    w[0, 0], w[1, 1], w[2] = 448, -448, 0
    w = w.to(torch.float8_e4m3fn)
    scale = torch.tensor([[120, 118]], dtype=torch.uint8)
    packed, channel = pack_ue8m0_linear(w, scale, (32, 32))
    assert channel.shape == (32,) and channel.dtype == torch.float32
    assert channel[2] == 1 and channel[0] == 2**-6 and channel[3] == 2**-14
    assert packed.float().abs().max() <= 240
    assert packed.float()[0, 0] == 224 and packed.float()[1, 1] == -224
    expected = w.float() * torch.tensor([2**-7, 2**-9]).repeat_interleave(32)
    assert torch.equal(packed.float() * channel[:, None], expected)
    assert torch.equal(pack_ue8m0_linear(w, scale.view(torch.float8_e8m0fnu).float(),
                                        (32, 32))[0].float(), packed.float())

    # 2. Pure bit-level OCP MXFP4 [E, N, K/2] -> GaudiRT [E, K, N/2] nibble transpose:
    E, N, K = 2, 6, 64
    nib = torch.randint(0, 16, (E, N, K), dtype=torch.uint8)
    w_nk = (nib[..., 0::2] | (nib[..., 1::2] << 4)).contiguous()
    sc_nk = torch.randint(100, 130, (E, N, K // 32), dtype=torch.uint8)
    w_kn, sc_kn = repack_mxfp4_nk_to_gaudirt_kn(w_nk, sc_nk)
    assert tuple(w_kn.shape) == (E, K, N // 2)
    assert tuple(sc_kn.shape) == (E, K // 32, N)
    # Unpack [E, K, N/2] (lo=even n, hi=odd n) and assert bit-exact match with nib.transpose(1, 2)!
    unpacked = torch.empty((E, K, N), dtype=torch.uint8)
    unpacked[..., 0::2] = w_kn & 0x0F
    unpacked[..., 1::2] = (w_kn >> 4) & 0x0F
    assert torch.equal(unpacked, nib.transpose(1, 2))
    assert torch.equal(sc_kn, sc_nk.transpose(1, 2))

    # 3. Platform OOT hooks exposed cleanly on GaudiSRTPlatform (pure resources only)
    plat = GaudiSRTPlatform()
    assert callable(plat.register_host_memory)
    assert callable(plat.host_mapping_is_hugepage)
    pool = plat.get_kv_pool_cls(kind="dsv4")
    assert pool.__name__ == "GaudiCompressedKVPool"
    assert pool.paged_token_bytes(512, 128, torch.bfloat16) == (1024, 256)
    assert pool.paged_token_bytes(512, 128, torch.float8_e4m3fn) == (528, 132)
    assert pool.paged_token_bytes(512, 128, torch.uint8) == (272, 68)
    with pytest.raises(ValueError, match="Unsupported Gaudi KV cache dtype"):
        pool.paged_token_bytes(512, 128, torch.float16)
    # Operator and attention-backend hooks must live in BaseFusedOp / OOT_ATTENTION_BACKENDS,
    # never on SRTPlatform.
    removed_platform_ops = (
        "get_mhc_ops",
        "apply_silu_and_mul_clamp",
        "apply_dsv4_wo_a",
        "get_dsv4_attn_backend_cls",
        "has_dsv4_rope_tail",
        "apply_dsv4_rope_tail",
        "apply_engram_gate",
        "apply_engram_gather",
        "rope_cache_initialization_context",
        "prepare_rope_cache",
        "get_speculative_tree_reconstruction_fn",
    )
    for attr in removed_platform_ops:
        assert not hasattr(plat, attr), f"Stale operator method {attr} found on GaudiSRTPlatform"


def test_topk_rejects_unhandled_router_inputs(router_context) -> None:
    _require_sglang_oot()
    torch = _require_torch()
    from sglang.srt.layers.moe.topk import TopK
    from sglang_gaudirt.ops import _topk_gaudi

    router = TopK(top_k=6, layer_id=20, is_draft=True)
    logits = torch.zeros(2, 384)
    with pytest.raises(ValueError, match="sigmoid"):
        _topk_gaudi(router, logits, logits, dynamic_expert_bias=logits)
    with pytest.raises(NotImplementedError, match="ROCm"):
        _topk_gaudi(router, logits, logits, router_logits_partials=logits)


def test_swiglu_limit_contract() -> None:
    for mod_name in ("ops.py", "quantization.py"):
        src = (PKG_ROOT / mod_name).read_text(encoding="utf-8")
        assert "swiglu_limit" in src, f"{mod_name} must honor moe_runner_config.swiglu_limit"



def test_ue8m0_channel_rounding_and_invalid_scales():
    _require_sglang_oot()
    torch = _require_torch()
    from sglang_gaudirt.quantization import pack_ue8m0_linear

    # All finite E4M3FN bytes, including both signs and subnormal halfway cases.
    codes = torch.arange(256, dtype=torch.uint8)
    w = codes[(codes & 127) != 127].view(torch.float8_e4m3fn).reshape(1, -1)
    s = torch.full((1, 8), 127, dtype=torch.uint8)
    q, c = pack_ue8m0_linear(w, s, (1, 32))
    assert c.item() == 2
    assert torch.equal(q.view(torch.uint8), (w.float() / 2).to(w.dtype).view(torch.uint8))
    for invalid in (s[:, :7], s.fill_(255), torch.full_like(s, 1.5, dtype=torch.float32)):
        with pytest.raises(ValueError):
            pack_ue8m0_linear(w, invalid, (1, 32))
    with pytest.raises(ValueError):
        pack_ue8m0_linear(w, s.fill_(254), (1, 32))


def test_tree_mask_padding_node_and_branching() -> None:
    """Verify strict lower-triangular ancestor reconstruction with empty padding rows and 1D/2D buffers."""
    torch = _require_torch()
    from sglang_gaudirt.speculative import gaudi_reconstruct_indices_from_tree_mask

    fns = [gaudi_reconstruct_indices_from_tree_mask]
    try:
        from sglang.kernels.ops.speculative.reconstruct_tree import (
            ReconstructTreeFromMask,
            reconstruct_indices_from_tree_mask_native,
        )

        op = ReconstructTreeFromMask()
        fns.extend([reconstruct_indices_from_tree_mask_native, op.forward_native])
    except Exception:
        pass

    # 1. Empty padding node at index 1 (regression for old depths=row_sum-1 & false parent=0 bug)
    pad_mask = torch.tensor([[[1, 0, 0], [0, 0, 0], [1, 0, 1]]], dtype=torch.bool)
    seq_len = torch.tensor([31], dtype=torch.int32)
    for fn in fns:
        pos = torch.empty((3,), dtype=torch.int64)
        idx = torch.empty((1, 3), dtype=torch.int64)
        child = torch.empty((1, 3), dtype=torch.int64)
        sib = torch.empty((1, 3), dtype=torch.int64)
        fn(pad_mask, seq_len, pos, idx, child, sib, 1, 3)
        assert pos.tolist() == [31, 31, 32]
        assert idx.tolist() == [[0, 1, 2]]
        assert child.tolist() == [[2, -1, -1]]
        assert sib.tolist() == [[-1, -1, -1]]

    # 2. Batched mix: batch 0 = branching 4-node tree; batch 1 = padding at idx 1 & 3
    mix_mask = torch.tensor(
        [
            [[1, 0, 0, 0], [1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 1]],
            [[1, 0, 0, 0], [0, 0, 0, 0], [1, 0, 1, 0], [0, 0, 0, 0]],
        ],
        dtype=torch.bool,
    )
    seq_lens = torch.tensor([31, 100], dtype=torch.int32)
    for fn in fns:
        # 2D output layout
        pos = torch.empty((8,), dtype=torch.int64)
        idx = torch.empty((2, 4), dtype=torch.int64)
        child = torch.empty((2, 4), dtype=torch.int64)
        sib = torch.empty((2, 4), dtype=torch.int64)
        fn(mix_mask, seq_lens, pos, idx, child, sib, 2, 4)
        assert pos.tolist() == [31, 32, 32, 33, 100, 100, 101, 100]
        assert idx.tolist() == [[0, 1, 2, 3], [4, 5, 6, 7]]
        assert child.tolist() == [[1, 3, -1, -1], [2, -1, -1, -1]]
        assert sib.tolist() == [[-1, 2, -1, -1], [-1, -1, -1, -1]]

        # 1D flattened output layout
        pos1 = torch.empty((8,), dtype=torch.int64)
        idx1 = torch.empty((8,), dtype=torch.int64)
        child1 = torch.empty((8,), dtype=torch.int64)
        sib1 = torch.empty((8,), dtype=torch.int64)
        fn(mix_mask.reshape(-1), seq_lens, pos1, idx1, child1, sib1, 2, 4)
        assert pos1.tolist() == pos.tolist()
        assert idx1.tolist() == idx.reshape(-1).tolist()
        assert child1.tolist() == child.reshape(-1).tolist()
        assert sib1.tolist() == sib.reshape(-1).tolist()


def test_platform_purified_and_speculative_admission() -> None:
    """Verify GaudiSRTPlatform exposes pure resource hooks and accurate speculative admission."""
    _require_torch()
    try:
        import sglang.srt.arg_groups.speculative_hook as spec_hook
        from sglang_gaudirt.platform import GaudiSRTPlatform
    except Exception as exc:
        pytest.skip(f"requires SGLang SRTPlatform & speculative_hook ({exc})")

    plat = GaudiSRTPlatform()
    for algo in ("NGRAM", "EAGLE", "EAGLE3", "NEXTN", "STANDALONE", "eagle", "nextn"):
        assert plat.supports_speculative_algorithm(algo) is True, f"{algo} should be admitted"
    for algo in ("DFLASH", "FROZEN_KV_MTP", "UNKNOWN"):
        assert plat.supports_speculative_algorithm(algo) is False, f"{algo} should be rejected"

    removed_platform_ops = (
        "get_mhc_ops",
        "apply_silu_and_mul_clamp",
        "apply_dsv4_wo_a",
        "get_dsv4_attn_backend_cls",
        "has_dsv4_rope_tail",
        "apply_dsv4_rope_tail",
        "apply_engram_gate",
        "apply_engram_gather",
        "rope_cache_initialization_context",
        "prepare_rope_cache",
        "get_speculative_tree_reconstruction_fn",
    )
    for attr in removed_platform_ops:
        assert not hasattr(plat, attr), f"Stale operator method {attr} found on GaudiSRTPlatform"
    assert callable(plat.register_host_memory)
    assert callable(plat.host_mapping_is_hugepage)

    # Exercise upstream speculative_hook OOT admission checks with GaudiSRTPlatform active.
    orig_plat = spec_hook.current_platform
    spec_hook.current_platform = plat
    try:
        for algo in ("EAGLE", "EAGLE3", "NEXTN", "STANDALONE", "NGRAM", "DSPARK"):
            spec_hook._check_oot_speculative_algorithm(algo, "gaudi")
        with pytest.raises(ValueError, match="DFLASH"):
            spec_hook._check_oot_speculative_algorithm("DFLASH", "gaudi")
    finally:
        spec_hook.current_platform = orig_plat


def test_server_args_resolve_once_speculative_algorithms(tmp_path) -> None:
    """Full ServerArgs.resolve_once() admission regression for EAGLE family, NGRAM, and DFLASH."""
    import json

    _require_torch()
    try:
        import sglang.srt.arg_groups.speculative_hook as spec_hook
        import sglang.srt.platforms as plat_mod
        from sglang.srt.configs.model_config import ModelConfig  # noqa: F401
        from sglang.srt.server_args import ServerArgs
        from sglang_gaudirt.platform import GaudiSRTPlatform
    except Exception as exc:
        pytest.skip(f"requires full SGLang ModelConfig runtime deps ({exc})")

    cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "num_hidden_layers": 2,
        "vocab_size": 1024,
        "max_position_embeddings": 2048,
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    plat = GaudiSRTPlatform()
    orig_p, orig_sh_p = plat_mod.current_platform, spec_hook.current_platform
    plat_mod.current_platform = plat
    spec_hook.current_platform = plat
    try:
        for algo, expected in (
            ("NGRAM", "NGRAM"),
            ("EAGLE", "EAGLE"),
            ("EAGLE3", "EAGLE3"),
            ("NEXTN", "EAGLE"),
            ("STANDALONE", "STANDALONE"),
            ("DSPARK", "DSPARK"),
        ):
            kw = dict(model_path=str(tmp_path), device="gaudi", speculative_algorithm=algo)
            if algo in ("EAGLE", "EAGLE3", "STANDALONE", "DSPARK"):
                kw["speculative_draft_model_path"] = str(tmp_path)
            if algo == "NGRAM":
                kw["speculative_num_draft_tokens"] = 4
                kw["speculative_ngram_max_bfs_breadth"] = 1
            sa = ServerArgs(**kw)
            sa.resolve_once()
            assert sa.resolved_dict()["speculative_algorithm"] == expected

        sa_bad = ServerArgs(
            model_path=str(tmp_path),
            device="gaudi",
            speculative_algorithm="DFLASH",
            speculative_draft_model_path=str(tmp_path),
        )
        with pytest.raises(ValueError, match="DFLASH"):
            sa_bad.resolve_once()
    finally:
        plat_mod.current_platform = orig_p
        spec_hook.current_platform = orig_sh_p


def test_server_args_resolve_once_dsv41_yoco_and_gc_defaults(tmp_path) -> None:
    """Verify DSV4.1 YoCo bounded replay resolution and GC freeze default on GaudiSRTPlatform."""
    import json

    _require_torch()
    try:
        import sglang.srt.platforms as plat_mod
        from sglang.srt.server_args import ServerArgs
        from sglang_gaudirt.platform import GaudiSRTPlatform
    except Exception as exc:
        pytest.skip(f"requires SGLang ServerArgs & GaudiSRTPlatform ({exc})")

    cfg = {
        "architectures": ["DeepseekV4ForCausalLM"],
        "model_type": "deepseek_v41",
        "vocab_size": 1024,
        "hidden_size": 256,
        "intermediate_size": 512,
        "moe_intermediate_size": 128,
        "num_hidden_layers": 6,
        "num_attention_heads": 8,
        "num_key_value_heads": 1,
        "head_dim": 64,
        "n_routed_experts": 8,
        "num_experts_per_tok": 2,
        "sliding_window": 128,
        "compress_ratios": [0, 1, 1, 1, 1, 1],
        "kv_source_layer_ids": [1, 3],
        "index_source_layer_ids": [1, 3, 5],
        "index_n_heads": 32,
        "index_head_dim": 128,
        "index_topk": 512,
        "candidate_source_layer_id": 3,
        "max_position_embeddings": 4096,
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    plat = GaudiSRTPlatform()
    orig_p = plat_mod.current_platform
    plat_mod.current_platform = plat
    try:
        # 1. TP-only (dp=1) auto-enables YoCo bounded replay and GC freeze default
        sa_tp = ServerArgs(model_path=str(tmp_path), device="gaudi", tp_size=4)
        sa_tp.resolve_once()
        res_tp = sa_tp.resolved_dict()
        assert res_tp["enable_decoder_swa_bounded_replay"] is True
        assert res_tp["gc_freeze_on_idle_secs"] == 5.0

        # 2. DP==TP (DP8+TP1) auto-enables YoCo bounded replay
        sa_dp8 = ServerArgs(
            model_path=str(tmp_path),
            device="gaudi",
            tp_size=8,
            attn_dp_size=8,
        )
        sa_dp8.resolve_once()
        assert sa_dp8.resolved_dict()["enable_decoder_swa_bounded_replay"] is True

        # 3. DP2+TP4 (attn_dp != tp) resolves cleanly to False without raising
        sa_dp2 = ServerArgs(
            model_path=str(tmp_path),
            device="gaudi",
            tp_size=8,
            attn_dp_size=2,
        )
        sa_dp2.resolve_once()
        assert sa_dp2.resolved_dict()["enable_decoder_swa_bounded_replay"] is False

        # 4. Explicit opt-out is honored
        sa_off = ServerArgs(
            model_path=str(tmp_path),
            device="gaudi",
            tp_size=4,
            enable_decoder_swa_bounded_replay=False,
        )
        sa_off.resolve_once()
        assert sa_off.resolved_dict()["enable_decoder_swa_bounded_replay"] is False
    finally:
        plat_mod.current_platform = orig_p


def test_base_fused_op_native_semantics_and_oot_dispatch() -> None:
    """Verify BaseFusedOp native numerics and OOT dispatch for SiluAndMulClamp and DSV4RopeTail."""
    torch = _require_torch()
    import torch.nn.functional as F

    try:
        from sglang.kernels.fused_op import BaseFusedOp
        from sglang.kernels.ops.activation.silu_and_mul_clamp import SiluAndMulClamp
        from sglang.kernels.ops.attention.dsv4.norm_rope import DSV4RopeTail
    except Exception as exc:
        pytest.skip(f"requires SGLang BaseFusedOp DSV4 ops ({exc})")

    # 1. SiluAndMulClamp.forward_native matches exact clamped SwiGLU
    torch.manual_seed(0)
    x = torch.randn(4, 16, dtype=torch.bfloat16) * 5.0
    out = torch.empty((4, 8), dtype=torch.bfloat16)
    limit = 3.5
    SiluAndMulClamp().forward_native(x, out, limit)
    g, u = x.chunk(2, dim=-1)
    ref = (F.silu(g.float().clamp(max=limit)) * u.float().clamp(-limit, limit)).to(torch.bfloat16)
    assert torch.equal(out, ref)

    # 2. DSV4RopeTail forward + inverse roundtrip (complex64 & float32, inplace=False & True)
    T, H, D, rope_dim = 5, 3, 128, 64
    q = torch.randn(T, H, D, dtype=torch.float32)
    angles = torch.randn(32, rope_dim // 2, dtype=torch.float32)
    freqs_c64 = torch.polar(torch.ones_like(angles), angles)
    freqs_f32 = torch.view_as_real(freqs_c64).flatten(-2).contiguous()
    pos = torch.tensor([0, 5, 11, 17, 31], dtype=torch.int32)

    rope_op = DSV4RopeTail()
    q_orig = q.clone()
    q_rot = rope_op.forward_native(q, freqs_c64, pos, inverse=False, inplace=False)
    # Out-of-place must never mutate caller input, and prefix [:-rope_dim] is preserved bit-exact.
    assert torch.equal(q, q_orig)
    assert torch.equal(q_rot[..., :-rope_dim], q_orig[..., :-rope_dim])
    # float32 table matches complex64 table bit-exact
    q_rot_f32 = rope_op.forward_native(q, freqs_f32, pos, inverse=False, inplace=False)
    assert torch.equal(q_rot, q_rot_f32)
    # Inverse roundtrip recovers original tensor
    q_back = rope_op.forward_native(q_rot, freqs_c64, pos, inverse=True, inplace=False)
    assert torch.allclose(q_back, q_orig, atol=1e-5, rtol=1e-5)
    # In-place mutates buffer and returns the same tensor object
    q_mut = q_orig.clone()
    ret = rope_op.forward_native(q_mut, freqs_c64, pos, inverse=False, inplace=True)
    assert ret is q_mut
    assert torch.equal(q_mut, q_rot)
    # positions=None uses pre-indexed [T, rope_dim//2] directly
    q_rot_pre = rope_op.forward_native(q_orig, freqs_c64[pos], None, inverse=False, inplace=False)
    assert torch.equal(q_rot_pre, q_rot)

    # 3. Verify BaseFusedOp.register_oot_forward registry mechanism accepts our Gaudi forward
    assert hasattr(BaseFusedOp, "register_oot_forward")


def test_engram_host_table_2mib_alignment_and_pmmu_lifecycle() -> None:
    """Verify OOT Engram _HostTable executes 2 MiB alignment -> THP collapse -> PMMU pin -> hugepage check."""
    _require_torch()
    try:
        import sglang.srt.layers.engram as engram_mod
        from sglang.srt.arg_groups.engram_config import EngramReplication
    except Exception as exc:
        pytest.skip(f"requires SGLang engram runtime deps ({exc})")

    events: list[str] = []
    registered: dict[str, int] = {}

    class _MockOOTPlatform:
        def is_out_of_tree(self) -> bool:
            return True

        def register_host_memory(self, tensor, nbytes: int) -> int:
            events.append("register")
            registered["ptr"] = int(tensor.data_ptr())
            registered["nbytes"] = int(nbytes)
            registered["tensor_nbytes"] = int(tensor.numel() * tensor.element_size())
            return 0xFFF0_8000_0020_0000

        def host_mapping_is_hugepage(self, dev_addr: int) -> bool:
            events.append("check_pmmu")
            return (int(dev_addr) >> 47) == 0x1FFE1

    orig_plat = engram_mod.current_platform
    orig_collapse = engram_mod._HostTable._collapse
    engram_mod.current_platform = _MockOOTPlatform()

    def _spy_collapse(self, tries: int = 3) -> None:
        events.append("collapse")

    engram_mod._HostTable._collapse = _spy_collapse
    try:
        # Odd non-2MiB-multiple size > 2 MiB: must round mapped size up to 4 MiB and align VA to 2 MiB.
        nbytes = 3 * 1024 * 1024 + 12345
        tbl = engram_mod._HostTable(EngramReplication.NONE, nbytes, "unit_test", None)
        huge = 2 * 1024 * 1024
        assert tbl.bytes.numel() == nbytes
        assert tbl.mapped_nbytes == 4 * 1024 * 1024
        assert tbl.bytes.data_ptr() % huge == 0
        assert registered["ptr"] == tbl.bytes.data_ptr()
        assert registered["nbytes"] == 4 * 1024 * 1024
        assert registered["tensor_nbytes"] == 4 * 1024 * 1024
        assert tbl.pmmu_hugepage is True
        assert events.index("register") < events.index("check_pmmu")
        if "collapse" in events:
            assert events.index("collapse") < events.index("register")

        # finish_load on OOT must never call _collapse after PMMU pin.
        pre_events = list(events)
        tbl.dirty = True
        tbl.finish_load("unit_test")
        assert events == pre_events
    finally:
        engram_mod.current_platform = orig_plat
        engram_mod._HostTable._collapse = orig_collapse


def test_b20_dynamic_slice_copy_base_fused_op():
    """Verify DynamicSliceCopy replaces memcpy_torch via official BaseFusedOp."""
    _require_sglang_oot()
    import torch
    from sglang.kernels.fused_op import BaseFusedOp
    from sglang.srt.layers import dp_attention
    from sglang_gaudirt import ops as gaudi_ops

    assert not hasattr(dp_attention, "memcpy_torch")
    assert issubclass(dp_attention.DynamicSliceCopy, BaseFusedOp)

    # Host / CPU correctness for both offset_src modes + negative / 0 / OOB edges.
    src = torch.arange(20, dtype=torch.int32).view(5, 4)
    dst = torch.full((4, 4), -1, dtype=torch.int32)
    dp_attention.memcpy(dst, src, 0, 2, 2, True)
    assert torch.equal(dst[:2], src[2:4]) and torch.equal(dst[2:], torch.full((2, 4), -1, dtype=torch.int32))

    dst2 = torch.full((5, 4), -1, dtype=torch.int32)
    dp_attention.memcpy(dst2, src, 0, 1, 3, False)
    assert torch.equal(dst2[1:4], src[0:3]) and (dst2[0] == -1).all() and (dst2[4] == -1).all()

    dst3 = torch.full((4, 4), -1, dtype=torch.int32)
    dp_attention.memcpy(dst3, src, 0, -1, 3, True)
    assert (dst3[0] == -1).all() and torch.equal(dst3[1:3], src[0:2]) and (dst3[3] == -1).all()

    # Verify Gaudi OOT registration dispatches device-scalar calls to slice_copy_dynamic_.
    calls = []
    orig_op = getattr(torch.ops.gaudi, "slice_copy_dynamic_", None)

    class _FakeOp:
        def __call__(self, d, s, o, z, offset_src):
            calls.append((d.shape, s.shape, o.tolist(), z.tolist(), offset_src))
            return d

    try:
        torch.ops.gaudi.slice_copy_dynamic_ = _FakeOp()
        op = dp_attention.DynamicSliceCopy()
        d_t = torch.zeros((8, 16), dtype=torch.bfloat16)
        s_t = torch.ones((16, 16), dtype=torch.bfloat16)
        gaudi_ops._dynamic_slice_copy_gaudi(
            op, d_t, s_t, 0, torch.tensor(4, dtype=torch.int64), torch.tensor(3, dtype=torch.int64), True
        )
        assert calls == [((8, 16), (16, 16), [4], [3], True)]
    finally:
        if orig_op is not None:
            torch.ops.gaudi.slice_copy_dynamic_ = orig_op
        else:
            delattr(torch.ops.gaudi, "slice_copy_dynamic_")


def test_b21_gaudi_communicator_and_zero_padding_parallel_state(monkeypatch):
    """Verify SRTPlatform.create_device_communicator, GaudiCommunicator variable-length RDMA
    dispatch, and removal of max(sizes) padding fallback in parallel_state.py."""
    _require_sglang_oot()
    torch = _require_torch()
    import torch.distributed as dist
    from sglang.srt.platforms.interface import SRTPlatform
    from sglang_gaudirt.communicator import GaudiCommunicator
    from sglang_gaudirt.platform import GaudiSRTPlatform

    # 1. Official SRTPlatform seam exists & parallel_state deleted max(sizes) padding fallback.
    assert hasattr(SRTPlatform, "create_device_communicator")
    pstate_path = (
        pathlib.Path(__file__).resolve().parents[2]
        / "sglang-oot-v1"
        / "python"
        / "sglang"
        / "srt"
        / "distributed"
        / "parallel_state.py"
    )
    if pstate_path.exists():
        pstate_src = pstate_path.read_text(encoding="utf-8")
        ast.parse(pstate_src, filename=str(pstate_path))
        assert "def get_available_device_comm(" in pstate_src
        assert "create_device_communicator(" in pstate_src
        assert "max_sz = max(sizes)" not in pstate_src
        assert "padded_in" not in pstate_src

    # 2. GaudiCommunicator delegates variable-length all_gather / reduce_scatter / all_to_all
    #    directly to ProcessGroupGaudi.*_v with exact unpadded element counts.
    calls = []

    class _FakePgBackend:
        def all_gather_v(self, send, recv, counts, on_comm_stream, slice_slot):
            calls.append(("ag_v", tuple(send.shape), tuple(recv.shape), list(counts), on_comm_stream, slice_slot))
            return recv

        def reduce_scatter_v(self, send, recv, recv_counts, reduce_op, on_comm_stream, slice_slot):
            calls.append(("rs_v", tuple(send.shape), tuple(recv.shape), list(recv_counts), reduce_op, on_comm_stream))
            return recv

        def all_to_all_v(self, send, recv, send_counts, recv_counts, on_comm_stream, slice_slot):
            calls.append(("a2a_v", list(send_counts), list(recv_counts), on_comm_stream))
            return recv

        def outplace_all_reduce(self, send, recv, reduce_op):
            calls.append(("ar_oop", tuple(send.shape), tuple(recv.shape), reduce_op))
            return recv

    class _FakeGroup:
        def _get_backend(self, dev):
            return _FakePgBackend()

    monkeypatch.setattr(dist, "get_world_size", lambda g: 4)
    monkeypatch.setattr(dist, "get_rank", lambda g: 0)
    monkeypatch.setattr(
        dist,
        "all_reduce",
        lambda t, op=dist.ReduceOp.SUM, group=None: calls.append(
            ("dist_ar", tuple(t.shape), op)
        ),
    )

    plat = GaudiSRTPlatform()
    comm = plat.create_device_communicator(
        group=_FakeGroup(), device=torch.device("cpu"), group_name="dp_test"
    )
    assert isinstance(comm, GaudiCommunicator)
    assert comm.available is True
    assert comm.disabled is True

    # DP4 1x8K unbalanced split: rank 0 has 8192 rows, ranks 1..3 have 0 rows -> zero padding!
    inp = torch.empty((8192, 16), dtype=torch.bfloat16)
    out = torch.empty((8192, 16), dtype=torch.bfloat16)
    with comm.change_state(enable=True):
        comm.all_gather(out, inp, sizes=[8192, 0, 0, 0])
        comm.reduce_scatter(out, inp, op=dist.ReduceOp.SUM, sizes=[8192, 0, 0, 0])
        comm.all_to_all_single(out[:4], inp[:4], output_split_sizes=[2, 0, 2, 0], input_split_sizes=[2, 1, 1, 0])
        comm.all_reduce(inp[:4])
        comm.outplace_all_reduce(inp[:4], out[:4])
    assert comm.disabled is True

    assert ("ag_v", (8192, 16), (8192, 16), [8192 * 16, 0, 0, 0], False, None) in calls
    assert ("rs_v", (8192, 16), (8192, 16), [8192 * 16, 0, 0, 0], "sum", False) in calls
    assert ("a2a_v", [32, 16, 16, 0], [32, 0, 32, 0], False) in calls
    assert ("dist_ar", (4, 16), dist.ReduceOp.SUM) in calls
    assert ("ar_oop", (4, 16), (4, 16), "sum") in calls


def test_b22_fork_join_async_overlap_seams(monkeypatch):
    """Verify B2.2 Fork-Join HW SOB async overlap ordering on GaudiCommunicator and
    SGLang DP/TBO/MoE transport seams (zero torch.cuda hardcodes, exact self-slice + Fork -> Comm -> Compute -> Join)."""
    _require_sglang_oot()
    torch = _require_torch()
    import types
    import torch.distributed as dist
    from sglang_gaudirt.communicator import GaudiCommunicator

    # 1. Verify syntax and capability-driven Fork-Join wiring in upstream transport/MoE files.
    oot_root = pathlib.Path(__file__).resolve().parents[2] / "sglang-oot-v1" / "python" / "sglang" / "srt"
    if oot_root.exists():
        for rel, required in (
            (
                "layers/dp_attention.py",
                ("def dp_gather_replicate_async(", "supports_native_gatherv", "supports_async_fork_join"),
            ),
            (
                "models/deepseek_common/moe_transport.py",
                ("def _wait_async_comm(", "dp_gather_replicate_async(", "all_gather_async("),
            ),
            (
                "models/deepseek_v4_platform_stage.py",
                ("_wait_async_comm(",),
            ),
            (
                "models/deepseek_v2.py",
                ("all_reduce_async(", "supports_async_fork_join", "can_merge_post_experts_all_reduce"),
            ),
        ):
            src_path = oot_root / rel
            src = src_path.read_text(encoding="utf-8")
            ast.parse(src, filename=str(src_path))
            for token in required:
                assert token in src, f"Missing {token!r} in {rel}"

    # 2. Verify thin delegation to ProcessGroupGaudi.*_async (zero event/self-copy duplication in
    #    sglang-gaudirt), fail-fast on unavailable multi-rank backend, and clean pynccl vs device_comm boundary.
    import sglang_gaudirt.communicator as comm_mod
    assert not hasattr(comm_mod, "_GaudiAsyncCommHandle")

    calls = []

    class _FakeWork:
        def __init__(self, tag: str):
            self.tag = tag
            self.waited = False

        def is_completed(self) -> bool:
            return True

        def wait(self) -> bool:
            self.waited = True
            calls.append(("wait", self.tag))
            return True

    class _FakePgBackend:
        def all_gather_v(self, send, recv, counts, on_comm_stream, slice_slot):
            return recv

        def reduce_scatter_v(self, send, recv, recv_counts, reduce_op, on_comm_stream, slice_slot):
            return recv

        def all_to_all_v(self, send, recv, send_counts, recv_counts, on_comm_stream, slice_slot):
            return recv

        def all_gather_v_async(self, recv, send, counts, slice_slot):
            calls.append(("ag_v_async", tuple(recv.shape), tuple(send.shape), list(counts), slice_slot))
            return _FakeWork("ag")

        def reduce_scatter_v_async(self, recv, send, recv_counts, reduce_op, slice_slot):
            calls.append(("rs_v_async", tuple(recv.shape), tuple(send.shape), list(recv_counts), str(reduce_op), slice_slot))
            return _FakeWork("rs")

        def all_reduce_async(self, tensor, reduce_op):
            calls.append(("ar_async", tuple(tensor.shape), str(reduce_op)))
            return _FakeWork("ar")

    class _FakeGroup:
        def _get_backend(self, dev):
            return _FakePgBackend()

    monkeypatch.setattr(dist, "get_world_size", lambda g: 4)
    monkeypatch.setattr(dist, "get_rank", lambda g: 1)

    comm = GaudiCommunicator(group=_FakeGroup(), device=torch.device("cpu"), group_name="b22_test")
    assert comm.available is True
    assert comm.supports_native_gatherv is True
    assert comm.supports_native_reduce_scatter is True
    assert comm.supports_async_fork_join is True

    # (a) Variable-length all_gather_async delegates directly to ProcessGroupGaudi.all_gather_v_async.
    local_in = torch.full((2, 8), 7.0, dtype=torch.bfloat16)
    global_out = torch.zeros((6, 8), dtype=torch.bfloat16)
    w_ag = comm.all_gather_async(global_out, local_in, sizes=[3, 2, 0, 1])
    calls.append(("shared_expert_compute",))
    w_ag.wait()
    assert calls == [
        ("ag_v_async", (6, 8), (2, 8), [24, 16, 0, 8], None),
        ("shared_expert_compute",),
        ("wait", "ag"),
    ]

    # (b) reduce_scatter_async delegates directly to ProcessGroupGaudi.reduce_scatter_v_async.
    calls.clear()
    global_in = torch.arange(6 * 8, dtype=torch.bfloat16).view(6, 8)
    local_out = torch.zeros((2, 8), dtype=torch.bfloat16)
    w_rs = comm.reduce_scatter_async(local_out, global_in, op=dist.ReduceOp.SUM, sizes=[3, 2, 0, 1])
    calls.append(("tbo_other_ubatch_compute",))
    w_rs.wait()
    assert calls == [
        ("rs_v_async", (2, 8), (6, 8), [24, 16, 0, 8], "sum", None),
        ("tbo_other_ubatch_compute",),
        ("wait", "rs"),
    ]

    # (c) all_reduce_async delegates directly to ProcessGroupGaudi.all_reduce_async.
    calls.clear()
    routed_out = torch.ones((4, 8), dtype=torch.bfloat16)
    w_ar = comm.all_reduce_async(routed_out, op=dist.ReduceOp.SUM)
    calls.append(("shared_expert_compute",))
    w_ar.wait()
    assert calls == [
        ("ar_async", (4, 8), "sum"),
        ("shared_expert_compute",),
        ("wait", "ar"),
    ]

    # (d) Multi-rank unavailable backend MUST fail fast (zero silent local-copy downgrade!).
    class _BrokenGroup:
        def _get_backend(self, dev):
            return None

    broken = GaudiCommunicator(group=_BrokenGroup(), device=torch.device("cpu"), group_name="broken")
    assert broken.available is False
    for fn in (
        lambda: broken.all_gather_async(global_out, local_in, sizes=[3, 2, 0, 1]),
        lambda: broken.reduce_scatter_async(local_out, global_in, sizes=[3, 2, 0, 1]),
        lambda: broken.all_reduce_async(routed_out),
    ):
        with pytest.raises(RuntimeError, match="unavailable"):
            fn()

    # (e) Capability boundary in parallel_state.py: get_available_pynccl_comm() must NOT return device_comm.
    pstate_path = oot_root / "distributed" / "parallel_state.py"
    if pstate_path.exists():
        pstate_src = pstate_path.read_text(encoding="utf-8")
        assert "def require_device_comm(" in pstate_src
        # Extract get_available_pynccl_comm body and confirm it checks self.pynccl_comm only.
        idx_fn = pstate_src.index("def get_available_pynccl_comm(")
        snippet = pstate_src[idx_fn : idx_fn + 300]
        assert "self.pynccl_comm" in snippet
        assert "get_available_device_comm" not in snippet


def test_b23_paged_indexer_and_no_kv_buckets(monkeypatch) -> None:
    """Pure-host B2.3 check: composable paged score+topk+block_max wiring and zero KV buckets."""
    _require_sglang_oot()
    torch = _require_torch()
    import inspect
    import sglang.srt.managers.scheduler_components.dp_attn as dp_attn_mod
    import sglang_gaudirt.compressed_attention as ca
    import sglang_gaudirt.graph_runner as gr

    # 1. Static KV buckets, dp_attn bucket-voting patch, and _fits_kv_bucket are completely gone.
    assert not hasattr(ca, "_DEFAULT_GRAPH_KV_BUCKETS")
    assert not hasattr(ca, "_parse_kv_buckets")
    assert not hasattr(ca, "_GaudiKvBucketVariants")
    assert "get_decode_graph_variants" not in ca.GaudiCompressedAttnBackend.__dict__
    assert not hasattr(ca.GaudiCompressedAttnBackend, "can_run_graph_batch")
    assert not hasattr(gr, "_fits_kv_bucket")
    assert "graph_kv_bucket_len" not in inspect.getsource(
        dp_attn_mod._local_decode_cuda_graph_vote
    )

    # 2. End-to-end host reference check of full / publish / consume wiring via stubbed B2.3 ops.
    def _ref_gather_strided_2d(table, row_ids, col_ids, out, row_lens=None, col_stride=1, val_shift=0):
        B, C = col_ids.shape
        for b in range(B):
            r = int(row_ids[b])
            lim = int(row_lens[b]) if row_lens is not None else table.shape[1]
            for j in range(C):
                c = int(col_ids[b, j])
                tc = c * col_stride
                if c < 0 or c >= lim or r < 0 or r >= table.shape[0] or tc >= table.shape[1]:
                    out[b, j] = -1
                else:
                    v = int(table[r, tc])
                    out[b, j] = (v >> val_shift) if v >= 0 else -1
        return out

    def _ref_paged_score_topk(
        q, weights, k_pool, slot_table, out_vals, out_idx,
        req_rows=None, row_lens=None, out_block_max=None,
        max_cols=0, slot_stride=1, slot_shift=0, block_size=0,
        kv_format="bf16", k_scale_pool=None,
    ):
        B, H, D = q.shape
        k = out_idx.shape[1]
        for b in range(B):
            lim = int(row_lens[b]) if row_lens is not None else max_cols
            lim = max(0, min(lim, max_cols))
            scores = torch.full((max_cols,), float("-inf"), dtype=torch.float32)
            valid_c = torch.zeros((max_cols,), dtype=torch.bool)
            for c in range(lim):
                if req_rows is not None:
                    r = int(req_rows[b])
                    raw = int(slot_table[r, c * slot_stride])
                    sl = (raw >> slot_shift) if raw >= 0 else -1
                else:
                    sl = int(slot_table[b, c])
                if 0 <= sl < k_pool.shape[0]:
                    dots = (q[b].float() * k_pool[sl].float()).sum(dim=-1).clamp_min(0.0)
                    scores[c] = (dots * weights[b].float()).sum()
                    valid_c[c] = True
            if block_size > 0 and out_block_max is not None:
                vb = (lim + block_size - 1) // block_size
                for blk in range(vb):
                    out_block_max[b, blk] = scores[blk * block_size : min(max_cols, (blk + 1) * block_size)].max()
            if valid_c.any():
                # Stable descending score, smallest-index tie-break, ascending output order
                order = scores.argsort(descending=True, stable=True)
                valid_order = order[valid_c[order]][:k]
                kept_idx = valid_order.sort().values
                out_idx[b] = -1
                out_idx[b, : kept_idx.numel()] = kept_idx.to(torch.int32)
                if out_vals is not None:
                    out_vals[b] = float("-inf")
                    out_vals[b, : kept_idx.numel()] = scores[kept_idx]
            else:
                out_idx[b] = -1
                if out_vals is not None:
                    out_vals[b] = float("-inf")
        return out_vals, out_idx

    def _ref_row_topk_dynamic(inp, row_lens, out_vals, out_idx, sorted_flag=False):
        B, C = inp.shape
        k = out_idx.shape[1]
        out_vals.fill_(float("-inf"))
        out_idx.fill_(-1)
        for b in range(B):
            n = max(0, min(int(row_lens[b]), C))
            if n == 0:
                continue
            m = min(n, k)
            if not sorted_flag and n <= k:
                out_vals[b, :n] = inp[b, :n]
                out_idx[b, :n] = torch.arange(n, dtype=torch.int32)
                continue
            order = inp[b, :n].float().argsort(descending=True, stable=True)[:m]
            if not sorted_flag:
                order = order.sort().values
            out_vals[b, :m] = inp[b, order]
            out_idx[b, :m] = order.to(torch.int32)
        return out_vals, out_idx

    fake_ops = SimpleNamespace(
        gather_strided_2d_out=_ref_gather_strided_2d,
        paged_weighted_score_topk_out=_ref_paged_score_topk,
        row_topk_dynamic_out=_ref_row_topk_dynamic,
    )
    monkeypatch.setattr(torch.ops, "gaudi", fake_ops, raising=False)

    rng = torch.Generator().manual_seed(7)
    length, ratio = 128, 2
    max_cols = length // ratio  # 64
    k_topk = 16
    table = torch.stack([torch.randperm(length, generator=rng) for _ in range(2)]).to(torch.int32)
    k_pool = torch.randint(1, 50, (length, 16), generator=rng).to(torch.bfloat16)
    q = torch.zeros((2, 4, 16), dtype=torch.bfloat16)
    q[:, 0, 0] = 1
    w = torch.ones((2, 4), dtype=torch.bfloat16)
    proj = SimpleNamespace(index_head_dim=16, index_topk=k_topk, queries=lambda *a, **kw: q, head_weights=lambda _: w)
    pool = SimpleNamespace(get_low_ratio_index_k_pool=lambda layer_id: k_pool)
    positions = torch.tensor([119, 19], dtype=torch.long)  # lens = [60, 10] (< k_topk for row 1)
    common = dict(
        indexer=proj, compress_ratio=ratio, freqs_cis=None, x=None, q_lora=None,
        positions=positions, req_rows=torch.tensor([0, 1], dtype=torch.int32),
        paged_metadata=SimpleNamespace(max_compressed_seq_len=max_cols), is_verify=False,
    )
    out_full = torch.empty((2, k_topk), dtype=torch.int32)
    out_pub = torch.empty((2, k_topk), dtype=torch.int32)
    out_con = torch.empty((2, k_topk), dtype=torch.int32)
    full = ca._GaudiFullTopKIndexer(token_to_kv_pool=pool, req_to_token=table)
    cand = ca._GaudiCandidateIndexer(
        token_to_kv_pool=pool, req_to_token=table, candidate_topk_blocks=4, candidate_block_size=8
    )
    full.topk_decode(ca.DecodeInputs(**common, layer_id=20, out_page_indices=out_full))
    published = cand.publish_decode(ca.DecodeInputs(**common, layer_id=20, out_page_indices=out_pub))
    cand.consume_decode(ca.DecodeInputs(**common, layer_id=24, out_page_indices=out_con), published)

    assert published is not None and published.slots.shape == (2, 32)
    assert torch.equal(out_full, out_pub)
    # Row 1 has only 10 valid compressed entries (< k_topk=16): exact logical slots + 6 trailing -1s
    expected_r1 = table[1, :20:2] // 2
    assert torch.equal(out_full[1, :10], expected_r1)
    assert torch.all(out_full[1, 10:] == -1)
    assert torch.equal(out_con[1], out_full[1])
    # Row 0: newest valid block (col 56..59 -> block 7) MUST be present in published columns!
    assert (published.columns[0] == 59).any()

    # Prefill indexer parity: lc <= k short-circuit, lc > k full, publish_prefill (odd lc,
    # len=0), consume_prefill (candidate-restricted lc > candidate_width), multi-req, RowShard.
    from sglang.srt.layers.attention.dsv4.v41_indexer.types import PrefillInputs, RowShard

    def _ref_weighted_relu_reduce(s_mat, w_mat, out):
        out.copy_((torch.relu(s_mat.float()) * w_mat.float().unsqueeze(-1)).sum(dim=1))
        return out

    fake_ops.weighted_relu_reduce_out = _ref_weighted_relu_reduce
    pool.get_low_ratio_index_k_dequant = lambda layer_id, slots: k_pool[slots.long()]

    # Request 0: seq_len=118 (ratio=2 -> lc=59, odd vs bs=8, > cand_w=32, > k=12)
    # Request 1: seq_len=10  (ratio=2 -> lc=5, <= k=12 short-circuit)
    rng_p = torch.Generator().manual_seed(19)
    kp = torch.randint(-3, 4, (128, 16), generator=rng_p).to(torch.bfloat16)
    pool.get_low_ratio_index_k_pool = lambda layer_id: kp
    pool.get_low_ratio_index_k_dequant = lambda layer_id, slots: kp[slots.long()]
    k_slots_p = torch.randperm(128, generator=rng_p)[: 59 + 5].to(torch.int64)
    pos_r0 = torch.tensor([0, 1, 2, 15, 63, 117], dtype=torch.long)  # lens=[0,1,1,8,32,59]
    pos_r1 = torch.tensor([0, 5, 9], dtype=torch.long)  # lens=[0,3,5]
    pos_p = torch.cat([pos_r0, pos_r1])
    req_p = torch.tensor([0] * 6 + [1] * 3, dtype=torch.int32)
    T_p = pos_p.numel()
    q_p = torch.randint(-2, 3, (T_p, 4, 16), generator=rng_p).to(torch.bfloat16)
    w_p = torch.randint(0, 3, (T_p, 4), generator=rng_p).to(torch.float32)

    class _FakeProj:
        index_head_dim = 16
        index_topk = 12
        n_heads = 4
        n_local_heads = 4

        def queries(self, ql, freqs, positions=None):
            return ql

        def head_weights(self, x_in):
            return x_in

        def scores(self, q_in, k_in, w_in):
            return (torch.relu(torch.einsum("bhd,nd->bhn", q_in.float(), k_in.float())) * w_in.float().unsqueeze(-1)).sum(dim=1)

    proj_p = _FakeProj()
    def _make_pi(out_r, out_pg, shard=None):
        return PrefillInputs(
            indexer=proj_p, layer_id=20, compress_ratio=2,
            freqs_cis=torch.empty((128, 8)), x=w_p, q_lora=q_p, positions=pos_p,
            req_rows=req_p, req_pool_indices=torch.tensor([0, 1], dtype=torch.int32),
            k_slots=k_slots_p, index_plans=None, kv_page_table=torch.empty((2, 16), dtype=torch.int32),
            seq_lens_cpu=[118, 10], rows_per_request=[6, 3], rows_per_request_device=None,
            out_raw_indices=out_r, out_page_indices=out_pg, row_shard=shard,
        )

    full_p = ca._GaudiFullTopKIndexer(token_to_kv_pool=pool, req_to_token=table)
    cand_p = ca._GaudiCandidateIndexer(
        token_to_kv_pool=pool, req_to_token=table, candidate_topk_blocks=4, candidate_block_size=8
    )
    rf_g, pf_g = torch.full((T_p, 12), -9, dtype=torch.int32), torch.full((T_p, 12), -9, dtype=torch.int32)
    rf_t, pf_t = torch.full((T_p, 12), -9, dtype=torch.int32), torch.full((T_p, 12), -9, dtype=torch.int32)
    full_p.topk_prefill(_make_pi(rf_g, pf_g))
    full_p._torch_prefill(_make_pi(rf_t, pf_t))
    # Compare per-row valid sets & exact len=0 rows (ties handled via score equality).
    assert torch.all(rf_g[0] == -1) and torch.all(rf_g[6] == -1)
    assert torch.equal(rf_g[6:], rf_t[6:]) and torch.equal(pf_g[6:], pf_t[6:])
    for i in range(T_p):
        ln = int((pos_p[i].item() + 1) // 2)
        ke = min(12, ln)
        assert torch.all(rf_g[i, ke:] == -1)
        if ke > 0:
            ks_base = 0 if i < 6 else 59
            assert torch.equal(pf_g[i, :ke], k_slots_p[ks_base + rf_g[i, :ke].long()].to(torch.int32))
            sc_i = proj_p.scores(q_p[i : i + 1], kp[k_slots_p[ks_base : ks_base + (59 if i < 6 else 5)]], w_p[i : i + 1])[0]
            assert torch.equal(sc_i[rf_g[i, :ke].long()].sort(descending=True).values,
                               sc_i[rf_t[i, :ke].long()].sort(descending=True).values)

    rp_g, pp_g = torch.full((T_p, 12), -9, dtype=torch.int32), torch.full((T_p, 12), -9, dtype=torch.int32)
    pub_g = cand_p.publish_prefill(_make_pi(rp_g, pp_g))
    assert pub_g is not None and pub_g.blocks.shape == (T_p, 4)
    assert torch.all(pub_g.blocks[0] == -1) and torch.all(pub_g.blocks[6] == -1)
    assert 7 in pub_g.blocks[5].tolist()  # last valid block of lc=59 (58//8=7) pinned
    assert torch.equal(rp_g, rf_g)

    rc_g, pc_g = torch.full((T_p, 12), -9, dtype=torch.int32), torch.full((T_p, 12), -9, dtype=torch.int32)
    cand_p.consume_prefill(_make_pi(rc_g, pc_g), pub_g)
    assert torch.all(rc_g[0] == -1) and torch.all(rc_g[6] == -1)
    assert torch.equal(rc_g[6:], rf_g[6:])
    # Row 5 (lc=59 > cand_w=32): every chosen column must belong to one of its published blocks.
    allowed = {b * 8 + o for b in pub_g.blocks[5].tolist() if b >= 0 for o in range(8) if b * 8 + o < 59}
    assert set(rc_g[5].tolist()).issubset(allowed) and len(set(rc_g[5].tolist())) == 12

    # Simulated 2-rank RowShard must match unsharded publish_prefill identically.
    rec = {"r": {}, "b": {}}
    for rk in (0, 1):
        class _CapGroup:
            def __init__(self, r): self.r = r; self.calls = 0
            def all_gather_into_tensor(self, dst, src):
                key = "r" if self.calls == 0 else "b"
                rec[key][self.r] = src.clone()
                self.calls += 1
                dst.fill_(-1)
        sh = RowShard(group=_CapGroup(rk), rank=rk, world=2, row_align=4)
        cand_p.publish_prefill(_make_pi(torch.empty((T_p, 12), dtype=torch.int32), None, shard=sh))
    assert torch.equal(torch.cat([rec["r"][0], rec["r"][1]], dim=0)[:T_p], rp_g)
    assert torch.equal(torch.cat([rec["b"][0], rec["b"][1]], dim=0)[:T_p], pub_g.blocks)


def test_d21_lowbit_kv_storage_and_pools():
    """Verify D2.1 storage-orthogonal BF16 / FP8_143 / MXFP4 KV cache registration,
    exact physical byte accounting, pool shapes/scales, and fail-fast contracts."""
    _require_sglang_oot()
    torch = _require_torch()
    from sglang.srt.mem_cache.platform_kv_cache_dtype import (
        registered_kv_cache_storage_dtype,
    )
    from sglang_gaudirt import register_plugins
    from sglang_gaudirt.compressed_attention import (
        GaudiCompressedKVPool,
        GaudiIndexerBF16Pool,
        GaudiSingleBF16KVPool,
    )
    from sglang_gaudirt.kv_pool import (
        GaudiMHATokenToKVPool,
        gaudi_kv_bytes_per_token,
        gaudi_kv_format_spec,
    )
    from sglang_gaudirt.platform import GaudiSRTPlatform

    register_plugins()
    assert registered_kv_cache_storage_dtype("mxfp4") == torch.uint8

    plat = GaudiSRTPlatform()
    assert plat.supports_kv_cache_dtype("bfloat16") is True
    assert plat.supports_kv_cache_dtype("fp8_e4m3") is True
    assert plat.supports_kv_cache_dtype("mxfp4") is True
    assert plat.supports_kv_cache_dtype("int2") is False

    # Exact physical byte accounting (BF16 / FP8_143+UE8M0 / MXFP4+UE8M0)
    assert GaudiCompressedKVPool.paged_token_bytes(512, 128, torch.bfloat16) == (1024, 256)
    assert GaudiCompressedKVPool.paged_token_bytes(512, 128, torch.float8_e4m3fn) == (528, 132)
    assert GaudiCompressedKVPool.paged_token_bytes(512, 128, torch.uint8) == (272, 68)
    assert gaudi_kv_bytes_per_token(128, torch.bfloat16) == 256
    assert gaudi_kv_bytes_per_token(128, torch.float8_e4m3fn) == 132
    assert gaudi_kv_bytes_per_token(128, torch.uint8) == 68

    with pytest.raises(ValueError):
        gaudi_kv_format_spec(torch.float16, 128)
    with pytest.raises(ValueError):
        gaudi_kv_format_spec(torch.float8_e4m3fn, 48)
    with pytest.raises(ValueError):
        gaudi_kv_format_spec(torch.uint8, 48)

    # Verify MHA & Compressed single/indexer pool allocations on CPU (and Mod 4 silicon if selected)
    for dt, expected_fmt, expected_d0, expected_sc in [
        (torch.bfloat16, "bf16", 128, 0),
        (torch.float8_e4m3fn, "fp8_143", 128, 4),
        (torch.uint8, "mxfp4", 64, 4),
    ]:
        mha = GaudiMHATokenToKVPool(
            size=64,
            page_size=16,
            dtype=dt,
            head_num=2,
            head_dim=128,
            layer_num=2,
            device="cpu",
        )
        assert mha.kv_format == expected_fmt
        assert mha.k_buffer[0].shape == (5, 2, 16, expected_d0)
        assert mha.k_buffer[0].dtype == dt
        if expected_sc == 0:
            assert mha.k_scale_buffer is None and mha.v_scale_buffer is None
            assert mha.get_kv_scale_buffer(0) == (None, None)
        else:
            assert mha.k_scale_buffer is not None
            assert mha.k_scale_buffer[0].shape == (5, 2, 16, expected_sc)
            assert mha.k_scale_buffer[0].dtype == torch.uint8
            # Verify move_kv_cache relocates both data and UE8M0 scales
            mha.k_buffer[0].view(torch.uint8)[1, :, 3, :] = 7
            mha.k_scale_buffer[0][1, :, 3, :] = 131
            mha.move_kv_cache(torch.tensor([35]), torch.tensor([19]))
            assert int(mha.k_buffer[0].view(torch.uint8)[2, 0, 3, 0].item()) == 7
            assert int(mha.k_scale_buffer[0][2, 0, 3, 0].item()) == 131

        sp = GaudiSingleBF16KVPool(
            size=256,
            page_size=256,
            dtype=dt,
            qk_nope_head_dim=64,
            qk_rope_head_dim=64,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
        )
        assert sp.kv_format == expected_fmt
        assert sp.get_key_buffer(0).shape == (512, expected_d0)
        assert sp.get_bytes_per_token() == gaudi_kv_bytes_per_token(128, dt)
        if expected_sc == 0:
            assert sp.get_scale_buffer(0) is None
        else:
            assert sp.get_scale_buffer(0).shape == (512, expected_sc)

        ip = GaudiIndexerBF16Pool(
            size=256,
            page_size=256,
            dtype=dt,
            index_head_dim=128,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
            use_fp4_indexer=False,
        )
        assert ip.kv_format == expected_fmt
        assert ip.index_k_with_scale_buffer[0].shape == (512, expected_d0)
        if expected_sc > 0:
            assert ip.index_k_scale_buffer[0].shape == (512, expected_sc)
            with pytest.raises(NotImplementedError):
                ip.get_index_k_dequant(0)

    # Optional Mod 4 silicon E2E verification of GaudiMHATokenToKVPool + paged attention
    import os
    from types import SimpleNamespace

    selected = os.environ.get("GAUDI_TEST_MODULE_ID")
    if selected is not None:
        import torch_gaudirt  # noqa: F401
        import torch.nn.functional as F

        mod = int(selected)
        torch.gaudi.set_device(mod)
        dev = f"gaudi:{mod}"
        rng = torch.Generator().manual_seed(11)
        B, Hq, Hkv, D, ps = 2, 8, 2, 128, 16
        k_tok = (torch.randn((32, Hkv, D), generator=rng, dtype=torch.bfloat16) * 0.5).to(dev)
        v_tok = (torch.randn((32, Hkv, D), generator=rng, dtype=torch.bfloat16) * 0.5).to(dev)
        q_tok = (torch.randn((B, Hq, D), generator=rng, dtype=torch.bfloat16) * 0.5).to(dev)
        slots = torch.arange(16, 48, dtype=torch.int32, device=dev)
        bt = torch.tensor([[1], [2]], dtype=torch.int32, device=dev)
        sl = torch.tensor([16, 16], dtype=torch.int32, device=dev)
        layer = SimpleNamespace(layer_id=0)
        ref = None
        for dt, cos_min in [
            (torch.bfloat16, 0.99999),
            (torch.float8_e4m3fn, 0.998),
            (torch.uint8, 0.985),
        ]:
            pool = GaudiMHATokenToKVPool(
                size=64, page_size=ps, dtype=dt, head_num=Hkv, head_dim=D, layer_num=1, device=dev
            )
            pool.set_kv_buffer(layer, slots, k_tok, v_tok)
            kb, vb = pool.get_kv_buffer(0)
            ks, vs = pool.get_kv_scale_buffer(0)
            out = torch.empty_like(q_tok)
            torch.ops.gaudi.paged_attention_dynamic_out(
                q_tok, kb, vb, bt, sl, out, 16, "hnd", True, -1, 0.0, None, 0, 0, True, 0,
                pool.kv_format, ks, vs,
            )
            torch.gaudi.synchronize(mod)
            if ref is None:
                ref = out.cpu().float()
            else:
                cos = F.cosine_similarity(out.cpu().float().flatten(), ref.flatten(), dim=0).item()
                assert cos >= cos_min, f"MHA pool {pool.kv_format} cos={cos:.6f} < {cos_min}"





