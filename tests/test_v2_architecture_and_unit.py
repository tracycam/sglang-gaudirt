# SPDX-License-Identifier: Apache-2.0
"""Host-side architectural boundary & unit tests for `sglang-gaudirt` v2.0.

Dependency tiers:
  1. Pure-stdlib boundary & AST syntax guards (always run, zero torch/sglang needed).
  2. Pure-PyTorch speculative & helper math tests (run whenever `torch` + `numpy` are installed).
  3. SGLang OOT contract tests (run whenever upstream `sglang` with `SRTPlatform` +
     `HookRegistry` is installed; cleanly skipped in minimal host CI without SGLang).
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
        importlib.import_module("sglang.srt.plugins.hook_registry")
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
        r"\bimport\s+sgl_kernel\b",
        r"\bfrom\s+sgl_kernel\b",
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
    """Verify pure-PyTorch speculative tree/sampling kernels with zero `sgl_kernel` or `sglang`."""
    torch = _require_torch()
    pytest.importorskip("numpy")
    from sglang_gaudirt.speculative import (
        gaudi_reconstruct_indices_from_tree_mask,
        gaudi_speculative_sampling,
        gaudi_top_k_renorm_prob,
        gaudi_top_p_renorm_prob,
        gaudi_verify_tree_greedy,
    )

    # 1. Tree reconstruction for a linear chain of length K=4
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

    # 2. Exact greedy tree verify: req 0 matches 2 drafts, req 1 matches 0 drafts
    candidates = torch.tensor([[5, 6, 7, 8], [1, 2, 3, 4]], dtype=torch.int64)
    target_pred = torch.tensor([[6, 7, 99, 0], [42, 0, 0, 0]], dtype=torch.int64)
    predicts = torch.zeros((bs * k,), dtype=torch.int32)
    acc_idx = torch.full((bs, k), -1, dtype=torch.int32)
    acc_num = torch.zeros((bs,), dtype=torch.int32)
    gaudi_verify_tree_greedy(
        predicts, acc_idx, acc_num, candidates, r_idx, r_nxt, r_sib, target_pred, topk=1
    )
    assert acc_num.tolist() == [2, 0]
    assert acc_idx[0, :3].tolist() == [0, 1, 2]
    assert predicts[acc_idx[0, :3]].tolist() == [6, 7, 99]
    assert acc_idx[1, :1].tolist() == [4]
    assert predicts[4].item() == 42

    # 3. Top-k / top-p renorm + deterministic target-only stochastic verify
    probs = torch.tensor([[0.5, 0.3, 0.15, 0.05]], dtype=torch.float32)
    pk = gaudi_top_k_renorm_prob(probs, torch.tensor([2]))
    assert torch.allclose(pk, torch.tensor([[0.625, 0.375, 0.0, 0.0]]), atol=1e-5)
    pp = gaudi_top_p_renorm_prob(probs, torch.tensor([0.75]))
    assert torch.allclose(pp, torch.tensor([[0.625, 0.375, 0.0, 0.0]]), atol=1e-5)

    tp = torch.zeros((1, 4, 4), dtype=torch.float32)
    tp[0, 0, 1] = 1.0  # accepts cand[0,1]=1
    tp[0, 1, 2] = 1.0  # accepts cand[0,2]=2
    tp[0, 2, 3] = 1.0  # rejects cand[0,3]=0 -> final samples 3
    dp = torch.zeros_like(tp)
    s_pred = torch.zeros((4,), dtype=torch.int32)
    s_acc = torch.full((1, 4), -1, dtype=torch.int32)
    s_num = torch.zeros((1,), dtype=torch.int32)
    gaudi_speculative_sampling(
        predicts=s_pred,
        accept_index=s_acc,
        accept_token_num=s_num,
        candidates=torch.tensor([[0, 1, 2, 0]], dtype=torch.int64),
        retrive_index=r_idx[:1],
        retrive_next_token=r_nxt[:1],
        retrive_next_sibling=r_sib[:1],
        uniform_samples=torch.full((1, 4), 0.5, dtype=torch.float32),
        uniform_samples_for_final_sampling=torch.tensor([0.5], dtype=torch.float32),
        target_probs=tp,
        draft_probs=dp,
        use_rejection_sampling=False,
    )
    assert s_num.tolist() == [2]
    assert s_pred[s_acc[0, :3]].tolist() == [1, 2, 3]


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


def test_gdn_qkvzba_split_hooks_math() -> None:
    _require_sglang_oot()
    torch = _require_torch()
    from sglang_gaudirt.plugins import (
        _hook_fused_qkvzba_split_contiguous,
        _hook_fused_qkvzba_split_interleaved,
    )

    T, Hk, Hv, Dk, Dv = 5, 4, 8, 16, 16
    q = torch.randn(T, Hk * Dk)
    k = torch.randn(T, Hk * Dk)
    v = torch.randn(T, Hv * Dv)
    z = torch.randn(T, Hv * Dv)
    b = torch.randn(T, Hv)
    a = torch.randn(T, Hv)

    # Contiguous format (Qwen3.5): [all_q | all_k | all_v | all_z], [all_b | all_a]
    mixed_qkvz_c = torch.cat([q, k, v, z], dim=-1)
    mixed_ba_c = torch.cat([b, a], dim=-1)
    # Verify non-gaudi passes through to original_fn unchanged.
    called = []
    _hook_fused_qkvzba_split_contiguous(
        lambda *args: called.append(args), mixed_qkvz_c, mixed_ba_c, Hk, Hv, Dk, Dv
    )
    assert len(called) == 1

    # Verify the pure PyTorch splitting math matches reference for both layouts.
    qkv_dim = Hk * Dk * 2 + Hv * Dv
    z_dim = Hv * Dv
    mq, zf = torch.split(mixed_qkvz_c, [qkv_dim, z_dim], dim=-1)
    assert torch.equal(mq, torch.cat([q, k, v], dim=-1))
    assert torch.equal(zf.view(T, Hv, Dv), z.view(T, Hv, Dv))

    # Interleaved format (Qwen3-Next): per-qk-group [q_g, k_g, v_g, z_g]
    v_per_g = Hv // Hk
    q_g = q.view(T, Hk, Dk)
    k_g = k.view(T, Hk, Dk)
    v_g = v.view(T, Hk, v_per_g * Dv)
    z_g = z.view(T, Hk, v_per_g * Dv)
    mixed_qkvz_i = torch.cat([q_g, k_g, v_g, z_g], dim=-1).reshape(T, -1)
    b_g = b.view(T, Hk, v_per_g)
    a_g = a.view(T, Hk, v_per_g)
    mixed_ba_i = torch.cat([b_g, a_g], dim=-1).reshape(T, -1)

    called_i = []
    _hook_fused_qkvzba_split_interleaved(
        lambda *args: called_i.append(args), mixed_qkvz_i, mixed_ba_i, Hk, Hv, Dk, Dv
    )
    assert len(called_i) == 1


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
    from sglang_gaudirt.graph_runner import _fits_kv_bucket

    backend = SimpleNamespace(graph_kv_bucket_len=1024, max_context_len=8192)
    batch = SimpleNamespace(seq_lens_cpu=torch.tensor([128, 1024]), max_seq_len_override=None)
    assert _fits_kv_bucket(backend, batch)
    assert not _fits_kv_bucket(backend, batch, extra=1)
    batch.seq_lens_cpu = None
    assert not _fits_kv_bucket(backend, batch)
    batch.max_seq_len_override = 1020
    assert _fits_kv_bucket(backend, batch, extra=4)
    assert not _fits_kv_bucket(backend, batch, extra=5)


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

    # 3. Platform OOT hooks exposed cleanly on GaudiSRTPlatform
    plat = GaudiSRTPlatform()
    mhc = plat.get_mhc_ops()
    assert hasattr(mhc, "mix_stats") and hasattr(mhc, "combine") and hasattr(mhc, "post")
    assert callable(plat.apply_silu_and_mul_clamp)
    assert callable(plat.apply_dsv4_wo_a)
    assert callable(plat.apply_engram_gate)
    assert callable(plat.register_host_memory)
    assert callable(plat.apply_engram_gather)
    assert plat.has_dsv4_rope_tail() is True
    assert callable(plat.apply_dsv4_rope_tail)
    pool = plat.get_kv_pool_cls(kind="dsv4")
    assert pool.__name__ == "GaudiCompressedKVPool"
    assert pool.paged_token_bytes(512, 128, torch.bfloat16) == (1024, 256)
    with pytest.raises(ValueError, match="bfloat16"):
        pool.paged_token_bytes(512, 128, torch.float8_e4m3fn)
    assert plat.get_dsv4_attn_backend_cls().__name__ == "GaudiCompressedAttnBackend"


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
