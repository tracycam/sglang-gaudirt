# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Qwen4-MoE (`qwen4_moe`) OOT registration and Gaudi2 QSA backend."""

from __future__ import annotations

import pytest
import torch

from sglang.srt.configs.model_config import (
    is_multimodal_model,
    is_qwen4_exp,
)
from sglang.srt.configs.qwen4_exp import (
    Qwen4ExpTextConfig,
    Qwen4MoeConfig,
    Qwen4MoeTextConfig,
)
from sglang.srt.hf_transformers.common import _CONFIG_REGISTRY
from sglang.srt.layers.attention.qsa.config import is_qwen_qsa, parse_qsa_profile
from sglang.srt.layers.attention.qsa.kernel import (
    gather_qsa_compressed_keys,
    torch_expand_qsa_block_indices,
)
from sglang_gaudirt.qsa_attention import expand_packed_qsa_block_indices


def _sample_qwen4_moe_config_dict() -> dict:
    layer_types = [
        "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(40)
    ]
    return {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "tie_word_embeddings": False,
        "text_config": {
            "model_type": "qwen4_moe_text",
            "dtype": "bfloat16",
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "layer_types": layer_types,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_value_head_dim": 128,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "indexer_head_dim": 128,
            "indexer_kv_heads": 1,
            "indexer_n_heads": 4,
            "hc_count": 4,
            "hc_lowrank": 256,
            "ple_layer_ids": [1],
            "ple_embed_dim": 2048,
            "ple_conv_kernel_size": 4,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "ngram_vocab_size_base": 10000000,
            "make_ngram_vocab_size_divisible_by": 512,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "max_position_embeddings": 1048576,
            "vocab_size": 248320,
            "eos_token_id": 248044,
        },
        "vision_config": {
            "model_type": "qwen4_moe",
            "depth": 27,
            "hidden_size": 1152,
            "num_heads": 16,
            "out_hidden_size": 2048,
        },
    }


def test_qwen4_moe_config_and_registration():
    assert _CONFIG_REGISTRY.get("qwen4_moe") is Qwen4MoeConfig
    assert _CONFIG_REGISTRY.get("qwen4_moe_text") is Qwen4MoeTextConfig

    cfg = Qwen4MoeConfig(**_sample_qwen4_moe_config_dict())
    assert isinstance(cfg.text_config, Qwen4ExpTextConfig)
    assert isinstance(cfg.text_config, Qwen4MoeTextConfig)
    assert cfg.text_config.norm_topk_prob is True
    assert is_qwen4_exp(cfg)
    assert is_multimodal_model(cfg.architectures)
    assert is_qwen_qsa(cfg)

    profile = parse_qsa_profile(cfg)
    assert profile is not None
    assert (profile.n_heads, profile.kv_heads, profile.head_dim) == (4, 1, 128)
    assert (profile.budget, profile.compress_ratio, profile.block_topk) == (2048, 4, 512)

    assert len(cfg.text_config.layers_block_type) == 40
    assert cfg.text_config.layers_block_type.count("attention") == 10
    assert cfg.text_config.layers_block_type.count("linear_attention") == 30
    assert cfg.text_config.short_conv_layer_ids == [0]
    assert cfg.text_config.ngram_context_len == 2

    from sglang.srt.models.qwen4_exp import (
        EntryClass as qwen4_entries,
        Qwen4MoeForConditionalGeneration,
    )
    from sglang.srt.models.qwen4_exp_mtp import (
        EntryClass as qwen4_mtp_entries,
        Qwen4MoeForCausalLMMTP,
    )

    assert Qwen4MoeForConditionalGeneration in qwen4_entries
    assert Qwen4MoeForCausalLMMTP in qwen4_mtp_entries


def test_gather_qsa_compressed_keys_non_cuda_with_zero_block_seq():
    # 3 sequences: seq0 has 2 blocks (8 tokens), seq1 has 0 blocks (3 tokens), seq2 has 3 blocks (12 tokens)
    ratio = 4
    compressed = torch.arange(32 * 1 * 8, dtype=torch.bfloat16).reshape(32, 1, 8)
    # Physical slots for each token (page-aligned groups of 4).
    slot_table = torch.zeros((3, 12), dtype=torch.int32)
    # seq0: blocks at compressed slots 5, 11 -> token slots 20..23, 44..47
    slot_table[0, 0:4] = torch.arange(20, 24, dtype=torch.int32)
    slot_table[0, 4:8] = torch.arange(44, 48, dtype=torch.int32)
    # seq1: 3 tokens (0 complete blocks)
    slot_table[1, 0:3] = torch.arange(8, 11, dtype=torch.int32)
    # seq2: blocks at compressed slots 2, 19, 30
    slot_table[2, 0:4] = torch.arange(8, 12, dtype=torch.int32)
    slot_table[2, 4:8] = torch.arange(76, 80, dtype=torch.int32)
    slot_table[2, 8:12] = torch.arange(120, 124, dtype=torch.int32)

    cu_blocks = torch.tensor([0, 2, 2, 5], dtype=torch.int32)
    out = gather_qsa_compressed_keys(
        compressed, slot_table, cu_blocks, total_blocks=5, max_blocks=3, compress_ratio=ratio
    )
    expected = compressed[[5, 11, 2, 19, 30]]
    assert torch.equal(out, expected)


def test_gather_qsa_compressed_keys_empty():
    compressed = torch.zeros((8, 1, 16), dtype=torch.bfloat16)
    slot_table = torch.zeros((2, 4), dtype=torch.int32)
    cu_blocks = torch.zeros((3,), dtype=torch.int32)
    out = gather_qsa_compressed_keys(
        compressed, slot_table, cu_blocks, total_blocks=0, max_blocks=0, compress_ratio=4
    )
    assert out.shape == (0, 1, 16)


@pytest.mark.parametrize("compress_ratio,block_topk", [(4, 8), (4, 512)])
def test_expand_packed_qsa_block_indices_matches_reference(compress_ratio, block_topk):
    token_topk = block_topk * compress_ratio
    seq_lens = torch.tensor([1, 3, 4, 7, 10, 32, 35, 64, 2051, 10003], dtype=torch.int32)
    query_pos = seq_lens - 1
    rows = seq_lens.shape[0]
    block_indices = torch.full((rows, block_topk), -1, dtype=torch.int32)
    gen = torch.Generator().manual_seed(42)
    for r in range(rows):
        n_blocks = int(seq_lens[r].item()) // compress_ratio
        if n_blocks == 0:
            continue
        k = min(n_blocks, block_topk)
        perm = torch.randperm(n_blocks, generator=gen)[:k].to(torch.int32)
        block_indices[r, :k] = perm

    got = expand_packed_qsa_block_indices(
        block_indices, query_pos, seq_lens, compress_ratio, token_topk
    )
    ref = torch_expand_qsa_block_indices(
        block_indices, query_pos, seq_lens, compress_ratio, token_topk
    )
    assert torch.equal(got, ref)


def _has_free_gaudi() -> bool:
    import os

    if os.environ.get("SGLANG_GAUDI_SKIP_DEVICE_TESTS") == "1":
        return False
    try:
        import torch_gaudirt  # noqa: F401

        return hasattr(torch, "gaudi") and bool(torch.gaudi.is_available())
    except Exception:
        return False


@pytest.mark.skipif(not _has_free_gaudi(), reason="Gaudi device unavailable or skipped")
def test_gaudi_qsa_sparse_hnd_attention_parity():
    """Verify GaudiQwenSparseAttnBackend sparse packed HND path matches CPU reference."""
    import math
    from types import SimpleNamespace

    from sglang.srt.layers.attention.qsa.kernel import qsa_sparse_attention_reference
    from sglang_gaudirt.kv_pool import GaudiMHATokenToKVPool
    from sglang_gaudirt.qsa_attention import GaudiQwenSparseAttnBackend

    torch.manual_seed(7)
    device = "gaudi:0"
    page_size = 64
    num_kv_heads = 1
    num_q_heads = 4
    head_dim = 256
    max_ctx = 512
    ratio = 4
    token_topk = 32  # deliberately small so seq_len=160 exercises _forward_sparse_hnd!
    seq_len = 160
    q_rows = 6

    full_pool = GaudiMHATokenToKVPool(
        size=max_ctx,
        page_size=page_size,
        dtype=torch.bfloat16,
        head_num=num_kv_heads,
        head_dim=head_dim,
        layer_num=1,
        device=device,
    )
    req_to_token = torch.zeros((4, max_ctx), dtype=torch.int32, device=device)
    # Use non-contiguous page order [3, 1, 5] to catch any page-addressing bug.
    pages = [3, 1, 5]
    phys_slots = torch.cat(
        [
            torch.arange(p * page_size, (p + 1) * page_size, dtype=torch.int32, device=device)
            for p in pages
        ]
    )[:seq_len]
    req_to_token[1, :seq_len] = phys_slots

    k_src = torch.randn((seq_len, num_kv_heads, head_dim), dtype=torch.bfloat16) * 0.2
    v_src = torch.randn((seq_len, num_kv_heads, head_dim), dtype=torch.bfloat16) * 0.2
    layer = SimpleNamespace(
        layer_id=0,
        tp_q_head_num=num_q_heads,
        head_dim=head_dim,
        scaling=1.0 / math.sqrt(head_dim),
    )
    full_pool.set_kv_buffer(layer, phys_slots, k_src.to(device), v_src.to(device))

    class _MockHybridPool:
        def __init__(self, fp):
            self.full_kv_pool = fp
            self.qsa_compress_ratio = ratio
            self.qsa_compressed_page_size = page_size // ratio
            self.qsa_block_topk = token_topk // ratio

        def _transfer_full_attention_id(self, lid: int) -> int:
            return lid

    cfg = SimpleNamespace(
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=2048,
        indexer_compress_ratio=4,
    )
    runner = SimpleNamespace(
        device=device,
        page_size=page_size,
        token_to_kv_pool=_MockHybridPool(full_pool),
        req_to_token_pool=SimpleNamespace(req_to_token=req_to_token, max_context_len=max_ctx),
        kv_cache_dtype=torch.bfloat16,
        model_config=SimpleNamespace(hf_text_config=cfg, hf_config=cfg, context_len=max_ctx),
    )
    backend = GaudiQwenSparseAttnBackend(runner)
    backend.token_topk = token_topk

    q_cpu = torch.randn((q_rows, num_q_heads, head_dim), dtype=torch.bfloat16) * 0.2
    # Select 20..35 valid logical positions per row, packed before -1.
    topk_cpu = torch.full((q_rows, token_topk + ratio - 1), -1, dtype=torch.int32)
    for r in range(q_rows):
        n_sel = 20 + r * 3
        topk_cpu[r, :n_sel] = torch.randperm(seq_len)[:n_sel].to(torch.int32)

    from sglang_gaudirt.qsa_attention import _GaudiQSAMetadata

    meta = _GaudiQSAMetadata(
        sequence_lengths=torch.tensor([seq_len], dtype=torch.int32, device=device),
        token_to_batch_idx=torch.zeros((q_rows,), dtype=torch.int32, device=device),
        token_slot_table=req_to_token[1:2, :seq_len].contiguous(),
        indexer_metadata=None,  # type: ignore[arg-type]
        row_req_pool_indices=torch.tensor([1], dtype=torch.int32, device=device),
        block_table=torch.tensor([pages], dtype=torch.int32, device=device),
        kv_bucket_len=len(pages) * page_size,
        max_seq_len=seq_len,
        is_cuda_graph=False,
        req_to_token=req_to_token,
    )
    out_gaudi = backend._forward_sparse_hnd(
        q_cpu.to(device), layer, meta, topk_cpu.to(device)
    ).cpu()

    # CPU reference over flat [seq_len, H_kv, D] indexed by logical positions directly.
    out_ref = qsa_sparse_attention_reference(
        q_cpu, k_src, v_src, topk_cpu, layer.scaling
    ).reshape(q_rows, -1)
    max_diff = (out_gaudi.float() - out_ref.float()).abs().max().item()
    assert max_diff < 2e-2, f"Sparse HND attention max_diff={max_diff}"
