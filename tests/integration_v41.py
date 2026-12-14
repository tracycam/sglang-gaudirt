# SPDX-License-Identifier: Apache-2.0
"""Run in a fresh process with the platform extension and a V4.1 Flash model config.

One device emulates the second rank for construction and local operators. No
process group, network connection or model weight allocation is required.
"""

import os
from types import SimpleNamespace

import torch
import torch_gaudirt  # noqa: F401
from sglang.srt.arg_groups.model_override_base import model_config_of
from sglang.srt.layers.attention.attention_registry import ATTENTION_BACKENDS
from sglang.srt.layers.engram import EngramEmbedding
from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator, _PoolSizes
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.model_executor.pool_configurator import DSV4PoolConfigurator
from sglang.srt.models import deepseek_v4_mhc as mhc
from sglang.srt.runtime_context import SpawnRanks, publish
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

from sglang_gaudirt import register_plugins
from sglang_gaudirt.compressed_attention import (
    GaudiCompressedAttnBackend,
    GaudiCompressedKVPool,
)
from sglang_gaudirt.ops import register_gaudi_ops


def check_storage(args, card):
    config = model_config_of(args)
    depth = config.hf_text_config.num_hidden_layers
    c = KVCacheConfigurator(
        device=f"gaudi:{card}",
        gpu_id=card,
        attn_dp_size=1,
        pp_size=1,
        pp_group=None,
        model=None,
        model_config=config,
        server_args=args,
        kv_cache_dtype=torch.bfloat16,
        model_dtype=torch.bfloat16,
        page_size=256,
        sliding_window_size=config.window_size,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        is_draft_worker=False,
        post_capture_kv_active=False,
        spec_aux_config=None,
        is_hybrid_swa=True,
        is_hybrid_swa_compress=True,
        use_mla_backend=True,
        layer_info=SimpleNamespace(
            start_layer=0,
            end_layer=depth,
            num_effective_layers=depth,
            draft_owns_its_depth=False,
        ),
        forward_stream=None,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
        memory_pool_config=None,
        kv_cache_dtype_str="bfloat16",
    )
    budget = DSV4PoolConfigurator(c)
    assert (budget.kv_bytes, budget.low_ratio_index_bytes) == (1024, 256)
    req = ReqToTokenPool(2, 4096, c.device, False)
    sizes = _PoolSizes(
        max_total_num_tokens=1024,
        max_running_requests=2,
        full_max_total_num_tokens=1024,
        swa_max_total_num_tokens=1024,
        c4_max_total_num_tokens=256,
        c128_max_total_num_tokens=8,
        c4_state_pool_size=1024,
        c128_state_pool_size=1024,
        c4_state_dtype=torch.bfloat16,
        c128_state_dtype=torch.bfloat16,
    )
    pool = c._build_token_to_kv_pool(
        sizes=sizes,
        is_dsa_model=False,
        is_compressed_kv_model=True,
        req_to_token_pool=req,
    )
    assert isinstance(pool, GaudiCompressedKVPool)
    runner = SimpleNamespace(
        model_config=config,
        device=c.device,
        req_to_token_pool=req,
        token_to_kv_pool=pool,
        page_size=256,
        is_draft_worker=False,
        spec_algorithm=c.spec_algorithm,
        hisparse_coordinator=None,
    )
    backend = ATTENTION_BACKENDS[args.resolved_dict()["attention_backend"]](runner)
    assert isinstance(backend, GaudiCompressedAttnBackend)
    expected = budget._get_low_ratio_kv_padding_bytes(1024)
    actual = 0
    for r in (1, 2):
        main = pool.kv_pools[r].kv_buffer
        index = pool.index_pools[r].index_k_with_scale_buffer
        assert len(main) == len(index) == budget.num_layers(r)
        actual += sum(t.nbytes for t in [*main, *index])
        expected += (
            1024 * budget.num_layers(r) * budget._compressed_bytes_per_full_token(r)
        )
    assert expected == actual
    print(type(backend).__name__, depth, "layers, compressed bytes", actual)


def check_host_shard(card):
    device = f"gaudi:{card}"
    layer = EngramEmbedding(2048, 256, 1, tuple(range(0, 2049, 256)))
    assert layer.row_start == 256 and layer.rows == 256
    assert layer.weight.device.type == "cpu"
    try:
        rows = (torch.arange(2048) % 16).float()[:, None].expand(-1, 256)
        layer._load_rows(layer.weight, rows.to(torch.float8_e4m3fn))
        layer._load_rows(
            layer.scale,
            torch.full((2048, 8), 126, dtype=torch.uint8).view(torch.float8_e8m0fnu),
        )
        layer.finish_load("test")
        indices = torch.tensor([255, 256, 257, 498, 511, 512, -1, 257])
        ids = indices.to(device)
        with torch.gaudi.graph(card) as graph:
            result = layer._owned_rows(ids)
        try:
            for order in (indices, indices.flip(0)):
                ids.copy_(order)
                graph.replay()
                ref = rows[order].bfloat16() * 0.5
                ref[(order < 256) | (order >= 512)] = 0
                assert torch.equal(result.cpu(), ref)
        finally:
            graph.close()
    finally:
        torch.gaudi.host_unregister(layer.host_table.device_ptr)


def check_mixing(card):
    device = f"gaudi:{card}"
    cfg = mhc.HcConfig(4, 20, 1e-6, 1e-20, 5120, True, False)
    hc = mhc.HcSubLayer(
        cfg,
        torch.zeros(24, 20480, device=device),
        torch.ones(3, device=device),
        torch.zeros(24, device=device),
        torch.nn.Identity(),
    )
    x = torch.ones(16, 4, 5120, dtype=torch.bfloat16, device=device)
    with torch.gaudi.graph(card) as graph:
        pre, post, comb = mhc.mix_stats(hc, x)
        y = mhc.combine(hc, mhc.HcState(streams=x, pre=pre))
        result = mhc.post(cfg, y, x, post, comb)
    try:
        graph.replay()
        assert torch.equal(result.cpu(), torch.full_like(x.cpu(), 3))
    finally:
        graph.close()


if __name__ == "__main__":
    card = int(os.environ["GAUDI_TEST_MODULE_ID"])
    torch.gaudi.set_device(card)
    register_plugins()
    register_gaudi_ops()
    args = ServerArgs(
        model_path=os.environ["GAUDI_TEST_DSV41_MODEL"],
        device="gaudi",
        tp_size=8,
        quantization="fp8",
        page_size=256,
    )
    args.resolve_once()
    assert args.resolved_dict()["dsv4_attn_backend"] == "gaudi"
    publish(args, role="scheduler", ranks=SpawnRanks(world_rank=1, gpu_id=card))
    check_storage(args, card)
    check_host_shard(card)
    check_mixing(card)
    print("Verified paged KV storage, host shard replay and hyper-connections")
