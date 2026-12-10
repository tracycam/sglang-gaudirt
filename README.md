# sglang-gaudirt

Out-of-tree **GaudiRT v2.0** hardware platform plugin for upstream **SGLang 1.0+** (`python3 -m sglang.launch_server`), powered by [`torch-gaudirt`](https://github.com/tracycam/torch-gaudirt) (`torch.gaudi` PrivateUse1 + `ProcessGroupGaudi`) and [`GaudiRT`](https://github.com/tracycam/GaudiRT).

- **Zero Synapse, zero HCL, zero `torch.compile`/Dynamo/FX graph breaks**
- **Upstream SGLang 1.0+ OOT extension points**: `SRTPlatform`, `AttentionBackend`, `MultiPlatformOp`, `register_sampler_backend`, `GaudiMHATokenToKVPool`, `GaudiPagedTokenToKVPoolAllocator`, and `GaudiGraphRunner`
- **Single-graph Decode (`torch.gaudi.graph`) across TP=1/2/4/8**: captures the entire decode forward pass—including attention metadata gather (`row_gather_out`), paged HND attention, GDN linear attention, and Scale-Up RDMA collectives—into one Gaudi2 `GraphExec` per batch size

## Architecture

| Module | Responsibility |
|---|---|
| `sglang_gaudirt/__init__.py` | `sglang.srt.platforms` & `sglang.srt.plugins` entry points |
| `sglang_gaudirt/platform.py` | `GaudiSRTPlatform(SRTPlatform)` device/memory/OOT configuration |
| `sglang_gaudirt/kv_pool.py` | `GaudiMHATokenToKVPool` (HND `[num_pages, H_kv, P, D]`) & zero-Triton `GaudiPagedTokenToKVPoolAllocator` |
| `sglang_gaudirt/attention.py` | `GaudiAttnBackend` (`@register_attention_backend("gaudi")`) with on-device `row_gather_out` block table and `paged_attention_dynamic_out` |
| `sglang_gaudirt/hybrid_attn.py` | `GaudiGDNBackend` & `GaudiHybridLinearAttnBackend` for hybrid linear-attention models (`causal_conv1d_*`, `delta_rule_prefill_wy_out`, `delta_rule_recurrent_out`) |
| `sglang_gaudirt/ops.py` | Official `MultiPlatformOp` OOT forwards (`RMSNorm`, `GemmaRMSNorm`, `SiluAndMul`, `GeluAndMul`, `RotaryEmbedding`, `MRotaryEmbedding`, `UnquantizedFusedMoEMethod`) |
| `sglang_gaudirt/sampler.py` | `GaudiSampler` registered via `register_sampler_backend("gaudi", ...)` |
| `sglang_gaudirt/graph_runner.py` | `GaudiFullGraphBackend` & `GaudiGraphRunner(DecodeCudaGraphRunner)` |
| `sglang_gaudirt/plugins.py` | Minimal audited `HookRegistry` entries for upstream SGLang non-OOT Triton call sites |

## Verified Silicon Results (Intel Gaudi2 HL-225, Upstream SGLang 1.0+)

Measured end-to-end via unmodified `python3 -m sglang.launch_server` on a 64-layer 27B BF16 hybrid linear/full-attention VLM (`Qwen3_5ForConditionalGeneration`, 48 GDN linear-attention + 16 full-attention layers + 27-layer ViT, `--page-size 64`, `--cuda-graph-bs-decode 1 2 4 8`, Overlap Scheduler enabled, single-graph `torch.gaudi.graph` decode capture across all 64 layers including native RDMA `all_reduce`):

| Config | Weights / Card | Weight Load | Single-Graph Capture (`bs=[1,2,4,8]`) | B=1 Greedy (128 tok) | Concurrent B=8 (512 tok) |
|---|---:|---:|---:|---:|---:|
| **TP=1** (1× Gaudi2) | `51.01 GB` | `59.3 s` | `3.35 s` (`0.36 GB`) | `23.92 tok/s` (`41.81 ms/tok`) | `127.46 tok/s` (`62.77 ms/step`) |
| **TP=2** (2× Gaudi2) | `25.60 GB` | `30.4 s` | `4.32 s` (`0.23 GB`) | `26.97 tok/s` (`37.08 ms/tok`) | `138.85 tok/s` (`57.62 ms/step`) |
| **TP=4** (4× Gaudi2) | `12.97 GB` | `14.7 s` | `3.36 s` (`0.16 GB`) | `27.37 tok/s` (`36.53 ms/tok`) | `297.51 tok/s` (`26.89 ms/step`) |

All configurations passed multimodal warmup, greedy and stochastic `/generate`, 8-way concurrent arithmetic verification with zero cross-request leakage, and OpenAI-compatible `/v1/chat/completions`.

## Quick Start

```bash
# Single-card serving (attention & sampler backends default to `gaudi` automatically)
python3 -m sglang.launch_server \
    --model-path <hf-model-or-local-path> \
    --device gaudi \
    --page-size 64 \
    --port 30000

# Tensor-parallel serving (TP=2 / TP=4 / TP=8)
python3 -m sglang.launch_server \
    --model-path <hf-model-or-local-path> \
    --device gaudi \
    --page-size 64 \
    --tp 4 \
    --port 30000
```

> **Note for hybrid linear-attention models**: Upstream SGLang's `extra_buffer` Mamba radix-cache validation currently hardcodes CUDA/MUSA/NPU/ROCm when `page_size > 1`; pass `--disable-radix-cache` for hybrid GDN/Mamba models to keep paged KV (`page_size=64`) and Overlap Scheduler enabled.

## License

Apache-2.0
