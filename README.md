# sglang-gaudirt

Out-of-tree **GaudiRT v2.0** hardware platform plugin for upstream **SGLang 1.0.0** (`python3 -m sglang.launch_server`), powered by [`torch-gaudirt`](https://github.com/tracycam/torch-gaudirt) (`torch.gaudi` PrivateUse1 + `ProcessGroupGaudi`) and [`GaudiRT`](https://github.com/tracycam/GaudiRT).

The plugin targets the [SGLang 1.0.0 release](https://github.com/sgl-project/sglang/releases/tag/v1.0.0) and Python 3.11 or later. [Compressed indexing](docs/compressed-index.md) has single-device regression coverage. The local v1.0.0 branch `refactor/v1-oot-boundaries` adds NGRAM, compressed attention, mHC and Engram dispatch. Stock 1.0.0 lacks these extensions. DeepSeek-V4.1-Flash end-to-end serving is functional on both 4× Gaudi2 (`TP4`) and 8× Gaudi2 (`TP8+EP8`, `38.82 GB`/card weights, `11.84M` KV tokens, `2,056 / 1,939 / 1,773 tok/s` 4K/8K/15K prefill with 3/3 NIAH, `299.25 tok/s` HTTP / `312.5 tok/s` server steady-state `BS=16` graph decode, cross-config single-plane FP8 `PPL = 2.3330` vs pre-SIMD TP4 `2.3233`; reference-precision PPL parity and hardware utilization optimization remain tracked under B1). See [FP8 projections](docs/fp8-linear.md) and [TODO.md](TODO.md) for measured latency and verification scope.

- **GaudiRT execution without Synapse or HCL**
- **SGLang 1.0.0 OOT extension points**: `SRTPlatform`, `AttentionBackend`, `MultiPlatformOp`, `register_sampler_backend`, `GaudiMHATokenToKVPool`, `GaudiPagedTokenToKVPoolAllocator`, and `GaudiGraphRunner`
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
| `sglang_gaudirt/graph_runner.py` | `GaudiFullGraphBackend` & `GaudiGraphRunner(DecodeCudaGraphRunner)` (decode, verify, draft & draft-extend) |
| `sglang_gaudirt/speculative.py` | Draft cache placement, tree links and verification operators for upstream workers |
| `sglang_gaudirt/plugins.py` | Minimal audited `HookRegistry` entries for upstream SGLang non-OOT Triton call sites & `MambaRadixCache` |

## Historical silicon measurements on Intel Gaudi2 HL-225

Measured end-to-end via unmodified `python3 -m sglang.launch_server` (zero `--device gaudi` flag, native **`262,144`** context length via pure-VLIW `sin`/`cos` RoPE, automatic local PCIe NUMA CPU affinity in `torch.gaudi.set_device()`, native hardware-strided TPC input views with zero `.contiguous()` copies on the hot path, hardware stream-ordered batched async H2D/D2H + 2-submit deep composite `GraphExec` launch with zero-blocking overlap pipeline, `--page-size 64`, `--cuda-graph-bs-decode 1 2 4 8`, Overlap Scheduler enabled) on a 64-layer 27B BF16 hybrid linear/full-attention VLM (`Qwen3_5ForConditionalGeneration`, 48 GDN linear-attention + 16 full-attention layers + 27-layer ViT):

| Config | Weights / Card | Weight Load | Single-Graph Capture (`bs=[1,2,4,8]`) | B=1 Greedy (128 tok, HTTP / Server Decode) | Concurrent B=8 (512 tok, HTTP / Server Decode) |
|---|---:|---:|---:|---:|---:|
| **TP=1** (1× Gaudi2) | `51.01 GB` | `47.2 s` | `2.05 s` (`0.34 GB`) | `37.17 tok/s` (`26.90 ms/tok`) / `37.93 tok/s` | `214.75 tok/s` (`37.25 ms/step`) / `228.66 tok/s` |
| **TP=2** (2× Gaudi2) | `25.60 GB` | `24.8 s` | `2.11 s` (`0.22 GB`) | `55.64 tok/s` (`17.97 ms/tok`) / `57.60 tok/s` | `303.56 tok/s` (`26.35 ms/step`) / `323.27 tok/s` |
| **TP=4** (4× Gaudi2) | `12.97 GB` | `12.8 s` | `2.17 s` (`0.15 GB`) | **`79.73 tok/s` (`12.54 ms/tok`)** / **`83.50 tok/s`** | **`401.65 tok/s` (`19.92 ms/step`)** / **`435.88 tok/s`** |

All configurations passed native 262K-context boot, warmed-up greedy `/generate`, 8-way concurrent arithmetic verification (`8/8` exact, zero cross-request leakage), and OpenAI-compatible `/v1/chat/completions`.

### FP8 Prefill Overlap, ViT, Speculative Decoding & `MambaRadixCache` (`ScarletKc-2.0` 27B FP8)

Verified end-to-end via unmodified `python3 -m sglang.launch_server --quantization fp8` (stream-ordered `GaudiCachingAllocator`, non-blocking `ProcessGroupGaudi` collectives, `Stream::run_batched()` multi-op eager coalescing, and 2-slot SRAM ping-pong `fp8_linear`):

| Capability | Config | Measured Result |
|---|---|---|
| **Long-Context Prefill + Needle** (`chunked-prefill=4096`) | `TP=4` (`4K / 16K / 32K`) | 4K: **`686.8 ms`** (`6,021 tok/s`) · 16K: **`2,603.8 ms`** (`6,316 tok/s`) · 32K: **`5,872.8 ms`** (`5,590 tok/s`) · `3/3` needles exact |
| **Multimodal ViT** (`/v1/chat/completions`, real PNGs) | `TP=4` (`red_square`, `blue_circle`, `digits_74`, mixed `B=4`) | `331.7–368.3 ms` TTFT · mixed text+image `B=4` `280.4 ms` · `4/4` exact |
| **NGRAM Speculative Decoding** (historical worker, since removed) | `TP=4`, `B=4` `code_copy` (`K=4 / K=8`) | `244.21` → **`520.30 tok/s` (`2.13×`)** / **`721.70 tok/s` (`2.96×`)** · greedy exact & stochastic pass |
| **Hybrid `MambaRadixCache`** (`UnifiedRadixCache`, `page_size=64`) | `TP=2` (`4K / 16K` prefix + 256-tok decode track + `B=4`) | 4K: `901.7 → 149.2 ms` (**`6.0×`**) · 16K: `3,796.2 → 213.5 ms` (**`17.8×`**) · decode-tracked `cached=256/323` (`62.4 tok/s` graph decode) |

## Quick Start

```bash
# Single-card serving (platform, attention, sampler, MambaRadixCache, and NUMA affinity auto-configure)
python3 -m sglang.launch_server \
    --model-path <hf-model-or-local-path> \
    --page-size 64 \
    --port 30000

# Tensor-parallel serving (TP=2 / TP=4 / TP=8)
python3 -m sglang.launch_server \
    --model-path <hf-model-or-local-path> \
    --page-size 64 \
    --tp 4 \
    --port 30000
```

## License

Apache-2.0
