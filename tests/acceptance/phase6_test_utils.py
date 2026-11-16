"""Shared checkpoint builders, CPU FP32 references, audits, and probes for Phase 6 acceptance tests."""

import contextlib
import hashlib
import importlib.util
import json
import math
import operator
import os
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

QWEN3_NEXT_SHA256 = "50d72caa4adaf8f45a44e250ca0c32c990e90f6c18fcc21616e18b4398d69704"
HUNYUAN_V3_SHA256 = "bcf21fe22dafbf739b009eb3ea0c996251c08c69b07d5a61284e735ae6d184ff"

# Multi-layer rollout full-vocab logits bounds: (rel_l2_max, max_abs_max, cosine_min, kl_max)
# Aligned with ROADMAP.md Section 4.2 & 4.3:
# - Frozen single-operator / single-stage accuracy is hard-gated separately in
#   audit_frozen_checkpoint_operators (<= 0.01 for BF16 MoE & W8A8 block_fp8_linear,
#   <= 0.02 for FP8/MXFP4 FusedMoE & MXFP4 linear) and assert_frozen_router_nontie_match (100%).
# - Multi-step rollout distribution hard-gates KL (<= 5e-3 BF16, <= 1e-2 FP8, <= 2e-2 MXFP4),
#   non-tie Top-1 / near-tie Top-2 match, and multi-layer rollout distance envelope.
HARD_BOUNDS = {
    "bf16": (0.03, 0.12, 0.999, 5e-3),
    "fp8": (0.12, 0.55, 0.992, 1e-2),
    "mxfp4": (0.12, 0.55, 0.992, 2e-2),
}

E2M1_TABLE = torch.tensor(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=torch.float32,
)

_FORBIDDEN_MAP_MARKERS = ("libhabana_pytorch", "gaudi-pytorch-bridge", "habana_frameworks")


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(65536):
            h.update(chunk)
    return h.hexdigest()


def verify_upstream_model_sha256() -> dict[str, str]:
    q3n_spec = importlib.util.find_spec("sglang.srt.models.qwen3_next")
    hy3_spec = importlib.util.find_spec("sglang.srt.models.hunyuan_v3")
    if q3n_spec is None or q3n_spec.origin is None or hy3_spec is None or hy3_spec.origin is None:
        raise AssertionError("Unable to locate upstream sglang.srt.models modules")

    q3n_sha = file_sha256(q3n_spec.origin)
    hy3_sha = file_sha256(hy3_spec.origin)
    assert q3n_sha == QWEN3_NEXT_SHA256, f"qwen3_next.py modified: {q3n_sha} != {QWEN3_NEXT_SHA256}"
    assert hy3_sha == HUNYUAN_V3_SHA256, f"hunyuan_v3.py modified: {hy3_sha} != {HUNYUAN_V3_SHA256}"
    return {"qwen3_next.py": q3n_sha, "hunyuan_v3.py": hy3_sha}


def verify_proc_maps_clean(pid: int) -> None:
    maps_path = Path(f"/proc/{pid}/maps")
    if not maps_path.exists():
        raise AssertionError(f"Missing {maps_path} during legacy-bridge audit")
    text = maps_path.read_text(errors="replace")
    for marker in _FORBIDDEN_MAP_MARKERS:
        if marker in text:
            raise AssertionError(f"Process {pid} mapped forbidden legacy-bridge module {marker!r}")


def verify_legacy_bridge_clean(extra_pids: list[int] | None = None) -> dict:
    assert os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD") == "0", "TORCH_DEVICE_BACKEND_AUTOLOAD must be 0"
    assert os.environ.get("SGLANG_PLATFORM") == "gaudirt", "SGLANG_PLATFORM must be gaudirt"
    assert "PT_HPU_LAZY_MODE" not in os.environ, "PT_HPU_LAZY_MODE must not be set"
    assert "habana_frameworks" not in sys.modules, "habana_frameworks imported into sys.modules"

    import gaudirt

    gaudirt._audit_legacy_bridge()
    pids = [os.getpid()]
    if extra_pids:
        pids.extend(int(p) for p in extra_pids)
    seen = []
    for pid in pids:
        if pid not in seen:
            verify_proc_maps_clean(pid)
            seen.append(pid)
    return {"audited_pids": seen, "gaudirt_audit": "ok"}


def collect_engine_workers(engine) -> list[tuple[str, object]]:
    watchdog = engine.tokenizer_manager._subprocess_watchdog
    return list(zip(watchdog._names, watchdog._processes))


def audit_and_shutdown_engine(engine) -> dict:
    workers = collect_engine_workers(engine)
    assert workers, "No SGLang worker subprocesses registered"
    worker_pids = []
    for name, proc in workers:
        assert proc.is_alive(), f"Worker {name} ({proc.pid}) died before shutdown"
        worker_pids.append(int(proc.pid))
    audit = verify_legacy_bridge_clean(worker_pids)
    engine.shutdown()
    for name, proc in workers:
        assert proc.exitcode == 0, f"Worker {name} ({proc.pid}) exited with {proc.exitcode}"
    audit["worker_names"] = [name for name, _ in workers]
    audit["worker_exitcodes"] = [int(proc.exitcode) for _, proc in workers]
    return audit


def e8m0_to_float(u: torch.Tensor) -> torch.Tensor:
    u_i = u.to(torch.int32)
    return torch.where(
        u_i == 0,
        torch.full_like(u_i, 2.0**-127, dtype=torch.float32),
        torch.ldexp(torch.ones_like(u_i, dtype=torch.float32), u_i - 127),
    )


def quantize_mxfp4(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [..., K] FP32 tensor (K % 32 == 0) into packed uint8 [..., K//2] and E8M0 uint8 [..., K//32]."""
    assert w.shape[-1] % 32 == 0
    prefix = w.shape[:-1]
    k = w.shape[-1]
    groups = w.reshape(*prefix, k // 32, 32).float()
    amax = groups.abs().amax(dim=-1)
    needed = torch.clamp(amax / 6.0, min=2.0**-127)
    exp = torch.ceil(torch.log2(needed)).to(torch.int32)
    exp = torch.clamp(exp + 127, min=0, max=254)
    scale_u8 = exp.to(torch.uint8)
    scale_f32 = e8m0_to_float(scale_u8).unsqueeze(-1)
    norm = torch.clamp(groups / scale_f32, min=-6.0, max=6.0)
    pos_vals = E2M1_TABLE[:8].view(*([1] * norm.ndim), 8)
    mag_idx = torch.argmin((norm.abs().unsqueeze(-1) - pos_vals).abs(), dim=-1).to(torch.uint8)
    sign_bit = (norm < 0).to(torch.uint8) * 8
    nibble = (sign_bit | mag_idx).reshape(*prefix, k // 2, 2)
    packed = (nibble[..., 0] & 0x0F) | ((nibble[..., 1] & 0x0F) << 4)
    return packed.contiguous(), scale_u8.contiguous()


def dequantize_mxfp4(packed: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    prefix = packed.shape[:-1]
    k_half = packed.shape[-1]
    lo = (packed & 0x0F).to(torch.long)
    hi = ((packed >> 4) & 0x0F).to(torch.long)
    vals = torch.stack((E2M1_TABLE[lo], E2M1_TABLE[hi]), dim=-1).reshape(*prefix, k_half * 2 // 32, 32)
    sc = e8m0_to_float(scale_u8).unsqueeze(-1)
    return (vals * sc).reshape(*prefix, k_half * 2)


def quantize_block_fp8(w: torch.Tensor, block_size: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    *prefix, n, k = w.shape
    bn = (n + block_size - 1) // block_size
    bk = (k + block_size - 1) // block_size
    w_pad = F.pad(w.float(), (0, bk * block_size - k, 0, bn * block_size - n))
    blocks = w_pad.reshape(*prefix, bn, block_size, bk, block_size)
    amax = blocks.abs().amax(dim=(-3, -1))
    scales = torch.clamp(amax / 448.0, min=1e-12).to(torch.float32)
    scale_exp = scales.unsqueeze(-2).unsqueeze(-1).expand_as(blocks)
    scaled = torch.clamp(blocks / scale_exp, min=-448.0, max=448.0).reshape(
        *prefix, bn * block_size, bk * block_size
    )
    q = scaled[..., :n, :k].to(torch.float8_e4m3fn).contiguous()
    return q, scales.contiguous()


def dequantize_block_fp8(q: torch.Tensor, scale_inv: torch.Tensor, block_size: int = 128) -> torch.Tensor:
    *prefix, n, k = q.shape
    bn, bk = scale_inv.shape[-2], scale_inv.shape[-1]
    q_pad = F.pad(q.float(), (0, bk * block_size - k, 0, bn * block_size - n))
    blocks = q_pad.reshape(*prefix, bn, block_size, bk, block_size)
    deq = (blocks * scale_inv.float().unsqueeze(-2).unsqueeze(-1)).reshape(
        *prefix, bn * block_size, bk * block_size
    )
    return deq[..., :n, :k].contiguous()


def _store_linear_weight(tensors: dict[str, torch.Tensor], key_prefix: str, w_f32: torch.Tensor, quant_mode: str):
    if quant_mode == "bf16":
        tensors[f"{key_prefix}.weight"] = w_f32.to(torch.bfloat16)
    elif quant_mode == "fp8":
        q, s = quantize_block_fp8(w_f32)
        tensors[f"{key_prefix}.weight"] = q
        tensors[f"{key_prefix}.weight_scale_inv"] = s
    elif quant_mode == "mxfp4":
        p, s = quantize_mxfp4(w_f32)
        tensors[f"{key_prefix}.weight"] = p
        tensors[f"{key_prefix}.weight_scale"] = s
    else:
        raise ValueError(f"Unsupported quant_mode={quant_mode!r}")


def build_qwen3_next_checkpoint(out_dir: str | Path, quant_mode: str, seed: int = 202611) -> Path:
    path = Path(out_dir)
    path.mkdir(parents=True, exist_ok=True)
    hidden = 512
    vocab = 512
    layers = 4
    full_interval = 2
    num_heads = 8
    num_kv_heads = 4
    head_dim = 128
    lin_kh = 4
    lin_vh = 8
    lin_kd = 128
    lin_vd = 128
    conv_k = 4
    num_experts = 16
    top_k = 4
    moe_inter = 256
    shared_inter = 512

    config = dict(
        architectures=["Qwen3NextForCausalLM"],
        model_type="qwen3_next",
        hidden_size=hidden,
        intermediate_size=1024,
        moe_intermediate_size=moe_inter,
        shared_expert_intermediate_size=shared_inter,
        num_hidden_layers=layers,
        full_attention_interval=full_interval,
        layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        partial_rotary_factor=0.25,
        attn_output_gate=True,
        linear_num_key_heads=lin_kh,
        linear_num_value_heads=lin_vh,
        linear_key_head_dim=lin_kd,
        linear_value_head_dim=lin_vd,
        linear_conv_kernel_dim=conv_k,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        norm_topk_prob=True,
        decoder_sparse_step=1,
        mlp_only_layers=[],
        vocab_size=vocab,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        max_position_embeddings=2048,
        hidden_act="silu",
        tie_word_embeddings=False,
        torch_dtype="bfloat16",
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    ignored = ["lm_head", "mlp.gate", "mlp.shared_expert_gate", "in_proj_ba"]
    if quant_mode == "fp8":
        config["quantization_config"] = {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
            "ignored_layers": ignored,
        }
    elif quant_mode == "mxfp4":
        config["quantization_config"] = {
            "quant_method": "mxfp4",
            "ignored_layers": ignored,
        }
    elif quant_mode != "bf16":
        raise ValueError(f"Unsupported quant_mode={quant_mode!r}")

    (path / "config.json").write_text(json.dumps(config, indent=2))

    gen = torch.Generator(device="cpu").manual_seed(seed)

    def rand_w(*shape: int, std: float | None = None) -> torch.Tensor:
        s = (0.45 / math.sqrt(shape[-1])) if std is None else std
        return torch.randn(shape, generator=gen, dtype=torch.float32) * s

    tensors: dict[str, torch.Tensor] = {}
    tensors["model.embed_tokens.weight"] = rand_w(vocab, hidden, std=0.06).to(torch.bfloat16)
    tensors["model.norm.weight"] = rand_w(hidden, std=0.03).to(torch.bfloat16)
    tensors["lm_head.weight"] = rand_w(vocab, hidden, std=0.06).to(torch.bfloat16)

    for layer_idx in range(layers):
        p = f"model.layers.{layer_idx}"
        tensors[f"{p}.input_layernorm.weight"] = rand_w(hidden, std=0.03).to(torch.bfloat16)
        tensors[f"{p}.post_attention_layernorm.weight"] = rand_w(hidden, std=0.03).to(torch.bfloat16)

        if (layer_idx + 1) % full_interval == 0:
            # Gated full attention: q_proj outputs [num_heads, 2 * head_dim]
            _store_linear_weight(tensors, f"{p}.self_attn.q_proj", rand_w(num_heads * 2 * head_dim, hidden), quant_mode)
            _store_linear_weight(tensors, f"{p}.self_attn.k_proj", rand_w(num_kv_heads * head_dim, hidden), quant_mode)
            _store_linear_weight(tensors, f"{p}.self_attn.v_proj", rand_w(num_kv_heads * head_dim, hidden), quant_mode)
            _store_linear_weight(tensors, f"{p}.self_attn.o_proj", rand_w(hidden, num_heads * head_dim), quant_mode)
            tensors[f"{p}.self_attn.q_norm.weight"] = rand_w(head_dim, std=0.03).to(torch.bfloat16)
            tensors[f"{p}.self_attn.k_norm.weight"] = rand_w(head_dim, std=0.03).to(torch.bfloat16)
        else:
            v_per_k = lin_vh // lin_kh
            qkvz_rows = lin_kh * (2 * lin_kd + 2 * v_per_k * lin_vd)
            ba_rows = lin_kh * (2 * v_per_k)
            conv_channels = 2 * lin_kh * lin_kd + lin_vh * lin_vd
            _store_linear_weight(tensors, f"{p}.linear_attn.in_proj_qkvz", rand_w(qkvz_rows, hidden), quant_mode)
            tensors[f"{p}.linear_attn.in_proj_ba.weight"] = rand_w(ba_rows, hidden, std=0.05).to(torch.bfloat16)
            tensors[f"{p}.linear_attn.conv1d.weight"] = rand_w(conv_channels, 1, conv_k, std=0.12).to(torch.bfloat16)
            a_log = -1.8 + 1.4 * torch.rand((lin_vh,), generator=gen, dtype=torch.float32)
            tensors[f"{p}.linear_attn.A_log"] = a_log
            tensors[f"{p}.linear_attn.dt_bias"] = rand_w(lin_vh, std=0.25).to(torch.bfloat16)
            tensors[f"{p}.linear_attn.norm.weight"] = (1.0 + rand_w(lin_vd, std=0.03)).to(torch.bfloat16)
            _store_linear_weight(tensors, f"{p}.linear_attn.out_proj", rand_w(hidden, lin_vh * lin_vd), quant_mode)

        # Router & MoE
        tensors[f"{p}.mlp.gate.weight"] = rand_w(num_experts, hidden, std=0.06).to(torch.bfloat16)
        _store_linear_weight(tensors, f"{p}.mlp.shared_expert.gate_proj", rand_w(shared_inter, hidden), quant_mode)
        _store_linear_weight(tensors, f"{p}.mlp.shared_expert.up_proj", rand_w(shared_inter, hidden), quant_mode)
        _store_linear_weight(tensors, f"{p}.mlp.shared_expert.down_proj", rand_w(hidden, shared_inter), quant_mode)
        tensors[f"{p}.mlp.shared_expert_gate.weight"] = rand_w(1, hidden, std=0.05).to(torch.bfloat16)

        for eid in range(num_experts):
            _store_linear_weight(tensors, f"{p}.mlp.experts.{eid}.gate_proj", rand_w(moe_inter, hidden), quant_mode)
            _store_linear_weight(tensors, f"{p}.mlp.experts.{eid}.up_proj", rand_w(moe_inter, hidden), quant_mode)
            _store_linear_weight(tensors, f"{p}.mlp.experts.{eid}.down_proj", rand_w(hidden, moe_inter), quant_mode)

    save_file(tensors, str(path / "model.safetensors"))
    return path


def build_hunyuan_v3_checkpoint(out_dir: str | Path, quant_mode: str, seed: int = 202612) -> Path:
    path = Path(out_dir)
    path.mkdir(parents=True, exist_ok=True)
    hidden = 512
    vocab = 512
    layers = 4
    first_k_dense = 1
    dense_inter = 512
    moe_inter = 256
    num_shared = 2  # 2 * 256 = 512 -> divisible by 128 across TP=1,2,4
    num_heads = 8
    num_kv_heads = 4
    head_dim = 128
    num_experts = 16
    top_k = 4

    config = dict(
        architectures=["HYV3ForCausalLM"],
        model_type="hunyuan_v1_moe",
        hidden_size=hidden,
        intermediate_size=dense_inter,
        moe_intermediate_size=moe_inter,
        num_shared_experts=num_shared,
        num_hidden_layers=layers,
        first_k_dense_replace=first_k_dense,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        use_qk_norm=True,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        moe_topk=top_k,
        use_mixed_mlp_moe=True,
        route_norm=True,
        router_scaling_factor=2.5,
        vocab_size=vocab,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        max_position_embeddings=2048,
        hidden_act="silu",
        tie_word_embeddings=False,
        torch_dtype="bfloat16",
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    ignored = ["lm_head"]
    if quant_mode == "fp8":
        config["quantization_config"] = {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
            "ignored_layers": ignored,
        }
    elif quant_mode == "mxfp4":
        config["quantization_config"] = {
            "quant_method": "mxfp4",
            "ignored_layers": ignored,
        }
    elif quant_mode != "bf16":
        raise ValueError(f"Unsupported quant_mode={quant_mode!r}")

    (path / "config.json").write_text(json.dumps(config, indent=2))

    gen = torch.Generator(device="cpu").manual_seed(seed)

    def rand_w(*shape: int, std: float | None = None) -> torch.Tensor:
        s = (0.45 / math.sqrt(shape[-1])) if std is None else std
        return torch.randn(shape, generator=gen, dtype=torch.float32) * s

    tensors: dict[str, torch.Tensor] = {}
    tensors["model.embed_tokens.weight"] = rand_w(vocab, hidden, std=0.06).to(torch.bfloat16)
    tensors["model.norm.weight"] = (1.0 + rand_w(hidden, std=0.03)).to(torch.bfloat16)
    tensors["lm_head.weight"] = rand_w(vocab, hidden, std=0.06).to(torch.bfloat16)

    for layer_idx in range(layers):
        p = f"model.layers.{layer_idx}"
        tensors[f"{p}.input_layernorm.weight"] = (1.0 + rand_w(hidden, std=0.03)).to(torch.bfloat16)
        tensors[f"{p}.post_attention_layernorm.weight"] = (1.0 + rand_w(hidden, std=0.03)).to(torch.bfloat16)

        _store_linear_weight(tensors, f"{p}.self_attn.q_proj", rand_w(num_heads * head_dim, hidden), quant_mode)
        _store_linear_weight(tensors, f"{p}.self_attn.k_proj", rand_w(num_kv_heads * head_dim, hidden), quant_mode)
        _store_linear_weight(tensors, f"{p}.self_attn.v_proj", rand_w(num_kv_heads * head_dim, hidden), quant_mode)
        _store_linear_weight(tensors, f"{p}.self_attn.o_proj", rand_w(hidden, num_heads * head_dim), quant_mode)
        tensors[f"{p}.self_attn.q_norm.weight"] = (1.0 + rand_w(head_dim, std=0.03)).to(torch.bfloat16)
        tensors[f"{p}.self_attn.k_norm.weight"] = (1.0 + rand_w(head_dim, std=0.03)).to(torch.bfloat16)

        if layer_idx < first_k_dense:
            _store_linear_weight(tensors, f"{p}.mlp.gate_proj", rand_w(dense_inter, hidden), quant_mode)
            _store_linear_weight(tensors, f"{p}.mlp.up_proj", rand_w(dense_inter, hidden), quant_mode)
            _store_linear_weight(tensors, f"{p}.mlp.down_proj", rand_w(hidden, dense_inter), quant_mode)
        else:
            tensors[f"{p}.mlp.gate.weight"] = rand_w(num_experts, hidden, std=0.06).to(torch.float32)
            # Non-zero correction bias exercising sigmoid + bias routing divergence vs unbiased sigmoid
            ebias = torch.linspace(-0.22, 0.22, num_experts, dtype=torch.float32)
            perm = torch.randperm(num_experts, generator=gen)
            tensors[f"{p}.mlp.expert_bias"] = ebias[perm].contiguous()

            shared_inter = moe_inter * num_shared
            _store_linear_weight(tensors, f"{p}.mlp.shared_mlp.gate_proj", rand_w(shared_inter, hidden), quant_mode)
            _store_linear_weight(tensors, f"{p}.mlp.shared_mlp.up_proj", rand_w(shared_inter, hidden), quant_mode)
            _store_linear_weight(tensors, f"{p}.mlp.shared_mlp.down_proj", rand_w(hidden, shared_inter), quant_mode)

            for eid in range(num_experts):
                _store_linear_weight(tensors, f"{p}.mlp.experts.{eid}.gate_proj", rand_w(moe_inter, hidden), quant_mode)
                _store_linear_weight(tensors, f"{p}.mlp.experts.{eid}.up_proj", rand_w(moe_inter, hidden), quant_mode)
                _store_linear_weight(tensors, f"{p}.mlp.experts.{eid}.down_proj", rand_w(hidden, moe_inter), quant_mode)

    save_file(tensors, str(path / "model.safetensors"))
    return path


def _load_dequant_fp32_dict(ckpt_dir: str | Path) -> tuple[dict, dict[str, torch.Tensor]]:
    path = Path(ckpt_dir)
    cfg = json.loads((path / "config.json").read_text())
    raw = load_file(str(path / "model.safetensors"), device="cpu")
    qcfg = cfg.get("quantization_config") or {}
    qmethod = qcfg.get("quant_method")
    out: dict[str, torch.Tensor] = {}
    for key, val in raw.items():
        if key.endswith(".weight_scale_inv") or key.endswith(".weight_scale"):
            continue
        if key.endswith(".weight"):
            prefix = key[: -len(".weight")]
            if qmethod == "fp8" and f"{prefix}.weight_scale_inv" in raw:
                bs = int(qcfg.get("weight_block_size", [128, 128])[0])
                out[key] = dequantize_block_fp8(val, raw[f"{prefix}.weight_scale_inv"], block_size=bs)
            elif qmethod == "mxfp4" and f"{prefix}.weight_scale" in raw:
                out[key] = dequantize_mxfp4(val, raw[f"{prefix}.weight_scale"]).to(torch.float32)
            else:
                out[key] = val.float()
        else:
            out[key] = val.float()
    return cfg, out


def _rms_norm_f32(x: torch.Tensor, weight: torch.Tensor, eps: float, add_one: bool = False) -> torch.Tensor:
    xf = x.float()
    w = weight.float() + 1.0 if add_one else weight.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w


def _apply_neox_rope_f32(x: torch.Tensor, positions: torch.Tensor, head_dim: int, rotary_dim: int, theta: float) -> torch.Tensor:
    # x: [T, H, D]
    inv_freq = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float64) / rotary_dim))
    freqs = positions.to(torch.float64).unsqueeze(-1) * inv_freq.unsqueeze(0)
    cos = freqs.cos().to(torch.float32).unsqueeze(1)  # [T, 1, R//2]
    sin = freqs.sin().to(torch.float32).unsqueeze(1)
    x_rot = x[..., :rotary_dim]
    x1, x2 = x_rot[..., : rotary_dim // 2], x_rot[..., rotary_dim // 2 :]
    out_rot = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
    if rotary_dim == head_dim:
        return out_rot
    return torch.cat((out_rot, x[..., rotary_dim:]), dim=-1)


def _cpu_gqa_causal_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: list[torch.Tensor],
    v_cache: list[torch.Tensor],
    head_dim: int,
) -> torch.Tensor:
    # q: [T, H, D], k: [T, KVH, D], v: [T, KVH, D]
    k_cache.append(k)
    v_cache.append(v)
    k_all = torch.cat(k_cache, dim=0)
    v_all = torch.cat(v_cache, dim=0)
    total_k = k_all.shape[0]
    t_cur = q.shape[0]
    start_pos = total_k - t_cur
    num_h = q.shape[1]
    num_kv = k.shape[1]
    rep = num_h // num_kv
    k_rep = k_all.repeat_interleave(rep, dim=1)  # [S, H, D]
    v_rep = v_all.repeat_interleave(rep, dim=1)
    scale = head_dim**-0.5
    scores = torch.einsum("thd,shd->hts", q, k_rep) * scale
    pos_q = torch.arange(start_pos, total_k).unsqueeze(-1)
    pos_k = torch.arange(0, total_k).unsqueeze(0)
    scores = scores.masked_fill(pos_k > pos_q, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.einsum("hts,shd->thd", probs, v_rep).reshape(t_cur, num_h * head_dim)


def _cpu_moe_route_and_eval(
    x: torch.Tensor,
    gate_w: torch.Tensor,
    experts_w: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    top_k: int,
    scoring_func: str,
    renormalize: bool,
    routed_scale: float,
    correction_bias: torch.Tensor | None = None,
    fixed_topk_ids: torch.Tensor | None = None,
    gate_bf16_boundary: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    raw_logits = F.linear(x.float(), gate_w.float())  # [T, E]
    logits = _b16_boundary(raw_logits) if gate_bf16_boundary else raw_logits
    if scoring_func == "softmax":
        probs = torch.softmax(logits, dim=-1)
        scores = probs
    elif scoring_func == "sigmoid":
        probs = torch.sigmoid(logits)
        scores = probs + correction_bias.float().unsqueeze(0) if correction_bias is not None else probs
    else:
        raise ValueError(f"Unsupported scoring_func={scoring_func!r}")

    sorted_scores, sorted_ids = torch.sort(scores, dim=-1, descending=True, stable=True)
    topk_ids = fixed_topk_ids.to(torch.int32) if fixed_topk_ids is not None else sorted_ids[:, :top_k].to(torch.int32)
    score_gap = (sorted_scores[:, top_k - 1] - sorted_scores[:, top_k]).float()
    topk_w = torch.gather(probs, 1, topk_ids.long())
    if renormalize:
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    if routed_scale != 1.0:
        topk_w = topk_w * float(routed_scale)

    out = torch.zeros_like(x.float())
    for tok in range(x.shape[0]):
        xt = x[tok].float()
        for j in range(top_k):
            eid = int(topk_ids[tok, j].item())
            wg, wu, wd = experts_w[eid]
            act = _b16_boundary(F.silu(F.linear(xt, wg)) * F.linear(xt, wu))
            out[tok] += float(topk_w[tok, j].item()) * F.linear(act, wd)
    return out, topk_ids, score_gap


def _b16_boundary(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).float()


def _ocp_w8a8_or_dense_linear(x: torch.Tensor, w_deq: torch.Tensor, is_w8a8: bool) -> torch.Tensor:
    """Standard OCP dynamic group=128 E4M3FN W8A8 or BF16-input dense linear with BF16 output boundary."""
    xf = x.to(torch.bfloat16).float()
    if not is_w8a8:
        return F.linear(xf, w_deq.float()).to(torch.bfloat16).float()
    orig_shape = xf.shape
    k = orig_shape[-1]
    assert k % 128 == 0, f"OCP group=128 requires K % 128 == 0, got {k}"
    xg = xf.reshape(-1, k // 128, 128)
    amax = xg.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0.0, amax / 448.0, torch.ones_like(amax))
    xq = torch.where(amax > 0.0, torch.clamp(xg / scale, min=-448.0, max=448.0), torch.zeros_like(xg)).to(
        torch.float8_e4m3fn
    )
    x_deq = (xq.float() * torch.where(amax > 0.0, scale, torch.zeros_like(scale))).reshape(orig_shape)
    return F.linear(x_deq, w_deq.float()).to(torch.bfloat16).float()


def _w8a8_dense_weight_keys(ckpt_dir: str | Path, cfg: dict) -> set[str]:
    qcfg = cfg.get("quantization_config") or {}
    if qcfg.get("quant_method") != "fp8":
        return set()
    raw = load_file(str(Path(ckpt_dir) / "model.safetensors"), device="cpu")
    return {
        k[: -len(".weight_scale_inv")] + ".weight"
        for k in raw
        if k.endswith(".weight_scale_inv") and ".experts." not in k
    }


def _cpu_gdn_step(
    x: torch.Tensor,
    weights: dict[str, torch.Tensor],
    w8a8_keys: set[str],
    layer_idx: int,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    has_init: bool,
    kh: int,
    vh: int,
    kd: int,
    vd: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    p = f"model.layers.{layer_idx}.linear_attn"
    t = x.shape[0]
    qkvz = _ocp_w8a8_or_dense_linear(
        x, weights[f"{p}.in_proj_qkvz.weight"], f"{p}.in_proj_qkvz.weight" in w8a8_keys
    )
    ba = _ocp_w8a8_or_dense_linear(
        x, weights[f"{p}.in_proj_ba.weight"], f"{p}.in_proj_ba.weight" in w8a8_keys
    )
    v_per_k = vh // kh
    qkvz_g = qkvz.view(t, kh, 2 * kd + 2 * v_per_k * vd)
    ba_g = ba.view(t, kh, 2 * v_per_k)
    q, k, v, z = torch.split(qkvz_g, [kd, kd, v_per_k * vd, v_per_k * vd], dim=2)
    b_raw, a_raw = torch.split(ba_g, [v_per_k, v_per_k], dim=2)
    mixed_qkv = torch.cat((q.reshape(t, -1), k.reshape(t, -1), v.reshape(t, -1)), dim=-1)
    z_heads = z.reshape(t, vh, vd)
    b = b_raw.reshape(t, vh)
    a = a_raw.reshape(t, vh)

    # Causal conv1d (weight shape [D, 1, K] -> [D, K])
    conv_w = weights[f"{p}.conv1d.weight"].squeeze(1)
    klen = conv_w.shape[1]
    hist_len = klen - 1
    d_conv = conv_w.shape[0]
    hist = conv_state.clone() if has_init else torch.zeros((d_conv, hist_len), dtype=torch.float32)
    conv_out = torch.empty_like(mixed_qkv)
    for step in range(t):
        cur = mixed_qkv[step]
        win = torch.cat((hist, cur.unsqueeze(-1)), dim=-1)
        conv_out[step] = _b16_boundary(F.silu((win * conv_w).sum(dim=-1)))
        hist = torch.cat((hist[:, 1:], cur.unsqueeze(-1)), dim=-1)
    conv_state_next = hist

    qf = conv_out[:, : kh * kd].view(t, kh, kd)
    kf = conv_out[:, kh * kd : 2 * kh * kd].view(t, kh, kd)
    vf = conv_out[:, 2 * kh * kd :].view(t, vh, vd)

    a_exp = torch.exp(weights[f"{p}.A_log"])
    dt_b = weights[f"{p}.dt_bias"]
    q_scale = kd**-0.5
    h_mat = ssm_state.clone() if has_init else torch.zeros((vh, vd, kd), dtype=torch.float32)
    rec_out = torch.empty((t, vh, vd), dtype=torch.float32)
    for step in range(t):
        for hv_idx in range(vh):
            hqk = hv_idx // v_per_k
            qt = qf[step, hqk]
            kt = kf[step, hqk]
            vt = vf[step, hv_idx]
            qt = qt * torch.rsqrt((qt * qt).sum() + 1e-6) * q_scale
            kt = kt * torch.rsqrt((kt * kt).sum() + 1e-6)
            g = -a_exp[hv_idx] * F.softplus(a[step, hv_idx] + dt_b[hv_idx], beta=1.0, threshold=20.0)
            beta = torch.sigmoid(b[step, hv_idx])
            h_hv = h_mat[hv_idx] * torch.exp(g)
            delta = (vt - torch.matmul(h_hv, kt)) * beta
            h_hv = h_hv + torch.outer(delta, kt)
            h_mat[hv_idx] = h_hv
            rec_out[step, hv_idx] = torch.matmul(h_hv, qt)

    rec_out = _b16_boundary(rec_out)
    norm_w = weights[f"{p}.norm.weight"]
    normed = _b16_boundary(_rms_norm_f32(rec_out, norm_w, eps, add_one=False) * F.silu(z_heads))
    out = _ocp_w8a8_or_dense_linear(
        normed.reshape(t, vh * vd), weights[f"{p}.out_proj.weight"], f"{p}.out_proj.weight" in w8a8_keys
    )
    return out, conv_state_next, h_mat


def qwen3_next_cpu_ref(
    ckpt_dir: str | Path,
    token_chunks: list[list[int]],
    *,
    unquant_act_diag: bool = False,
    fixed_router_steps: list[dict] | None = None,
) -> dict:
    """Run independent same-boundary FP32 CPU reference (with standard OCP W8A8 on dense FP8 linears)."""
    cfg, weights = _load_dequant_fp32_dict(ckpt_dir)
    w8a8_keys = set() if unquant_act_diag else _w8a8_dense_weight_keys(ckpt_dir, cfg)
    layers = int(cfg["num_hidden_layers"])
    full_interval = int(cfg["full_attention_interval"])
    num_h = int(cfg["num_attention_heads"])
    num_kv = int(cfg["num_key_value_heads"])
    hd = int(cfg["head_dim"])
    rot_dim = int(round(hd * float(cfg["partial_rotary_factor"])))
    theta = float(cfg["rope_theta"])
    eps = float(cfg["rms_norm_eps"])
    kh = int(cfg["linear_num_key_heads"])
    vh = int(cfg["linear_num_value_heads"])
    kd = int(cfg["linear_key_head_dim"])
    vd = int(cfg["linear_value_head_dim"])
    ck = int(cfg["linear_conv_kernel_dim"])
    num_experts = int(cfg["num_experts"])
    top_k = int(cfg["num_experts_per_tok"])

    kv_cache = {i: ([], []) for i in range(layers) if (i + 1) % full_interval == 0}
    conv_dim = 2 * kh * kd + vh * vd
    conv_state = {i: torch.zeros((conv_dim, ck - 1), dtype=torch.float32) for i in range(layers) if (i + 1) % full_interval != 0}
    ssm_state = {i: torch.zeros((vh, vd, kd), dtype=torch.float32) for i in range(layers) if (i + 1) % full_interval != 0}

    step_logits: list[torch.Tensor] = []
    router_records: list[list[dict]] = []
    pos_offset = 0

    for step_idx, chunk in enumerate(token_chunks):
        ids = torch.tensor(chunk, dtype=torch.long)
        positions = torch.arange(pos_offset, pos_offset + len(chunk), dtype=torch.long)
        pos_offset += len(chunk)
        hidden_states = _b16_boundary(weights["model.embed_tokens.weight"][ids])
        residual: torch.Tensor | None = None
        step_routers = []
        r_ptr = 0

        for layer_idx in range(layers):
            p = f"model.layers.{layer_idx}"
            if residual is None:
                residual = hidden_states
                normed = _b16_boundary(_rms_norm_f32(hidden_states, weights[f"{p}.input_layernorm.weight"], eps, add_one=True))
            else:
                residual = _b16_boundary(hidden_states + residual)
                normed = _b16_boundary(_rms_norm_f32(residual, weights[f"{p}.input_layernorm.weight"], eps, add_one=True))

            if (layer_idx + 1) % full_interval == 0:
                q_gate = _ocp_w8a8_or_dense_linear(
                    normed, weights[f"{p}.self_attn.q_proj.weight"], f"{p}.self_attn.q_proj.weight" in w8a8_keys
                ).view(len(chunk), num_h, 2 * hd)
                q, gate = torch.chunk(q_gate, 2, dim=-1)
                k = _ocp_w8a8_or_dense_linear(
                    normed, weights[f"{p}.self_attn.k_proj.weight"], f"{p}.self_attn.k_proj.weight" in w8a8_keys
                ).view(len(chunk), num_kv, hd)
                v = _ocp_w8a8_or_dense_linear(
                    normed, weights[f"{p}.self_attn.v_proj.weight"], f"{p}.self_attn.v_proj.weight" in w8a8_keys
                ).view(len(chunk), num_kv, hd)
                q = _b16_boundary(_rms_norm_f32(q, weights[f"{p}.self_attn.q_norm.weight"], eps, add_one=True))
                k = _b16_boundary(_rms_norm_f32(k, weights[f"{p}.self_attn.k_norm.weight"], eps, add_one=True))
                q = _b16_boundary(_apply_neox_rope_f32(q, positions, hd, rot_dim, theta))
                k = _b16_boundary(_apply_neox_rope_f32(k, positions, hd, rot_dim, theta))
                k_list, v_list = kv_cache[layer_idx]
                attn_out = _b16_boundary(_cpu_gqa_causal_attn(q, k, v, k_list, v_list, hd))
                attn_out = _b16_boundary(attn_out * _b16_boundary(torch.sigmoid(gate.reshape(len(chunk), -1))))
                attn_out = _ocp_w8a8_or_dense_linear(
                    attn_out, weights[f"{p}.self_attn.o_proj.weight"], f"{p}.self_attn.o_proj.weight" in w8a8_keys
                )
            else:
                has_init = pos_offset > len(chunk)
                attn_out, conv_state[layer_idx], ssm_state[layer_idx] = _cpu_gdn_step(
                    normed, weights, w8a8_keys, layer_idx, conv_state[layer_idx], ssm_state[layer_idx],
                    has_init, kh, vh, kd, vd, eps,
                )

            residual = _b16_boundary(attn_out + residual)
            mlp_in = _b16_boundary(_rms_norm_f32(residual, weights[f"{p}.post_attention_layernorm.weight"], eps, add_one=True))

            exp_ws = [
                (
                    weights[f"{p}.mlp.experts.{e}.gate_proj.weight"],
                    weights[f"{p}.mlp.experts.{e}.up_proj.weight"],
                    weights[f"{p}.mlp.experts.{e}.down_proj.weight"],
                )
                for e in range(num_experts)
            ]
            fixed_ids = (
                fixed_router_steps[step_idx]["routers"][r_ptr]["topk_ids"]
                if fixed_router_steps is not None
                else None
            )
            r_ptr += 1
            moe_out, tk_ids, tk_gap = _cpu_moe_route_and_eval(
                mlp_in,
                weights[f"{p}.mlp.gate.weight"],
                exp_ws,
                top_k=top_k,
                scoring_func="softmax",
                renormalize=bool(cfg["norm_topk_prob"]),
                routed_scale=1.0,
                correction_bias=None,
                fixed_topk_ids=fixed_ids,
                gate_bf16_boundary=True,
            )
            moe_out = _b16_boundary(moe_out)
            step_routers.append({"layer_id": layer_idx, "topk_ids": tk_ids, "score_gap": tk_gap})

            sh_g = _ocp_w8a8_or_dense_linear(
                mlp_in, weights[f"{p}.mlp.shared_expert.gate_proj.weight"], f"{p}.mlp.shared_expert.gate_proj.weight" in w8a8_keys
            )
            sh_u = _ocp_w8a8_or_dense_linear(
                mlp_in, weights[f"{p}.mlp.shared_expert.up_proj.weight"], f"{p}.mlp.shared_expert.up_proj.weight" in w8a8_keys
            )
            sh_act = _b16_boundary(F.silu(sh_g) * sh_u)
            sh_out = _ocp_w8a8_or_dense_linear(
                sh_act, weights[f"{p}.mlp.shared_expert.down_proj.weight"], f"{p}.mlp.shared_expert.down_proj.weight" in w8a8_keys
            )
            sh_gate = torch.sigmoid(_b16_boundary(F.linear(mlp_in, weights[f"{p}.mlp.shared_expert_gate.weight"])))
            hidden_states = _b16_boundary(moe_out + _b16_boundary(sh_gate * sh_out))

        assert residual is not None
        final_res = _b16_boundary(hidden_states + residual)
        hidden_final = _b16_boundary(_rms_norm_f32(final_res, weights["model.norm.weight"], eps, add_one=True))
        logits = F.linear(hidden_final[-1:], weights["lm_head.weight"])
        step_logits.append(logits.detach().cpu())
        router_records.append(step_routers)

    return {"step_logits": step_logits, "router_records": router_records}


def hunyuan_v3_cpu_ref(
    ckpt_dir: str | Path,
    token_chunks: list[list[int]],
    *,
    unquant_act_diag: bool = False,
    fixed_router_steps: list[dict] | None = None,
) -> dict:
    """Run independent same-boundary FP32 CPU reference for HYV3ForCausalLM."""
    cfg, weights = _load_dequant_fp32_dict(ckpt_dir)
    w8a8_keys = set() if unquant_act_diag else _w8a8_dense_weight_keys(ckpt_dir, cfg)
    layers = int(cfg["num_hidden_layers"])
    first_dense = int(cfg.get("first_k_dense_replace", 0))
    num_h = int(cfg["num_attention_heads"])
    num_kv = int(cfg["num_key_value_heads"])
    hd = int(cfg["head_dim"])
    theta = float(cfg["rope_theta"])
    eps = float(cfg["rms_norm_eps"])
    use_qk_norm = bool(cfg.get("use_qk_norm", False))
    num_experts = int(cfg["num_experts"])
    top_k = int(cfg["num_experts_per_tok"])
    route_norm = bool(cfg.get("route_norm", True))
    routed_scale = float(cfg.get("router_scaling_factor", 1.0))
    num_shared = int(cfg.get("num_shared_experts", 0))

    kv_cache = {i: ([], []) for i in range(layers)}
    step_logits: list[torch.Tensor] = []
    router_records: list[list[dict]] = []
    pos_offset = 0

    for step_idx, chunk in enumerate(token_chunks):
        ids = torch.tensor(chunk, dtype=torch.long)
        positions = torch.arange(pos_offset, pos_offset + len(chunk), dtype=torch.long)
        pos_offset += len(chunk)
        hidden_states = _b16_boundary(weights["model.embed_tokens.weight"][ids])
        residual: torch.Tensor | None = None
        step_routers = []
        r_ptr = 0

        for layer_idx in range(layers):
            p = f"model.layers.{layer_idx}"
            if residual is None:
                residual = hidden_states
                normed = _b16_boundary(_rms_norm_f32(hidden_states, weights[f"{p}.input_layernorm.weight"], eps, add_one=False))
            else:
                residual = _b16_boundary(hidden_states + residual)
                normed = _b16_boundary(_rms_norm_f32(residual, weights[f"{p}.input_layernorm.weight"], eps, add_one=False))

            q = _ocp_w8a8_or_dense_linear(
                normed, weights[f"{p}.self_attn.q_proj.weight"], f"{p}.self_attn.q_proj.weight" in w8a8_keys
            ).view(len(chunk), num_h, hd)
            k = _ocp_w8a8_or_dense_linear(
                normed, weights[f"{p}.self_attn.k_proj.weight"], f"{p}.self_attn.k_proj.weight" in w8a8_keys
            ).view(len(chunk), num_kv, hd)
            v = _ocp_w8a8_or_dense_linear(
                normed, weights[f"{p}.self_attn.v_proj.weight"], f"{p}.self_attn.v_proj.weight" in w8a8_keys
            ).view(len(chunk), num_kv, hd)
            if use_qk_norm:
                q = _b16_boundary(_rms_norm_f32(q, weights[f"{p}.self_attn.q_norm.weight"], eps, add_one=False))
                k = _b16_boundary(_rms_norm_f32(k, weights[f"{p}.self_attn.k_norm.weight"], eps, add_one=False))
            q = _b16_boundary(_apply_neox_rope_f32(q, positions, hd, hd, theta))
            k = _b16_boundary(_apply_neox_rope_f32(k, positions, hd, hd, theta))
            k_list, v_list = kv_cache[layer_idx]
            attn_out = _b16_boundary(_cpu_gqa_causal_attn(q, k, v, k_list, v_list, hd))
            attn_out = _ocp_w8a8_or_dense_linear(
                attn_out, weights[f"{p}.self_attn.o_proj.weight"], f"{p}.self_attn.o_proj.weight" in w8a8_keys
            )

            residual = _b16_boundary(attn_out + residual)
            mlp_in = _b16_boundary(_rms_norm_f32(residual, weights[f"{p}.post_attention_layernorm.weight"], eps, add_one=False))

            if layer_idx < first_dense:
                dg = _ocp_w8a8_or_dense_linear(
                    mlp_in, weights[f"{p}.mlp.gate_proj.weight"], f"{p}.mlp.gate_proj.weight" in w8a8_keys
                )
                du = _ocp_w8a8_or_dense_linear(
                    mlp_in, weights[f"{p}.mlp.up_proj.weight"], f"{p}.mlp.up_proj.weight" in w8a8_keys
                )
                act = _b16_boundary(F.silu(dg) * du)
                mlp_out = _ocp_w8a8_or_dense_linear(
                    act, weights[f"{p}.mlp.down_proj.weight"], f"{p}.mlp.down_proj.weight" in w8a8_keys
                )
            else:
                exp_ws = [
                    (
                        weights[f"{p}.mlp.experts.{e}.gate_proj.weight"],
                        weights[f"{p}.mlp.experts.{e}.up_proj.weight"],
                        weights[f"{p}.mlp.experts.{e}.down_proj.weight"],
                    )
                    for e in range(num_experts)
                ]
                ebias = weights[f"{p}.mlp.expert_bias"]
                fixed_ids = (
                    fixed_router_steps[step_idx]["routers"][r_ptr]["topk_ids"]
                    if fixed_router_steps is not None
                    else None
                )
                r_ptr += 1
                moe_out, tk_ids, tk_gap = _cpu_moe_route_and_eval(
                    mlp_in,
                    weights[f"{p}.mlp.gate.weight"],
                    exp_ws,
                    top_k=top_k,
                    scoring_func="sigmoid",
                    renormalize=route_norm,
                    routed_scale=routed_scale,
                    correction_bias=ebias,
                    fixed_topk_ids=fixed_ids,
                )
                moe_out = _b16_boundary(moe_out)
                step_routers.append({"layer_id": layer_idx, "topk_ids": tk_ids, "score_gap": tk_gap})
                if num_shared > 0:
                    sg = _ocp_w8a8_or_dense_linear(
                        mlp_in, weights[f"{p}.mlp.shared_mlp.gate_proj.weight"], f"{p}.mlp.shared_mlp.gate_proj.weight" in w8a8_keys
                    )
                    su = _ocp_w8a8_or_dense_linear(
                        mlp_in, weights[f"{p}.mlp.shared_mlp.up_proj.weight"], f"{p}.mlp.shared_mlp.up_proj.weight" in w8a8_keys
                    )
                    sh_act = _b16_boundary(F.silu(sg) * su)
                    sh_out = _ocp_w8a8_or_dense_linear(
                        sh_act, weights[f"{p}.mlp.shared_mlp.down_proj.weight"], f"{p}.mlp.shared_mlp.down_proj.weight" in w8a8_keys
                    )
                    mlp_out = _b16_boundary(moe_out + sh_out)
                else:
                    mlp_out = moe_out

            hidden_states = mlp_out

        assert residual is not None
        final_res = _b16_boundary(hidden_states + residual)
        hidden_final = _b16_boundary(_rms_norm_f32(final_res, weights["model.norm.weight"], eps, add_one=False))
        logits = F.linear(hidden_final[-1:], weights["lm_head.weight"])
        step_logits.append(logits.detach().cpu())
        router_records.append(step_routers)

    return {"step_logits": step_logits, "router_records": router_records}


def logit_metrics(ref_logits: torch.Tensor, cand_logits: torch.Tensor) -> dict:
    assert torch.isfinite(ref_logits).all(), "Reference logits contain non-finite values"
    assert torch.isfinite(cand_logits).all(), "Candidate logits contain non-finite values"
    ref = ref_logits.double().reshape(-1)
    cand = cand_logits.double().reshape(-1)
    diff = cand - ref
    rel_l2 = float((diff.norm() / ref.norm().clamp_min(1e-12)).item())
    max_abs = float(diff.abs().max().item())
    cos = float(F.cosine_similarity(ref.unsqueeze(0), cand.unsqueeze(0)).item())
    log_p = torch.log_softmax(ref, dim=-1)
    log_q = torch.log_softmax(cand, dim=-1)
    kl = float(torch.sum(log_p.exp() * (log_p - log_q)).clamp_min(0.0).item())
    top2_vals, top2_ids = torch.topk(ref, k=2)
    top1_ref = int(top2_ids[0].item())
    top1_cand = int(cand.argmax().item())
    top2_ref_list = [int(x) for x in top2_ids.tolist()]
    return {
        "rel_l2": rel_l2,
        "max_abs": max_abs,
        "cosine": cos,
        "kl": kl,
        "top1_ref": top1_ref,
        "top1_cand": top1_cand,
        "top1_match": top1_ref == top1_cand,
        "top2_hit": top1_cand in top2_ref_list,
        "ref_top12_gap": float((top2_vals[0] - top2_vals[1]).item()),
    }


def assert_logit_metrics(ref_logits: torch.Tensor, cand_logits: torch.Tensor, quant_mode: str, tag: str) -> dict:
    metrics = logit_metrics(ref_logits, cand_logits)
    rel_l2_lim, max_abs_lim, cos_lim, kl_lim = HARD_BOUNDS[quant_mode]
    assert metrics["rel_l2"] <= rel_l2_lim, (
        f"{tag} ({quant_mode}): rel_l2={metrics['rel_l2']:.6e} > {rel_l2_lim}"
    )
    assert metrics["max_abs"] <= max_abs_lim, (
        f"{tag} ({quant_mode}): max_abs={metrics['max_abs']:.6e} > {max_abs_lim}"
    )
    assert metrics["cosine"] >= cos_lim, (
        f"{tag} ({quant_mode}): cosine={metrics['cosine']:.6f} < {cos_lim}"
    )
    assert metrics["kl"] <= kl_lim, (
        f"{tag} ({quant_mode}): kl={metrics['kl']:.6e} > {kl_lim}"
    )
    tie_margin = 0.15 if quant_mode == "bf16" else 0.50
    ref_flat = ref_logits.double().reshape(-1)
    cand_ref_deficit = float((ref_flat[metrics["top1_ref"]] - ref_flat[metrics["top1_cand"]]).item())
    if metrics["ref_top12_gap"] > tie_margin:
        assert metrics["top1_match"], (
            f"{tag} ({quant_mode}): non-tie top1 mismatch ref={metrics['top1_ref']} "
            f"vs cand={metrics['top1_cand']} (gap={metrics['ref_top12_gap']:.6f})"
        )
    else:
        assert metrics["top2_hit"] or cand_ref_deficit <= tie_margin, (
            f"{tag} ({quant_mode}): cand top1={metrics['top1_cand']} missed tied ref leaders "
            f"(ref_top1={metrics['top1_ref']}, top12_gap={metrics['ref_top12_gap']:.6f}, "
            f"cand_deficit={cand_ref_deficit:.6f} > {tie_margin})"
        )
    return metrics


def _max_row_rel_l2(ref: torch.Tensor, cand: torch.Tensor) -> float:
    assert torch.isfinite(ref).all() and torch.isfinite(cand).all(), "Non-finite operator output"
    r = ref.double().reshape(-1, ref.shape[-1])
    c = cand.double().reshape(-1, cand.shape[-1])
    num = (c - r).norm(dim=-1)
    den = r.norm(dim=-1).clamp_min(1e-12)
    return float((num / den).max().item())


def audit_frozen_checkpoint_operators(
    ckpt_dir: str | Path,
    quant_mode: str,
    frozen_mlp_ins: list[torch.Tensor],
) -> dict:
    """Enforce ROADMAP.md Section 4.2 & 4.3 single-operator frozen-input accuracy gates on GaudiRT."""
    import gaudirt
    from gaudi_kernels.fp8_codec import reencode_e4m3fn_half

    gaudirt.configure_default_runtime(hbm_bytes=4 * 1024**3)
    verify_legacy_bridge_clean()

    ckpt_path = Path(ckpt_dir)
    cfg, weights_deq = _load_dequant_fp32_dict(ckpt_path)
    raw = load_file(str(ckpt_path / "model.safetensors"), device="cpu")
    first_moe = int(cfg.get("first_k_dense_replace", 0))
    num_experts = int(cfg["num_experts"])
    top_k = int(cfg["num_experts_per_tok"])
    is_hy = cfg.get("model_type") == "hunyuan_v1_moe"
    p_moe = f"model.layers.{first_moe}"

    # 1. Pack first MoE layer expert weights and audit _fused_moe_validated on frozen device inputs.
    if quant_mode == "bf16":
        w13_cpu = torch.stack(
            [
                torch.cat(
                    (
                        raw[f"{p_moe}.mlp.experts.{e}.gate_proj.weight"],
                        raw[f"{p_moe}.mlp.experts.{e}.up_proj.weight"],
                    ),
                    dim=0,
                )
                for e in range(num_experts)
            ],
            dim=0,
        ).contiguous()
        w2_cpu = torch.stack(
            [raw[f"{p_moe}.mlp.experts.{e}.down_proj.weight"] for e in range(num_experts)], dim=0
        ).contiguous()
        w13_dev = w13_cpu.transpose(1, 2).contiguous().to("gaudirt")
        w2_dev = w2_cpu.transpose(1, 2).contiguous().to("gaudirt")
        w13_s_dev, w2_s_dev = None, None
        qmode_id = 0
        moe_gate_limit = 0.01
    elif quant_mode == "fp8":
        w13_raw = torch.stack(
            [
                torch.cat(
                    (
                        raw[f"{p_moe}.mlp.experts.{e}.gate_proj.weight"],
                        raw[f"{p_moe}.mlp.experts.{e}.up_proj.weight"],
                    ),
                    dim=0,
                )
                for e in range(num_experts)
            ],
            dim=0,
        ).contiguous()
        w13_s_raw = torch.stack(
            [
                torch.cat(
                    (
                        raw[f"{p_moe}.mlp.experts.{e}.gate_proj.weight_scale_inv"],
                        raw[f"{p_moe}.mlp.experts.{e}.up_proj.weight_scale_inv"],
                    ),
                    dim=0,
                )
                for e in range(num_experts)
            ],
            dim=0,
        ).contiguous()
        w2_raw = torch.stack(
            [raw[f"{p_moe}.mlp.experts.{e}.down_proj.weight"] for e in range(num_experts)], dim=0
        ).contiguous()
        w2_s_raw = torch.stack(
            [raw[f"{p_moe}.mlp.experts.{e}.down_proj.weight_scale_inv"] for e in range(num_experts)], dim=0
        ).contiguous()
        w13_enc, w13_adj, _ = reencode_e4m3fn_half(w13_raw, w13_s_raw)
        w2_enc, w2_adj, _ = reencode_e4m3fn_half(w2_raw, w2_s_raw)
        w13_dev = w13_enc.transpose(1, 2).contiguous().to("gaudirt")
        w2_dev = w2_enc.transpose(1, 2).contiguous().to("gaudirt")
        w13_s_dev = w13_adj.transpose(1, 2).contiguous().to("gaudirt")
        w2_s_dev = w2_adj.transpose(1, 2).contiguous().to("gaudirt")
        qmode_id = 1
        moe_gate_limit = 0.02
    elif quant_mode == "mxfp4":
        w13_cpu = torch.stack(
            [
                torch.cat(
                    (
                        raw[f"{p_moe}.mlp.experts.{e}.gate_proj.weight"],
                        raw[f"{p_moe}.mlp.experts.{e}.up_proj.weight"],
                    ),
                    dim=0,
                )
                for e in range(num_experts)
            ],
            dim=0,
        ).contiguous()
        w13_s_cpu = torch.stack(
            [
                torch.cat(
                    (
                        raw[f"{p_moe}.mlp.experts.{e}.gate_proj.weight_scale"],
                        raw[f"{p_moe}.mlp.experts.{e}.up_proj.weight_scale"],
                    ),
                    dim=0,
                )
                for e in range(num_experts)
            ],
            dim=0,
        ).contiguous()
        w2_cpu = torch.stack(
            [raw[f"{p_moe}.mlp.experts.{e}.down_proj.weight"] for e in range(num_experts)], dim=0
        ).contiguous()
        w2_s_cpu = torch.stack(
            [raw[f"{p_moe}.mlp.experts.{e}.down_proj.weight_scale"] for e in range(num_experts)], dim=0
        ).contiguous()
        w13_dev = w13_cpu.transpose(1, 2).contiguous().to("gaudirt")
        w2_dev = w2_cpu.transpose(1, 2).contiguous().to("gaudirt")
        w13_s_dev = w13_s_cpu.transpose(1, 2).contiguous().to("gaudirt")
        w2_s_dev = w2_s_cpu.transpose(1, 2).contiguous().to("gaudirt")
        qmode_id = 2
        moe_gate_limit = 0.02
    else:
        raise ValueError(f"Unsupported quant_mode={quant_mode!r}")

    gate_w = weights_deq[f"{p_moe}.mlp.gate.weight"].double()
    ebias = weights_deq[f"{p_moe}.mlp.expert_bias"].double() if is_hy else None
    renorm = bool(cfg["route_norm"]) if is_hy else bool(cfg["norm_topk_prob"])
    r_scale = float(cfg.get("router_scaling_factor", 1.0)) if is_hy else 1.0

    moe_max_row_rel_l2 = 0.0
    for x_in in frozen_mlp_ins:
        xb = x_in.to(torch.bfloat16).contiguous()
        logits = F.linear(xb.double(), gate_w)
        if is_hy:
            probs = torch.sigmoid(logits)
            scores = probs + ebias.unsqueeze(0) if ebias is not None else probs
        else:
            probs = torch.softmax(logits, dim=-1)
            scores = probs
        _, sids = torch.sort(scores, dim=-1, descending=True, stable=True)
        tk_ids = sids[:, :top_k].to(torch.int32).contiguous()
        tk_w = torch.gather(probs, 1, tk_ids.long())
        if renorm:
            tk_w = tk_w / tk_w.sum(dim=-1, keepdim=True).clamp_min(1e-20)
        if r_scale != 1.0:
            tk_w = tk_w * r_scale
        tk_w_f32 = tk_w.to(torch.float32).contiguous()

        cand_moe = torch.ops.gaudirt._fused_moe_validated(
            xb.to("gaudirt"),
            w13_dev,
            w2_dev,
            tk_w_f32.to("gaudirt"),
            tk_ids.to("gaudirt"),
            w13_s_dev,
            w2_s_dev,
            qmode_id,
            0,
            0,
            1,
        ).cpu()

        ref_moe = torch.zeros((xb.shape[0], xb.shape[1]), dtype=torch.float64)
        for tok in range(xb.shape[0]):
            xt = xb[tok].double()
            for j in range(top_k):
                eid = int(tk_ids[tok, j].item())
                wg = weights_deq[f"{p_moe}.mlp.experts.{eid}.gate_proj.weight"].double()
                wu = weights_deq[f"{p_moe}.mlp.experts.{eid}.up_proj.weight"].double()
                wd = weights_deq[f"{p_moe}.mlp.experts.{eid}.down_proj.weight"].double()
                act = F.silu(F.linear(xt, wg)) * F.linear(xt, wu)
                ref_moe[tok] += float(tk_w_f32[tok, j].item()) * F.linear(act, wd)

        err = _max_row_rel_l2(ref_moe, cand_moe)
        assert err <= moe_gate_limit, (
            f"Frozen FusedMoE ({quant_mode}, rows={xb.shape[0]}): max_row_rel_l2={err:.6e} > {moe_gate_limit}"
        )
        moe_max_row_rel_l2 = max(moe_max_row_rel_l2, err)

    # 2. Audit dense quantized projections on frozen inputs (W8A8 block_fp8_linear / W4A16 mxfp4_linear).
    dense_max_row_rel_l2 = 0.0
    dense_unquant_act_diag = 0.0
    if quant_mode in ("fp8", "mxfp4"):
        proj_prefixes = [
            "model.layers.0.mlp.gate_proj" if is_hy else "model.layers.0.mlp.shared_expert.gate_proj",
            "model.layers.0.mlp.up_proj" if is_hy else "model.layers.0.mlp.shared_expert.up_proj",
            "model.layers.1.self_attn.q_proj",
            "model.layers.1.self_attn.k_proj",
        ]
        dense_limit = 0.01 if quant_mode == "fp8" else 0.02
        for pref in proj_prefixes:
            w_deq_f64 = weights_deq[f"{pref}.weight"].double()
            if quant_mode == "fp8":
                rw = raw[f"{pref}.weight"].contiguous()
                rs = raw[f"{pref}.weight_scale_inv"].contiguous()
                n, k = rw.shape
                enc, adj, _ = reencode_e4m3fn_half(rw, rs)
                packed = enc.view(torch.uint8).reshape(n, k // 128, 128).permute(1, 0, 2).contiguous().view(torch.float8_e4m3fn)
                w_dev, s_dev = packed.to("gaudirt"), adj.to("gaudirt")
            else:
                w_dev = raw[f"{pref}.weight"].contiguous().to("gaudirt")
                s_dev = raw[f"{pref}.weight_scale"].contiguous().to("gaudirt")

            for x_in in frozen_mlp_ins:
                xb = x_in.to(torch.bfloat16).contiguous()
                if quant_mode == "fp8":
                    cand_lin = torch.ops.gaudirt.block_fp8_linear.default(xb.to("gaudirt"), w_dev, s_dev, None).cpu()
                    xg = xb.float().reshape(-1, xb.shape[-1] // 128, 128)
                    amax = xg.abs().amax(dim=-1, keepdim=True)
                    sc = torch.where(amax > 0.0, amax / 448.0, torch.ones_like(amax))
                    xq = torch.where(amax > 0.0, torch.clamp(xg / sc, -448.0, 448.0), torch.zeros_like(xg)).to(
                        torch.float8_e4m3fn
                    )
                    x_ocp = (xq.double() * torch.where(amax > 0.0, sc, torch.zeros_like(sc)).double()).reshape_as(xb)
                    ref_primary = F.linear(x_ocp, w_deq_f64)
                    ref_diag = F.linear(xb.double(), w_deq_f64)
                    dense_unquant_act_diag = max(dense_unquant_act_diag, _max_row_rel_l2(ref_diag, cand_lin))
                else:
                    cand_lin = torch.ops.gaudirt.mxfp4_linear(xb.to("gaudirt"), w_dev, s_dev, None).cpu()
                    ref_primary = F.linear(xb.double(), w_deq_f64)

                lin_err = _max_row_rel_l2(ref_primary, cand_lin)
                assert lin_err <= dense_limit, (
                    f"Frozen {pref} ({quant_mode}, rows={xb.shape[0]}): max_row_rel_l2={lin_err:.6e} > {dense_limit}"
                )
                dense_max_row_rel_l2 = max(dense_max_row_rel_l2, lin_err)

    gaudirt.synchronize()
    report = {
        "moe_max_row_rel_l2": moe_max_row_rel_l2,
        "moe_gate_limit": moe_gate_limit,
    }
    if quant_mode in ("fp8", "mxfp4"):
        report["dense_linear_max_row_rel_l2"] = dense_max_row_rel_l2
        report["dense_linear_gate_limit"] = 0.01 if quant_mode == "fp8" else 0.02
    if quant_mode == "fp8":
        report["dense_linear_unquant_act_diag_max_row_rel_l2"] = dense_unquant_act_diag
    return report


def load_frozen_router_specs(ckpt_dir: str | Path) -> list[dict]:
    """Load exact FP64 router weights and scoring metadata per MoE layer for frozen same-input audits."""
    cfg, weights = _load_dequant_fp32_dict(ckpt_dir)
    layers = int(cfg["num_hidden_layers"])
    first_dense = int(cfg.get("first_k_dense_replace", 0))
    top_k = int(cfg["num_experts_per_tok"])
    is_hy = cfg.get("model_type") == "hunyuan_v1_moe"
    specs: list[dict] = []
    for layer_idx in range(first_dense, layers):
        p = f"model.layers.{layer_idx}"
        specs.append(
            {
                "layer_id": layer_idx,
                "top_k": top_k,
                "scoring_func": "sigmoid" if is_hy else "softmax",
                "gate_w": weights[f"{p}.mlp.gate.weight"].double(),
                "correction_bias": weights[f"{p}.mlp.expert_bias"].double() if is_hy else None,
            }
        )
    return specs


def assert_frozen_router_nontie_match(
    router_specs: list[dict],
    cand_routers_by_layer: list[dict],
    tie_margin: float = 1e-3,
    tag: str = "",
) -> dict:
    """Audit device Router Top-K IDs against independent CPU FP64 routing on the exact frozen MoE input."""
    assert len(cand_routers_by_layer) == len(router_specs), (
        f"{tag}: captured {len(cand_routers_by_layer)} MoE layers != spec {len(router_specs)}"
    )
    non_tie_tokens = 0
    matched_tokens = 0
    for spec, cand in zip(router_specs, cand_routers_by_layer):
        mlp_in = cand["mlp_in"].double()
        cand_ids = cand["topk_ids"]
        top_k = int(spec["top_k"])
        logits = F.linear(mlp_in, spec["gate_w"])
        if spec["scoring_func"] == "softmax":
            scores = torch.softmax(logits, dim=-1)
        elif spec["scoring_func"] == "sigmoid":
            probs = torch.sigmoid(logits)
            cb = spec["correction_bias"]
            scores = probs + cb.unsqueeze(0) if cb is not None else probs
        else:
            raise ValueError(f"Unsupported scoring_func={spec['scoring_func']!r}")

        sorted_scores, sorted_ids = torch.sort(scores, dim=-1, descending=True, stable=True)
        ref_ids = sorted_ids[:, :top_k].to(torch.int32)
        gaps = sorted_scores[:, top_k - 1] - sorted_scores[:, top_k]
        assert cand_ids.shape == ref_ids.shape, (
            f"{tag} layer {spec['layer_id']}: shape {cand_ids.shape} != {ref_ids.shape}"
        )
        for tok in range(ref_ids.shape[0]):
            gap_val = float(gaps[tok].item())
            if gap_val > tie_margin:
                non_tie_tokens += 1
                ref_set = {int(v) for v in ref_ids[tok].tolist()}
                cand_set = {int(v) for v in cand_ids[tok].tolist()}
                assert cand_set == ref_set, (
                    f"{tag} layer={spec['layer_id']} tok={tok} gap={gap_val:.6f}: "
                    f"frozen router TopK mismatch ref={sorted(ref_set)} vs cand={sorted(cand_set)}"
                )
                matched_tokens += 1
    return {"non_tie_tokens": non_tie_tokens, "matched_tokens": matched_tokens}


def install_accuracy_step_probe(capture_dir: str | Path, capture_routers: bool = True) -> None:
    """Wrap GaudiRTSRTPlatform.prepare_model_forward in worker subprocesses ONLY for accuracy/determinism audits."""
    from sglang.srt.distributed import get_tp_group
    from sglang_gaudirt.platform import GaudiRTSRTPlatform

    cap_path = Path(capture_dir)
    cap_path.mkdir(parents=True, exist_ok=True)
    orig_prepare = GaudiRTSRTPlatform.prepare_model_forward
    state = {"step": 0}
    current_routers: list[dict[str, torch.Tensor]] = []
    pre_step_storages: dict[int, torch.Tensor] = {}

    if capture_routers:
        import gaudirt.compiler as gd_compiler
        from gaudirt import _C as gd_c
        from gaudirt.op_lowering import _program_backend
        from gaudirt.partitioner import _SegmentExecution

        orig_backend = gd_compiler.gaudirt_backend
        hooked_executions: set[int] = set()

        def _traced_backend(graph, inputs):
            fwd = orig_backend(graph, inputs)
            execution = getattr(fwd, "__self__", None)
            if isinstance(execution, _SegmentExecution) and id(execution) not in hooked_executions:
                hooked_executions.add(id(execution))
                execution.enable_trace()
                if int(get_tp_group().rank_in_group) == 0:
                    for _, seg in execution.named_children():
                        moe_nodes = [
                            n for n in seg.graph.nodes
                            if n.op == "call_function" and "_fused_moe_validated" in str(n.target)
                        ]
                        if not moe_nodes:
                            continue
                        probe_graph = torch.fx.Graph()
                        val_map: dict[torch.fx.Node, torch.fx.Node] = {}
                        for orig_n in seg.graph.nodes:
                            if orig_n.op == "output":
                                continue
                            copied = probe_graph.node_copy(orig_n, lambda x: val_map[x])
                            copied.meta.update(orig_n.meta)
                            val_map[orig_n] = copied
                        out_pairs = []
                        for mn in moe_nodes:
                            out_pairs.append(val_map[mn.args[0]])
                            out_pairs.append(val_map[mn.args[4]])
                        probe_graph.output(tuple(out_pairs))
                        needed: set[torch.fx.Node] = set()
                        worklist = list(out_pairs)
                        while worklist:
                            cur = worklist.pop()
                            if cur in needed:
                                continue
                            needed.add(cur)
                            for inp in cur.all_input_nodes:
                                if inp not in needed:
                                    worklist.append(inp)
                        for pn in reversed(list(probe_graph.nodes)):
                            if pn.op not in ("placeholder", "output") and pn not in needed:
                                probe_graph.erase_node(pn)
                        seg_phs = [n for n in probe_graph.nodes if n.op == "placeholder"]
                        ph_to_idx = {ph: idx for idx, ph in enumerate(seg_phs)}
                        rmw_ph_indices: set[int] = set()
                        for pn in probe_graph.nodes:
                            if pn.op == "call_function" and "_gdn_attn_validated" in str(pn.target):
                                for arg_pos in (1, 11):
                                    if arg_pos < len(pn.args) and pn.args[arg_pos] in ph_to_idx:
                                        rmw_ph_indices.add(ph_to_idx[pn.args[arg_pos]])
                        probe_gm = torch.fx.GraphModule(seg, probe_graph)
                        seg_examples = [
                            n.meta.get("example_value")
                            for n in seg.graph.nodes
                            if n.op == "placeholder"
                        ]
                        (
                            probe_prog,
                            probe_targs,
                            probe_routes,
                            _,
                            _,
                            _,
                        ) = _program_backend(probe_gm, seg_examples)._gaudirt_segment
                        prev_seg_fwd = seg.forward

                        def _router_hook(
                            *vals,
                            _prev=prev_seg_fwd,
                            _pprog=probe_prog,
                            _ptargs=probe_targs,
                            _proutes=probe_routes,
                            _rmw_idxs=frozenset(rmw_ph_indices),
                            _cnt=len(moe_nodes),
                        ):
                            if (cap_path / "armed").exists() and not (cap_path / "frozen").exists():
                                mapped = [
                                    pre_step_storages[v.untyped_storage().data_ptr()]
                                    .as_strided(v.shape, v.stride(), v.storage_offset())
                                    .clone()
                                    if isinstance(v, torch.Tensor)
                                    and v.untyped_storage().data_ptr() in pre_step_storages
                                    else v
                                    for v in vals
                                ]
                                for r_idx in _rmw_idxs:
                                    assert mapped[r_idx].data_ptr() != vals[r_idx].data_ptr(), (
                                        f"Router probe RMW input {r_idx} was not isolated from live MambaPool"
                                    )
                                raw_out = _pprog.run([mapped[idx] for idx in _ptargs]) if _pprog else ()
                                captured = []
                                for is_inp, idx, views in _proutes:
                                    t = mapped[idx] if is_inp else raw_out[idx]
                                    for vop in views:
                                        if vop[0] == "feature":
                                            t = gd_c._feature_view(t, vop[1], vop[2])
                                        elif vop[0] == "reshape":
                                            t = gd_c._reshape_view(t, vop[1])
                                        else:
                                            t = gd_c._transpose_feature_view(t, vop[1], vop[2])
                                    captured.append(t)
                                for k_idx in range(_cnt):
                                    current_routers.append(
                                        {
                                            "mlp_in": captured[2 * k_idx].detach().cpu().clone(),
                                            "topk_ids": captured[2 * k_idx + 1].detach().cpu().clone(),
                                        }
                                    )
                            return _prev(*vals)

                        seg.forward = _router_hook
            return fwd

        gd_compiler.gaudirt_backend = _traced_backend

    def _probed_prepare(self, forward):
        compiled = orig_prepare(self, forward)

        def _wrapped(*args, **kwargs):
            from sglang.srt.model_executor.forward_batch_info import ForwardMode

            batch = args[2]
            if batch.forward_mode == ForwardMode.IDLE or int(get_tp_group().rank_in_group) != 0:
                return compiled(*args, **kwargs)

            if capture_routers:
                current_routers.clear()
                pre_step_storages.clear()
                if (cap_path / "armed").exists() and not (cap_path / "frozen").exists():
                    from sglang.srt.model_executor.forward_context import get_attn_backend

                    req_pool = getattr(batch, "req_to_token_pool", None)
                    if req_pool is None:
                        be = get_attn_backend()
                        for sub in (be, *getattr(be, "attn_backend_list", ())):
                            req_pool = getattr(sub, "req_to_token_pool", None)
                            if req_pool is not None:
                                break
                    mpool = getattr(req_pool, "mamba_pool", None)
                    mc = getattr(mpool, "mamba_cache", None)
                    if mc is not None:
                        for st in (*mc.conv, mc.temporal):
                            pre_step_storages[st.untyped_storage().data_ptr()] = st.clone()
            out = compiled(*args, **kwargs)
            pre_step_storages.clear()
            routers = list(current_routers) if capture_routers else []

            if out.next_token_logits is not None and (cap_path / "armed").exists() and not (cap_path / "frozen").exists():
                idx = state["step"]
                state["step"] = idx + 1
                logits_cpu = out.next_token_logits.detach().cpu().contiguous()
                assert torch.isfinite(logits_cpu).all(), f"Non-finite logits at step {idx}"
                torch.save(
                    {
                        "mode": getattr(batch.forward_mode, "name", str(batch.forward_mode)),
                        "batch_size": int(batch.batch_size),
                        "logits": logits_cpu,
                        "routers": routers,
                    },
                    cap_path / f"step_{idx:04d}.pt",
                )
            if hasattr(compiled, "_gaudirt_last_execution"):
                _wrapped._gaudirt_last_execution = compiled._gaudirt_last_execution
            return out

        return _wrapped

    GaudiRTSRTPlatform.prepare_model_forward = _probed_prepare


def install_pool_sentinel_and_stats_hooks(page_sentinel: float = 7.75, mamba_sentinel: float = -3.25) -> None:
    """Install Scheduler.get_internal_state hook for recipe stats and KV/Mamba sentinel audits."""
    from sglang.srt.managers.scheduler import Scheduler

    orig_internal_state = Scheduler.get_internal_state
    state_holder = {
        "armed": False,
        "kv_candidates": [],
        "kv_touched_rows": set(),
        "kv_k_snapshots": None,
        "kv_v_snapshots": None,
        "mamba_layer_ids": [],
        "mamba_alloc_max": 0,
        "mamba_num_slots": 0,
        "mamba_candidates": [],
        "mamba_touched_slots": set(),
        "mamba_conv_snapshot": None,
        "mamba_temp_snapshot": None,
    }

    def _patched_internal_state(self, request):
        import gaudirt
        from sglang.srt.distributed import get_tp_group

        runner = self.tp_worker.model_runner
        cmd = os.environ.get("GAUDIRT_SENTINEL_MODE", "")
        if cmd == "stamp_and_verify" and not state_holder["armed"]:
            alloc = runner.token_to_kv_pool_allocator
            kv_pool = getattr(runner.token_to_kv_pool, "full_kv_pool", runner.token_to_kv_pool)
            page_sz = int(alloc.page_size)
            total_rows = int(kv_pool._combined_kv.shape[3])
            num_pages = total_rows // max(page_sz, 1)
            cand_pages = [0] + list(range(max(1, num_pages - 64), num_pages))
            cand_rows = [pg * page_sz + off for pg in cand_pages for off in range(page_sz)]
            state_holder["kv_candidates"] = cand_rows
            idx_t = torch.tensor(cand_rows, dtype=torch.long)

            host_kv = kv_pool._combined_kv.detach().cpu().clone()
            host_kv[:, 0, :, idx_t, :] = float(page_sentinel)
            host_kv[:, 1, :, idx_t, :] = float(-page_sentinel)
            kv_pool._combined_kv.copy_(host_kv)
            state_holder["kv_k_snapshots"] = host_kv[:, 0, :, idx_t, :].clone()
            state_holder["kv_v_snapshots"] = host_kv[:, 1, :, idx_t, :].clone()

            orig_kv_alloc = alloc.alloc
            orig_kv_alloc_ext = alloc.alloc_extend
            orig_kv_alloc_dec = alloc.alloc_decode

            def _record_kv(res):
                if res is not None and isinstance(res, torch.Tensor) and res.numel() > 0:
                    vals = res.detach().cpu().tolist()
                    state_holder["kv_touched_rows"].update(int(x) for x in vals)
                return res

            alloc.alloc = lambda need_size: _record_kv(orig_kv_alloc(need_size))
            alloc.alloc_extend = lambda *a, **kw: _record_kv(orig_kv_alloc_ext(*a, **kw))
            alloc.alloc_decode = lambda *a, **kw: _record_kv(orig_kv_alloc_dec(*a, **kw))

            req_pool = runner.req_to_token_pool
            if getattr(req_pool, "mamba_pool", None) is not None and getattr(req_pool, "mamba_map", None):
                m_layers = sorted(int(lid) for lid in req_pool.mamba_map)
                state_holder["mamba_layer_ids"] = m_layers
                mc = req_pool.mamba_pool.mamba_cache
                c0 = mc.conv[0]
                t0 = mc.temporal
                num_slots = int(c0.shape[1])
                m_alloc = req_pool.mamba_allocator
                alloc_max = int(m_alloc.size)
                state_holder["mamba_alloc_max"] = alloc_max
                state_holder["mamba_num_slots"] = num_slots
                high_start = max(1, alloc_max - 16)
                cand_slots = (
                    list(range(num_slots))
                    if num_slots <= 512
                    else sorted(
                        set([0] + list(range(high_start, alloc_max + 1)) + list(range(alloc_max + 1, num_slots)))
                    )
                )
                state_holder["mamba_candidates"] = cand_slots
                m_idx = torch.tensor(cand_slots, dtype=torch.long)

                hc = c0.detach().cpu().clone()
                hc[:, m_idx] = float(mamba_sentinel)
                c0.copy_(hc)
                ht = t0.detach().cpu().clone()
                ht[:, m_idx] = float(-mamba_sentinel)
                t0.copy_(ht)
                state_holder["mamba_conv_snapshot"] = hc[:, m_idx].clone()
                state_holder["mamba_temp_snapshot"] = ht[:, m_idx].clone()

                orig_m_alloc = m_alloc.alloc
                orig_m_do_alloc = m_alloc._do_alloc

                def _record_mamba(res):
                    if res is not None:
                        vals = res.detach().cpu().tolist() if isinstance(res, torch.Tensor) else list(res)
                        state_holder["mamba_touched_slots"].update(int(x) for x in vals)
                    return res

                m_alloc.alloc = lambda need_size: _record_mamba(orig_m_alloc(need_size))
                m_alloc._do_alloc = lambda need_size: _record_mamba(orig_m_do_alloc(need_size))

            state_holder["armed"] = True

        result = orig_internal_state(self, request)
        local = {
            "tp_rank": int(get_tp_group().rank_in_group),
            "recipe_cache_stats": list(gaudirt.recipe_cache_stats()),
        }
        if state_holder["armed"]:
            kv_pool = getattr(runner.token_to_kv_pool, "full_kv_pool", runner.token_to_kv_pool)
            untouched_kv_pos = [
                i for i, r in enumerate(state_holder["kv_candidates"]) if r not in state_holder["kv_touched_rows"]
            ]
            assert untouched_kv_pos, "All candidate sentinel KV rows were allocated!"
            kv_rows_t = torch.tensor([state_holder["kv_candidates"][i] for i in untouched_kv_pos], dtype=torch.long)
            kv_pos_t = torch.tensor(untouched_kv_pos, dtype=torch.long)
            cur_kv = kv_pool._combined_kv.detach().cpu()
            kd = (
                cur_kv[:, 0, :, kv_rows_t, :].float()
                - state_holder["kv_k_snapshots"][:, :, kv_pos_t, :].float()
            ).abs().max().item()
            vd = (
                cur_kv[:, 1, :, kv_rows_t, :].float()
                - state_holder["kv_v_snapshots"][:, :, kv_pos_t, :].float()
            ).abs().max().item()
            local["kv_sentinel_max_abs"] = float(max(kd, vd))
            local["kv_untouched_rows_count"] = len(untouched_kv_pos)

            if state_holder["mamba_layer_ids"]:
                req_pool = runner.req_to_token_pool
                mc = req_pool.mamba_pool.mamba_cache
                untouched_m_pos = [
                    i
                    for i, s in enumerate(state_holder["mamba_candidates"])
                    if s not in state_holder["mamba_touched_slots"]
                ]
                assert untouched_m_pos, "All candidate Mamba slots were allocated!"
                untouched_slots = {state_holder["mamba_candidates"][i] for i in untouched_m_pos}
                assert 0 in untouched_slots, "Padding Mamba slot 0 must stay untouched"
                alloc_max = state_holder["mamba_alloc_max"]
                num_slots = state_holder["mamba_num_slots"]
                for tail_s in range(alloc_max + 1, num_slots):
                    assert tail_s in untouched_slots, f"128-aligned tail Mamba slot {tail_s} was allocated"

                m_slots_t = torch.tensor(
                    [state_holder["mamba_candidates"][i] for i in untouched_m_pos], dtype=torch.long
                )
                m_pos_t = torch.tensor(untouched_m_pos, dtype=torch.long)
                cd = (
                    mc.conv[0].detach().cpu()[:, m_slots_t].float()
                    - state_holder["mamba_conv_snapshot"][:, m_pos_t].float()
                ).abs().max().item()
                td = (
                    mc.temporal.detach().cpu()[:, m_slots_t].float()
                    - state_holder["mamba_temp_snapshot"][:, m_pos_t].float()
                ).abs().max().item()
                local["mamba_conv_sentinel_max_abs"] = float(cd)
                local["mamba_temp_sentinel_max_abs"] = float(td)
                local["mamba_untouched_slots_count"] = len(untouched_m_pos)

        tp_group = get_tp_group()
        tp_size = int(tp_group.world_size)
        if tp_size > 1 and tp_group.cpu_group is not None:
            gathered = [None] * tp_size
            torch.distributed.all_gather_object(gathered, local, group=tp_group.cpu_group)
            result.internal_state["gaudirt_phase6"] = gathered
        else:
            result.internal_state["gaudirt_phase6"] = [local]
        return result

    Scheduler.get_internal_state = _patched_internal_state


def install_readonly_recipe_stats_hook() -> None:
    """Attach a read-only Scheduler.get_internal_state getter for recipe_cache_stats() only."""
    from sglang.srt.managers.scheduler import Scheduler

    orig_internal_state = Scheduler.get_internal_state

    def _stats_only(self, request):
        import gaudirt
        from sglang.srt.distributed import get_tp_group

        result = orig_internal_state(self, request)
        tp_group = get_tp_group()
        local = {
            "tp_rank": int(tp_group.rank_in_group),
            "recipe_cache_stats": [int(x) for x in gaudirt.recipe_cache_stats()],
        }
        tp_size = int(tp_group.world_size)
        if tp_size > 1 and tp_group.cpu_group is not None:
            gathered = [None] * tp_size
            torch.distributed.all_gather_object(gathered, local, group=tp_group.cpu_group)
            result.internal_state["gaudirt_phase6"] = gathered
        else:
            result.internal_state["gaudirt_phase6"] = [local]
        return result

    Scheduler.get_internal_state = _stats_only


_ENV_HOOKS_INSTALLED = False


def install_env_worker_hooks() -> None:
    """Install worker hooks at import time so multiprocessing.spawn Scheduler children inherit them."""
    global _ENV_HOOKS_INSTALLED
    role = os.environ.get("GAUDIRT_PHASE6_WORKER_ROLE", "")
    if not role or _ENV_HOOKS_INSTALLED:
        return
    _ENV_HOOKS_INSTALLED = True
    if role in ("cold_acc", "parity"):
        install_accuracy_step_probe(os.environ["GAUDIRT_PHASE6_CAPTURE_DIR"], capture_routers=True)
        install_pool_sentinel_and_stats_hooks()
    elif role == "warm_det":
        install_accuracy_step_probe(os.environ["GAUDIRT_PHASE6_CAPTURE_DIR"], capture_routers=False)
        install_pool_sentinel_and_stats_hooks()
    elif role == "sentinel":
        os.environ["GAUDIRT_SENTINEL_MODE"] = "stamp_and_verify"
        install_pool_sentinel_and_stats_hooks()
    elif role == "throughput":
        install_readonly_recipe_stats_hook()
    elif role == "op_audit":
        pass
    else:
        raise ValueError(f"Unknown GAUDIRT_PHASE6_WORKER_ROLE={role!r}")


def verify_hl_smi_clean(module_ids: list[int], max_used_mib: int = 800) -> dict[int, int]:
    """Verify idle HBM usage on specified Gaudi modules (0..3 only) via hl-smi."""
    cmd = [
        "hl-smi",
        "-Q",
        "index,module_id,memory.used",
        "-f",
        "csv,noheader,nounits",
    ]
    out = subprocess.check_output(cmd, text=True)
    used_by_mod: dict[int, int] = {}
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3:
            mod_id = int(parts[1])
            used_mib = int(parts[2])
            if mod_id in module_ids:
                used_by_mod[mod_id] = used_mib
    for mod_id in module_ids:
        assert mod_id in used_by_mod, f"Module {mod_id} missing from hl-smi output: {used_by_mod}"
        assert used_by_mod[mod_id] <= max_used_mib, (
            f"Module {mod_id} HBM leaked: {used_by_mod[mod_id]} MiB > {max_used_mib} MiB"
        )
    return used_by_mod


def extract_phase6_state(engine, tp_size: int) -> list[dict]:
    info = engine.get_server_info()
    found: dict[int, dict] = {}

    def _walk(obj):
        if isinstance(obj, dict):
            if "gaudirt_phase6" in obj:
                for entry in obj["gaudirt_phase6"]:
                    if isinstance(entry, dict) and "tp_rank" in entry:
                        found[int(entry["tp_rank"])] = entry
            for v in obj.values():
                _walk(v)
        elif isinstance(obj, list):
            for v in obj:
                _walk(v)

    _walk(info)
    assert len(found) == tp_size, f"Expected {tp_size} rank states, got {sorted(found)}"
    return [found[r] for r in range(tp_size)]
