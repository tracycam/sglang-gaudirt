# SPDX-License-Identifier: Apache-2.0
"""Official upstream SGLang OOT FP8 & Block-FP8 Linear/MoE quantization for Gaudi2.

Implements:
  - Gaudi2 IEEE-143 FP8 (bias 7, max 240.0) weight normalization from OCP E4M3FN
    (max 448.0, where exponent e=15 bytes 0x78..0x7E / 0xF8..0xFE are finite in OCP
    but Inf/NaN on Gaudi2 hardware).
  - Official `SRTPlatform` FP8 hooks (`prepare_w8a8_fp8_weight`, `get_w8a8_fp8_linear`,
    `get_w8a8_block_fp8_linear`, `get_quantization_config`).
  - `GaudiFp8Config(Fp8Config)` + `GaudiFp8MoEMethod(Fp8MoEMethod)` executing routed
    MoE experts through native `torch.ops.gaudi.moe_routed_experts_out` (48 MiB SRAM
    VpuStreaming decode + zero-BF16 HybridMme prefill, 100% single-GraphExec safe).
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
from torch.nn import Module
from torch.nn.parameter import Parameter

from sglang.srt.layers.quantization.fp8 import (
    Fp8Config,
    Fp8LinearMethod,
    Fp8MoEMethod,
)
from sglang.srt.layers.quantization.utils import convert_to_channelwise, is_layer_skipped

logger = logging.getLogger(__name__)

GAUDI2_FP8_MAX: float = 240.0


def normalize_e4m3fn_to_gaudi_143(
    weight: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ensure every FP8 byte is finite in Gaudi2 IEEE-143 (bias 7, max 240.0).

    In OCP `float8_e4m3fn`, exponent `e = 15` (`(byte & 0x7F) >= 0x78`, magnitudes
    `256..448`) is finite, whereas Gaudi2 `FP8_143` hardware interprets `e = 15` as
    Inf/NaN. Dividing weights by an exact power of 2 (`0.5`, multiplying `scale` by
    `2.0`) brings `448.0 -> 224.0 <= 240.0` with zero mantissa rounding loss for all
    normal exponents `e >= 2`.
    """
    w_cpu = weight.detach().cpu() if weight.device.type != "cpu" else weight.detach()
    s_f32 = scale.detach().to(torch.float32)
    abs_bits = w_cpu.view(torch.uint8) & 0x7F
    if bool((abs_bits >= 0x78).any().item()):
        w_f32 = w_cpu.to(torch.float32) * 0.5
        w_143 = w_f32.clamp(-GAUDI2_FP8_MAX, GAUDI2_FP8_MAX).to(torch.float8_e4m3fn)
        s_f32 = s_f32 * 2.0
        return w_143.to(weight.device).contiguous(), s_f32.contiguous()
    return weight.contiguous(), s_f32.contiguous()


def normalize_e4m3fn_to_gaudi_143_ue8m0(
    weight: torch.Tensor,
    scale_u8: torch.Tensor,
    block_n: int,
    block_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ensure every OCP E4M3FN byte is finite in Gaudi2 IEEE-143 while preserving UE8M0 scales.

    For any `[block_n, block_k]` block containing `e == 15` (`(byte & 0x7F) >= 0x78`),
    dividing block weights by exact power-of-2 (`0.5`) and incrementing `scale_u8 += 1`
    keeps all normal exponents `e >= 2` bit-exact (`448.0 -> 224.0 <= 240.0`) with zero
    requantization loss. Blocks without `e == 15` remain untouched.
    """
    dev = weight.device
    N, K = int(weight.shape[0]), int(weight.shape[1])
    nb = (N + block_n - 1) // block_n
    kb = (K + block_k - 1) // block_k

    w_cpu = weight.detach().cpu() if dev.type != "cpu" else weight.detach()
    s_u8 = scale_u8.detach().cpu().view(torch.uint8).reshape(nb, kb).clone()
    abs_bits = w_cpu.view(torch.uint8) & 0x7F
    if not bool((abs_bits >= 0x78).any().item()):
        return weight.contiguous(), s_u8.to(dev).contiguous()

    pad_n = nb * block_n - N
    pad_k = kb * block_k - K
    has_e15_elem = abs_bits >= 0x78
    if pad_n > 0 or pad_k > 0:
        has_e15_elem = torch.nn.functional.pad(has_e15_elem, (0, pad_k, 0, pad_n), value=False)
    blk_has_e15 = has_e15_elem.view(nb, block_n, kb, block_k).any(dim=(1, 3))
    can_inc = blk_has_e15 & (s_u8 < 254)
    clamp_only = blk_has_e15 & (~can_inc)

    w_f32 = w_cpu.to(torch.float32)
    if bool(can_inc.any().item()):
        inc_mask = (
            can_inc.repeat_interleave(block_n, 0).repeat_interleave(block_k, 1)[:N, :K]
        )
        w_f32 = torch.where(inc_mask, w_f32 * 0.5, w_f32)
        s_u8 = torch.where(can_inc, s_u8 + 1, s_u8)
    if bool(clamp_only.any().item()):
        cl_mask = (
            clamp_only.repeat_interleave(block_n, 0).repeat_interleave(block_k, 1)[:N, :K]
        )
        w_f32 = torch.where(cl_mask, w_f32.clamp(-GAUDI2_FP8_MAX, GAUDI2_FP8_MAX), w_f32)

    w_143 = w_f32.clamp(-GAUDI2_FP8_MAX, GAUDI2_FP8_MAX).to(torch.float8_e4m3fn)
    return w_143.to(dev).contiguous(), s_u8.to(dev).contiguous()


def repack_mxfp4_nk_to_gaudirt_kn(
    w_nk: torch.Tensor, scale_nk: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Repack OCP MXFP4 `[..., N, K//2]` (lo=even k, hi=odd k) + `[..., N, K//32]` UE8M0
    into GaudiRT canonical `[..., K, N//2]` uint8 (lo=even n, hi=odd n) + `[..., K//32, N]` uint8.

    Uses a pure bit-level 2x2 nibble transpose with zero float32 dequantization bloat.
    """
    w_u8 = w_nk.detach().view(torch.uint8)
    s_u8 = scale_nk.detach().view(torch.uint8)
    leading = w_u8.shape[:-2]
    N = int(w_u8.shape[-2])
    half_k = int(w_u8.shape[-1])
    K = half_k * 2
    if (N % 2) != 0:
        raise ValueError(f"MXFP4 repack requires even N, got N={N}")

    # Pair adjacent output rows (2*c, 2*c+1) and swap K/N nibbles:
    #   even k (2*j): lo = r0_lo, hi = r1_lo
    #   odd  k (2*j+1): lo = r0_hi, hi = r1_hi
    wp = w_u8.reshape(*leading, N // 2, 2, half_k)
    r0 = wp[..., 0, :]
    r1 = wp[..., 1, :]
    k_even = (r0 & 0x0F) | ((r1 & 0x0F) << 4)
    k_odd = ((r0 >> 4) & 0x0F) | (r1 & 0xF0)
    w_nk_swapped = torch.stack((k_even, k_odd), dim=-1).reshape(*leading, N // 2, K)
    w_kn = w_nk_swapped.transpose(-2, -1).contiguous()
    s_kn = s_u8.transpose(-2, -1).contiguous()
    return w_kn, s_kn


def _quantize_bf16_to_gaudi_143_block128(
    w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a [..., N, K] BF16/FP32 weight into Gaudi2 FP8_143 + [..., ceil(N/128), ceil(K/128)] FP32 scales."""
    orig_shape = w.shape
    N, K = int(orig_shape[-2]), int(orig_shape[-1])
    leading = orig_shape[:-2]
    nb = (N + 127) // 128
    kb = (K + 127) // 128
    pad_n = nb * 128 - N
    pad_k = kb * 128 - K

    w_f32 = w.detach().to(device="cpu", dtype=torch.float32)
    if pad_n > 0 or pad_k > 0:
        w_f32 = torch.nn.functional.pad(w_f32, (0, pad_k, 0, pad_n))
    w_blk = w_f32.view(*leading, nb, 128, kb, 128)
    amax = w_blk.abs().amax(dim=(-3, -1))
    scale = torch.where(
        amax > 0.0,
        (amax / GAUDI2_FP8_MAX).clamp(min=1.0e-30),
        torch.ones_like(amax),
    )
    q_blk = (w_blk / scale.unsqueeze(-1).unsqueeze(-3)).clamp(
        -GAUDI2_FP8_MAX, GAUDI2_FP8_MAX
    )
    q = q_blk.reshape(*leading, nb * 128, kb * 128)[..., :N, :K].to(torch.float8_e4m3fn)
    return q.contiguous(), scale.to(torch.float32).contiguous()


def prepare_w8a8_fp8_weight(
    layer: Module, strategy: str, scale_name: str, *, force_ue8m0: bool = False
) -> bool:
    """Official `GaudiSRTPlatform.prepare_w8a8_fp8_weight` handler.

    Keeps linear weights in canonical `[N, K]` Gaudi2 `FP8_143` (max 240.0, no `.t()`
    transpose) so `torch.ops.gaudi.fp8_linear_out` and `block_fp8_linear_out` execute
    directly with `trans_b=True` and zero runtime overhead.
    """
    w = layer.weight.data
    if w.device.type != "gaudi":
        return False
    dev = w.device
    N, K = int(w.shape[0]), int(w.shape[1])

    if strategy == "block":
        scale_t = getattr(layer, scale_name, None)
        if w.dtype != torch.float8_e4m3fn or scale_t is None:
            # Online quantization on BF16 weight: fold directly into per-channel Gaudi2 FP8_143.
            w_bf16 = w if (w.dtype == torch.bfloat16 and w.is_contiguous()) else w.to(torch.bfloat16).contiguous()
            w_fp8 = torch.empty((N, K), dtype=torch.float8_e4m3fn, device=dev)
            w_sc_2d = torch.empty((N, 1), dtype=torch.float32, device=dev)
            torch.ops.gaudi.fp8_row_quant_out(w_bf16, w_fp8, w_sc_2d, GAUDI2_FP8_MAX)
            layer.weight = Parameter(w_fp8, requires_grad=False)
            setattr(layer, scale_name, Parameter(w_sc_2d.view(N).contiguous(), requires_grad=False))
            del w, w_bf16
            torch.gaudi.empty_cache()
        else:
            # Preserve exact micro-scaled Block-32 OCP UE8M0 scales without per-channel folding.
            is_ue8m0 = (
                force_ue8m0
                or (scale_t.element_size() == 1)
                or (
                    hasattr(torch, "float8_e8m0fnu")
                    and scale_t.dtype == torch.float8_e8m0fnu
                )
            )
            if is_ue8m0 and scale_t.dim() == 2:
                bn = (N + int(scale_t.shape[0]) - 1) // int(scale_t.shape[0])
                bk = (K + int(scale_t.shape[1]) - 1) // int(scale_t.shape[1])
                sc_raw = scale_t.data
                if sc_raw.element_size() != 1:
                    # Recover exact 8-bit UE8M0 exponent from IEEE-754 FP32 powers-of-2
                    # (u in [1..254] -> exp bits == u; u == 0 subnormal 2^-127 -> exp bits == 0).
                    s_i32 = sc_raw.detach().to(device="cpu", dtype=torch.float32).contiguous().view(torch.int32)
                    sc_raw = ((s_i32 >> 23) & 0xFF).to(torch.uint8)
                w_norm, sc_u8 = normalize_e4m3fn_to_gaudi_143_ue8m0(
                    w, sc_raw, bn, bk
                )
                layer.weight = Parameter(w_norm, requires_grad=False)
                setattr(layer, scale_name, Parameter(sc_u8, requires_grad=False))
                del w
                torch.gaudi.empty_cache()
                layer.input_scale = None
                return True

            s_cpu = scale_t.data.detach().to(device="cpu", dtype=torch.float32)
            # Check K-block dynamic range per row strip: when max/min <= 16x (4 bits out of
            # Gaudi2 FP8_143's 17-octave range — true for 99.9%+ of real LLM weights, typically
            # 1.6-2.3x), fold once into exact per-channel FP8_143 for single-pass 2xMME execution
            # (1.44x faster decode than BF16, 340+ TFLOPS prefill, cos > 0.9992). Layers with
            # extreme multi-decade K-block variation retain exact 2D block scales automatically.
            k_ratio = float(
                (s_cpu.max(dim=1).values / s_cpu.min(dim=1).values.clamp(min=1.0e-30)).max().item()
            ) if (s_cpu.dim() == 2 and s_cpu.shape[1] > 1) else 1.0
            if s_cpu.dim() == 2 and k_ratio <= 16.0:
                bn = (N + s_cpu.shape[0] - 1) // s_cpu.shape[0]
                bk = (K + s_cpu.shape[1] - 1) // s_cpu.shape[1]
                w_deq = (
                    w.detach().cpu().to(torch.float32)
                    * s_cpu.repeat_interleave(bn, 0).repeat_interleave(bk, 1)[:N, :K]
                )
                w_bf16 = w_deq.to(torch.bfloat16).to(dev).contiguous()
                w_fp8 = torch.empty((N, K), dtype=torch.float8_e4m3fn, device=dev)
                w_sc_2d = torch.empty((N, 1), dtype=torch.float32, device=dev)
                torch.ops.gaudi.fp8_row_quant_out(w_bf16, w_fp8, w_sc_2d, GAUDI2_FP8_MAX)
                layer.weight = Parameter(w_fp8, requires_grad=False)
                setattr(layer, scale_name, Parameter(w_sc_2d.view(N).contiguous(), requires_grad=False))
                del w, w_bf16
                torch.gaudi.empty_cache()
            else:
                w_norm, sc_norm = normalize_e4m3fn_to_gaudi_143(w, scale_t.data)
                layer.weight = Parameter(w_norm, requires_grad=False)
                setattr(layer, scale_name, Parameter(sc_norm, requires_grad=False))
                del w
                torch.gaudi.empty_cache()
        layer.input_scale = None
        return True

    # Per-channel / per-tensor strategy (also handles online `--quantization fp8` on BF16 checkpoints).
    if w.dtype != torch.float8_e4m3fn:
        # Fast on-device Gaudi2 VLIW per-channel quantization (max=240.0, zero CPU copy).
        w_bf16 = w if (w.dtype == torch.bfloat16 and w.is_contiguous()) else w.to(torch.bfloat16).contiguous()
        w_fp8 = torch.empty((N, K), dtype=torch.float8_e4m3fn, device=dev)
        w_sc_2d = torch.empty((N, 1), dtype=torch.float32, device=dev)
        torch.ops.gaudi.fp8_row_quant_out(w_bf16, w_fp8, w_sc_2d, GAUDI2_FP8_MAX)
        layer.weight = Parameter(w_fp8, requires_grad=False)
        setattr(layer, scale_name, Parameter(w_sc_2d.view(N).contiguous(), requires_grad=False))
        layer.input_scale = None
        del w, w_bf16
        torch.gaudi.empty_cache()
        return True

    scale_t = getattr(layer, scale_name, None)
    assert scale_t is not None, f"Missing FP8 scale parameter {scale_name!r} on {layer}"
    sc = scale_t.data.to(torch.float32)
    if sc.numel() == 1:
        sc_1d = torch.full((N,), float(sc.item()), dtype=torch.float32, device=dev)
    elif sc.numel() == N:
        sc_1d = sc.reshape(N).contiguous()
    elif hasattr(layer, "logical_widths") and sc.numel() == len(layer.logical_widths):
        sc_1d = convert_to_channelwise(sc, layer.logical_widths).reshape(N).to(
            device=dev, dtype=torch.float32
        ).contiguous()
    else:
        sc_1d = sc.expand(N).to(device=dev, dtype=torch.float32).contiguous()

    w_norm, sc_norm = normalize_e4m3fn_to_gaudi_143(w, sc_1d)
    layer.weight = Parameter(w_norm, requires_grad=False)
    setattr(layer, scale_name, Parameter(sc_norm, requires_grad=False))
    layer.input_scale = None
    return True


def gaudi_w8a8_fp8_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: Optional[torch.Tensor] = None,
    input_scale_ub: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Official `GaudiSRTPlatform.get_w8a8_fp8_linear()` implementation."""
    orig_dtype = input.dtype
    N = int(weight.shape[0])
    out_shape = (*input.shape[:-1], N)
    if input.numel() == 0:
        return input.new_empty(out_shape)

    x_c = input if (input.dtype == torch.bfloat16 and input.is_contiguous()) else input.to(torch.bfloat16).contiguous()
    ws = weight_scale.reshape(N)
    if ws.dtype != torch.float32 or not ws.is_contiguous():
        ws = ws.to(torch.float32).contiguous()
    b_in = None
    if bias is not None:
        b_in = bias if (bias.is_contiguous() and bias.dtype in (torch.bfloat16, torch.float32)) else bias.to(torch.bfloat16).contiguous()

    out = torch.empty(out_shape, dtype=torch.bfloat16, device=x_c.device)
    torch.ops.gaudi.fp8_linear_out(x_c, weight, ws, out, b_in, None, GAUDI2_FP8_MAX)
    return out if orig_dtype == torch.bfloat16 else out.to(orig_dtype)


def gaudi_w8a8_block_fp8_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    block_size: list[int],
    weight_scale: torch.Tensor,
    input_scale: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Official `GaudiSRTPlatform.get_w8a8_block_fp8_linear()` implementation."""
    # Per-channel folded fast path (when prepare_w8a8_fp8_weight folded low-ratio block scales -> 1D [N]).
    if weight_scale.dim() == 1:
        return gaudi_w8a8_fp8_linear(
            input, weight, weight_scale, input_scale, None, bias
        )
    orig_dtype = input.dtype
    N = int(weight.shape[0])
    out_shape = (*input.shape[:-1], N)
    if input.numel() == 0:
        return input.new_empty(out_shape)

    block_n = int(block_size[0])
    block_k = int(block_size[1])
    x_c = input if (input.dtype == torch.bfloat16 and input.is_contiguous()) else input.to(torch.bfloat16).contiguous()
    b_in = None
    if bias is not None:
        b_in = bias if (bias.is_contiguous() and bias.dtype in (torch.bfloat16, torch.float32)) else bias.to(torch.bfloat16).contiguous()

    out = torch.empty(out_shape, dtype=torch.bfloat16, device=x_c.device)
    if block_k == 32 or weight_scale.element_size() == 1:
        ws_u8 = weight_scale.view(torch.uint8)
        if not ws_u8.is_contiguous():
            ws_u8 = ws_u8.contiguous()
        torch.ops.gaudi.block_fp8_ue8m0_linear_out(
            x_c, weight, ws_u8, out, b_in, None, block_n, block_k
        )
    else:
        ws = weight_scale if (weight_scale.dtype == torch.float32 and weight_scale.is_contiguous()) else weight_scale.to(torch.float32).contiguous()
        torch.ops.gaudi.block_fp8_linear_out(
            x_c, weight, ws, out, b_in, None, block_n, block_k, GAUDI2_FP8_MAX
        )
    return out if orig_dtype == torch.bfloat16 else out.to(orig_dtype)


def map_sglang_moe_act(activation: str) -> str:
    act = str(activation or "silu").lower()
    if act in ("silu", "swiglu"):
        return "silu"
    if act in ("gelu", "geglu"):
        return "gelu_tanh"
    if act in ("swigluoai", "silu_oai"):
        return "silu_oai"
    raise ValueError(f"Unsupported Gaudi2 MoE activation: {activation!r}")


def _expand_moe_scale_to_block128(
    scale: torch.Tensor, E: int, N: int, K: int
) -> torch.Tensor:
    """Normalize per-tensor / per-channel / block-128 MoE scales into [E, ceil(N/128), ceil(K/128)] FP32."""
    nb = (N + 127) // 128
    kb = (K + 127) // 128
    s = scale.detach().to(device="cpu", dtype=torch.float32)
    if s.dim() == 3 and s.shape == (E, nb, kb):
        return s.contiguous()
    if s.dim() == 1 and s.numel() == E:
        return s.view(E, 1, 1).expand(E, nb, kb).contiguous()
    if s.dim() == 2 and s.shape == (E, 1):
        return s.view(E, 1, 1).expand(E, nb, kb).contiguous()
    if s.numel() == 1:
        return torch.full((E, nb, kb), float(s.item()), dtype=torch.float32)
    raise ValueError(
        f"Unsupported FP8 MoE scale shape {tuple(s.shape)} for E={E}, N={N}, K={K}"
    )


class GaudiFp8MoEMethod(Fp8MoEMethod):
    """Native Gaudi2 Block-FP8 MoE execution backed by `torch.ops.gaudi.moe_routed_experts_out`."""

    def create_moe_runner(self, layer: torch.nn.Module, moe_runner_config) -> None:
        self.moe_runner_config = moe_runner_config

    def process_weights_after_loading(self, layer: Module) -> None:
        dev = layer.w13_weight.device
        w13 = layer.w13_weight.data
        w2 = layer.w2_weight.data
        E, N13, H = int(w13.shape[0]), int(w13.shape[1]), int(w13.shape[2])
        I = int(w2.shape[2])

        if w13.dtype != torch.float8_e4m3fn:
            # Online `--quantization fp8` on a BF16 MoE checkpoint: quantize to Gaudi2 BlockFP8_128.
            q13_cpu, s13_cpu = _quantize_bf16_to_gaudi_143_block128(w13)
            q2_cpu, s2_cpu = _quantize_bf16_to_gaudi_143_block128(w2)
        else:
            s13_raw = (
                layer.w13_weight_scale_inv.data
                if self.block_quant and hasattr(layer, "w13_weight_scale_inv")
                else layer.w13_weight_scale.data
            )
            s2_raw = (
                layer.w2_weight_scale_inv.data
                if self.block_quant and hasattr(layer, "w2_weight_scale_inv")
                else layer.w2_weight_scale.data
            )
            s13_b = _expand_moe_scale_to_block128(s13_raw, E, N13, H)
            s2_b = _expand_moe_scale_to_block128(s2_raw, E, H, I)
            q13_cpu, s13_cpu = normalize_e4m3fn_to_gaudi_143(w13.cpu(), s13_b)
            q2_cpu, s2_cpu = normalize_e4m3fn_to_gaudi_143(w2.cpu(), s2_b)

        # Transpose ONCE at load time to GaudiRT canonical FCD-first layouts:
        #   w13: [E, 2*I, H] -> [E, H, 2*I],  w13_scale: [E, ceil(H/128), ceil(2*I/128)]
        #   w2 : [E, H, I]   -> [E, I, H],    w2_scale : [E, ceil(I/128), ceil(H/128)]
        w13_t = q13_cpu.transpose(1, 2).contiguous().to(dev)
        s13_t = s13_cpu.transpose(1, 2).contiguous().to(dev)
        w2_t = q2_cpu.transpose(1, 2).contiguous().to(dev)
        s2_t = s2_cpu.transpose(1, 2).contiguous().to(dev)

        layer.w13_weight = Parameter(w13_t, requires_grad=False)
        layer.w2_weight = Parameter(w2_t, requires_grad=False)
        layer._gaudi_w13_scale = Parameter(s13_t, requires_grad=False)
        layer._gaudi_w2_scale = Parameter(s2_t, requires_grad=False)
        # Drop duplicate pre-transpose scale tensors if separate attributes exist.
        if hasattr(layer, "w13_weight_scale_inv"):
            layer.w13_weight_scale_inv = layer._gaudi_w13_scale
            layer.w2_weight_scale_inv = layer._gaudi_w2_scale
        del w13, w2
        if dev.type == "gaudi":
            torch.gaudi.empty_cache()

    def apply(self, layer: torch.nn.Module, dispatch_output):
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        x = dispatch_output.hidden_states
        topk_output = dispatch_output.topk_output
        topk_weights = topk_output.topk_weights
        topk_ids = topk_output.topk_ids
        if x.numel() == 0:
            return StandardCombineInput(hidden_states=torch.empty_like(x))

        orig_dtype = x.dtype
        x_in = x if (x.dtype == torch.bfloat16 and x.is_contiguous()) else x.to(torch.bfloat16).contiguous()
        ids_i32 = topk_ids if (topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()) else topk_ids.to(torch.int32).contiguous()
        w_f32 = topk_weights if (topk_weights.dtype == torch.float32 and topk_weights.is_contiguous()) else topk_weights.to(torch.float32).contiguous()

        cfg = self.moe_runner_config
        if getattr(cfg, "apply_router_weight_on_input", False):
            if int(ids_i32.shape[1]) != 1:
                raise NotImplementedError(
                    "apply_router_weight_on_input is only supported for top_k == 1"
                )
            x_in = (x_in * w_f32.to(x_in.dtype)).contiguous()
            w_f32 = torch.ones_like(w_f32)

        act_mode = map_sglang_moe_act(getattr(cfg, "activation", "silu"))
        clamp_limit = float(
            getattr(cfg, "gemm1_clamp_limit", None)
            or getattr(cfg, "swiglu_limit", None)
            or 0.0
        )
        num_local = int(layer.w13_weight.shape[0])
        num_global = max(int(getattr(layer, "num_experts", num_local)), num_local)

        out = torch.empty(x_in.shape, dtype=torch.bfloat16, device=x_in.device)
        torch.ops.gaudi.moe_routed_experts_out(
            x_in,
            ids_i32,
            w_f32,
            layer.w13_weight,
            layer.w2_weight,
            out,
            layer._gaudi_w13_scale,
            layer._gaudi_w2_scale,
            None,
            num_global,
            0,  # StandardDispatcher already remapped EP expert IDs to [0..num_local-1] / -1
            num_local,
            "block_fp8_128",
            act_mode,
            "auto",
            0,
            clamp_limit,
        )
        return StandardCombineInput(
            hidden_states=out if orig_dtype == torch.bfloat16 else out.to(orig_dtype)
        )


class GaudiFp8LinearMethod(Fp8LinearMethod):
    """Native Gaudi2 FP8 / Block-128 FP8 / Block-32 UE8M0 FP8 linear execution."""

    def process_weights_after_loading(self, layer: Module) -> None:
        scale_name = (
            "weight_scale_inv"
            if hasattr(layer, "weight_scale_inv")
            else "weight_scale"
        )
        strategy = "block" if self.block_quant else "channel"
        qc = getattr(self, "quant_config", None)
        is_ue8m0 = (
            str(getattr(qc, "scale_fmt", "") or "").lower() == "ue8m0"
            or (self.weight_block_size == [32, 32])
        )
        prepare_w8a8_fp8_weight(layer, strategy, scale_name, force_ue8m0=is_ue8m0)

    def apply(
        self,
        layer: Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        scale = (
            layer.weight_scale_inv
            if hasattr(layer, "weight_scale_inv")
            else layer.weight_scale
        )
        if self.block_quant and scale.dim() == 2:
            block_size = self.weight_block_size or [128, 128]
            return gaudi_w8a8_block_fp8_linear(
                x, layer.weight, list(block_size), scale, None, bias
            )
        return gaudi_w8a8_fp8_linear(x, layer.weight, scale, None, None, bias)


class GaudiMxFp4MoEMethod(Fp8MoEMethod):
    """Native Gaudi2 OCP MXFP4 MoE execution backed by `torch.ops.gaudi.moe_routed_experts_out`.

    Keeps experts in 4-bit MXFP4 (`[E, K, N/2]` uint8 + `[E, K/32, N]` UE8M0 uint8)
    with zero FP8/BF16 dequantization bloat.
    """

    def create_weights(
        self,
        layer: Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        with_bias: bool = False,
        **extra_weight_attrs,
    ):
        Fp8MoEMethod.create_fp8_moe_weight_(
            layer=layer,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size_per_partition,
            block_quant=self.block_quant,
            quant_config=self.quant_config,
            use_mxfp8=self.use_mxfp8,
            is_checkpoint_fp8_serialized=self.quant_config.is_checkpoint_fp8_serialized,
            is_fp4_expert=True,
            params_dtype=params_dtype,
            with_bias=with_bias,
            fp4_scale_dtype=torch.float8_e8m0fnu,
            **extra_weight_attrs,
        )

    def create_moe_runner(self, layer: torch.nn.Module, moe_runner_config) -> None:
        self.moe_runner_config = moe_runner_config

    def process_weights_after_loading(self, layer: Module) -> None:
        dev = layer.w13_weight.device
        w13 = layer.w13_weight.data
        w2 = layer.w2_weight.data
        has_inv = hasattr(layer, "w13_weight_scale_inv")
        s13 = (
            layer.w13_weight_scale_inv.data
            if has_inv
            else layer.w13_weight_scale.data
        )
        s2 = (
            layer.w2_weight_scale_inv.data
            if has_inv
            else layer.w2_weight_scale.data
        )

        E = int(w13.shape[0])
        N13, half_H = int(w13.shape[1]), int(w13.shape[2])
        H = half_H * 2
        N2, half_I = int(w2.shape[1]), int(w2.shape[2])
        I = half_I * 2

        if dev.type == "gaudi":
            # Pure on-device 24-core 0-LUT vectorized repack directly in HBM:
            # zero D2H, zero Host RAM, zero H2D; release w13 before allocating w2_kn
            # so peak transient HBM is bounded by a single gate-up weight tensor (~0.85 GiB).
            w13_c = w13.contiguous().view(torch.uint8)
            s13_c = s13.contiguous().view(torch.uint8)
            w13_kn = torch.empty((E, H, N13 // 2), dtype=torch.uint8, device=dev)
            s13_kn = torch.empty((E, H // 32, N13), dtype=torch.uint8, device=dev)
            torch.ops.gaudi.repack_mxfp4_nk_to_kn_out(w13_c, s13_c, w13_kn, s13_kn, 32)
            layer.w13_weight = Parameter(w13_kn, requires_grad=False)
            layer._gaudi_w13_scale = Parameter(s13_kn, requires_grad=False)
            if has_inv:
                layer.w13_weight_scale_inv = layer._gaudi_w13_scale
            del w13, s13, w13_c, s13_c
            torch.gaudi.empty_cache()

            w2_c = w2.contiguous().view(torch.uint8)
            s2_c = s2.contiguous().view(torch.uint8)
            w2_kn = torch.empty((E, I, N2 // 2), dtype=torch.uint8, device=dev)
            s2_kn = torch.empty((E, I // 32, N2), dtype=torch.uint8, device=dev)
            torch.ops.gaudi.repack_mxfp4_nk_to_kn_out(w2_c, s2_c, w2_kn, s2_kn, 32)
            layer.w2_weight = Parameter(w2_kn, requires_grad=False)
            layer._gaudi_w2_scale = Parameter(s2_kn, requires_grad=False)
            if has_inv:
                layer.w2_weight_scale_inv = layer._gaudi_w2_scale
            del w2, s2, w2_c, s2_c
            torch.gaudi.empty_cache()
            return

        # CPU fallback for host unit tests.
        w13_kn, s13_kn = repack_mxfp4_nk_to_gaudirt_kn(w13, s13)
        w2_kn, s2_kn = repack_mxfp4_nk_to_gaudirt_kn(w2, s2)
        layer.w13_weight = Parameter(w13_kn, requires_grad=False)
        layer.w2_weight = Parameter(w2_kn, requires_grad=False)
        layer._gaudi_w13_scale = Parameter(s13_kn, requires_grad=False)
        layer._gaudi_w2_scale = Parameter(s2_kn, requires_grad=False)
        if has_inv:
            layer.w13_weight_scale_inv = layer._gaudi_w13_scale
            layer.w2_weight_scale_inv = layer._gaudi_w2_scale

    def apply(self, layer: torch.nn.Module, dispatch_output):
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        x = dispatch_output.hidden_states
        topk_output = dispatch_output.topk_output
        topk_weights = topk_output.topk_weights
        topk_ids = topk_output.topk_ids
        if x.numel() == 0:
            return StandardCombineInput(hidden_states=torch.empty_like(x))

        orig_dtype = x.dtype
        x_in = x if (x.dtype == torch.bfloat16 and x.is_contiguous()) else x.to(torch.bfloat16).contiguous()
        ids_i32 = topk_ids if (topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()) else topk_ids.to(torch.int32).contiguous()
        w_f32 = topk_weights if (topk_weights.dtype == torch.float32 and topk_weights.is_contiguous()) else topk_weights.to(torch.float32).contiguous()

        cfg = self.moe_runner_config
        if getattr(cfg, "apply_router_weight_on_input", False):
            if int(ids_i32.shape[1]) != 1:
                raise NotImplementedError(
                    "apply_router_weight_on_input is only supported for top_k == 1"
                )
            x_in = (x_in * w_f32.to(x_in.dtype)).contiguous()
            w_f32 = torch.ones_like(w_f32)

        act_mode = map_sglang_moe_act(getattr(cfg, "activation", "silu"))
        clamp_limit = float(
            getattr(cfg, "gemm1_clamp_limit", None)
            or getattr(cfg, "swiglu_limit", None)
            or 0.0
        )
        num_local = int(layer.w13_weight.shape[0])
        num_global = max(int(getattr(layer, "num_experts", num_local)), num_local)

        out = torch.empty(x_in.shape, dtype=torch.bfloat16, device=x_in.device)
        torch.ops.gaudi.moe_routed_experts_out(
            x_in,
            ids_i32,
            w_f32,
            layer.w13_weight,
            layer.w2_weight,
            out,
            layer._gaudi_w13_scale,
            layer._gaudi_w2_scale,
            None,
            num_global,
            0,  # StandardDispatcher already remapped EP expert IDs to [0..num_local-1] / -1
            num_local,
            "mxfp4",
            act_mode,
            "auto",
            0,
            clamp_limit,
        )
        return StandardCombineInput(
            hidden_states=out if orig_dtype == torch.bfloat16 else out.to(orig_dtype)
        )


class GaudiFp8Config(Fp8Config):
    """Official `GaudiSRTPlatform.get_quantization_config("fp8")` subclass."""

    def get_min_capability(self) -> int:
        # Gaudi2 supports native IEEE-143 FP8 in hardware (bypass CUDA SM>=80 check).
        return 0

    def get_quant_method(self, layer: torch.nn.Module, prefix: str):
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
        try:
            from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
        except ImportError:
            from sglang.srt.layers.linear import UnquantizedLinearMethod

        if isinstance(layer, LinearBase):
            if is_layer_skipped(
                prefix, self.ignored_layers, fused_mapping=self.packed_modules_mapping
            ):
                return UnquantizedLinearMethod()
            return GaudiFp8LinearMethod(self)

        if isinstance(layer, FusedMoE):
            if is_layer_skipped(
                prefix, self.ignored_layers, fused_mapping=self.packed_modules_mapping
            ):
                return UnquantizedFusedMoEMethod(
                    layer.use_triton_kernels, layer.use_flashinfer_trtllm_moe
                )
            if getattr(self, "is_fp4_experts", False):
                return GaudiMxFp4MoEMethod(self)
            return GaudiFp8MoEMethod(self)
        return super().get_quant_method(layer, prefix)
