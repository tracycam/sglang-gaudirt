"""Load-time preparation and dispatch for the supported OCP block-FP8 scheme."""

import gaudirt
import torch
import torch.nn.functional as F
from torch.nn import Parameter

from gaudirt.fp8_codec import reencode_e4m3fn_half


def prepare_dense_block32_weight(layer, scale_name):
    """Expand [32, 32] OCP FP8 + UE8M0/FP32 block scales into exact-operand BF16 weight."""
    if getattr(layer, "input_scale", None) is not None:
        raise ValueError("GaudiRT FP8 block32: static activation scales are not implemented")
    weight = layer.weight
    scales = getattr(layer, scale_name)
    if weight.dtype != torch.float8_e4m3fn or weight.ndim != 2 or scales.ndim != 2:
        raise ValueError("GaudiRT FP8 block32: expected 2D OCP FP8 weight and 2D block scales")
    n, k = weight.shape
    if n <= 0 or k <= 0 or n % 32 or k % 32 or tuple(scales.shape) != (n // 32, k // 32):
        raise ValueError(
            f"GaudiRT FP8 block32: shape mismatch weight={tuple(weight.shape)} scales={tuple(scales.shape)}"
        )
    if scales.dtype in (torch.float8_e8m0fnu, torch.uint8) and weight.device.type == "gaudirt":
        if gaudirt.mem_get_info()[0] < max(n * k * 4, 4 * 1024**3):
            gaudirt.empty_cache()
        bf16_w = torch.ops.gaudirt.dequant_fp8_g32_to_bf16(
            weight.detach().contiguous(), scales.detach().contiguous()
        )
        del weight, scales
        layer.weight = None
        setattr(layer, scale_name, None)
        layer.weight = Parameter(gaudirt.mark_static(bf16_w), requires_grad=False)
        layer.input_scale = None
        layer._gaudirt_fp8_g32_bf16 = True
        return
    device = weight.device
    raw_w = weight.detach().cpu().contiguous()
    raw_s = scales.detach().cpu().contiguous()
    w_f32 = raw_w.to(torch.float32).reshape(n // 32, 32, k // 32, 32)
    s_f32 = raw_s.to(torch.float32)
    bf16_w = (w_f32 * s_f32[:, None, :, None]).reshape(n, k).to(torch.bfloat16).contiguous()
    del weight, scales, raw_w, raw_s
    layer.weight = None
    setattr(layer, scale_name, None)
    layer.weight = Parameter(gaudirt.mark_static(bf16_w.to(device)), requires_grad=False)
    layer.input_scale = None
    layer._gaudirt_fp8_g32_bf16 = True


def prepare_fp8_g32_weight(layer, scale_name):
    """Retain [32, 32] OCP FP8 + UE8M0 weights in native 1-byte HBM format for fp8_g32_linear."""
    if getattr(layer, "input_scale", None) is not None:
        raise ValueError("GaudiRT FP8 block32: static activation scales are not implemented")
    weight = layer.weight
    scales = getattr(layer, scale_name)
    if weight.dtype != torch.float8_e4m3fn or weight.ndim != 2 or scales.ndim != 2:
        raise ValueError("GaudiRT FP8 block32: expected 2D OCP FP8 weight and 2D block scales")
    n, k = weight.shape
    if n <= 0 or k <= 0 or n % 32 or k % 32 or tuple(scales.shape) != (n // 32, k // 32):
        raise ValueError(
            f"GaudiRT FP8 block32: shape mismatch weight={tuple(weight.shape)} scales={tuple(scales.shape)}"
        )
    if scales.dtype in (torch.float8_e8m0fnu, torch.uint8):
        s_u8 = scales.detach().contiguous().view(torch.uint8)
    elif scales.dtype == torch.float32:
        # SGLang Fp8LinearMethod stores UE8M0 block scales as exact power-of-2 FP32 floats
        # unless use_mxfp8=True. Recover the exact 1-byte E8M0 exponent losslessly.
        s_cpu = scales.detach().cpu().contiguous()
        bits = s_cpu.view(torch.int32)
        is_ue8m0 = ((bits & 0x807FFFFF) == 0) | (bits == 0x00400000)
        if not bool(is_ue8m0.all().item()):
            prepare_dense_block32_weight(layer, scale_name)
            return
        s_u8 = ((bits >> 23) & 0xFF).to(torch.uint8).to(device=scales.device).contiguous()
    else:
        prepare_dense_block32_weight(layer, scale_name)
        return
    w_u8 = weight.detach().contiguous().view(torch.uint8)
    layer.weight = Parameter(gaudirt.mark_static(w_u8), requires_grad=False)
    setattr(layer, scale_name, Parameter(gaudirt.mark_static(s_u8), requires_grad=False))
    layer.input_scale = None
    layer._gaudirt_fp8_g32_native = True


def fp8_g32_linear(input, weight_u8, scale_u8, bias=None, qdq_act: bool = False):
    return torch.ops.gaudirt.fp8_g32_linear.default(input, weight_u8, scale_u8, bias, qdq_act)


def dense_block32_linear(input, weight, bias=None):
    return F.linear(input, weight, bias)


def prepare_block_weight(layer, scale_name):
    if getattr(layer, "input_scale", None) is not None:
        raise ValueError("GaudiRT FP8: static activation scales are not implemented")
    weight = layer.weight
    scales = getattr(layer, scale_name)
    if (weight.dtype != torch.float8_e4m3fn or weight.ndim != 2 or
            scales.dtype != torch.float32 or scales.ndim != 2):
        raise ValueError("GaudiRT FP8: expected an OCP matrix and FP32 block scales")
    n, k = weight.shape
    if n <= 0 or k <= 0 or n % 128 or k % 128 or tuple(scales.shape) != (n // 128, k // 128):
        raise ValueError("GaudiRT FP8: block matrix and scales must have aligned 128x128 geometry")
    device = weight.device
    if scales.device != device:
        raise ValueError("GaudiRT FP8: weight and scales must share a device")
    # Loading and packing run once. Retain only the packed one-byte weights
    # on the device; raw checkpoint tensors remain the independent reference.
    raw = weight.detach().cpu().contiguous()
    raw_scales = scales.detach().cpu().contiguous()
    encoded, adjusted, _ = reencode_e4m3fn_half(raw, raw_scales)
    packed = encoded.view(torch.uint8).reshape(n, k // 128, 128).permute(1, 0, 2).contiguous()
    packed = packed.view(torch.float8_e4m3fn)
    del weight, scales
    layer.weight = None
    setattr(layer, scale_name, None)
    layer.weight = Parameter(packed.to(device), requires_grad=False)
    setattr(layer, scale_name, Parameter(adjusted.to(device), requires_grad=False))
    getattr(layer, scale_name).format_ue8m0 = False
    layer.input_scale = None


def prepare_channel_weight(layer, scale_name):
    weight = layer.weight
    scales = getattr(layer, scale_name)
    if getattr(layer, "input_scale", None) is not None:
        raise ValueError("GaudiRT FP8: static activation scales are not implemented")
    if (weight.dtype != torch.float8_e4m3fn or weight.ndim != 2 or scales.dtype != torch.float32 or
            weight.device != scales.device):
        raise ValueError("GaudiRT FP8: expected an OCP matrix and FP32 scales on the same device")
    n, k = weight.shape
    if n <= 0 or k <= 0 or n % 128 or k % 128:
        raise ValueError("GaudiRT FP8: channel matrix must have aligned geometry")
    device = weight.device
    raw = weight.detach().cpu().contiguous()
    raw_scales = scales.detach().cpu().reshape(-1).contiguous()
    if raw_scales.numel() == 1:
        raw_scales = raw_scales.expand(n).contiguous()
    elif raw_scales.numel() != n:
        widths = getattr(layer, "logical_widths", None)
        if not widths or len(widths) != raw_scales.numel() or sum(widths) != n or min(widths) <= 0:
            raise ValueError("GaudiRT FP8: scales do not match merged weight partitions")
        raw_scales = torch.repeat_interleave(raw_scales, torch.tensor(widths, dtype=torch.int64, device="cpu"))
    encoded, adjusted, _ = reencode_e4m3fn_half(raw, raw_scales)
    del weight, scales
    layer.weight = None
    setattr(layer, scale_name, None)
    layer.weight = Parameter(encoded.to(device), requires_grad=False)
    setattr(layer, scale_name, Parameter(adjusted.to(device), requires_grad=False))
    layer.input_scale = None


def block_fp8_linear(input, weight, block_size, weight_scale, input_scale=None, bias=None):
    if tuple(block_size) != (128, 128) or input_scale is not None:
        raise ValueError("GaudiRT FP8: only dynamic activation and 128x128 weight blocks are supported")
    return torch.ops.gaudirt.block_fp8_linear.default(input, weight, weight_scale, bias)


def fp8_linear(input, weight, weight_scale, input_scale=None, input_scale_ub=None, bias=None):
    if input_scale is not None or input_scale_ub is not None:
        raise ValueError("GaudiRT FP8: static or bounded activation scales are not implemented")
    return torch.ops.gaudirt.fp8_linear.default(input, weight, weight_scale, bias)


DEFAULT_ONLINE_FP8_EXCLUDE_PARTS = frozenset({
    "lm_head",
    "embed_tokens",
    "visual",
    "vision_tower",
    "router",
    "gate",
    "shared_expert_gate",
    "conv1d",
})


class GaudiRTOnlineFP8LinearMethod:
    """LinearMethod drop-in for SGLang LinearBase layers quantized on-device from BF16 to FP8."""

    __slots__ = ()

    def apply(self, layer, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        pad_k = int(getattr(layer, "_gaudirt_fp8_pad_k", 0))
        pad_n = int(getattr(layer, "_gaudirt_fp8_pad_n", 0))
        out_features = int(getattr(layer, "_gaudirt_fp8_out_features", layer.weight.shape[0]))
        if pad_k > 0:
            pad_z = torch.zeros((*x.shape[:-1], pad_k), dtype=x.dtype, device=x.device)
            x = torch.cat([x, pad_z], dim=-1)
        if pad_n > 0:
            out = torch.ops.gaudirt.fp8_linear.default(x, layer.weight, layer.weight_scale)
            out = out.narrow(-1, 0, out_features)
            if bias is not None:
                out = out + bias
            return out
        if bias is None:
            return torch.ops.gaudirt.fp8_linear.default(x, layer.weight, layer.weight_scale)
        return torch.ops.gaudirt.fp8_linear.default(x, layer.weight, layer.weight_scale, bias)


def _is_excluded_module(full_name: str, exclude_parts: frozenset[str]) -> bool:
    return any(part in exclude_parts for part in full_name.split("."))


def _quantize_weight_tensor(weight: torch.Tensor, *, pad_to_128: bool):
    from gaudirt.quant import quantize_weight_fp8_gaudi2, quantize_weight_fp8_gaudi2_device

    if weight.device.type == "gaudirt":
        return quantize_weight_fp8_gaudi2_device(weight, pad_to_128=pad_to_128)
    w_fp8, w_scale = quantize_weight_fp8_gaudi2(weight, pad_to_128=pad_to_128)
    return w_fp8.to(device=weight.device), w_scale.to(device=weight.device)


def quantize_model_online_fp8(
    model: torch.nn.Module,
    *,
    min_features: int = 512,
    exclude_parts: frozenset[str] = DEFAULT_ONLINE_FP8_EXCLUDE_PARTS,
    pad_to_128: bool = True,
) -> tuple[int, int]:
    """Quantize qualifying unquantized BF16 linear layers in-place to GaudiRT FP8.

    Covers both SGLang ``LinearBase`` subclasses (using ``UnquantizedLinearMethod``)
    and plain ``nn.Linear`` submodules. Returns ``(converted_count, bytes_saved)``.
    """
    from gaudirt.quant import FP8Linear

    try:
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    except ImportError:
        LinearBase = ()
        UnquantizedLinearMethod = ()

    online_method = GaudiRTOnlineFP8LinearMethod()
    converted = 0
    saved_bytes = 0

    def _walk(parent: torch.nn.Module, prefix: str) -> None:
        nonlocal converted, saved_bytes
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if _is_excluded_module(full_name, exclude_parts):
                continue

            if LinearBase and isinstance(child, LinearBase):
                qm = getattr(child, "quant_method", None)
                weight = getattr(child, "weight", None)
                if (
                    isinstance(qm, UnquantizedLinearMethod)
                    and isinstance(weight, torch.Tensor)
                    and weight.ndim == 2
                    and weight.dtype == torch.bfloat16
                ):
                    n_out, k_in = int(weight.shape[0]), int(weight.shape[1])
                    shape_ok = pad_to_128 or (n_out % 128 == 0 and k_in % 128 == 0)
                    if n_out >= min_features and k_in >= min_features and shape_ok:
                        orig_bytes = weight.numel() * weight.element_size()
                        w_fp8, w_scale = _quantize_weight_tensor(weight, pad_to_128=pad_to_128)
                        new_bytes = w_fp8.numel() + w_scale.numel() * 4
                        pad_n = int(w_fp8.shape[0]) - n_out
                        pad_k = int(w_fp8.shape[1]) - k_in
                        del weight
                        child.weight = None
                        child.weight = Parameter(gaudirt.mark_static(w_fp8), requires_grad=False)
                        child.weight_scale = Parameter(gaudirt.mark_static(w_scale), requires_grad=False)
                        child._gaudirt_fp8_pad_k = pad_k
                        child._gaudirt_fp8_pad_n = pad_n
                        child._gaudirt_fp8_out_features = n_out
                        child.quant_method = online_method
                        converted += 1
                        saved_bytes += max(0, orig_bytes - new_bytes)
                continue

            if isinstance(child, torch.nn.Linear):
                weight = child.weight
                if weight.ndim == 2 and weight.dtype == torch.bfloat16:
                    n_out, k_in = int(weight.shape[0]), int(weight.shape[1])
                    shape_ok = pad_to_128 or (n_out % 128 == 0 and k_in % 128 == 0)
                    if n_out >= min_features and k_in >= min_features and shape_ok:
                        orig_bytes = weight.numel() * weight.element_size()
                        fp8_mod = FP8Linear.from_linear(child, pad_to_128=pad_to_128)
                        gaudirt.mark_static(fp8_mod.weight)
                        gaudirt.mark_static(fp8_mod.weight_scale)
                        new_bytes = fp8_mod.weight.numel() + fp8_mod.weight_scale.numel() * 4
                        setattr(parent, child_name, fp8_mod)
                        converted += 1
                        saved_bytes += max(0, orig_bytes - new_bytes)
                continue

            _walk(child, full_name)

    _walk(model, "")
    return converted, saved_bytes
