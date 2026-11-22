"""Generic Gaudi2 dynamic per-channel FP8 linear quantization for sglang.multimodal_gen.

Supports both ``sglang.multimodal_gen.runtime.layers.linear.LinearBase``
(preserving TP ``ColumnParallelLinear`` / ``MergedColumnParallelLinear`` /
``RowParallelLinear`` collectives) and plain ``torch.nn.Linear`` submodules.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Iterable

import torch
import torch.nn as nn

from gaudirt.quant import FP8Linear, quantize_weight_fp8_gaudi2
from sglang.multimodal_gen.runtime.layers.linear import LinearBase, LinearMethodBase


class GaudiRTFP8LinearMethod(LinearMethodBase):
    """Drop-in ``LinearMethodBase`` backed by ``torch.ops.gaudirt.fp8_linear``."""

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        raise NotImplementedError(
            "GaudiRTFP8LinearMethod is attached post-load via quantize_multimodal_module_fp8"
        )

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.dtype != torch.bfloat16:
            x = x.to(torch.bfloat16)
        if bias is None:
            return torch.ops.gaudirt.fp8_linear.default(
                x, layer.weight, layer.weight_scale
            )
        if bias.dtype not in (torch.bfloat16, torch.float32):
            bias = bias.to(torch.bfloat16)
        return torch.ops.gaudirt.fp8_linear.default(
            x, layer.weight, layer.weight_scale, bias
        )


def quantize_multimodal_module_fp8(
    module: nn.Module,
    *,
    min_features: int = 256,
    exclude: Iterable[str] = (),
    device: torch.device | str | None = None,
    num_workers: int = 16,
) -> tuple[int, int]:
    """Quantize qualifying ``LinearBase`` and ``nn.Linear`` layers in-place to Gaudi2 FP8.

    Quantizes CPU weight tensors in parallel across ``num_workers`` threads, then
    uploads compact FP8 buffers to ``device``. Returns ``(converted_count, bytes_saved)``.
    """
    exclude_tuple = tuple(exclude)
    method = GaudiRTFP8LinearMethod()
    targets: list[tuple[nn.Module, str, nn.Module, bool]] = []

    def _qualifies(weight: torch.Tensor) -> bool:
        if weight.ndim != 2 or weight.is_meta:
            return False
        if weight.dtype == torch.float8_e4m3fn:
            return False
        n_out, k_in = int(weight.shape[0]), int(weight.shape[1])
        return (
            k_in >= min_features
            and n_out >= min_features
            and (k_in % 128) == 0
            and (n_out % 128) == 0
        )

    def _collect(parent: nn.Module, prefix: str) -> None:
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if any(pat in full_name for pat in exclude_tuple):
                continue
            if isinstance(child, LinearBase):
                weight = getattr(child, "weight", None)
                if isinstance(weight, torch.Tensor) and _qualifies(weight):
                    targets.append((parent, child_name, child, True))
            elif isinstance(child, nn.Linear):
                if _qualifies(child.weight):
                    targets.append((parent, child_name, child, False))
            else:
                _collect(child, full_name)

    _collect(module, "")
    if not targets:
        return 0, 0

    # Parallelize CPU FP8 quantization in bounded chunks to keep host peak low.
    # Copy any device-resident weights to CPU sequentially on the main thread so
    # worker threads never contend on GaudiRT's single pinned staging pool.
    converted = 0
    saved_bytes = 0
    chunk_size = max(1, num_workers * 2)
    with ThreadPoolExecutor(max_workers=max(1, min(num_workers, len(targets)))) as pool:
        for start in range(0, len(targets), chunk_size):
            batch = targets[start : start + chunk_size]
            w_cpus = []
            for _, _, child, _ in batch:
                w = child.weight.detach()
                w_cpus.append(w.cpu() if w.device.type != "cpu" else w)
            results = list(pool.map(quantize_weight_fp8_gaudi2, w_cpus))
            del w_cpus
            for (parent, child_name, child, is_linear_base), (w_fp8, w_scale) in zip(batch, results):
                weight = child.weight
                target_dev = weight.device if device is None else torch.device(device)
                orig_bytes = weight.numel() * weight.element_size()
                w_fp8_dev = w_fp8.to(device=target_dev)
                w_scale_dev = w_scale.to(device=target_dev)
                new_bytes = w_fp8_dev.numel() + w_scale_dev.numel() * 4
                if is_linear_base:
                    if "weight" in child._parameters:
                        del child._parameters["weight"]
                    child.register_buffer("weight", w_fp8_dev)
                    child.register_buffer("weight_scale", w_scale_dev)
                    bias = getattr(child, "bias", None)
                    if isinstance(bias, torch.Tensor):
                        b_dtype = (
                            bias.dtype
                            if bias.dtype in (torch.bfloat16, torch.float32)
                            else torch.bfloat16
                        )
                        if "bias" in child._parameters:
                            del child._parameters["bias"]
                        child.register_buffer(
                            "bias",
                            bias.detach().to(device=target_dev, dtype=b_dtype).contiguous(),
                        )
                    child.quant_method = method
                else:
                    bias = None
                    if child.bias is not None:
                        b_dtype = (
                            child.bias.dtype
                            if child.bias.dtype in (torch.bfloat16, torch.float32)
                            else torch.bfloat16
                        )
                        bias = child.bias.detach().to(device=target_dev, dtype=b_dtype).contiguous()
                    setattr(
                        parent,
                        child_name,
                        FP8Linear(child.in_features, child.out_features, w_fp8_dev, w_scale_dev, bias),
                    )
                converted += 1
                saved_bytes += max(0, orig_bytes - new_bytes)

    return converted, saved_bytes


__all__ = ["GaudiRTFP8LinearMethod", "quantize_multimodal_module_fp8"]
