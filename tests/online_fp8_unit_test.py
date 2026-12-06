"""Unit test for generic post-load online BF16->FP8 quantization in sglang_gaudirt.fp8."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
GAUDIRT_PY = ROOT.parents[1] / "runtimes" / "GaudiRT" / "python"
for p in (str(ROOT), str(GAUDIRT_PY)):
    if p not in sys.path:
        sys.path.insert(0, p)


def _install_stubs():
    # Minimal stub for gaudirt module when running offline on CPU-only dev host
    if "gaudirt" not in sys.modules:
        g_mod = types.ModuleType("gaudirt")
        g_mod.__path__ = [str(GAUDIRT_PY / "gaudirt")]
        g_mod.mark_static = lambda t: t
        g_mod.empty_cache = lambda: None
        sys.modules["gaudirt"] = g_mod

    # Minimal stub for sglang LinearBase + UnquantizedLinearMethod
    class UnquantizedLinearMethod:
        def apply(self, layer, x, bias=None):
            return nn.functional.linear(x, layer.weight, bias)

    class LinearBase(nn.Module):
        def __init__(self, in_features: int, out_features: int, dtype=torch.bfloat16, qm=None):
            super().__init__()
            self.weight = nn.Parameter(
                torch.randn(out_features, in_features, dtype=torch.bfloat16).to(dtype),
                requires_grad=False,
            )
            self.quant_method = qm if qm is not None else UnquantizedLinearMethod()

    for pkg in (
        "sglang",
        "sglang.srt",
        "sglang.srt.layers",
        "sglang.srt.layers.linear",
        "sglang.srt.layers.quantization",
        "sglang.srt.layers.quantization.unquant",
    ):
        if pkg not in sys.modules:
            sys.modules[pkg] = types.ModuleType(pkg)
    sys.modules["sglang.srt.layers.linear"].LinearBase = LinearBase
    sys.modules["sglang.srt.layers.quantization.unquant"].UnquantizedLinearMethod = (
        UnquantizedLinearMethod
    )
    return LinearBase, UnquantizedLinearMethod


def test_online_fp8_selection_and_padding():
    LinearBase, UnquantizedLinearMethod = _install_stubs()
    from sglang_gaudirt.fp8 import GaudiRTOnlineFP8LinearMethod, quantize_model_online_fp8

    class AlreadyFp8Method:
        pass

    class DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(1024, 512)
            self.layers = nn.ModuleList([nn.Module()])
            layer0 = self.layers[0]
            # Qualifying SGLang LinearBase (128-aligned and non-128-aligned)
            layer0.qkv_proj = LinearBase(1024, 1536, dtype=torch.bfloat16)
            layer0.non_aligned_proj = LinearBase(600, 700, dtype=torch.bfloat16)
            # MLP gate_up_proj must NOT be excluded by exact-part 'gate'
            layer0.mlp = nn.Module()
            layer0.mlp.gate_up_proj = LinearBase(1024, 2048, dtype=torch.bfloat16)
            # MoE router 'gate' MUST be excluded
            layer0.mlp.gate = LinearBase(1024, 512, dtype=torch.bfloat16)
            # Already-quantized layer MUST be skipped
            layer0.already_fp8 = LinearBase(
                1024, 1024, dtype=torch.float8_e4m3fn, qm=AlreadyFp8Method()
            )
            # Tiny projection MUST be skipped
            layer0.tiny = LinearBase(128, 128, dtype=torch.bfloat16)
            # Plain nn.Linear qualifying
            layer0.plain_linear = nn.Linear(512, 640, bias=True, dtype=torch.bfloat16)
            # Excluded top-level heads
            self.lm_head = LinearBase(1024, 2048, dtype=torch.bfloat16)
            self.visual = nn.Module()
            self.visual.proj = LinearBase(1024, 1024, dtype=torch.bfloat16)

    model = DummyModel()
    converted, saved_bytes = quantize_model_online_fp8(model, min_features=512, pad_to_128=True)
    assert converted == 4, f"Expected 4 converted layers, got {converted}"
    assert saved_bytes > 0, saved_bytes

    layer0 = model.layers[0]
    for mod in (layer0.qkv_proj, layer0.non_aligned_proj, layer0.mlp.gate_up_proj):
        assert isinstance(mod.quant_method, GaudiRTOnlineFP8LinearMethod)
        assert mod.weight.dtype == torch.float8_e4m3fn
        assert mod.weight_scale.dtype == torch.float32
        assert mod.weight.shape[0] % 128 == 0 and mod.weight.shape[1] % 128 == 0

    assert layer0.non_aligned_proj._gaudirt_fp8_pad_n == 768 - 700
    assert layer0.non_aligned_proj._gaudirt_fp8_pad_k == 640 - 600
    assert layer0.non_aligned_proj._gaudirt_fp8_out_features == 700

    from gaudirt.quant import FP8Linear

    assert isinstance(layer0.plain_linear, FP8Linear)
    assert layer0.plain_linear.weight.dtype == torch.float8_e4m3fn

    # Excluded / untouched layers remain BF16 or FP8 original
    assert isinstance(layer0.mlp.gate.quant_method, UnquantizedLinearMethod)
    assert layer0.mlp.gate.weight.dtype == torch.bfloat16
    assert isinstance(layer0.tiny.quant_method, UnquantizedLinearMethod)
    assert isinstance(model.lm_head.quant_method, UnquantizedLinearMethod)
    assert isinstance(model.visual.proj.quant_method, UnquantizedLinearMethod)
    assert isinstance(layer0.already_fp8.quant_method, AlreadyFp8Method)
    print("online_fp8_unit_test: OK")


if __name__ == "__main__":
    test_online_fp8_selection_and_padding()
