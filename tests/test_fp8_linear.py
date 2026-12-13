# SPDX-License-Identifier: Apache-2.0
"""The checkpoint scale grid must disappear before the first projection."""
import os

import pytest
import torch


@pytest.mark.parametrize("decoded", [False, True])
def test_fp8_linear_load_and_replay(decoded):
    selected = os.environ.get("GAUDI_TEST_MODULE_ID")
    if selected is None:
        pytest.skip("select a free Gaudi with GAUDI_TEST_MODULE_ID")
    pytest.importorskip("torch_gaudirt")
    pytest.importorskip("sglang.srt.layers.quantization.fp8")
    if not torch.gaudi.is_available():
        pytest.skip("no Gaudi device available")
    from sglang_gaudirt.quantization import GaudiFp8Config, GaudiFp8LinearMethod

    idx = int(selected)
    torch.gaudi.set_device(idx)
    device = f"gaudi:{idx}"
    method = GaudiFp8LinearMethod(GaudiFp8Config(
        is_checkpoint_fp8_serialized=True, weight_block_size=[32, 32], scale_fmt="ue8m0"
    ))
    layer = torch.nn.Module()
    w = torch.zeros(128, 256)
    row = torch.arange(128)
    w[row, 2 * row] = 448
    raw = torch.arange(32, dtype=torch.uint8).reshape(4, 8) % 4 + 118
    scales = raw.view(torch.float8_e8m0fnu).float()
    layer.weight = torch.nn.Parameter(w.to(torch.float8_e4m3fn).to(device), requires_grad=False)
    layer.weight_scale_inv = torch.nn.Parameter(
        (scales if decoded else raw).to(device), requires_grad=False
    )
    method.process_weights_after_loading(layer)
    assert layer.weight_scale_inv.shape == (128,)
    assert layer.weight_scale_inv.dtype == torch.float32
    assert torch.equal(layer.weight.cpu().float(), w / 2)
    x = torch.arange(256).bfloat16().reshape(1, -1)
    xd = x.to(device)
    with torch.gaudi.graph(idx) as graph:
        out = method.apply(layer, xd)
    try:
        graph.replay()
        # peak=255 -> power-of-two row scale 2. Check exact FP8 rounding.
        q = (x.float() / 2).to(torch.float8_e4m3fn)
        expected = q[:, ::2].float() * 2 * 448 * scales[row // 32, row // 16]
        assert torch.equal(out.cpu(), expected.bfloat16())
        supplied = torch.tensor([2.0]).to(device)
        native = method.apply(layer, (q.to(device), supplied))
        assert torch.equal(native.cpu(), out.cpu())
    finally:
        graph.close()


def test_block_scales_and_static_contract():
    selected = os.environ.get("GAUDI_TEST_MODULE_ID")
    if selected is None:
        pytest.skip("select a free Gaudi with GAUDI_TEST_MODULE_ID")
    pytest.importorskip("torch_gaudirt")
    pytest.importorskip("sglang.srt.layers.quantization.fp8")
    if not torch.gaudi.is_available():
        pytest.skip("no Gaudi device available")
    from sglang.srt.layers.quantization import get_quantization_config
    from sglang_gaudirt.quantization import GaudiFp8Config, GaudiFp8LinearMethod

    assert get_quantization_config("fp8") is GaudiFp8Config
    device = f"gaudi:{selected}"
    torch.gaudi.set_device(int(selected))
    layer = torch.nn.Module()
    w = torch.eye(256).to(torch.float8_e4m3fn)
    layer.weight = torch.nn.Parameter(w.to(device), requires_grad=False)
    # Small and large ratios both retain the given K-block semantics.
    s = torch.tensor([[1.0, 1.25], [0.25, 8.]])
    layer.weight_scale_inv = torch.nn.Parameter(s.to(device), requires_grad=False)
    method = GaudiFp8LinearMethod(GaudiFp8Config(
        is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128]
    ))
    method.process_weights_after_loading(layer)
    assert torch.equal(layer.weight_scale_inv.cpu(), s)
    x = torch.ones((17, 256), dtype=torch.bfloat16, device=device)
    expected = s.diag().repeat_interleave(128).expand(17, 256).bfloat16()
    assert torch.equal(method.apply(layer, x).cpu(), expected)
    with pytest.raises(ValueError, match="BF16"):
        method.apply(layer, (layer.weight, layer.weight_scale_inv))
    static = GaudiFp8LinearMethod(GaudiFp8Config(
        is_checkpoint_fp8_serialized=True, activation_scheme="static"
    ))
    with pytest.raises(ValueError, match="Static"):
        static.process_weights_after_loading(layer)
