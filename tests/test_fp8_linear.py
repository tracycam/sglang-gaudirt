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
        expected = x[:, ::2].float() * 448 * scales[row // 32, row // 16]
        assert torch.equal(out.cpu(), expected.bfloat16())
    finally:
        graph.close()
