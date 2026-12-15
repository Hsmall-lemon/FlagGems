# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import importlib
from unittest.mock import patch

import pytest
import torch

import flag_gems


@pytest.mark.conv2d
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon pointwise path")
@pytest.mark.parametrize(
    "tuned_key,spatial,offset,expected_route",
    [
        pytest.param(
            (384, 768, 115_200, True),
            1536,
            0,
            "specialized",
            id="full-tiles-short-group",
        ),
        pytest.param(
            (74, 384, 1_038_240, True),
            1440,
            0,
            "specialized",
            id="masked-k-and-spatial",
        ),
        pytest.param(
            (74, 73, 1_038_240, False), 544, 0, "specialized", id="prefetch-k-c-s-tails"
        ),
        pytest.param(
            (768, 384, 1_038_240, True),
            1440,
            0,
            "specialized",
            id="shifted-spatial-tail",
        ),
        pytest.param(
            (768, 384, 115_200, True), 1536, 0, "pointwise", id="retained-k768"
        ),
        pytest.param(
            (74, 73, 1_038_240, False), 544, 1, "native", id="offset-keeps-native"
        ),
    ],
)
@torch.no_grad()
def test_hygon_conv2d_fp32_pointwise(
    monkeypatch, tuned_key, spatial, offset, expected_route
):
    device = torch.device("cuda", torch.cuda.current_device())
    if (
        torch.cuda.get_device_properties(device).gcnArchName.split(":", 1)[0]
        != "gfx936"
    ):
        pytest.skip("The pointwise configurations are restricted to gfx936")

    mod = importlib.import_module(flag_gems.conv2d.__module__)
    ci, co, _, has_bias = tuned_key
    pointwise = (
        mod._NCHW_1X1_FP32_K768_CONFIGS if ci == 768 else mod._NCHW_1X1_FP32_CONFIGS
    )
    specialized = mod._NCHW_1X1_SPECIALIZED_CONFIGS
    key = (ci, co, spatial, has_bias)
    # Reuse the shipped configurations with small spatial sizes. Keep the
    # production guards and public ATen dispatcher active in every case.
    monkeypatch.setitem(pointwise, key, pointwise[tuned_key])
    if tuned_key in specialized:
        monkeypatch.setitem(specialized, key, specialized[tuned_key])

    gen = torch.Generator(device="cpu").manual_seed(202)
    x = torch.randn(
        (1, ci, 1, spatial), generator=gen, dtype=torch.float32, device="cpu"
    )
    w = (
        torch.rand((co, ci, 1, 1), generator=gen, dtype=torch.float32, device="cpu")
        .mul_(2)
        .sub_(1)
    )
    w.mul_(ci**-0.5)
    bias = (
        torch.randn(co, generator=gen, dtype=torch.float32, device="cpu")
        if has_bias
        else None
    )
    if offset:
        storage = torch.empty(x.numel() + offset, device=device, dtype=x.dtype)
        x_dev = storage[offset:].view_as(x).copy_(x)
    else:
        x_dev = x.to(device)
    bias_dev = bias.to(device) if has_bias else None
    op = torch.ops.aten.conv2d.default
    expected = op(x, w, bias)
    w_dev = w.to(device)

    with (
        patch.object(
            mod, "_nchw_1x1_fp32_forward", wraps=mod._nchw_1x1_fp32_forward
        ) as fast,
        patch.object(
            mod,
            "_conv2d_1x1_specialized_launch",
            wraps=mod._conv2d_1x1_specialized_launch,
        ) as launch,
        patch.object(
            mod, "_native_miopen_conv2d", wraps=mod._native_miopen_conv2d
        ) as native,
        flag_gems.use_gems(include=["conv2d"]),
    ):
        actual = op(x_dev, w_dev, bias_dev)

    assert fast.call_count == (expected_route != "native")
    assert launch.call_count == (expected_route == "specialized")
    assert native.call_count == (expected_route == "native")
    assert actual.device == device and actual.is_contiguous()
    torch.testing.assert_close(actual.cpu(), expected, atol=1e-4, rtol=1.3e-6)
