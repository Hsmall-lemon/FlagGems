# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import importlib
from unittest.mock import patch

import pytest
import torch

import flag_gems


from flag_gems.runtime.backend._hygon.arch import get_hygon_arch


@pytest.mark.einsum
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon SFNO BMM")
@pytest.mark.parametrize(
    "dtype,bmm_shape,variant,expected_route",
    [
        pytest.param(torch.float32, (2, 4, 2, 7), "plain", "small", id="small-fp32"),
        pytest.param(torch.complex64, (3, 5, 3, 5), "plain", "small", id="small-c64"),
        pytest.param(
            torch.float32, (76, 121, 76, 228), "plain", "sfno_fp32", id="tiled-fp32-tails"
        ),
        pytest.param(
            torch.float32, (120, 384, 120, 361), "plain", "sfno_fp32", id="sfno-361x720-fp32"
        ),
        pytest.param(
            torch.complex64, (120, 128, 120, 128), "plain", "sfno_complex", id="sfno-361x720-c64"
        ),
        pytest.param(
            torch.float32, (2, 4, 2, 7), "layout", "fallback", id="unmatched-stride"
        ),
        pytest.param(
            torch.float32, (76, 121, 76, 228), "offset", "fallback", id="storage-offset"
        ),
        pytest.param(torch.complex64, (3, 5, 3, 5), "grad", "fallback", id="autograd"),
    ],
)
def test_hygon_sfno_einsum(dtype, bmm_shape, variant, expected_route):
    device = torch.device(flag_gems.device)
    arch = get_hygon_arch(device)
    if arch != "gfx938":
        pytest.skip("SFNO extension configurations require gfx938")

    batch, m, n, k = bmm_shape
    if dtype == torch.complex64:
        equation = "bgixy,giox->bgoxy"
        # ATen places the second einsum operand on the left of the BMM.
        a_shape, b_shape = (1, 1, k, batch, n), (1, k, m, batch)
    else:
        equation = "...mk,mlk->...lm"
        a_shape, b_shape = (1, m, batch, k), (batch, n, k)
    gen = torch.Generator(device="cpu").manual_seed(2301)
    a = torch.randn(a_shape, dtype=dtype, generator=gen, device="cpu") * 0.25
    b = torch.randn(b_shape, dtype=dtype, generator=gen, device="cpu") * 0.25
    a_dev, b_dev = a.to(device), b.to(device)
    if variant == "layout":
        a_dev = a_dev.transpose(-2, -1).contiguous().transpose(-2, -1)
    elif variant == "offset":
        storage = torch.empty(a.numel() + 1, dtype=dtype, device=device)
        a_dev = storage[1:].view_as(a_dev).copy_(a_dev)
    elif variant == "grad":
        a.requires_grad_(True)
        a_dev.requires_grad_(True)

    # Patch the backend module used by the registered BMM.
    bmm_mod = importlib.import_module(flag_gems.bmm.__module__)
    sfno = bmm_mod.sfno
    sfno_fp32 = bmm_mod.sfno_fp32
    sfno_tiled = bmm_mod.sfno_tiled
    op = torch.ops.aten.einsum.default
    with torch.set_grad_enabled(variant == "grad"):
        expected = op(equation, [a, b])
        with (
            patch.object(sfno, "extension_bmm", wraps=sfno.extension_bmm) as extension,
            patch.object(
                sfno, "_launch_small_bmm", wraps=sfno._launch_small_bmm
            ) as small,
            patch.object(sfno_fp32, "real_bmm", wraps=sfno_fp32.real_bmm) as real_tiled,
            patch.object(
                sfno_tiled, "complex_bmm", wraps=sfno_tiled.complex_bmm
            ) as cplx_tiled,
            flag_gems.use_gems(include=["bmm"]),
        ):
            actual = op(equation, [a_dev, b_dev])

    assert small.call_count == (expected_route == "small")
    assert real_tiled.call_count == (expected_route == "sfno_fp32")
    assert cplx_tiled.call_count == (expected_route == "sfno_complex")
    if expected_route in ("small", "fallback"):
        extension.assert_called_once()
    assert actual.requires_grad == expected.requires_grad
    torch.testing.assert_close(
        actual.detach().cpu(), expected.detach(), atol=1e-3, rtol=1e-3
    )
