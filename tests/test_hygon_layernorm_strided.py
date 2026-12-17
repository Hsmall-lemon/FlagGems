# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import pytest
import torch

import flag_gems

pytestmark = [
    pytest.mark.native_layer_norm,
    pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon fast path"),
]


def device():
    if hasattr(torch, "flagos") and torch.flagos.is_available():
        return "flagos:0"
    return flag_gems.device


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("width", [20, 320, 1025, 4096])
@pytest.mark.parametrize("entrypoint", ["layer_norm", "native_layer_norm"])
def test_strided_native_outputs(dtype, width, entrypoint):
    base = torch.randn(3, 5, width, dtype=dtype)
    x = base.to(device()).permute(1, 0, 2)[1:]
    w = torch.randn(width, dtype=dtype, device=x.device)
    b = torch.randn(width, dtype=dtype, device=x.device)
    before = x.cpu().clone()
    reference = torch.ops.aten.native_layer_norm.default(
        x.cpu().float(), (width,), w.cpu().float(), b.cpu().float(), 1e-5
    )
    result = getattr(flag_gems, entrypoint)(x, (width,), w, b, 1e-5)
    for index, (actual, expected) in enumerate(zip(result, reference)):
        output_dtype = torch.float32 if index else dtype
        assert actual.dtype == output_dtype and actual.shape == expected.shape
        torch.testing.assert_close(actual.cpu(), expected.to(output_dtype))
    torch.testing.assert_close(x.cpu(), before, rtol=0, atol=0)


def test_warm_plan_uses_current_data_and_epsilon():
    x = torch.randn(2, 3, 320, device=device())
    first = flag_gems.layer_norm(x, (320,), None, None, 1e-5)
    second = flag_gems.layer_norm(x + 3, (320,), None, None, 1e-2)
    assert len({v.untyped_storage().data_ptr() for v in (*first, *second)}) == 6
    reference = torch.ops.aten.native_layer_norm.default(
        x.cpu() + 3, (320,), None, None, 1e-2
    )
    for actual, expected in zip(second, reference):
        torch.testing.assert_close(actual.cpu(), expected)


def test_last_axis_stride_generic_path():
    x = torch.randn(2, 3, 640, device=device())[..., ::2]
    result = flag_gems.layer_norm(x, (320,))
    reference = torch.ops.aten.native_layer_norm.default(
        x.cpu(), (320,), None, None, 1e-5
    )
    for actual, expected in zip(result, reference):
        torch.testing.assert_close(actual.cpu(), expected)


@pytest.mark.parametrize(
    "rows,width,dtype,transposed,offset",
    [
        (2049, 127, torch.bfloat16, False, 1),
        (65539, 128, torch.bfloat16, True, 1),
        (65536, 127, torch.float32, True, 1),
        (65536, 128, torch.float32, True, 0),
    ],
)
def test_short_rows_with_fp32_affine(rows, width, dtype, transposed, offset):
    rng = torch.Generator().manual_seed(2274)
    storage = torch.randn(rows * width + offset, generator=rng, dtype=dtype)
    shape = (width, rows) if transposed else (rows, width)
    cpu = storage[offset:].view(shape)
    x = storage.to(device())[offset:].view(shape)
    if transposed:
        cpu, x = cpu.T, x.T
    weight = torch.randn(width, generator=rng)
    bias = torch.randn(width, generator=rng)
    reference = torch.ops.aten.native_layer_norm.default(
        cpu, (width,), weight, bias, 1e-5
    )
    result = flag_gems.native_layer_norm(
        x, (width,), weight.to(x.device), bias.to(x.device), 1e-5
    )
    for actual, expected in zip(result, reference):
        torch.testing.assert_close(actual.cpu(), expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("entrypoint", ["layer_norm", "native_layer_norm"])
@pytest.mark.parametrize(
    "shape,normalized_shape", [((2, 8193), (8193,)), ((2, 3, 20), (3, 20))]
)
def test_fallback_preserves_fp32_statistics(dtype, entrypoint, shape, normalized_shape):
    x = torch.randn(shape, dtype=dtype, device=device())
    result = getattr(flag_gems, entrypoint)(x, normalized_shape)
    reference = torch.ops.aten.native_layer_norm.default(
        x.cpu().float(), normalized_shape, None, None, 1e-5
    )
    for index, (actual, expected) in enumerate(zip(result, reference)):
        output_dtype = torch.float32 if index else dtype
        assert actual.dtype == output_dtype and actual.shape == expected.shape
        torch.testing.assert_close(actual.cpu(), expected.to(output_dtype))


@pytest.mark.parametrize(
    "rows,width,transposed",
    [(1040, 127, False), (29, 129, False), (512, 128, True), (9, 4097, False)],
)
def test_fp32_high_offset_rows(rows, width, transposed):
    rng = torch.Generator().manual_seed(2274)
    shape = (width, rows) if transposed else (rows, width)
    storage = 1e3 + 0.4 * torch.randn(shape, generator=rng)
    x = storage.to(device())
    if transposed:
        storage, x = storage.T, x.T
    weight = torch.randn(width, generator=rng)
    bias = torch.randn(width, generator=rng)
    expected = torch.ops.aten.native_layer_norm.default(
        storage, (width,), weight, bias, 1e-5
    )
    actual = flag_gems.native_layer_norm(
        x, (width,), weight.to(x.device), bias.to(x.device), 1e-5
    )
    for value, reference in zip(actual, expected):
        torch.testing.assert_close(value.cpu(), reference)


@pytest.mark.parametrize("rows,width", [(29, 65), (1025, 769), (1040, 128)])
@pytest.mark.parametrize("affine_mask", [(True, True), (False, True)])
def test_fp32_layernorm_backward_cancellation(rows, width, affine_mask):
    rng = torch.Generator().manual_seed(2274)
    x, weight, bias = (
        torch.randn(shape, generator=rng)
        for shape in ((rows, width), (width,), (width,))
    )
    dy = torch.linspace(-1.0, 1.0, x.numel()).view_as(x)
    output_mask = (True, *affine_mask)
    _, mean_ref, rstd_ref = torch.ops.aten.native_layer_norm.default(
        x.double(), (width,), weight.double(), bias.double(), 1e-5
    )
    expected = torch.ops.aten.native_layer_norm_backward.default(
        dy.double(),
        x.double(),
        (width,),
        mean_ref,
        rstd_ref,
        weight.double(),
        bias.double(),
        output_mask,
    )
    x, weight, bias, dy = (value.to(device()) for value in (x, weight, bias, dy))
    _, mean, rstd = flag_gems.native_layer_norm(x, (width,), weight, bias, 1e-5)
    actual = flag_gems.layer_norm_backward(
        dy, x, (width,), mean, rstd, weight, bias, output_mask
    )
    for value, reference in zip(actual, expected):
        if reference is None:
            assert value is None
        else:
            torch.testing.assert_close(value.cpu(), reference.float())
