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

from . import accuracy_utils as utils


@pytest.mark.div_tensor
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_true_divide(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1, False)
    ref_inp2 = utils.to_reference(inp2, False)

    ref_out = torch.true_divide(ref_inp1, ref_inp2)
    res_out = flag_gems.true_divide(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.div_tensor
@pytest.mark.parametrize("reverse", [False, True])
def test_true_divide_broadcast_singleton_axis(reverse):
    # Keep distinct values behind the view so a nonzero broadcast stride
    # gives a deterministic mismatch without reading past the allocation.
    values = torch.arange(1, 17, dtype=torch.float32, device=flag_gems.device).view(
        2, 8
    )
    column = values[:, :1]
    lhs, rhs = (column, values) if reverse else (values, column)
    ref = torch.true_divide(
        utils.to_reference(lhs, False), utils.to_reference(rhs, False)
    )
    result = flag_gems.true_divide(lhs, rhs)
    utils.gems_assert_close(result, ref, values.dtype)


@pytest.mark.div_tensor_
def test_true_divide_inplace_router_normalization():
    weights = torch.arange(1, 17, dtype=torch.float32, device=flag_gems.device).view(
        2, 8
    )
    ref = utils.to_reference(weights.clone(), False)
    ref = ref / ref.sum(dim=-1, keepdim=True)
    sums = weights.flatten().clone()
    denominator = sums[:2].view(2, 1)
    denominator.copy_(weights.sum(dim=-1, keepdim=True))
    result = flag_gems.true_divide_(weights, denominator)
    assert result is weights
    utils.gems_assert_close(result, ref, weights.dtype)


@pytest.mark.div_tensor_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_true_divide_(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1.clone(), False)
    ref_inp2 = utils.to_reference(inp2, False)

    ref_inp1.true_divide_(ref_inp2)
    flag_gems.true_divide_(inp1, inp2)

    utils.gems_assert_close(inp1, ref_inp1, dtype, equal_nan=True)


@pytest.mark.div_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_true_divide_out(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1, False)
    ref_inp2 = utils.to_reference(inp2, False)

    ref_out = torch.empty_like(ref_inp1)
    res_out = torch.empty_like(inp1)

    torch.true_divide(ref_inp1, ref_inp2, out=ref_out)
    flag_gems.true_divide_out(inp1, inp2, out=res_out)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.div_scalar
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_true_divide_tensor_scalar(shape, scalar, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = scalar
    ref_inp1 = utils.to_reference(inp1, False)

    ref_out = torch.true_divide(ref_inp1, inp2)
    res_out = flag_gems.true_divide(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.div_scalar_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_true_divide_tensor_scalar_(shape, scalar, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = scalar
    ref_inp1 = utils.to_reference(inp1.clone(), False)

    ref_inp1.true_divide_(inp2)
    flag_gems.true_divide_(inp1, inp2)

    utils.gems_assert_close(inp1, ref_inp1, dtype, equal_nan=True)


@pytest.mark.div_scalar
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_true_divide_scalar_tensor(shape, scalar, dtype):
    inp1 = scalar
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp2 = utils.to_reference(inp2, False)

    ref_out = torch.true_divide(inp1, ref_inp2)
    res_out = flag_gems.true_divide(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.true_divide
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_true_divide_tensor_dispatch(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1, False)
    ref_inp2 = utils.to_reference(inp2, False)

    ref_out = torch.ops.aten.true_divide.Tensor(ref_inp1, ref_inp2)
    res_out = flag_gems.true_divide(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.true_divide_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_true_divide_tensor_inplace_dispatch(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1.clone(), False)
    ref_inp2 = utils.to_reference(inp2, False)

    torch.ops.aten.true_divide_.Tensor(ref_inp1, ref_inp2)
    res_out = flag_gems.true_divide_(inp1, inp2)

    assert res_out is inp1
    utils.gems_assert_close(inp1, ref_inp1, dtype, equal_nan=True)


@pytest.mark.div_tensor
def test_true_divide_hygon_three_column_fp32_limits():
    if flag_gems.vendor_name != "hygon":
        pytest.skip("Exercises Hygon's streaming division path")

    rows = (1 << 20) // 3 + 17
    numerator = torch.full((rows, 3), 1.25, dtype=torch.float32)
    divisor = torch.full((rows, 1), -3.5, dtype=torch.float32)
    zero = torch.tensor(0.0)
    one = torch.tensor(1.0)
    finfo = torch.finfo(torch.float32)
    subnormal = torch.nextafter(zero, one)
    almost_max = torch.nextafter(torch.tensor(finfo.max), zero)
    numerator[0] = torch.tensor([almost_max, -almost_max, -0.0])
    divisor[0] = torch.nextafter(one, zero)
    numerator[513] = torch.tensor([subnormal, -subnormal, finfo.tiny])
    divisor[513] = subnormal
    numerator[1025] = torch.tensor([1.0, -1.0, 0.0])
    divisor[1025] = -0.0
    divisor[2049] = float("inf")
    divisor[rows - 1] = float("nan")

    expected = numerator / divisor
    actual = flag_gems.true_divide(
        numerator.to(flag_gems.device), divisor.to(flag_gems.device)
    ).cpu()
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=0, equal_nan=True)
    zero_mask = expected == 0
    assert torch.equal(
        torch.signbit(actual[zero_mask]), torch.signbit(expected[zero_mask])
    )
