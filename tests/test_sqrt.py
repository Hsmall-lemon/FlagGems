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


@pytest.mark.sqrt
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.ALL_FLOAT_DTYPES)
def test_sqrt(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.sqrt(ref_inp)
    res_out = flag_gems.sqrt(inp)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.sqrt_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.ALL_FLOAT_DTYPES)
def test_sqrt_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone(), True)

    ref_out = torch.sqrt_(ref_inp)
    res_out = flag_gems.sqrt_(inp)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.skipif(
    flag_gems.vendor_name != "hygon", reason="Hygon FP32 sqrt precision"
)
@pytest.mark.parametrize(
    "inplace",
    [
        pytest.param(False, marks=pytest.mark.sqrt, id="sqrt"),
        pytest.param(True, marks=pytest.mark.sqrt_, id="sqrt_"),
    ],
)
def test_sqrt_hygon_fp32_precision(inplace):
    # The first input exercises a one-ULP error on gfx938.
    values = torch.tensor(
        [0.12889862060546875, 2.0**-149, -(2.0**-149)],
        dtype=torch.float32,
        device="cpu",
    )
    expected = values.double().sqrt().float()
    sqrt = flag_gems.sqrt_ if inplace else flag_gems.sqrt

    actual = sqrt(values.to(flag_gems.device)).cpu()

    torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)
