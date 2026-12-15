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


@pytest.mark.contiguous
@pytest.mark.parametrize("shape", utils.SPECIAL_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + utils.ALL_INT_DTYPES)
def test_accuracy_contiguous(shape, dtype):
    if shape[0] <= 2:
        return

    if dtype in utils.FLOAT_DTYPES:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    else:
        inp = torch.randint(
            low=-10000, high=10000, size=shape, dtype=dtype, device="cpu"
        ).to(flag_gems.device)

    inp = inp[::2]
    assert inp.is_contiguous() is False

    ref_inp = utils.to_reference(inp)
    ref_out = ref_inp.contiguous()
    res_out = flag_gems.contiguous(inp)

    assert res_out.is_contiguous() is True
    assert res_out.is_contiguous() is True
    assert res_out.stride() == ref_out.stride()

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.contiguous
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon tiled layouts")
@pytest.mark.parametrize(
    ("shape", "stride", "offset"),
    [
        ((1, 64, 128, 128), (0, 256, 16384, 2), 1),
        ((1, 7, 9, 9), (0, 162, 2, 18), 1),
        ((1, 1, 13, 8, 8, 2), (0, 0, 16, 2, 208, 1), 0),
        ((1, 91, 57, 57), (0, 114, 10374, 2), 0),
        ((1, 139, 87, 87), (184320, 174, 24186, 2), 0),
        ((1, 77, 73, 71), (0, 142, 10934, 2), 4),
        ((1, 77, 73, 71), (0, 142, 10934, 2), 1),
        ((1, 88, 55, 55), (0, 6050, 2, 110), 1),
        ((1, 1, 64, 128, 128, 2), (0, 0, 256, 2, 16384, 1), 0),
        ((1, 1, 64, 128, 128, 2), (0, 0, 256, 16384, 2, 1), 0),
    ],
)
def test_accuracy_contiguous_hygon_tiled_layouts(shape, stride, offset):
    size = offset + 1 + sum((length - 1) * step for length, step in zip(shape, stride))
    cpu_storage = torch.arange(size, dtype=torch.float32)
    reference = cpu_storage.as_strided(shape, stride, offset).contiguous()
    privateuse1 = torch._C._get_privateuse1_backend_name()
    device = privateuse1 if privateuse1 == "flagos" else flag_gems.device
    inp = cpu_storage.to(device).as_strided(shape, stride, offset)

    direct = flag_gems.contiguous(inp)
    with flag_gems.use_gems(include=["contiguous"]):
        dispatched = inp.contiguous()

    assert direct.is_contiguous()
    assert dispatched.is_contiguous()
    assert torch.equal(direct.cpu(), reference)
    assert torch.equal(dispatched.cpu(), reference)
