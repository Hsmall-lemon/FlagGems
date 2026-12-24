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

device = flag_gems.device


@pytest.mark.normal_
@pytest.mark.parametrize("shape", utils.DISTRIBUTION_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_normal_(shape, dtype):
    if flag_gems.vendor_name == "cambricon":
        torch.manual_seed(42)
        torch.mlu.manual_seed_all(42)

    if flag_gems.vendor_name in ["metax", "iluvatar"]:
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)

    loc = 3.0
    scale = 10.0
    res_out = torch.randn(size=shape, dtype=dtype, device=flag_gems.device)
    flag_gems.normal_(res_out, loc, scale)

    ref_out = utils.to_reference(res_out)
    mean = torch.mean(ref_out)
    std = torch.std(ref_out)

    assert torch.abs(mean - 3.0) < 0.2
    assert torch.abs(std - 10.0) < 0.2


@pytest.mark.normal_float_float_
@pytest.mark.parametrize("shape", utils.DISTRIBUTION_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_normal_float_float_(shape, dtype):
    if flag_gems.vendor_name == "cambricon":
        torch.manual_seed(42)
        torch.mlu.manual_seed_all(42)

    if flag_gems.vendor_name in ["metax", "iluvatar"]:
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)

    loc = 3.0
    scale = 10.0
    res_out = torch.randn(size=shape, dtype=dtype, device=flag_gems.device)
    original_ptr = res_out.data_ptr()
    returned = flag_gems.normal_(res_out, loc, scale)

    assert returned.data_ptr() == original_ptr

    ref_out = utils.to_reference(res_out)
    mean = torch.mean(ref_out)
    std = torch.std(ref_out)

    assert torch.abs(mean - 3.0) < 0.2
    assert torch.abs(std - 10.0) < 0.2


@pytest.mark.normal_float_tensor
@pytest.mark.parametrize("shape", utils.DISTRIBUTION_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_normal_float_tensor(shape, dtype):
    if flag_gems.vendor_name == "cambricon":
        torch.manual_seed(42)
        torch.mlu.manual_seed_all(42)

    if flag_gems.vendor_name in ["metax", "iluvatar", "kunlunxin"]:
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)

    loc = 3.0
    scale = torch.full(size=shape, fill_value=10.0, dtype=dtype, device=device)

    res_out = flag_gems.normal_float_tensor(loc, scale)

    ref_out = utils.to_reference(res_out)
    mean = torch.mean(ref_out)
    std = torch.std(ref_out)

    assert torch.abs(mean - 3.0) < 0.2
    assert torch.abs(std - 10.0) < 0.2


@pytest.mark.normal_tensor_float
@pytest.mark.parametrize("shape", utils.DISTRIBUTION_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_normal_tensor_float(shape, dtype):
    if flag_gems.vendor_name == "cambricon":
        torch.manual_seed(42)
        torch.mlu.manual_seed_all(42)

    if flag_gems.vendor_name in ["metax", "iluvatar", "kunlunxin"]:
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)

    loc = torch.full(size=shape, fill_value=3.0, dtype=dtype, device=device)
    scale = 10.0
    res_out = flag_gems.normal_tensor_float(loc, scale)

    ref_out = utils.to_reference(res_out)
    mean = torch.mean(ref_out)
    std = torch.std(ref_out)

    assert torch.abs(mean - 3.0) < 0.2
    assert torch.abs(std - 10.0) < 0.2


@pytest.mark.normal_
@pytest.mark.parametrize(
    "entry",
    ["normal_", "normal_tensor_tensor", "normal_tensor_float", "normal_float_tensor"],
)
def test_normal_honors_generator(entry):
    """An explicit generator must drive the sample stream (Issue #7179).

    Every entry point used to call `normal_distribution` with `generator=None`,
    so a caller-supplied `torch.Generator` was ignored and two identically
    seeded runs diverged. Drawing from two generators seeded the same way must
    give bit-identical tensors.
    """
    shape = (256,)
    mean = torch.zeros(shape, device=flag_gems.device)
    std = torch.ones(shape, device=flag_gems.device)

    def draw(generator):
        if entry == "normal_":
            return flag_gems.normal_(
                torch.empty(shape, device=flag_gems.device),
                0.0,
                1.0,
                generator=generator,
            )
        if entry == "normal_tensor_tensor":
            return flag_gems.normal_tensor_tensor(mean, std, generator=generator)
        if entry == "normal_tensor_float":
            return flag_gems.normal_tensor_float(mean, 1.0, generator=generator)
        return flag_gems.normal_float_tensor(0.0, std, generator=generator)

    def seeded():
        generator = torch.Generator(device=flag_gems.device)
        generator.manual_seed(1234)
        return draw(generator)

    first, second = seeded(), seeded()
    assert torch.equal(first, second)
    assert first.std().item() > 0.5  # a real draw, not a constant fill


@pytest.mark.normal_
@pytest.mark.skipif(
    flag_gems.vendor_name != "hygon"
    or torch._C._get_privateuse1_backend_name() != "flagos",
    reason="requires Torch-FL on Hygon",
)
@pytest.mark.parametrize("generator_device", ["flagos", "flagos:0"])
def test_normal_flagos_generator(generator_device):
    target = "flagos:0"
    seed = 17110625290835541259
    generator = torch.Generator(device=generator_device).manual_seed(seed)
    reference = torch.Generator(device=target).manual_seed(seed)
    philox = torch.Generator(device="cuda:0")

    for shape, std in [((64, 192), 0.0625), ((192,), 1.0)]:
        samples = torch.empty(shape, device=target)
        expected = torch.empty_like(samples)
        draw_seed = torch.flagos._C._reserve_rng_seed(0, reference)
        flag_gems.normal_(expected, std=std, generator=philox.manual_seed(draw_seed))
        assert flag_gems.normal_(samples, std=std, generator=generator) is samples
        assert torch.equal(samples.cpu(), expected.cpu())
        assert torch.equal(generator.get_state(), reference.get_state())


@pytest.mark.normal_
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon RNG regression")
@pytest.mark.parametrize(
    "shape,std,invalid",
    [
        ((0, 7), 1.0, False),
        ((0, 7), -1.0, True),
        ((17,), -1.0, True),
        ((17,), float("nan"), True),
    ],
)
def test_normal_preserves_rng_without_a_draw(shape, std, invalid, normal_rng_device):
    generator = torch.Generator(device=normal_rng_device).manual_seed(1234)
    initial = generator.get_state()
    x = torch.full(shape, 123.0, device=normal_rng_device)
    if invalid:
        with pytest.raises(RuntimeError, match="normal expects std >= 0"):
            flag_gems.normal_(x, std=std, generator=generator)
    else:
        assert flag_gems.normal_(x, std=std, generator=generator) is x
    assert torch.equal(generator.get_state(), initial)
    assert torch.all(x.cpu() == 123.0)


@pytest.mark.normal_
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon RNG regression")
def test_normal_writes_through_a_slice():
    generator = torch.Generator(device=device).manual_seed(1234)
    x = torch.full((7, 10), 123.0, device=device)
    sliced = x[:, 1::2]
    with flag_gems.use_gems(include=["normal_"]):
        assert sliced.normal_(2.5, 0.0, generator=generator) is sliced
    result = x.cpu()
    assert torch.all(result[:, 1::2] == 2.5)
    assert torch.all(result[:, ::2] == 123.0)


@pytest.mark.normal_
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon RNG regression")
def test_normal_rejects_expanded_output_before_drawing(normal_rng_device):
    generator = torch.Generator(device=normal_rng_device).manual_seed(1234)
    initial = generator.get_state()
    base = torch.full((1,), 123.0, device=normal_rng_device)
    expanded = base.expand(17)
    with pytest.raises(RuntimeError, match="refers to a single memory location"):
        flag_gems.normal_(expanded, generator=generator)
    assert torch.equal(generator.get_state(), initial)
    assert base.cpu().item() == 123.0


@pytest.fixture
def normal_rng_device():
    if torch._C._get_privateuse1_backend_name() == "flagos":
        return "flagos:0"
    return device


@pytest.mark.normal_tensor_tensor
@pytest.mark.parametrize("shape", utils.DISTRIBUTION_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_normal_tensor_tensor(shape, dtype):
    if flag_gems.vendor_name == "cambricon":
        torch.manual_seed(42)
        torch.mlu.manual_seed_all(42)

    if flag_gems.vendor_name in ["metax", "iluvatar", "kunlunxin"]:
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)

    loc = torch.full(size=shape, fill_value=3.0, dtype=dtype, device=device)
    scale = torch.full(size=shape, fill_value=10.0, dtype=dtype, device=device)

    res_out = flag_gems.normal_tensor_tensor(loc, scale)

    ref_out = utils.to_reference(res_out)
    mean = torch.mean(ref_out)
    std = torch.std(ref_out)

    assert torch.abs(mean - 3.0) < 0.2
    assert torch.abs(std - 10.0) < 0.2
