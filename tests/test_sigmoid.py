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

import importlib
from unittest.mock import Mock

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.sigmoid
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_sigmoid(shape, dtype):
    res_inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(res_inp, True)

    ref_out = torch.sigmoid(ref_inp)
    res_out = flag_gems.sigmoid(res_inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.sigmoid_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_sigmoid_(shape, dtype):
    res_inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(res_inp.clone(), True)

    ref_out = torch.sigmoid_(ref_inp)
    res_out = flag_gems.sigmoid_(res_inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.sigmoid_backward
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_sigmoid_backward(shape, dtype):
    res_out = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    res_grad = torch.randn_like(res_out)

    ref_out = utils.to_reference(res_out, True)
    ref_grad = utils.to_reference(res_grad, True)

    ref_in_grad = torch.ops.aten.sigmoid_backward(ref_grad, ref_out)
    res_in_grad = flag_gems.sigmoid_backward(res_grad, res_out)

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.fixture
def hygon_sigmoid():
    if flag_gems.vendor_name != "hygon":
        pytest.skip("Hygon-specific sigmoid dispatch")
    module = importlib.import_module(flag_gems.sigmoid.__module__)
    assert module.__name__.endswith("_hygon.ops.sigmoid")
    device = flag_gems.device
    if hasattr(torch, "flagos") and torch.flagos.is_available():
        device = "flagos:0"
    return module, torch.device(device)


@pytest.fixture
def gfx938_sigmoid(hygon_sigmoid):
    module, device = hygon_sigmoid
    if module.get_hygon_arch(device) != "gfx938":
        pytest.skip("The dense sigmoid kernel requires gfx938")
    return hygon_sigmoid


def _check_hygon_sigmoid(source, hygon_sigmoid, monkeypatch, *, dense, atol=0):
    module, device = hygon_sigmoid
    # Move the backing storage first to preserve offset, gaps and zero strides.
    length = source.untyped_storage().nbytes() // source.element_size()
    cpu_storage = source.detach().as_strided((length,), (1,), 0)
    storage = cpu_storage.to(device)
    inp = storage.as_strided(source.shape, source.stride(), source.storage_offset())
    inp.requires_grad_(source.requires_grad)
    reference = torch.ops.aten.sigmoid.default(source)

    kernel = module._sigmoid_fp32_dense_kernel
    launch = Mock(wraps=kernel.run)
    fallback = Mock(wraps=module.generic_sigmoid)
    monkeypatch.setattr(kernel, "run", launch)
    monkeypatch.setattr(module, "generic_sigmoid", fallback)
    monkeypatch.setattr(flag_gems, "current_work_registrar", None)
    with flag_gems.use_gems(include=["sigmoid"]):
        result = torch.ops.aten.sigmoid.default(inp)

    assert launch.call_count == int(dense)
    assert fallback.call_count == int(not dense)
    assert result.device == inp.device
    assert result.stride() == reference.stride()
    actual = result.detach().cpu()
    rtol = max(2.5e-5, 2 * torch.finfo(reference.dtype).eps)
    torch.testing.assert_close(
        actual, reference.detach(), rtol=rtol, atol=atol, equal_nan=True
    )

    if source.requires_grad:
        (grad,) = torch.autograd.grad(result, inp, torch.ones_like(result))
        (ref_grad,) = torch.autograd.grad(reference, source, torch.ones_like(reference))
        torch.testing.assert_close(grad.cpu(), ref_grad, rtol=rtol, atol=2e-7)

    assert torch.equal(storage.cpu().view(torch.uint8), cpu_storage.view(torch.uint8))
    return actual


@pytest.mark.sigmoid
@pytest.mark.parametrize(
    "shape,stride,offset",
    [
        pytest.param((1, 12, 32, 64), (24576, 64, 768, 1), 0, id="ext-r1238"),
        pytest.param((1, 32, 32, 196), (200704, 6272, 196, 1), 0, id="ext-r1239"),
        pytest.param((1, 32, 32, 256), (262144, 8192, 256, 1), 0, id="ext-r1240"),
        pytest.param((1, 32, 768), (24576, 768, 1), 0, id="ext-r1241"),
        pytest.param((32768,), (1,), 0, id="block-switch-boundary"),
        pytest.param((32769,), (1,), 0, id="large-tail"),
        pytest.param((48, 8), (1, 48), 1, id="transpose-with-offset"),
        pytest.param((2, 3, 7, 11), (231, 1, 33, 3), 0, id="channels-last"),
        pytest.param((), (), 0, id="scalar"),
    ],
)
def test_sigmoid_hygon_dense(gfx938_sigmoid, monkeypatch, shape, stride, offset):
    size = offset + 1 + sum((n - 1) * s for n, s in zip(shape, stride))
    source = torch.linspace(-10, 10, size, dtype=torch.float32).as_strided(
        shape, stride, offset
    )
    _check_hygon_sigmoid(source, gfx938_sigmoid, monkeypatch, dense=True)


@pytest.mark.sigmoid
def test_sigmoid_hygon_special_values(gfx938_sigmoid, monkeypatch):
    # The odd tail exposed an earlier reciprocal implementation regression.
    source = torch.linspace(-100, 100, 513, dtype=torch.float32)
    special = [
        float("nan"),
        float("inf"),
        -float("inf"),
        -0.0,
        0.0,
        -88.5,
        -88.0,
        -87.5,
        -87.0,
        88.5,
    ]
    source[: len(special)] = torch.tensor(special, dtype=source.dtype)
    actual = _check_hygon_sigmoid(
        source, gfx938_sigmoid, monkeypatch, dense=True, atol=1e-40
    )
    assert actual[0].isnan()
    assert actual[1:5].tolist() == [1.0, 0.0, 0.5, 0.5]
    assert 0 < actual[5] < torch.finfo(torch.float32).tiny


@pytest.mark.sigmoid
@pytest.mark.parametrize(
    "make_input",
    [
        pytest.param(lambda x: x[:, 1::3], id="gapped-stride"),
        pytest.param(lambda x: x[:1].expand_as(x), id="broadcast"),
        pytest.param(lambda x: x[:0], id="empty"),
        pytest.param(lambda x: x.to(torch.float16), id="fp16"),
        pytest.param(lambda x: x.to(torch.bfloat16), id="bf16"),
        pytest.param(lambda x: x.to(torch.float64), id="fp64"),
        pytest.param(lambda x: x.to(torch.int32), id="int32"),
        pytest.param(lambda x: x.requires_grad_(), id="autograd"),
    ],
)
def test_sigmoid_hygon_fallback(hygon_sigmoid, monkeypatch, make_input):
    source = make_input(
        torch.linspace(-10, 10, 4 * 129, dtype=torch.float32).view(4, 129)
    )
    _check_hygon_sigmoid(source, hygon_sigmoid, monkeypatch, dense=False)


@pytest.mark.sigmoid
def test_sigmoid_hygon_fallback_other_arch(hygon_sigmoid, monkeypatch):
    module, _ = hygon_sigmoid
    monkeypatch.setattr(module, "get_hygon_arch", lambda device: "gfx936")
    source = torch.linspace(-10, 10, 513, dtype=torch.float32)
    _check_hygon_sigmoid(source, hygon_sigmoid, monkeypatch, dense=False)
