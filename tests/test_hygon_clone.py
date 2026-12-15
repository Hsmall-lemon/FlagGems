"""Numerical and layout regressions for the Hygon small-kernel paths."""

import pytest
import torch

import flag_gems

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name != "hygon", reason="Hygon kernels"
)


@pytest.mark.clone
@pytest.mark.parametrize(
    "memory_format", [torch.preserve_format, torch.contiguous_format]
)
@pytest.mark.parametrize("kind", ["transpose", "slice", "broadcast", "empty"])
def test_hygon_clone_layout(memory_format, kind):
    base = torch.randn((7, 13, 4), dtype=torch.float64)
    if kind == "transpose":
        a = base.transpose(1, 2)
    elif kind == "slice":
        a = base[:, ::2, 1:]
    elif kind == "broadcast":
        a = base[:1].expand(5, 13, 4)
    else:
        a = base[:0]
    expected = torch.clone(a, memory_format=memory_format)
    # Rebuild the original view on device, including its holes and zero strides.
    gpu_base = base.to(flag_gems.device)
    gpu = torch.as_strided(gpu_base, a.shape, a.stride(), a.storage_offset())
    result = flag_gems.clone(gpu, memory_format=memory_format)
    assert result.shape == expected.shape
    assert result.stride() == expected.stride()
    assert torch.equal(result.cpu(), expected)


"""Regression coverage for expanded Hygon layouts and precise reductions."""


pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name != "hygon", reason="Hygon kernels"
)


@pytest.mark.clone
@pytest.mark.parametrize("shape", [(1024, 1025), (17, 32, 64, 33)])
def test_hygon_clone_large_fp64_layout_conversion(shape):
    base = torch.randn(shape, dtype=torch.float64, device=flag_gems.device)
    inp = base.transpose(-2, -1)
    expected = inp.cpu().clone(memory_format=torch.contiguous_format)
    actual = flag_gems.clone(inp, memory_format=torch.contiguous_format)
    assert actual.is_contiguous()
    assert not torch._C._is_alias_of(actual, inp)
    assert torch.equal(actual.cpu(), expected)


@pytest.mark.clone
@pytest.mark.parametrize(
    "shape,stride,offset,expected_plan",
    [
        pytest.param((128, 33, 16), (16, 2048, 1), 1, "groups", id="groups"),
        pytest.param((17, 19, 205), (1, 17, 323), 2, "permuted", id="tile-tails"),
        pytest.param((1400, 6, 128), (811, 1, 6), 2, "padded", id="batch-padding"),
        pytest.param((1024, 3, 384), (1536, 1, 3), 5, "padded", id="three-padded-rows"),
        pytest.param((5, 32003, 7), (7, 35, 1), 1, "groups", id="seven-element-groups"),
        pytest.param(
            (128, 128, 89), (11392, 1, 128), 3, "batched", id="batched-column-tail"
        ),
        pytest.param((3072, 128, 3), (384, 1, 128), 1, "narrow", id="three-columns"),
        pytest.param((1792, 128, 5), (640, 1, 128), 1, "narrow", id="five-columns"),
        pytest.param((1280, 128, 7), (896, 1, 128), 3, "narrow", id="seven-columns"),
        pytest.param((24, 128, 89), (11392, 1, 128), 0, None, id="small-dense"),
    ],
)
def test_hygon_clone_fp64_transpose_bits(shape, stride, offset, expected_plan):
    from flag_gems.runtime.backend._hygon.ops.clone import _transpose_plan

    generator = torch.Generator().manual_seed(71041)
    size = offset + 1 + sum((dim - 1) * step for dim, step in zip(shape, stride))
    bits = torch.empty(size, dtype=torch.int64)
    bits.random_(-(2**63), 2**63 - 1, generator=generator)
    bits[offset] = -(2**63)  # Negative zero.
    bits[offset + 1] = 0x7FF8000000000042  # NaN with a payload.
    storage = bits.view(torch.float64)
    cpu = storage.as_strided(shape, stride, offset)
    device_storage = storage.to(flag_gems.device)
    inp = device_storage.as_strided(shape, stride, offset)

    plan = _transpose_plan(inp)
    assert (plan[0] if plan else None) == expected_plan
    expected = torch.clone(cpu, memory_format=torch.contiguous_format)
    actual = flag_gems.clone(inp, memory_format=torch.contiguous_format)
    assert actual.shape == expected.shape
    assert actual.stride() == expected.stride()
    assert actual.storage_offset() == expected.storage_offset()
    assert actual.dtype == expected.dtype
    assert not torch._C._is_alias_of(actual, inp)
    assert torch.equal(actual.cpu().view(torch.int64), expected.view(torch.int64))
    assert torch.equal(device_storage.cpu().view(torch.int64), bits)
