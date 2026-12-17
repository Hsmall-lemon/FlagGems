import pytest
import torch

import flag_gems


def check_fft(name, dtype, length, norm, *, backward=True):
    high_precision = dtype in (torch.float64, torch.complex128)
    if high_precision and not flag_gems.runtime.device.support_fp64:
        pytest.skip("Device does not support FP64")

    generator = torch.Generator().manual_seed(123)
    host = torch.randn((2, 3, 9), dtype=dtype, generator=generator).transpose(1, 2)
    device = host.to(flag_gems.device)
    host.requires_grad_(backward)
    device.requires_grad_(backward)
    reference = getattr(torch.fft, name)(host, n=length, dim=-2, norm=norm)
    actual = getattr(flag_gems, f"fft_{name}")(device, n=length, dim=-2, norm=norm)
    tolerance = 2e-12 if high_precision else 2e-5
    torch.testing.assert_close(actual.cpu(), reference, atol=tolerance, rtol=tolerance)
    if backward:
        grad = torch.randn(reference.shape, dtype=reference.dtype, generator=generator)
        device_grad = grad.to(device.device).requires_grad_()
        grad.requires_grad_()
        (expected_grad,) = torch.autograd.grad(reference, host, grad, create_graph=True)
        (actual_grad,) = torch.autograd.grad(
            actual, device, device_grad, create_graph=True
        )
        torch.testing.assert_close(
            actual_grad.cpu(), expected_grad, atol=tolerance, rtol=tolerance
        )
        vector = torch.randn(host.shape, dtype=host.dtype, generator=generator)
        (expected_second,) = torch.autograd.grad(expected_grad, grad, vector)
        (actual_second,) = torch.autograd.grad(
            actual_grad, device_grad, vector.to(device.device)
        )
        torch.testing.assert_close(
            actual_second.cpu(), expected_second, atol=tolerance, rtol=tolerance
        )


@pytest.mark.fft_fft
@pytest.mark.parametrize(
    "dtype,length,norm",
    [
        (torch.float32, 8, None),
        (torch.float32, 256, "ortho"),
        (torch.float32, 513, "ortho"),
        (torch.complex64, 1, "ortho"),
        (torch.complex64, None, "backward"),
        (torch.complex128, 7, "forward"),
    ],
)
def test_fft_fft(dtype, length, norm):
    check_fft("fft", dtype, length, norm, backward=length != 513)


@pytest.mark.fft_fft
@pytest.mark.parametrize("width", [2, 4, 8, 40, 128, 256, 362])
def test_fft_fft_fp32_zero_pad_to_512(width):
    generator = torch.Generator().manual_seed(731)
    host = torch.randn((1, 5, width), generator=generator)
    device = host.to(flag_gems.device).as_strided(host.shape, (1048576, width, 1))
    expected = torch.fft.fft(host, n=512)
    torch.testing.assert_close(
        flag_gems.fft_fft(device, n=512).cpu(), expected, atol=1e-4, rtol=1e-4
    )


@pytest.mark.fft_ifft
@pytest.mark.parametrize(
    "dtype,length,norm",
    [
        (torch.float32, 8, None),
        (torch.complex64, None, "backward"),
        (torch.complex64, 7, "forward"),
        (torch.complex64, 16, "ortho"),
        (torch.complex128, 11, None),
    ],
)
def test_fft_ifft(dtype, length, norm):
    check_fft("ifft", dtype, length, norm)


@pytest.mark.fft_ifft
@pytest.mark.parametrize("width", [6, 102, 203, 512])
def test_fft_ifft_complex64_512(width):
    generator = torch.Generator().manual_seed(731)
    host = torch.randn((1, 5, width), dtype=torch.complex64, generator=generator)
    device = host.to(flag_gems.device).as_strided(host.shape, (33554432, width, 1))
    expected = torch.fft.ifft(host, n=512)
    torch.testing.assert_close(
        flag_gems.fft_ifft(device, n=512).cpu(), expected, atol=1e-5, rtol=1e-4
    )


@pytest.mark.fft_irfft
@pytest.mark.parametrize(
    "dtype,length,norm",
    [
        (torch.float32, 8, "forward"),
        (torch.complex64, 1, "ortho"),
        (torch.complex64, None, None),
        (torch.complex64, 240, "forward"),
        (torch.complex128, 7, "backward"),
        (torch.complex128, 32, "ortho"),
    ],
)
def test_fft_irfft(dtype, length, norm):
    check_fft("irfft", dtype, length, norm)


@pytest.mark.fft_irfft
@pytest.mark.parametrize(
    "length,width,norm",
    [
        (480, 3, "forward"),
        (480, 240, None),
        (480, 241, "ortho"),
        (1440, 4, "forward"),
        (1440, 24, "ortho"),
        (1440, 721, "forward"),
    ],
)
def test_fft_irfft_strided_fourier_planes(length, width, norm):
    generator = torch.Generator().manual_seed(731)
    planes = torch.randn(
        (width + 1, 2, 3, 7), dtype=torch.complex64, generator=generator
    )
    host = planes[1:].movedim(0, -1)
    device = planes.to(flag_gems.device)[1:].movedim(0, -1)
    expected = torch.fft.irfft(host, n=length, norm=norm)
    actual = flag_gems.fft_irfft(device, n=length, norm=norm)
    torch.testing.assert_close(actual.cpu(), expected, atol=1e-4, rtol=1e-4)
