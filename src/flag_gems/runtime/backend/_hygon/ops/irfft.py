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

import torch
import triton
import triton.language as tl

from flag_gems.ops.fft_1d import (
    _angle,
    _bit_reverse,
    _inverse_radix3,
    _inverse_radix5,
    _phase,
)
from flag_gems.ops.fft_1d import fft_irfft as generic_fft_irfft
from flag_gems.runtime import torch_device_fn


@triton.jit
def _irfft_radix2_stage(
    real, imag, ROWS: tl.constexpr, HALF: tl.constexpr, GROUPS: tl.constexpr
):
    lanes: tl.constexpr = HALF * ROWS
    even_real, odd_real = tl.split(real.reshape(GROUPS, 2, lanes).permute(0, 2, 1))
    even_imag, odd_imag = tl.split(imag.reshape(GROUPS, 2, lanes).permute(0, 2, 1))
    phase = _angle(tl.arange(0, lanes) // ROWS, HALF, 1, tl.float32)
    cos_phase, sin_phase = _phase(phase)
    rotated_real = tl.fma(-odd_imag, sin_phase[None, :], odd_real * cos_phase[None, :])
    rotated_imag = tl.fma(odd_real, sin_phase[None, :], odd_imag * cos_phase[None, :])
    return (
        tl.join(even_real + rotated_real, even_real - rotated_real)
        .permute(0, 2, 1)
        .reshape(real.shape),
        tl.join(even_imag + rotated_imag, even_imag - rotated_imag)
        .permute(0, 2, 1)
        .reshape(imag.shape),
    )


@triton.jit
def _irfft_complex64_mixed_radix(
    inputs,
    output,
    batch,
    INPUT_LENGTH: tl.constexpr,
    N: tl.constexpr,
    ROWS: tl.constexpr,
    SCALE: tl.constexpr,
):
    M: tl.constexpr = N // 2
    B: tl.constexpr = M // (16 * 5)
    B_PAD: tl.constexpr = 4 if B == 3 else 16
    ROW_LANES: tl.constexpr = 16 * ROWS
    lane = tl.arange(0, 8 * B_PAD * ROW_LANES)
    row = tl.program_id(0).to(tl.int64) * ROWS + lane % ROWS
    a = (lane // ROWS) % 16
    digit_low = (lane // ROW_LANES) % 4
    digit_high = (lane // (ROW_LANES * 4)) % (B_PAD // 4)
    c = lane // (ROW_LANES * B_PAD)

    # Good–Thomas decomposition into coprime lengths 16, B and 5.
    b = digit_low + 3 * digit_high
    j = ((M // 16) * _bit_reverse(a, 4) + 80 * b + (M // 5) * c) % M
    mirror = M - j
    valid = (row < batch) & (digit_low < 3) & (digit_high < 3) & (c < 5)
    pair = tl.arange(0, 2)
    left = (2 * (j.to(tl.int64) * batch + row))[:, None] + pair[None, :]
    right = (2 * (mirror.to(tl.int64) * batch + row))[:, None] + pair[None, :]
    xr, xi = tl.split(tl.load(inputs + left, (valid & (j < INPUT_LENGTH))[:, None], 0))
    yr, yi = tl.split(
        tl.load(inputs + right, (valid & (mirror < INPUT_LENGTH))[:, None], 0)
    )
    xi = tl.where(j == 0, 0, xi)
    yi = tl.where(j == 0, 0, yi)

    # Combine the Hermitian pairs into a complex IFFT of half the output length.
    # Its real and imaginary components are the even and odd real samples.
    cos_phase, sin_phase = _phase(_angle(j, M, 1, tl.float32))
    diff_real = xr - yr
    diff_imag = xi + yi
    real = xr + yr - (diff_real * sin_phase + diff_imag * cos_phase)
    imag = xi - yi + (diff_real * cos_phase - diff_imag * sin_phase)
    for stage in tl.static_range(4):
        real, imag = _irfft_radix2_stage(
            real, imag, ROWS, 1 << stage, 8 * B_PAD * (8 >> stage)
        )
    if B == 9:
        real, imag = _inverse_radix3(real, imag, 8, 4 * ROW_LANES)
        cos_phase, sin_phase = _phase(_angle(digit_low * digit_high, 9, 2, tl.float32))
        temp_real = tl.fma(-imag, sin_phase, real * cos_phase)
        imag = tl.fma(real, sin_phase, imag * cos_phase)
        real = temp_real
        real, imag = _inverse_radix3(real, imag, 8 * 4, ROW_LANES)
        b = digit_high + 3 * digit_low
    else:
        real, imag = _inverse_radix3(real, imag, 8, ROW_LANES)
    real, imag = _inverse_radix5(real, imag, 1, B_PAD * ROW_LANES)

    # Invert the input permutation with the CRT coefficients for 240 or 720.
    if B == 9:
        k = (225 * a + 640 * b + 576 * c) % 720
    else:
        k = (225 * a + 160 * b + 96 * c) % 240
    offsets = (row * N + 2 * k)[:, None] + pair[None, :]
    tl.store(output + offsets, tl.join(real, imag) * SCALE, valid[:, None])


@triton.jit
def _irfft_complex64_short_spectrum(
    inputs,
    output,
    batch,
    INPUT_LENGTH: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    SCALE: tl.constexpr,
):
    tiles: tl.constexpr = triton.cdiv(N, BLOCK)
    pid = tl.program_id(0)
    row = (pid // tiles).to(tl.int64)
    sample = (pid % tiles) * BLOCK + tl.arange(0, BLOCK)
    phase = _angle(sample, N, 2, tl.float32)
    cos_step, sin_step = _phase(phase)
    acc = tl.full((BLOCK,), 0, tl.float32) + tl.load(inputs + 2 * row)

    # Direct synthesis avoids transforming a mostly zero spectrum. Refresh
    # the phase every eight bins to bound error in the angle recurrence.
    for group in tl.static_range(triton.cdiv(INPUT_LENGTH - 1, 8)):
        cos_term, sin_term = _phase(phase * (1 + 8 * group))
        for j in tl.static_range(8):
            k = 1 + 8 * group + j
            if k < INPUT_LENGTH:
                src = inputs + 2 * (k * batch + row)
                real = tl.load(src)
                imag = tl.load(src + 1)
                acc = tl.fma(2.0 * real, cos_term, acc)
                acc = tl.fma(-2.0 * imag, sin_term, acc)
                next_cos = tl.fma(-sin_term, sin_step, cos_term * cos_step)
                sin_term = tl.fma(cos_term, sin_step, sin_term * cos_step)
                cos_term = next_cos
    tl.store(output + row * N + sample, acc * SCALE, sample < N)


def fft_irfft(self, n=None, dim=-1, norm=None):
    if (
        n not in (480, 1440)
        or self.ndim == 0
        or dim not in (-1, self.ndim - 1)
        or self.dtype != torch.complex64
        or self.layout != torch.strided
        or self.is_conj()
        or self.is_neg()
        or self.numel() == 0
        or (self.requires_grad and torch.is_grad_enabled())
        or norm not in (None, "backward", "forward", "ortho")
        or not self.movedim(-1, 0).is_contiguous()
    ):
        return generic_fft_irfft(self, n=n, dim=dim, norm=norm)

    width = self.shape[-1]
    batch = self.numel() // width
    scale = {"forward": 1.0, "ortho": n**-0.5}.get(norm, 1.0 / n)
    inputs = torch.view_as_real(self)
    output = torch.empty((*self.shape[:-1], n), device=self.device, dtype=torch.float32)
    with torch_device_fn.device(self.device):
        if width <= 24 and batch <= 128:
            block, warps = (128, 2) if batch < 64 else (256, 4)
            _irfft_complex64_short_spectrum[(batch * triton.cdiv(n, block),)](
                inputs, output, batch, width, n, block, scale, num_warps=warps
            )
        else:
            # The longer transform needs more registers per row.
            rows, warps = (4, 4) if n == 480 else (1, 1)
            _irfft_complex64_mixed_radix[(triton.cdiv(batch, rows),)](
                inputs, output, batch, width, n, rows, scale, num_warps=warps
            )
    return output
