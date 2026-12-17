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

from flag_gems.ops.fft_1d import fft_fft as generic_fft_fft
from flag_gems.runtime import torch_device_fn


@triton.jit
def _packed_fft_stage(real, imag, ROWS: tl.constexpr, HALF: tl.constexpr):
    groups: tl.constexpr = 256 // (2 * HALF)
    real = tl.permute(tl.reshape(real, (ROWS, groups, 2, HALF)), (0, 1, 3, 2))
    imag = tl.permute(tl.reshape(imag, (ROWS, groups, 2, HALF)), (0, 1, 3, 2))
    even_real, odd_real = tl.split(real)
    even_imag, odd_imag = tl.split(imag)

    phase = tl.arange(0, HALF).to(tl.float32) * (-3.141592653589793 / HALF)
    cos_phase = tl.cos(phase)[None, None, :]
    sin_phase = tl.sin(phase)[None, None, :]
    rotated_real = tl.fma(-odd_imag, sin_phase, odd_real * cos_phase)
    rotated_imag = tl.fma(odd_real, sin_phase, odd_imag * cos_phase)
    real = tl.join(even_real + rotated_real, even_real - rotated_real)
    imag = tl.join(even_imag + rotated_imag, even_imag - rotated_imag)
    real = tl.reshape(tl.permute(real, (0, 1, 3, 2)), (ROWS, 256))
    imag = tl.reshape(tl.permute(imag, (0, 1, 3, 2)), (ROWS, 256))
    return real, imag


@triton.jit
def _fft_fp32_512(
    x,
    output,
    batch,
    INPUT_LENGTH: tl.constexpr,
    ROWS: tl.constexpr,
    FIRST: tl.constexpr,
):
    row = (tl.program_id(0) * ROWS + tl.arange(0, ROWS)).to(tl.int64)
    lane = tl.arange(0, 256)
    prefix = tl.arange(0, 256 >> FIRST)
    reversed_lane = ((prefix & 0x55) << 1) | ((prefix >> 1) & 0x55)
    reversed_lane = ((reversed_lane & 0x33) << 2) | ((reversed_lane >> 2) & 0x33)
    reversed_lane = ((reversed_lane & 0x0F) << 4) | (reversed_lane >> 4)
    even = 2 * (reversed_lane >> FIRST)
    odd = even + 1
    offsets = row[:, None] * INPUT_LENGTH
    valid_row = row[:, None] < batch

    # Pack even and odd real samples as one complex input to a 256-point FFT.
    real = tl.load(
        x + offsets + even[None, :], valid_row & (even[None, :] < INPUT_LENGTH), 0
    )
    imag = tl.load(
        x + offsets + odd[None, :], valid_row & (odd[None, :] < INPUT_LENGTH), 0
    )
    if FIRST > 0:
        real = tl.reshape(
            tl.broadcast_to(real[:, :, None], (ROWS, 256 >> FIRST, 1 << FIRST)),
            (ROWS, 256),
        )
        imag = tl.reshape(
            tl.broadcast_to(imag[:, :, None], (ROWS, 256 >> FIRST, 1 << FIRST)),
            (ROWS, 256),
        )
    for stage in tl.static_range(FIRST, 8):
        real, imag = _packed_fft_stage(real, imag, ROWS, 1 << stage)

    # Recover the even and odd spectra, then combine them into all 512 bins.
    mirror = tl.broadcast_to(((-lane) & 255)[None, :], (ROWS, 256))
    mirror_real = tl.gather(real, mirror, axis=1)
    mirror_imag = tl.gather(imag, mirror, axis=1)
    even_real = (real + mirror_real) * 0.5
    even_imag = (imag - mirror_imag) * 0.5
    odd_real = (imag + mirror_imag) * 0.5
    odd_imag = (mirror_real - real) * 0.5
    phase = lane.to(tl.float32) * (-3.141592653589793 / 256)
    cos_phase = tl.cos(phase)[None, :]
    sin_phase = tl.sin(phase)[None, :]
    rotated_real = tl.fma(-odd_imag, sin_phase, odd_real * cos_phase)
    rotated_imag = tl.fma(odd_real, sin_phase, odd_imag * cos_phase)
    lower = tl.join(even_real + rotated_real, even_imag + rotated_imag)
    upper = tl.join(even_real - rotated_real, even_imag - rotated_imag)
    output_offsets = row[:, None] * 1024 + tl.arange(0, 512)[None, :]
    tl.store(output + output_offsets, tl.reshape(lower, (ROWS, 512)), valid_row)
    tl.store(output + output_offsets + 512, tl.reshape(upper, (ROWS, 512)), valid_row)


def fft_fft(self, n=None, dim=-1, norm=None):
    if (
        n != 512
        or self.ndim == 0
        or dim not in (-1, self.ndim - 1)
        or norm not in (None, "backward")
        or self.dtype != torch.float32
        or not self.is_contiguous()
        or not 0 < self.shape[-1] <= n
        or self.numel() == 0
        or self.is_neg()
        or (self.requires_grad and torch.is_grad_enabled())
    ):
        return generic_fft_fft(self, n=n, dim=dim, norm=norm)

    length = self.shape[-1]
    batch = self.numel() // length
    rows = 4
    # Bit-reversed zero padding leaves the early butterfly stages as copies.
    first_stage = 8 - (triton.cdiv(length, 2) - 1).bit_length()
    pairs = torch.empty((*self.shape[:-1], n, 2), device=self.device, dtype=self.dtype)
    with torch_device_fn.device(self.device):
        _fft_fp32_512[(triton.cdiv(batch, rows),)](
            self, pairs, batch, length, rows, first_stage, num_warps=1
        )
    return torch.view_as_complex(pairs)
