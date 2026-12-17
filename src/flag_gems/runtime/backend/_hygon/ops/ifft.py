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

from flag_gems.ops.fft_1d import fft_ifft as generic_fft_ifft
from flag_gems.runtime import torch_device_fn


@triton.jit
def _ifft_butterfly(real, imag, ROWS: tl.constexpr, HALF: tl.constexpr):
    groups: tl.constexpr = 512 // (2 * HALF)
    real = tl.permute(tl.reshape(real, (ROWS, groups, 2, HALF)), (0, 1, 3, 2))
    imag = tl.permute(tl.reshape(imag, (ROWS, groups, 2, HALF)), (0, 1, 3, 2))
    even_real, odd_real = tl.split(real)
    even_imag, odd_imag = tl.split(imag)

    phase = tl.arange(0, HALF).to(tl.float32) * (3.141592653589793 / HALF)
    cos_phase = tl.cos(phase)[None, None, :]
    sin_phase = tl.sin(phase)[None, None, :]
    rotated_real = tl.fma(-odd_imag, sin_phase, odd_real * cos_phase)
    rotated_imag = tl.fma(odd_real, sin_phase, odd_imag * cos_phase)
    real = tl.join(even_real + rotated_real, even_real - rotated_real)
    imag = tl.join(even_imag + rotated_imag, even_imag - rotated_imag)
    real = tl.reshape(tl.permute(real, (0, 1, 3, 2)), (ROWS, 512))
    imag = tl.reshape(tl.permute(imag, (0, 1, 3, 2)), (ROWS, 512))
    return real, imag


@triton.jit
def _ifft_complex64_512(
    inputs,
    output,
    batch,
    INPUT_LENGTH: tl.constexpr,
    ROWS: tl.constexpr,
    FIRST_STAGE: tl.constexpr,
    SCALE: tl.constexpr,
):
    row = (tl.program_id(0) * ROWS + tl.arange(0, ROWS)).to(tl.int64)
    prefix = tl.arange(0, 512 >> FIRST_STAGE)
    reversed_low = ((prefix & 0x55) << 1) | ((prefix >> 1) & 0x55)
    reversed_low = ((reversed_low & 0x33) << 2) | ((reversed_low >> 2) & 0x33)
    reversed_low = ((reversed_low & 0x0F) << 4) | (reversed_low >> 4)
    index = ((reversed_low << 1) | (prefix >> 8)) >> FIRST_STAGE
    offsets = 2 * (row[:, None] * INPUT_LENGTH + index[None, :])
    valid_row = row[:, None] < batch
    valid = valid_row & (index[None, :] < INPUT_LENGTH)
    real = tl.load(inputs + offsets, valid, 0)
    imag = tl.load(inputs + offsets + 1, valid, 0)

    # A zero-padded input has only the first sample of each bit-reversed
    # group populated. The early butterflies therefore just broadcast it.
    if FIRST_STAGE > 0:
        tile: tl.constexpr = (ROWS, 512 >> FIRST_STAGE, 1 << FIRST_STAGE)
        real = tl.reshape(tl.broadcast_to(real[:, :, None], tile), (ROWS, 512))
        imag = tl.reshape(tl.broadcast_to(imag[:, :, None], tile), (ROWS, 512))
    for stage in tl.static_range(FIRST_STAGE, 9):
        real, imag = _ifft_butterfly(real, imag, ROWS, 1 << stage)

    pairs = tl.reshape(tl.join(real * SCALE, imag * SCALE), (ROWS, 1024))
    output_offsets = row[:, None] * 1024 + tl.arange(0, 1024)[None, :]
    tl.store(output + output_offsets, pairs, valid_row)


def fft_ifft(self, n=None, dim=-1, norm=None):
    if (
        self.ndim == 0
        or dim not in (-1, self.ndim - 1)
        or self.dtype != torch.complex64
        or not self.is_contiguous()
        or self.is_conj()
        or self.is_neg()
        or self.numel() == 0
        or (self.requires_grad and torch.is_grad_enabled())
    ):
        return generic_fft_ifft(self, n=n, dim=dim, norm=norm)

    length = self.shape[-1]
    if (length if n is None else n) != 512 or length > 512:
        return generic_fft_ifft(self, n=n, dim=dim, norm=norm)
    if norm not in (None, "backward", "forward", "ortho"):
        return generic_fft_ifft(self, n=n, dim=dim, norm=norm)

    batch = self.numel() // length
    # Small batches need more CTAs, while large batches benefit from row tiling.
    if batch <= 128:
        rows = 1
    elif batch <= 4096:
        rows = 2
    else:
        rows = 4
    first_stage = 9 - (length - 1).bit_length()
    scale = {"forward": 1.0, "ortho": 512**-0.5}.get(norm, 1.0 / 512)
    inputs = torch.view_as_real(self)
    pairs = torch.empty(
        (*self.shape[:-1], 512, 2), device=self.device, dtype=torch.float32
    )
    with torch_device_fn.device(self.device):
        _ifft_complex64_512[(triton.cdiv(batch, rows),)](
            inputs, pairs, batch, length, rows, first_stage, scale, num_warps=1
        )
    return torch.view_as_complex(pairs)
