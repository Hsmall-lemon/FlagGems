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

from flag_gems.ops.conv1d import conv1d as generic_conv1d
from flag_gems.ops.convolution import convolution as generic_convolution
from flag_gems.runtime import torch_device_fn


@triton.jit
def _depthwise_conv1d(
    x,
    w,
    y,
    CHANNELS: tl.constexpr,
    LENGTH: tl.constexpr,
    OUT_LENGTH: tl.constexpr,
    INPUT_STEP: tl.constexpr,
    WEIGHT_STEP: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_T: tl.constexpr,
    CHANNEL_MAJOR: tl.constexpr,
):
    c = tl.program_id(0) * BLOCK_C + tl.arange(0, BLOCK_C)
    t = tl.program_id(1) * BLOCK_T + tl.arange(0, BLOCK_T)
    if CHANNEL_MAJOR:
        c, t = c[:, None], t[None, :]
    else:
        c, t = c[None, :], t[:, None]
    keep = (c < CHANNELS) & (t < OUT_LENGTH)
    acc = tl.full(keep.shape, 0, tl.float32)
    for tap in tl.static_range(WIDTH):
        p = t + tap - (WIDTH - 1)
        v = tl.load(x + p * INPUT_STEP + c, keep & (p >= 0) & (p < LENGTH), other=0)
        a = tl.load(w + c * WEIGHT_STEP + tap, c < CHANNELS, other=0)
        acc = tl.fma(v, a, acc)
    tl.store(y + c * OUT_LENGTH + t, acc, keep)


@triton.jit
def _depthwise_conv1d_window4(
    x,
    w,
    y,
    C: tl.constexpr,
    L: tl.constexpr,
    O: tl.constexpr,
    XS: tl.constexpr,
    WS: tl.constexpr,
    K: tl.constexpr,
    BC: tl.constexpr,
    BT: tl.constexpr,
):
    channel = tl.program_id(0) * BC + tl.arange(0, BC)[:, None]
    time = (tl.program_id(1) * BT + tl.arange(0, BT)[None, :]) * 4
    valid = channel < C
    first = time - (K - 1)
    p = x + channel + first * XS
    x0 = tl.load(p, valid & (first >= 0) & (first < L), other=0)
    x1 = tl.load(p + XS, valid & (first + 1 >= 0) & (first + 1 < L), other=0)
    x2 = tl.load(p + 2 * XS, valid & (first + 2 >= 0) & (first + 2 < L), other=0)
    r0 = tl.full((BC, BT), 0, tl.float32)
    r1 = tl.full((BC, BT), 0, tl.float32)
    r2 = tl.full((BC, BT), 0, tl.float32)
    r3 = tl.full((BC, BT), 0, tl.float32)
    for tap in tl.static_range(K):
        q = first + tap + 3
        x3 = tl.load(x + channel + q * XS, valid & (q >= 0) & (q < L), other=0)
        v = tl.load(w + channel * WS + tap, valid, other=0)
        r0 = tl.fma(x0, v, r0)
        r1 = tl.fma(x1, v, r1)
        r2 = tl.fma(x2, v, r2)
        r3 = tl.fma(x3, v, r3)
        x0, x1, x2 = x1, x2, x3
    packed = tl.join(tl.join(r0, r2), tl.join(r1, r3)).reshape(BC, 4 * BT)
    t = tl.program_id(1) * BT * 4 + tl.arange(0, BT * 4)[None, :]
    tl.store(y + channel * O + t, packed, valid & (t < O))


def _number(value):
    if isinstance(value, (list, tuple)):
        return value[0] if len(value) == 1 else None
    return value


def _depthwise(input, weight, bias, stride, padding, dilation, groups):
    if (
        input.ndim != 3
        or weight.ndim != 3
        or input.device != weight.device
        or input.device.type not in ("cuda", "flagos")
        or input.dtype != torch.float32
        or weight.dtype != torch.float32
        or input.layout != torch.strided
        or weight.layout != torch.strided
        or input.is_neg()
        or weight.is_neg()
        or input.requires_grad
        or weight.requires_grad
        or bias is not None
        or stride != 1
        or dilation != 1
        or input.shape[0] != 1
        or input.stride(1) != 1
    ):
        return None

    channels, length = input.shape[1:]
    width = weight.shape[2]
    if (
        channels <= 0
        or length <= 0
        or input.stride(2) < channels
        or groups != channels
        or weight.shape[:2] != (channels, 1)
        or width not in (3, 7)
        or padding != width - 1
        or weight.stride(2) != 1
        or channels * (length + width - 1) >= 2**31
        or (length - 1) * input.stride(2) + channels >= 2**31
        or (channels - 1) * weight.stride(0) + width >= 2**31
    ):
        return None

    out_length = length + width - 1
    out = torch.empty((1, channels, out_length), dtype=input.dtype, device=input.device)
    if length == 2:
        bc, bt, warps, channel_major = (64, 8, 4, False)
    elif width == 3:
        bc, bt, warps, channel_major = (32, 32, 4, True)
    else:
        bc, bt, warps, channel_major = (64, 8, 4, False)
    with torch_device_fn.device(input.device):
        if (width == 7 and length >= 32) or (width == 3 and length >= 64):
            _depthwise_conv1d_window4[
                (triton.cdiv(channels, 64), triton.cdiv(out_length, 16))
            ](
                input,
                weight,
                out,
                channels,
                length,
                out_length,
                input.stride(2),
                weight.stride(0),
                width,
                64,
                4,
                num_warps=4,
            )
            return out
        _depthwise_conv1d[(triton.cdiv(channels, bc), triton.cdiv(out_length, bt))](
            input,
            weight,
            out,
            channels,
            length,
            out_length,
            input.stride(2),
            weight.stride(0),
            width,
            bc,
            bt,
            channel_major,
            num_warps=warps,
        )
    return out


def conv1d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    result = _depthwise(
        input,
        weight,
        bias,
        _number(stride),
        _number(padding),
        _number(dilation),
        groups,
    )
    if result is not None:
        return result
    return generic_conv1d(input, weight, bias, stride, padding, dilation, groups)


def convolution(
    input, weight, bias, stride, padding, dilation, transposed, output_padding, groups
):
    if not transposed and _number(output_padding) == 0:
        result = _depthwise(
            input,
            weight,
            bias,
            _number(stride),
            _number(padding),
            _number(dilation),
            groups,
        )
        if result is not None:
            return result
    return generic_convolution(
        input,
        weight,
        bias,
        stride,
        padding,
        dilation,
        transposed,
        output_padding,
        groups,
    )
