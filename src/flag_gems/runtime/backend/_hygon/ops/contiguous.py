# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tiled FP32 layout conversions on Hygon."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from flag_gems.ops.copy import copy_
from flag_gems.runtime import torch_device_fn


@triton.jit
def _copy_swapped_rows(
    src,
    dst,
    CHANNELS: tl.constexpr,
    HEIGHT: tl.constexpr,
    WIDTH: tl.constexpr,
    STEP: tl.constexpr,
    BLOCK_WIDTH: tl.constexpr,
):
    rows: tl.constexpr = 4
    row = tl.program_id(0) * rows + tl.arange(0, rows)
    lane = tl.arange(0, BLOCK_WIDTH)
    channel = row % CHANNELS
    height = row // CHANNELS
    mask = (row[:, None] < CHANNELS * HEIGHT) & (lane[None, :] < WIDTH)
    src_offset = (row[:, None] * WIDTH + lane[None, :]) * STEP
    dst_offset = (channel * HEIGHT + height)[:, None] * WIDTH + lane[None, :]
    values = tl.load(src + src_offset, mask, other=0)
    tl.store(dst + dst_offset, values, mask)


@triton.jit
def _transpose_interleaved_pairs(
    src,
    dst,
    CHANNELS: tl.constexpr,
    HEIGHT: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # Both layouts keep each FP32 pair together.
    src_pairs = tl.cast(src, tl.pointer_type(tl.int64))
    dst_pairs = tl.cast(dst, tl.pointer_type(tl.int64))
    height = tl.program_id(0) * BLOCK_H + tl.arange(0, BLOCK_H)
    width = tl.program_id(1) * BLOCK_W + tl.arange(0, BLOCK_W)
    channel = tl.program_id(2)
    src_offset = (width[:, None] * CHANNELS + channel) * HEIGHT + height[None, :]
    values = tl.load(
        src_pairs + src_offset,
        (width[:, None] < WIDTH) & (height[None, :] < HEIGHT),
        other=0,
    )
    dst_offset = (channel * HEIGHT + height[:, None]) * WIDTH + width[None, :]
    tl.store(
        dst_pairs + dst_offset,
        tl.trans(values),
        (height[:, None] < HEIGHT) & (width[None, :] < WIDTH),
    )


@triton.jit
def _flat_contiguous_copy(
    src,
    dst,
    HEIGHT: tl.constexpr,
    WIDTH: tl.constexpr,
    SIZE: tl.constexpr,
    CS: tl.constexpr,
    HS: tl.constexpr,
    WS: tl.constexpr,
    PAIRS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    if PAIRS:
        src = tl.cast(src, tl.pointer_type(tl.int64))
        dst = tl.cast(dst, tl.pointer_type(tl.int64))
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    width = idx % WIDTH
    row = idx // WIDTH
    height = row % HEIGHT
    channel = row // HEIGHT
    value = tl.load(src + channel * CS + height * HS + width * WS, idx < SIZE, other=0)
    tl.store(dst + idx, value, idx < SIZE)


@triton.jit
def _transpose_fp32_planes(
    src,
    dst,
    HEIGHT: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    h = tl.program_id(0) * BLOCK_H + tl.arange(0, BLOCK_H)
    w = tl.program_id(1) * BLOCK_W + tl.arange(0, BLOCK_W)
    c = tl.program_id(2)
    mask = (h[:, None] < HEIGHT) & (w[None, :] < WIDTH)
    src_offset = ((c * WIDTH + w[None, :]) * HEIGHT + h[:, None]) * 2
    dst_offset = (c * HEIGHT + h[:, None]) * WIDTH + w[None, :]
    values = tl.load(src + src_offset, mask, other=0)
    tl.store(dst + dst_offset, values, mask)


@triton.jit
def _copy_narrow_swapped_rows_paired(
    src,
    dst,
    CHANNELS: tl.constexpr,
    HEIGHT: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    size: tl.constexpr = CHANNELS * HEIGHT * WIDTH
    start = tl.program_id(0) * BLOCK
    pair = start + tl.arange(0, BLOCK)
    lane = 2 * start + tl.arange(0, 2 * BLOCK)

    src_row = (2 * pair) // WIDTH
    at_row_end = 2 * pair - src_row * WIDTH == WIDTH - 1
    h = src_row // CHANNELS
    c = src_row - h * CHANNELS
    valid = pair < size // 2

    # Across a physical row boundary, fetch the next logical output row's head.
    next_src = tl.where(
        h + 1 == HEIGHT, (c + 1) * WIDTH, ((h + 1) * CHANNELS + c) * WIDTH
    )
    next_value = tl.load(src + 2 * next_src, valid & at_row_end, other=0)
    # Each 64-bit input word holds a selected FP32 value in its low half.
    # The final scalar may have no padding after it in the underlying storage.
    words = tl.load(
        tl.cast(src, tl.pointer_type(tl.uint64)) + lane,
        lane < size - 1,
        other=0,
        cache_modifier=".cg",
    )
    low, high = tl.split(tl.reshape(words.to(tl.uint32), (BLOCK, 2)))
    high = tl.where(at_row_end, next_value.to(tl.uint32, bitcast=True), high)
    packed = (high.to(tl.uint64) << 32) | low.to(tl.uint64)

    # Odd channel and height counts preserve row-start parity after transposing.
    dst_pair = pair + (c * ((HEIGHT - 1) // 2) - h * ((CHANNELS - 1) // 2)) * WIDTH
    tl.store(
        tl.cast(dst, tl.pointer_type(tl.uint64)) + dst_pair,
        packed,
        valid,
        cache_modifier=".cs",
    )
    if start + BLOCK >= size // 2:
        tl.store(dst + size - 1, tl.load(src + 2 * (size - 1)))


@triton.jit
def _copy_narrow_swapped_rows(
    src,
    dst,
    CHANNELS: tl.constexpr,
    HEIGHT: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_WIDTH: tl.constexpr,
):
    block = tl.program_id(0)
    row = tl.arange(0, BLOCK_ROWS)
    if BLOCK_WIDTH <= 64:
        channel = block * BLOCK_ROWS + row
        height = tl.program_id(1)
        valid = channel[:, None] < CHANNELS
        src_row = (height * CHANNELS + channel)[:, None] * WIDTH
        dst_row = (channel * HEIGHT + height)[:, None] * WIDTH
        lane = tl.arange(0, BLOCK_WIDTH * 2)[None, :]
        src_offset = 2 * src_row + lane
        values = tl.load(
            src + src_offset,
            valid
            & (lane < 2 * WIDTH)
            & (src_offset < 2 * CHANNELS * HEIGHT * WIDTH - 1),
            other=0,
        )
        # The final pair may only have its even FP32 value allocated.
        even, _ = tl.split(tl.reshape(values, (BLOCK_ROWS, BLOCK_WIDTH, 2)))
        col = tl.arange(0, BLOCK_WIDTH)[None, :]
        tl.store(dst + dst_row + col, even, valid & (col < WIDTH))
    else:
        height_blocks: tl.constexpr = (HEIGHT + BLOCK_ROWS - 1) // BLOCK_ROWS
        first_height = (block % height_blocks) * BLOCK_ROWS
        first_channel = (block // height_blocks) * 2
        col = tl.arange(0, BLOCK_WIDTH)[None, :]
        valid = (row[:, None] < HEIGHT - first_height) & (col < WIDTH)

        src_base = src + (first_height * CHANNELS + first_channel) * (2 * WIDTH)
        dst_base = dst + (first_channel * HEIGHT + first_height) * WIDTH
        src_offset = row[:, None] * (CHANNELS * 2 * WIDTH) + 2 * col
        dst_offset = row[:, None] * WIDTH + col

        # Load both row tiles before storing so their reads can overlap.
        tiles = ()
        for plane in tl.static_range(2):
            mask = valid & (plane < CHANNELS - first_channel)
            values = tl.load(src_base + src_offset + plane * (2 * WIDTH), mask, other=0)
            tiles += ((mask, values),)

        for plane in tl.static_range(2):
            mask, values = tiles[plane]
            tl.store(
                dst_base + dst_offset + plane * (HEIGHT * WIDTH),
                values,
                mask,
                cache_modifier=".cs",
            )


class _CopyPlan(NamedTuple):
    kind: str
    shape: tuple[int, int, int]
    stride: tuple[int, int, int]
    pairs: bool = False


def _contiguous_layout(inp):
    if (
        inp.device.type not in ("cuda", "flagos")
        or inp.layout != torch.strided
        or inp.dtype != torch.float32
        or inp.is_conj()
        or inp.is_neg()
        or not 0 < inp.numel() < 2**30
    ):
        return None

    small = inp.numel() < 2**17
    dims = [
        (size, stride) for size, stride in zip(inp.shape, inp.stride()) if size != 1
    ]
    if len(dims) == 4 and dims[-1] == (2, 1):
        (channels, cs), (height, hs), (width, ws), _ = dims
        if (cs, hs, ws) == (
            2 * height,
            2,
            2 * channels * height,
        ) and inp.data_ptr() % 8 == 0:
            shape = (channels, height, width)
            strides = (cs // 2, hs // 2, ws // 2)
            if small:
                return _CopyPlan("flat", shape, strides, pairs=True)
            if 64 <= height <= 1024 and 16 <= width <= 1024 and channels <= 65535:
                return _CopyPlan("pairs", shape, strides, pairs=True)
        if ws == 2:
            dims = dims[:2] + [(width * 2, 1)]

    if len(dims) != 3:
        return None
    (channels, cs), (height, hs), (width, ws) = dims
    shape = (channels, height, width)
    strides = (cs, hs, ws)
    if ws in (1, 2) and cs == width * ws and hs == channels * cs:
        if small:
            return _CopyPlan("flat", shape, strides)
        if 128 <= width <= 512 and (width % 16 == 0 or inp.numel() <= 2**22):
            return _CopyPlan("rows", shape, strides)
        if ws == 2 and 32 <= width < 128 and max(channels, height) <= 65535:
            if (
                width > 64
                and all(dim % 2 for dim in shape)
                and inp.data_ptr() % 16 == 0
            ):
                return _CopyPlan("paired_rows", shape, strides)
            return _CopyPlan("narrow_rows", shape, strides)

    if (
        strides == (2 * height * width, 2, 2 * height)
        and height <= 128
        and width <= 128
    ):
        if small:
            return _CopyPlan("flat", shape, strides)
        if channels <= 65535:
            return _CopyPlan("planes", shape, strides)
    return None


class _ContiguousCopy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, memory_format, layout):
        out = torch.empty_like(inp, memory_format=memory_format)
        if layout is None:
            return copy_(out, inp)

        kind, (channels, height, width), strides, pairs = layout
        with torch_device_fn.device(inp.device):
            if kind == "flat":
                size = channels * height * width
                block, warps = (32, 1) if size < 4096 else (256, 2)
                _flat_contiguous_copy[(triton.cdiv(size, block),)](
                    inp,
                    out,
                    height,
                    width,
                    size,
                    *strides,
                    pairs,
                    block,
                    num_warps=warps,
                )
            elif kind == "pairs":
                block_h, block_w = 64, 16
                grid = (
                    triton.cdiv(height, block_h),
                    triton.cdiv(width, block_w),
                    channels,
                )
                _transpose_interleaved_pairs[grid](
                    inp, out, channels, height, width, block_h, block_w, num_warps=4
                )
            elif kind == "planes":
                block_h, block_w, warps = (8, 64, 1) if width <= 64 else (32, 32, 4)
                grid = (
                    triton.cdiv(height, block_h),
                    triton.cdiv(width, block_w),
                    channels,
                )
                _transpose_fp32_planes[grid](
                    inp, out, height, width, block_h, block_w, num_warps=warps
                )
            elif kind == "paired_rows":
                pairs = channels * height * width // 2
                _copy_narrow_swapped_rows_paired[(triton.cdiv(pairs, 512),)](
                    inp, out, channels, height, width, 512, num_warps=4
                )
            elif kind == "narrow_rows":
                if width <= 64:
                    block_rows = 8
                    grid = (triton.cdiv(channels, block_rows), height)
                else:
                    block_rows = 4
                    grid = (triton.cdiv(height, block_rows) * triton.cdiv(channels, 2),)
                _copy_narrow_swapped_rows[grid](
                    inp,
                    out,
                    channels,
                    height,
                    width,
                    block_rows,
                    triton.next_power_of_2(width),
                    num_warps=1,
                )
            else:
                grid = (triton.cdiv(channels * height, 4),)
                warps = 1 if strides[-1] == 1 and inp.numel() <= 2**22 else 4
                _copy_swapped_rows[grid](
                    inp,
                    out,
                    channels,
                    height,
                    width,
                    strides[-1],
                    triton.next_power_of_2(width),
                    num_warps=warps,
                )
        return out

    @staticmethod
    def backward(ctx, grad):
        return grad, None, None


def contiguous(inp, memory_format=torch.contiguous_format):
    if inp.is_contiguous(memory_format=memory_format):
        return inp
    if memory_format == torch.preserve_format:
        raise RuntimeError(
            "preserve memory format is unsupported by the contiguous operator"
        )
    if inp.is_meta or hasattr(inp, "fake_mode"):
        return torch.empty_like(inp, memory_format=memory_format)
    layout = (
        _contiguous_layout(inp) if memory_format == torch.contiguous_format else None
    )
    return _ContiguousCopy.apply(inp, memory_format, layout)
