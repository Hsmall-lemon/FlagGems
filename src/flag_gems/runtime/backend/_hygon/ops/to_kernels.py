# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Packed round-to-nearest-even FP32 to BF16 conversion."""

import triton
import triton.language as tl

from flag_gems.utils import libentry


@triton.jit
def round_bf16_single(val_u32):
    rounded = val_u32 + 0x7FFF + ((val_u32 >> 16) & 1)
    bf16_bits = tl.where((val_u32 & 0x7FFFFFFF) > 0x7F800000, 0x7FC0, rounded >> 16)
    return bf16_bits.to(tl.uint16)


@triton.jit
def round_bf16_pair(value):
    lo = value.to(tl.uint32)
    hi = (value >> 32).to(tl.uint32)
    a = lo + 0x7FFF + ((lo >> 16) & 1)
    b = hi + 0x7FFF + ((hi >> 16) & 1)
    a = tl.where((lo & 0x7FFFFFFF) > 0x7F800000, 0x7FC0, a >> 16)
    b = tl.where((hi & 0x7FFFFFFF) > 0x7F800000, 0x7FC00000, b & 0xFFFF0000)
    return a | b


@libentry()
@triton.jit
def cast_fp32_bf16_packed(X, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    xp = X.to(tl.pointer_type(tl.uint64))
    yp = Y.to(tl.pointer_type(tl.uint32))
    pid = tl.program_id(0)
    offsets = pid * (BLOCK // 2) + tl.arange(0, BLOCK // 2)
    if N % BLOCK == 0:
        tl.store(yp + offsets, round_bf16_pair(tl.load(xp + offsets)))
    else:
        if pid < N // BLOCK:
            tl.store(yp + offsets, round_bf16_pair(tl.load(xp + offsets)))
        else:
            n_pairs: tl.constexpr = N // 2
            mask = offsets < n_pairs
            value = tl.load(xp + offsets, mask=mask, other=0)
            tl.store(yp + offsets, round_bf16_pair(value), mask=mask)
            if N % 2 != 0:
                last = N - 1
                x32 = X.to(tl.pointer_type(tl.uint32))
                y16 = Y.to(tl.pointer_type(tl.uint16))
                val = tl.load(x32 + last)
                tl.store(y16 + last, round_bf16_single(val))


@libentry()
@triton.jit
def cast_fp32_bf16_quad(X, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    xp = X.to(tl.pointer_type(tl.uint64))
    yp = Y.to(tl.pointer_type(tl.uint64))
    pid = tl.program_id(0)
    src = pid * (BLOCK // 2) + tl.arange(0, BLOCK // 2)
    dst = pid * (BLOCK // 4) + tl.arange(0, BLOCK // 4)
    if N % BLOCK == 0:
        words = round_bf16_pair(tl.load(xp + src))
        a, b = tl.split(tl.reshape(words, (BLOCK // 4, 2)))
        tl.store(yp + dst, a.to(tl.uint64) | (b.to(tl.uint64) << 32))
    else:
        if pid < N // BLOCK:
            words = round_bf16_pair(tl.load(xp + src))
            a, b = tl.split(tl.reshape(words, (BLOCK // 4, 2)))
            tl.store(yp + dst, a.to(tl.uint64) | (b.to(tl.uint64) << 32))
        else:
            n_pairs: tl.constexpr = N // 2
            yp32 = Y.to(tl.pointer_type(tl.uint32))
            mask = src < n_pairs
            value = tl.load(xp + src, mask=mask, other=0)
            tl.store(yp32 + src, round_bf16_pair(value), mask=mask)
            if N % 2 != 0:
                last = N - 1
                x32 = X.to(tl.pointer_type(tl.uint32))
                y16 = Y.to(tl.pointer_type(tl.uint16))
                val = tl.load(x32 + last)
                tl.store(y16 + last, round_bf16_single(val))
