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

import logging
import math
from typing import Optional

import torch
import triton
import triton.language as tl

from flag_gems.ops.copy import copy_ as default_copy_
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_current_device = getattr(torch_device_fn, "current_device", None)
_FLOAT8_E8M0FNU = getattr(torch, "float8_e8m0fnu", None)
_NARROW_INT_DTYPES = (torch.int8, torch.uint8, torch.int16)
_FLAT_MAX_ELEMS = 2**31 - 1 - 4096
# Empirically validated on Hygon BW1100: row-per-program copy requires R >= 1024
# to avoid under-utilized blocks on short inner runs.
_MIN_ROW_COPY_RUN = 1024
_MIN_TRANSPOSE_ELEMS = 65536


@libentry()
@triton.jit
def _flat_cast_peeled_kernel(
    src_ptr,
    dst_ptr,
    n_elements,
    n_full_blocks,
    BLOCK_SIZE: tl.constexpr,
    TO_BOOL: tl.constexpr,
):
    """1D flat copy/cast with unmasked 128-bit main body and peeled tail block.

    Splitting full blocks from the single tail block prevents FlagTree/Triton
    from downgrading masked loads/stores to scalar instructions when n_elements
    is not divisible by 4/8.
    """
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    if pid < n_full_blocks:
        offsets = base + tl.arange(0, BLOCK_SIZE)
        tl.multiple_of(offsets, 8)
        val = tl.load(src_ptr + offsets)
        if TO_BOOL:
            val = val != 0
        tl.store(dst_ptr + offsets, val)
    else:
        offsets = base + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        val = tl.load(src_ptr + offsets, mask=mask)
        if TO_BOOL:
            val = val != 0
        tl.store(dst_ptr + offsets, val, mask=mask)


@libentry()
@triton.jit
def _fp32_to_bf16_vec_kernel(
    src_u32_ptr,
    dst_u32_ptr,
    n_pairs,
    n_full_blocks,
    BLOCK_PAIRS: tl.constexpr,
):
    """Vectorized paired FP32 -> BF16 cast with IEEE RNE rounding.

    Loads contiguous 2*BLOCK_PAIRS uint32 words, splits even/odd lanes,
    applies integer RNE rounding (preserving quiet NaNs), and writes packed
    32-bit pairs to eliminate 16-bit store pressure on mid-sized tensors.
    """
    pid = tl.program_id(0)
    base = pid * BLOCK_PAIRS
    if pid < n_full_blocks:
        offs2 = base * 2 + tl.arange(0, BLOCK_PAIRS * 2)
        tl.multiple_of(offs2, 8)
        raw = tl.load(src_u32_ptr + offs2)
        b0, b1 = tl.split(tl.reshape(raw, (BLOCK_PAIRS, 2)))
        r0 = 0x7FFF + ((b0 >> 16) & 1)
        r1 = 0x7FFF + ((b1 >> 16) & 1)
        q0 = tl.where((b0 & 0x7FFFFFFF) > 0x7F800000, (b0 >> 16) | 0x0040, (b0 + r0) >> 16)
        q1 = tl.where((b1 & 0x7FFFFFFF) > 0x7F800000, (b1 >> 16) | 0x0040, (b1 + r1) >> 16)
        packed = (q0 & 0xFFFF) | ((q1 & 0xFFFF) << 16)
        p = base + tl.arange(0, BLOCK_PAIRS)
        tl.multiple_of(p, 4)
        tl.store(dst_u32_ptr + p, packed)
    else:
        offs2 = base * 2 + tl.arange(0, BLOCK_PAIRS * 2)
        mask2 = offs2 < (n_pairs * 2)
        raw = tl.load(src_u32_ptr + offs2, mask=mask2, other=0)
        b0, b1 = tl.split(tl.reshape(raw, (BLOCK_PAIRS, 2)))
        r0 = 0x7FFF + ((b0 >> 16) & 1)
        r1 = 0x7FFF + ((b1 >> 16) & 1)
        q0 = tl.where((b0 & 0x7FFFFFFF) > 0x7F800000, (b0 >> 16) | 0x0040, (b0 + r0) >> 16)
        q1 = tl.where((b1 & 0x7FFFFFFF) > 0x7F800000, (b1 >> 16) | 0x0040, (b1 + r1) >> 16)
        packed = (q0 & 0xFFFF) | ((q1 & 0xFFFF) << 16)
        p = base + tl.arange(0, BLOCK_PAIRS)
        tl.store(dst_u32_ptr + p, packed, mask=(p < n_pairs))


@libentry()
@triton.jit
def _row_copy_1d_kernel(
    src_ptr,
    dst_ptr,
    row_stride,
    R,
    BLOCK_R: tl.constexpr,
    TO_BOOL: tl.constexpr,
):
    pid = tl.program_id(0)
    in_base = pid.to(tl.int64) * row_stride
    out_base = pid.to(tl.int64) * R
    n_full = R // BLOCK_R
    for bi in range(0, n_full):
        cols = bi * BLOCK_R + tl.arange(0, BLOCK_R)
        val = tl.load(src_ptr + in_base + cols)
        if TO_BOOL:
            val = val != 0
        tl.store(dst_ptr + out_base + cols, val)
    rem_start = n_full * BLOCK_R
    if rem_start < R:
        cols = rem_start + tl.arange(0, BLOCK_R)
        mask = cols < R
        val = tl.load(src_ptr + in_base + cols, mask=mask)
        if TO_BOOL:
            val = val != 0
        tl.store(dst_ptr + out_base + cols, val, mask=mask)


@libentry()
@triton.jit
def _row_copy_nd_kernel(
    src_ptr,
    dst_ptr,
    R,
    s0,
    t0,
    s1,
    t1,
    s2,
    t2,
    NDIM_OUTER: tl.constexpr,
    BLOCK_R: tl.constexpr,
    TO_BOOL: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    rem = pid
    in_base = tl.zeros((), dtype=tl.int64)
    if NDIM_OUTER >= 3:
        idx2 = rem % s2
        rem = rem // s2
        in_base += idx2 * t2
    if NDIM_OUTER >= 2:
        idx1 = rem % s1
        rem = rem // s1
        in_base += idx1 * t1
    in_base += rem * t0

    out_base = pid * R
    n_full = R // BLOCK_R
    for bi in range(0, n_full):
        cols = bi * BLOCK_R + tl.arange(0, BLOCK_R)
        val = tl.load(src_ptr + in_base + cols)
        if TO_BOOL:
            val = val != 0
        tl.store(dst_ptr + out_base + cols, val)
    rem_start = n_full * BLOCK_R
    if rem_start < R:
        cols = rem_start + tl.arange(0, BLOCK_R)
        mask = cols < R
        val = tl.load(src_ptr + in_base + cols, mask=mask)
        if TO_BOOL:
            val = val != 0
        tl.store(dst_ptr + out_base + cols, val, mask=mask)


@libentry()
@triton.jit
def _transpose_2d_lds_kernel(
    src_ptr,
    dst_ptr,
    B,
    M,
    N,
    stride_b,
    stride_m,
    stride_n,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    TO_BOOL: tl.constexpr,
):
    """2D / batched-2D coalesced LDS transpose copy for S > 1 layouts."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * TILE_M + tl.arange(0, TILE_M)
    offs_n = pid_n * TILE_N + tl.arange(0, TILE_N)

    src_ptrs = (
        src_ptr
        + pid_b.to(tl.int64) * stride_b
        + offs_n[:, None].to(tl.int64) * stride_n
        + offs_m[None, :].to(tl.int64) * stride_m
    )
    mask_in = (offs_n[:, None] < N) & (offs_m[None, :] < M)
    tile = tl.load(src_ptrs, mask=mask_in)
    if TO_BOOL:
        tile = tile != 0
    tile_t = tl.trans(tile)

    dst_ptrs = (
        dst_ptr
        + pid_b.to(tl.int64) * (M * N)
        + offs_m[:, None].to(tl.int64) * N
        + offs_n[None, :].to(tl.int64)
    )
    mask_out = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(dst_ptrs, tile_t, mask=mask_out)


def _merge_contiguous(sizes, strides):
    dims = [(sz, st) for sz, st in zip(sizes, strides) if sz != 1]
    if not dims:
        return [1], [1]
    merged_s = []
    merged_t = []
    for sz, st in reversed(dims):
        if merged_s and st == merged_t[-1] * merged_s[-1]:
            merged_s[-1] *= sz
        else:
            merged_s.append(sz)
            merged_t.append(st)
    merged_s.reverse()
    merged_t.reverse()
    return merged_s, merged_t


def _pick_tier_block_warps(n_elements: int, elem_bytes: int):
    total_bytes = n_elements * elem_bytes
    if total_bytes < 64 * 1024:
        return 512, 4
    if total_bytes < 16 * 1024 * 1024:
        return 2048, 4
    return 4096, 8


def _can_use_fast_hygon(dst: torch.Tensor, src: torch.Tensor) -> bool:
    if not isinstance(src, torch.Tensor):
        return False
    if dst._is_zerotensor() or src._is_zerotensor():
        return False
    if torch._C._is_alias_of(dst, src):
        return False
    if dst.layout != torch.strided or src.layout != torch.strided:
        return False
    if dst.device != src.device or dst.device.type not in ("cuda", "flagos"):
        return False
    if src.is_neg() or dst.is_neg() or src.is_conj() or dst.is_conj():
        return False
    if dst.is_quantized or src.is_quantized:
        return False
    if src.is_complex() or dst.is_complex():
        return False
    if _FLOAT8_E8M0FNU is not None and (
        src.dtype == _FLOAT8_E8M0FNU or dst.dtype == _FLOAT8_E8M0FNU
    ):
        return False
    # Float -> narrow int requires PyTorch int32-intermediate saturation semantics.
    if src.dtype.is_floating_point and dst.dtype in _NARROW_INT_DTYPES:
        return False
    if src.shape != dst.shape or not dst.is_contiguous():
        return False
    n = dst.numel()
    if n == 0 or n > _FLAT_MAX_ELEMS:
        return False
    return True


def _launch_on_device(device_index, fn):
    if (
        _current_device is None
        or device_index is None
        or _current_device() == device_index
    ):
        fn()
    else:
        with torch_device_fn.device(device_index):
            fn()


def copy(
    template: torch.Tensor, src: torch.Tensor, *, non_blocking: Optional[bool] = False
):
    logger.debug("GEMS_HYGON COPY (functional)")
    out = torch.empty_strided(
        template.size(), template.stride(), dtype=template.dtype, device=template.device
    )
    copy_(out, src, non_blocking=bool(non_blocking))
    return out


def copy_(dst: torch.Tensor, src: torch.Tensor, non_blocking: bool = False):
    if not _can_use_fast_hygon(dst, src):
        return default_copy_(dst, src, non_blocking=non_blocking)

    logger.debug("GEMS_HYGON COPY_")
    n = dst.numel()
    to_bool = dst.dtype == torch.bool and src.dtype != torch.bool
    elem_bytes = src.element_size() + dst.element_size()
    device_index = dst.device.index

    merged_s, merged_t = _merge_contiguous(list(src.shape), list(src.stride()))
    R = merged_s[-1]
    S = merged_t[-1]
    outer_s = merged_s[:-1]
    outer_t = merged_t[:-1]

    # 1. Contiguous fast path (also handles leading/trailing size-1 dims)
    if src.is_contiguous() or (not outer_s and S == 1):
        flat_src = src.reshape(-1)
        flat_dst = dst.reshape(-1)
        # Paired vectorized FP32 -> BF16 cast for mid-sized even tensors
        if (
            src.dtype == torch.float32
            and dst.dtype == torch.bfloat16
            and 200_000 <= n <= 4_000_000
            and n % 2 == 0
            and flat_src.data_ptr() % 4 == 0
            and flat_dst.data_ptr() % 4 == 0
        ):
            n_pairs = n // 2
            bp, pw = (512, 2) if n <= 512_000 else (1024, 4)
            n_full_blocks = n_pairs // bp
            grid = (triton.cdiv(n_pairs, bp),)
            _launch_on_device(
                device_index,
                lambda: _fp32_to_bf16_vec_kernel[grid](
                    flat_src.view(torch.uint32),
                    flat_dst.view(torch.uint32),
                    n_pairs,
                    n_full_blocks,
                    BLOCK_PAIRS=bp,
                    num_warps=pw,
                    num_stages=1,
                ),
            )
            return dst

        block, warps = _pick_tier_block_warps(n, elem_bytes)
        extra_kwargs = {}
        # Tail-straggler reduction for mid-sized INT64->FP32 and ~1MB FP32->BF16
        if (
            src.dtype == torch.int64
            and dst.dtype == torch.float32
            and 4_096 <= n <= 4_000_000
        ) or (
            src.dtype == torch.float32
            and dst.dtype == torch.bfloat16
            and 65_536 <= n < 200_000
        ):
            block, warps = 1024, 4
            extra_kwargs = {"num_stages": 1, "allow_flush_denorm": False}
        # Reinterpret same-dtype 4-byte-aligned tensors as int32 for wider traffic
        if (
            src.dtype == dst.dtype
            and src.element_size() < 4
            and (n * src.element_size()) % 4 == 0
            and (src.storage_offset() * src.element_size()) % 4 == 0
            and (dst.storage_offset() * dst.element_size()) % 4 == 0
            and flat_src.data_ptr() % 4 == 0
            and flat_dst.data_ptr() % 4 == 0
        ):
            flat_src = flat_src.view(torch.int32)
            flat_dst = flat_dst.view(torch.int32)
            n_launch = flat_src.numel()
            block, warps = _pick_tier_block_warps(n_launch, 8)
            to_bool = False
        else:
            n_launch = n

        n_full_blocks = n_launch // block
        grid = (triton.cdiv(n_launch, block),)
        _launch_on_device(
            device_index,
            lambda: _flat_cast_peeled_kernel[grid](
                flat_src,
                flat_dst,
                n_launch,
                n_full_blocks,
                BLOCK_SIZE=block,
                TO_BOOL=to_bool,
                num_warps=warps,
                **extra_kwargs,
            ),
        )
        return dst

    # 2. Inner-contiguous (S == 1) row copy with R >= 1024 guard
    if S == 1 and R >= _MIN_ROW_COPY_RUN and 1 <= len(outer_s) <= 3:
        n_rows = math.prod(outer_s)
        block_r = min(triton.next_power_of_2(R), 4096)
        row_warps = 4 if block_r <= 2048 else 8
        flat_dst = dst.reshape(-1)
        if len(outer_s) == 1:
            _launch_on_device(
                device_index,
                lambda: _row_copy_1d_kernel[(n_rows,)](
                    src,
                    flat_dst,
                    outer_t[0],
                    R,
                    BLOCK_R=block_r,
                    TO_BOOL=to_bool,
                    num_warps=row_warps,
                ),
            )
            return dst
        s0, t0 = outer_s[0], outer_t[0]
        s1 = outer_s[1] if len(outer_s) >= 2 else 1
        t1 = outer_t[1] if len(outer_s) >= 2 else 0
        s2 = outer_s[2] if len(outer_s) >= 3 else 1
        t2 = outer_t[2] if len(outer_s) >= 3 else 0
        _launch_on_device(
            device_index,
            lambda: _row_copy_nd_kernel[(n_rows,)](
                src,
                flat_dst,
                R,
                s0,
                t0,
                s1,
                t1,
                s2,
                t2,
                NDIM_OUTER=len(outer_s),
                BLOCK_R=block_r,
                TO_BOOL=to_bool,
                num_warps=row_warps,
            ),
        )
        return dst

    # 3. 2D / Batched-2D coalesced LDS transpose copy for S > 1 layouts
    if S > 1 and n >= _MIN_TRANSPOSE_ELEMS:
        flat_dst = dst.reshape(-1)
        if len(merged_s) == 2 and merged_t[0] == 1:
            M, N = merged_s[0], merged_s[1]
            grid = (triton.cdiv(M, 32), triton.cdiv(N, 32), 1)
            _launch_on_device(
                device_index,
                lambda: _transpose_2d_lds_kernel[grid](
                    src,
                    flat_dst,
                    1,
                    M,
                    N,
                    0,
                    1,
                    merged_t[1],
                    TILE_M=32,
                    TILE_N=32,
                    TO_BOOL=to_bool,
                    num_warps=4,
                ),
            )
            return dst
        if len(merged_s) == 3 and merged_t[1] == 1:
            B, M, N = merged_s[0], merged_s[1], merged_s[2]
            grid = (triton.cdiv(M, 32), triton.cdiv(N, 32), B)
            _launch_on_device(
                device_index,
                lambda: _transpose_2d_lds_kernel[grid](
                    src,
                    flat_dst,
                    B,
                    M,
                    N,
                    merged_t[0],
                    1,
                    merged_t[2],
                    TILE_M=32,
                    TILE_N=32,
                    TO_BOOL=to_bool,
                    num_warps=4,
                ),
            )
            return dst

    return default_copy_(dst, src, non_blocking=non_blocking)
