# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Flat vector loads for contiguous add, retaining generic broadcasting."""

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.ops.add import add as _generic_add
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.arithmetic_contracts import (
    normalize_binary_devices,
    validate_alpha,
)
from flag_gems.utils.shape_utils import broadcast

from ..arch import get_hygon_arch
from .mul_general import _needs_int64, _simplify_layout

logger = logging.getLogger(__name__)


@triton.jit
def _transposed_add(
    A,
    B,
    O,
    M: tl.constexpr,
    N: tl.constexpr,
    AS: tl.constexpr,
    AM: tl.constexpr,
    AN: tl.constexpr,
    BS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    ALPHA: tl.constexpr,
    TILE: tl.constexpr,
):
    batch = tl.program_id(2)
    m = tl.program_id(0) * TILE + tl.arange(0, TILE)
    n = tl.program_id(1) * TILE + tl.arange(0, TILE)
    valid = (m[:, None] < M) & (n[None, :] < N)
    a = tl.load(A + batch * AS + m[:, None] * AM + n[None, :] * AN, valid, other=0)
    b = tl.load(B + batch * BS + m[:, None] * BM + n[None, :] * BN, valid, other=0)
    dtype: tl.constexpr = O.dtype.element_ty
    compute: tl.constexpr = (
        tl.float32 if (dtype == tl.float16 or dtype == tl.bfloat16) else dtype
    )
    tl.store(
        O + batch * M * N + m[:, None] * N + n[None, :],
        a.to(compute) + b.to(compute) * ALPHA,
        valid,
    )


@triton.jit
def _strided_add(
    A,
    B,
    O,
    SIZE: tl.constexpr,
    SHAPE: tl.constexpr,
    AS: tl.constexpr,
    BS: tl.constexpr,
    ALPHA: tl.constexpr,
    BLOCK: tl.constexpr,
    INT64: tl.constexpr = True,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    cur = i
    itype: tl.constexpr = tl.int64 if INT64 else tl.int32
    ao = tl.full((BLOCK,), 0, itype)
    bo = tl.full((BLOCK,), 0, itype)
    for d in tl.static_range(len(SHAPE) - 1, -1, -1):
        coord = cur if d == 0 else cur % SHAPE[d]
        if AS[d] != 0:
            ao += coord.to(itype) * AS[d]
        if BS[d] != 0:
            bo += coord.to(itype) * BS[d]
        if d != 0:
            cur = cur // SHAPE[d]
    dtype: tl.constexpr = O.dtype.element_ty
    compute: tl.constexpr = (
        tl.float32 if (dtype == tl.float16 or dtype == tl.bfloat16) else dtype
    )
    a = tl.load(A + ao, i < SIZE, other=0).to(compute)
    b = tl.load(B + bo, i < SIZE, other=0).to(compute)
    tl.store(O + i, a + b * ALPHA, i < SIZE)


@triton.jit
def _flat_add(
    A,
    B,
    O,
    SIZE: tl.constexpr,
    ALPHA: tl.constexpr,
    SCALAR: tl.constexpr,
    PERIOD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < SIZE
    dtype: tl.constexpr = O.dtype.element_ty
    compute: tl.constexpr = (
        tl.float32 if (dtype == tl.float16 or dtype == tl.bfloat16) else dtype
    )
    x = tl.load(A + i, valid, other=0).to(compute)
    if SCALAR:
        y = tl.full((), B, compute)
    else:
        if PERIOD == SIZE:
            j = i
        else:
            j = i % PERIOD
        y = tl.load(B + j, valid, other=0).to(compute)
    # Keep multiplication and addition separate, matching ATen add's alpha rule.
    value = x + y * ALPHA
    tl.store(O + i, value, valid)


def _launch_strided(a, b, alpha, views):
    if views is None:
        shape = torch.broadcast_shapes(a.shape, b.shape)
        views = a.broadcast_to(shape), b.broadcast_to(shape)
    av, bv = views
    shape = av.shape
    size = av.numel()
    out = torch.empty(shape, dtype=a.dtype, device=a.device)
    if size:
        with torch_device_fn.device(a.device):
            tile = (
                len(shape) >= 2
                and a.shape == b.shape
                and a.stride(-1) == b.stride(-2) == 1
                and a.stride(-2) == b.stride(-1)
                and all(
                    a.stride(d) == a.stride(d + 1) * a.shape[d + 1]
                    and b.stride(d) == b.stride(d + 1) * b.shape[d + 1]
                    for d in range(a.ndim - 3)
                )
            )
            gfx938 = get_hygon_arch(a.device) == "gfx938"
            if tile:
                m, n = shape[-2:]
                batch = size // (m * n)
                _transposed_add[(triton.cdiv(m, 32), triton.cdiv(n, 32), batch)](
                    a,
                    b,
                    out,
                    m,
                    n,
                    a.stride(-3) if a.ndim >= 3 else 0,
                    *a.stride()[-2:],
                    b.stride(-3) if b.ndim >= 3 else 0,
                    *b.stride()[-2:],
                    alpha,
                    32,
                    num_warps=4,
                    enable_fp_fusion=False,
                )
            elif (
                gfx938
                and len(shape) >= 2
                and a.dtype == torch.float32
                and size <= 8388608
                and 16 <= shape[-1] <= 128
                and shape[-2] >= 64
                and av.stride(-2) == 1
                and av.stride(-1) >= shape[-2]
                and av.stride(-1) * shape[-1] < 2**30
                and bv.stride(-2) == 0
                and bv.stride(-1) == 1
            ):
                # Keep coalesced reads of the transposed matrix and reuse the
                # broadcast vector inside each tile. The result stays row-major.
                m, n = shape[-2:]
                _ordered_tile[
                    (triton.cdiv(m, 64), triton.cdiv(n, 32), size // (m * n))
                ](
                    a,
                    b,
                    out,
                    m,
                    n,
                    tuple(shape[:-2]),
                    av.stride()[:-2],
                    bv.stride()[:-2],
                    out.stride()[:-2],
                    *av.stride()[-2:],
                    *bv.stride()[-2:],
                    *out.stride()[-2:],
                    alpha,
                    64,
                    32,
                    num_warps=4,
                    enable_fp_fusion=False,
                )
            else:
                block = 64 if size <= 65536 else 512
                simplified, astr, bstr = tuple(shape), av.stride(), bv.stride()
                use_int64 = True
                if gfx938:
                    simplified, astr, bstr, ostr = _simplify_layout(
                        shape, astr, bstr, out.stride(), allow_reorder=False
                    )
                    use_int64 = _needs_int64(simplified, astr, bstr, ostr, size)
                _strided_add[(triton.cdiv(size, block),)](
                    a,
                    b,
                    out,
                    size,
                    simplified,
                    astr,
                    bstr,
                    alpha,
                    block,
                    INT64=use_int64,
                    num_warps=1 if size <= 65536 else 2,
                    enable_fp_fusion=False,
                )
    return out


def _legacy_add(a, b, *, alpha=1, views=None):
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        return _generic_add(a, b, alpha=alpha)
    if (
        not isinstance(a, torch.Tensor)
        or a.is_complex()
        or a.dtype in (torch.bool, torch.uint8)
    ):
        return _generic_add(a, b, alpha=alpha)
    if not a.dtype.is_floating_point and not isinstance(alpha, int):
        return _generic_add(a, b, alpha=alpha)
    scalar = not isinstance(b, torch.Tensor)
    if scalar:
        if (
            not a.is_contiguous()
            or not isinstance(b, (int, float))
            or torch.result_type(a, b) != a.dtype
        ):
            return _generic_add(a, b, alpha=alpha)
        period = 1
    else:
        if b.device != a.device or b.dtype != a.dtype:
            return _generic_add(a, b, alpha=alpha)
        if not a.is_contiguous() or not b.is_contiguous():
            return _launch_strided(a, b, alpha, views)
        if b.shape == a.shape:
            period = a.numel()
        elif (b.numel() == 1 and b.ndim <= a.ndim) or (
            b.ndim == 1 and a.ndim and b.shape[0] == a.shape[-1]
        ):
            period = b.numel()
        else:
            return _launch_strided(a, b, alpha, views)
    if not isinstance(alpha, (int, float)):
        return _generic_add(a, b, alpha=alpha)
    out = torch.empty(a.shape, device=a.device, dtype=a.dtype)
    if a.numel():
        if a.dtype == torch.float32 and 24576 <= a.numel() <= 32768:
            block, warps = 256, 1
        elif a.numel() <= 32768:
            block, warps = 64, 1
        elif a.numel() <= 65536 or (a.dtype == torch.float64 and a.numel() >= 1048576):
            block, warps = 256, 1
        elif a.numel() <= 131072:
            block, warps = 512, 2
        else:
            block, warps = 1024, 4
        with torch_device_fn.device(a.device):
            _flat_add[(triton.cdiv(a.numel(), block),)](
                a,
                b,
                out,
                a.numel(),
                alpha,
                scalar,
                period,
                block,
                num_warps=warps,
                enable_fp_fusion=False,
            )
    return out


@triton.jit
def _ordered_offset(i, SH: tl.constexpr, ST: tl.constexpr):
    out = tl.full(i.shape, 0, tl.int64)
    for d in tl.static_range(len(SH) - 1, -1, -1):
        if ST[d] != 0:
            out += (i % SH[d]) * ST[d]
        i = i // SH[d]
    return out


@triton.jit
def _ordered_flat(
    A,
    B,
    O,
    N: tl.constexpr,
    SH: tl.constexpr,
    AS: tl.constexpr,
    BS: tl.constexpr,
    ALINEAR: tl.constexpr,
    BLINEAR: tl.constexpr,
    SCALAR: tl.constexpr,
    ALPHA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    dtype: tl.constexpr = O.dtype.element_ty
    compute: tl.constexpr = (
        tl.float32 if dtype == tl.bfloat16 or dtype == tl.float16 else dtype
    )
    ao = i if ALINEAR else _ordered_offset(i, SH, AS)
    if (tl.program_id(0) + 1) * BLOCK <= N:
        a = tl.load(A + ao).to(compute)
    else:
        a = tl.load(A + ao, valid, other=0).to(compute)
    if SCALAR:
        b = tl.full((), B, compute)
    else:
        bo = i if BLINEAR else _ordered_offset(i, SH, BS)
        if (tl.program_id(0) + 1) * BLOCK <= N:
            b = tl.load(B + bo).to(compute)
        else:
            b = tl.load(B + bo, valid, other=0).to(compute)
    if (tl.program_id(0) + 1) * BLOCK <= N:
        tl.store(O + i, a + b * ALPHA)
    else:
        tl.store(O + i, a + b * ALPHA, valid)


@triton.jit
def _ordered_tile(
    A,
    B,
    O,
    M: tl.constexpr,
    N: tl.constexpr,
    PS: tl.constexpr,
    APS: tl.constexpr,
    BPS: tl.constexpr,
    OPS: tl.constexpr,
    AM: tl.constexpr,
    AN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    OM: tl.constexpr,
    ON: tl.constexpr,
    ALPHA: tl.constexpr,
    TM: tl.constexpr,
    TN: tl.constexpr,
):
    p = tl.program_id(2)
    m = tl.program_id(0) * TM + tl.arange(0, TM)
    n = tl.program_id(1) * TN + tl.arange(0, TN)
    valid = (m[:, None] < M) & (n[None, :] < N)
    a = tl.load(
        A + _ordered_offset(p, PS, APS) + m[:, None] * AM + n[None, :] * AN,
        valid,
        other=0,
    )
    b = tl.load(
        B + _ordered_offset(p, PS, BPS) + m[:, None] * BM + n[None, :] * BN,
        valid,
        other=0,
    )
    dtype: tl.constexpr = O.dtype.element_ty
    compute: tl.constexpr = (
        tl.float32 if dtype == tl.bfloat16 or dtype == tl.float16 else dtype
    )
    tl.store(
        O + _ordered_offset(p, PS, OPS) + m[:, None] * OM + n[None, :] * ON,
        a.to(compute) + b.to(compute) * ALPHA,
        valid,
    )


@triton.jit
def _ordered_row(
    A,
    B,
    O,
    COLS: tl.constexpr,
    SH: tl.constexpr,
    AS: tl.constexpr,
    BS: tl.constexpr,
    AC: tl.constexpr,
    BC: tl.constexpr,
    ALPHA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    dtype: tl.constexpr = O.dtype.element_ty
    compute: tl.constexpr = (
        tl.float32 if dtype == tl.bfloat16 or dtype == tl.float16 else dtype
    )
    if (tl.program_id(1) + 1) * BLOCK <= COLS:
        av = tl.load(A + _ordered_offset(row, SH, AS) + col * AC).to(compute)
    else:
        av = tl.load(
            A + _ordered_offset(row, SH, AS) + col * AC, col < COLS, other=0
        ).to(compute)
    if (tl.program_id(1) + 1) * BLOCK <= COLS:
        bv = tl.load(B + _ordered_offset(row, SH, BS) + col * BC).to(compute)
    else:
        bv = tl.load(
            B + _ordered_offset(row, SH, BS) + col * BC, col < COLS, other=0
        ).to(compute)
    if (tl.program_id(1) + 1) * BLOCK <= COLS:
        tl.store(O + row * COLS + col, av + bv * ALPHA)
    else:
        tl.store(O + row * COLS + col, av + bv * ALPHA, col < COLS)


@triton.jit
def _ordered_matrix(
    A,
    B,
    O,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    SH: tl.constexpr,
    AS: tl.constexpr,
    BS: tl.constexpr,
    AC: tl.constexpr,
    BC: tl.constexpr,
    ALPHA: tl.constexpr,
    TM: tl.constexpr,
    TN: tl.constexpr,
):
    row = tl.program_id(0) * TM + tl.arange(0, TM)
    col = tl.program_id(1) * TN + tl.arange(0, TN)
    valid = (row[:, None] < ROWS) & (col[None, :] < COLS)
    dtype: tl.constexpr = O.dtype.element_ty
    compute: tl.constexpr = (
        tl.float32 if dtype == tl.bfloat16 or dtype == tl.float16 else dtype
    )
    av = tl.load(
        A + _ordered_offset(row, SH, AS)[:, None] + col[None, :] * AC, valid, other=0
    ).to(compute)
    bv = tl.load(
        B + _ordered_offset(row, SH, BS)[:, None] + col[None, :] * BC, valid, other=0
    ).to(compute)
    tl.store(O + row[:, None] * COLS + col[None, :], av + bv * ALPHA, valid)


@triton.jit
def _add_1d_contig_kernel(
    A,
    B,
    O,
    N,
    ALPHA: tl.constexpr,
    ALPHA_ONE: tl.constexpr,
    BLOCK: tl.constexpr,
    CACHE_LD: tl.constexpr,
    CACHE_ST: tl.constexpr,
    USE_INT64: tl.constexpr,
):
    """Vectorized 128-bit streaming 1D contiguous add (4 fp32/thread on wave64)."""
    pid = tl.program_id(0)
    if USE_INT64:
        base = pid.to(tl.int64) * BLOCK
        offs = base + tl.arange(0, BLOCK).to(tl.int64)
    else:
        base = pid * BLOCK
        offs = base + tl.arange(0, BLOCK)
    if base + BLOCK <= N:
        if CACHE_LD != "":
            av = tl.load(A + offs, cache_modifier=CACHE_LD)
            bv = tl.load(B + offs, cache_modifier=CACHE_LD)
        else:
            av = tl.load(A + offs)
            bv = tl.load(B + offs)
        res = av + bv if ALPHA_ONE else av + bv * ALPHA
        if CACHE_ST != "":
            tl.store(O + offs, res, cache_modifier=CACHE_ST)
        else:
            tl.store(O + offs, res)
    else:
        mask = offs < N
        av = tl.load(A + offs, mask=mask, other=0.0)
        bv = tl.load(B + offs, mask=mask, other=0.0)
        res = av + bv if ALPHA_ONE else av + bv * ALPHA
        tl.store(O + offs, res, mask=mask)


@triton.jit
def _add_2d_row_bcast_kernel(
    X,
    V,
    O,
    R,
    C,
    ALPHA: tl.constexpr,
    ALPHA_ONE: tl.constexpr,
    A_BCAST: tl.constexpr,
    BN: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    CACHE_LD: tl.constexpr,
    CACHE_ST: tl.constexpr,
    USE_INT64: tl.constexpr,
):
    """Row-broadcast add reusing the broadcast vector V in VGPRs across ROWS_PER_CTA rows."""
    pid_c = tl.program_id(0)
    pid_r = tl.program_id(1)
    c0 = pid_c * BN
    r0 = pid_r * ROWS_PER_CTA
    cols = c0 + tl.arange(0, BN)
    full_c = c0 + BN <= C
    full_r = r0 + ROWS_PER_CTA <= R
    if USE_INT64:
        cols_i = cols.to(tl.int64)
        c_stride = C.to(tl.int64)
    else:
        cols_i = cols
        c_stride = C
    if full_c:
        vec = tl.load(V + cols_i)
    else:
        cmask = cols < C
        vec = tl.load(V + cols_i, mask=cmask, other=0.0)
    if not A_BCAST and not ALPHA_ONE:
        vec = vec * ALPHA
    if full_c and full_r:
        for dr in range(ROWS_PER_CTA):
            row = r0 + dr
            row_off = (row.to(tl.int64) if USE_INT64 else row) * c_stride + cols_i
            if CACHE_LD != "":
                xv = tl.load(X + row_off, cache_modifier=CACHE_LD)
            else:
                xv = tl.load(X + row_off)
            if A_BCAST:
                res = vec + (xv if ALPHA_ONE else xv * ALPHA)
            else:
                res = xv + vec
            if CACHE_ST != "":
                tl.store(O + row_off, res, cache_modifier=CACHE_ST)
            else:
                tl.store(O + row_off, res)
    elif full_c:
        for dr in range(ROWS_PER_CTA):
            row = r0 + dr
            if row < R:
                row_off = (row.to(tl.int64) if USE_INT64 else row) * c_stride + cols_i
                xv = tl.load(X + row_off)
                if A_BCAST:
                    res = vec + (xv if ALPHA_ONE else xv * ALPHA)
                else:
                    res = xv + vec
                tl.store(O + row_off, res)
    else:
        cmask = cols < C
        for dr in range(ROWS_PER_CTA):
            row = r0 + dr
            if row < R:
                row_off = (row.to(tl.int64) if USE_INT64 else row) * c_stride + cols_i
                xv = tl.load(X + row_off, mask=cmask, other=0.0)
                if A_BCAST:
                    res = vec + (xv if ALPHA_ONE else xv * ALPHA)
                else:
                    res = xv + vec
                tl.store(O + row_off, res, mask=cmask)


@triton.jit
def _add_1d_u4_kernel(
    A,
    B,
    O,
    N,
    ALPHA: tl.constexpr,
    ALPHA_ONE: tl.constexpr,
    BLOCK: tl.constexpr,
    CACHE_LD: tl.constexpr,
    CACHE_ST: tl.constexpr,
):
    base = tl.program_id(0) * (4 * BLOCK)
    r = tl.arange(0, BLOCK)
    o0 = base + r
    o1 = o0 + BLOCK
    o2 = o1 + BLOCK
    o3 = o2 + BLOCK
    if base + 4 * BLOCK <= N:
        a0 = tl.load(A + o0, cache_modifier=CACHE_LD) if CACHE_LD != "" else tl.load(A + o0)
        b0 = tl.load(B + o0, cache_modifier=CACHE_LD) if CACHE_LD != "" else tl.load(B + o0)
        a1 = tl.load(A + o1, cache_modifier=CACHE_LD) if CACHE_LD != "" else tl.load(A + o1)
        b1 = tl.load(B + o1, cache_modifier=CACHE_LD) if CACHE_LD != "" else tl.load(B + o1)
        a2 = tl.load(A + o2, cache_modifier=CACHE_LD) if CACHE_LD != "" else tl.load(A + o2)
        b2 = tl.load(B + o2, cache_modifier=CACHE_LD) if CACHE_LD != "" else tl.load(B + o2)
        a3 = tl.load(A + o3, cache_modifier=CACHE_LD) if CACHE_LD != "" else tl.load(A + o3)
        b3 = tl.load(B + o3, cache_modifier=CACHE_LD) if CACHE_LD != "" else tl.load(B + o3)
        r0 = a0 + b0 if ALPHA_ONE else a0 + b0 * ALPHA
        r1 = a1 + b1 if ALPHA_ONE else a1 + b1 * ALPHA
        r2 = a2 + b2 if ALPHA_ONE else a2 + b2 * ALPHA
        r3 = a3 + b3 if ALPHA_ONE else a3 + b3 * ALPHA
        if CACHE_ST != "":
            tl.store(O + o0, r0, cache_modifier=CACHE_ST)
            tl.store(O + o1, r1, cache_modifier=CACHE_ST)
            tl.store(O + o2, r2, cache_modifier=CACHE_ST)
            tl.store(O + o3, r3, cache_modifier=CACHE_ST)
        else:
            tl.store(O + o0, r0)
            tl.store(O + o1, r1)
            tl.store(O + o2, r2)
            tl.store(O + o3, r3)
    else:
        m0 = o0 < N
        a0 = tl.load(A + o0, mask=m0, other=0)
        b0 = tl.load(B + o0, mask=m0, other=0)
        tl.store(O + o0, a0 + b0 if ALPHA_ONE else a0 + b0 * ALPHA, mask=m0)
        m1 = o1 < N
        a1 = tl.load(A + o1, mask=m1, other=0)
        b1 = tl.load(B + o1, mask=m1, other=0)
        tl.store(O + o1, a1 + b1 if ALPHA_ONE else a1 + b1 * ALPHA, mask=m1)
        m2 = o2 < N
        a2 = tl.load(A + o2, mask=m2, other=0)
        b2 = tl.load(B + o2, mask=m2, other=0)
        tl.store(O + o2, a2 + b2 if ALPHA_ONE else a2 + b2 * ALPHA, mask=m2)
        m3 = o3 < N
        a3 = tl.load(A + o3, mask=m3, other=0)
        b3 = tl.load(B + o3, mask=m3, other=0)
        tl.store(O + o3, a3 + b3 if ALPHA_ONE else a3 + b3 * ALPHA, mask=m3)


@triton.jit
def _add_1d_gridstride_kernel(
    A,
    B,
    O,
    N,
    ALPHA: tl.constexpr,
    ALPHA_ONE: tl.constexpr,
    BLOCK: tl.constexpr,
    CACHE_LD: tl.constexpr,
    CACHE_ST: tl.constexpr,
):
    pid = tl.program_id(0)
    step = tl.num_programs(0) * BLOCK
    r = tl.arange(0, BLOCK)
    base = pid * BLOCK
    while base + BLOCK <= N:
        offs = base + r
        av = tl.load(A + offs, cache_modifier=CACHE_LD) if CACHE_LD != "" else tl.load(A + offs)
        bv = tl.load(B + offs, cache_modifier=CACHE_LD) if CACHE_LD != "" else tl.load(B + offs)
        res = av + bv if ALPHA_ONE else av + bv * ALPHA
        if CACHE_ST != "":
            tl.store(O + offs, res, cache_modifier=CACHE_ST)
        else:
            tl.store(O + offs, res)
        base += step
    if base < N:
        offs = base + r
        m = offs < N
        av = tl.load(A + offs, mask=m, other=0)
        bv = tl.load(B + offs, mask=m, other=0)
        tl.store(O + offs, av + bv if ALPHA_ONE else av + bv * ALPHA, mask=m)


@triton.jit
def _add_1d_scalar_ptr_kernel(
    X,
    S,
    O,
    N,
    ALPHA: tl.constexpr,
    ALPHA_ONE: tl.constexpr,
    A_IS_SCALAR: tl.constexpr,
    BLOCK: tl.constexpr,
    CACHE_LD: tl.constexpr,
    CACHE_ST: tl.constexpr,
    USE_INT64: tl.constexpr,
):
    pid = tl.program_id(0)
    if USE_INT64:
        base = pid.to(tl.int64) * BLOCK
        offs = base + tl.arange(0, BLOCK).to(tl.int64)
    else:
        base = pid * BLOCK
        offs = base + tl.arange(0, BLOCK)
    sv = tl.load(S)
    if not A_IS_SCALAR and not ALPHA_ONE:
        sv = sv * ALPHA
    if base + BLOCK <= N:
        xv = tl.load(X + offs, cache_modifier=CACHE_LD) if CACHE_LD != "" else tl.load(X + offs)
        res = (sv + (xv if ALPHA_ONE else xv * ALPHA)) if A_IS_SCALAR else (xv + sv)
        if CACHE_ST != "":
            tl.store(O + offs, res, cache_modifier=CACHE_ST)
        else:
            tl.store(O + offs, res)
    else:
        m = offs < N
        xv = tl.load(X + offs, mask=m, other=0)
        res = (sv + (xv if ALPHA_ONE else xv * ALPHA)) if A_IS_SCALAR else (xv + sv)
        tl.store(O + offs, res, mask=m)


@triton.jit
def _add_1d_row_bcast_magic_kernel(
    x_ptr,
    v_ptr,
    out_ptr,
    n_elements,
    cols,
    col_mul,
    col_sh,
    ALPHA: tl.constexpr,
    ALPHA_ONE: tl.constexpr,
    A_BCAST: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Flat 128-bit coalesced X/Out + L1-cached V[idx % cols] via Granlund-Montgomery umulhi."""
    base = tl.program_id(0) * BLOCK
    idx = base + tl.arange(0, BLOCK)
    u = idx.to(tl.uint32)
    t1 = tl.umulhi(u, col_mul.to(tl.uint32))
    q = (((u - t1) >> 1) + t1) >> (col_sh - 1)
    col = idx - q.to(tl.int32) * cols
    if base + BLOCK <= n_elements:
        xv = tl.load(x_ptr + idx)
        vv = tl.load(v_ptr + col)
        if ALPHA_ONE:
            res = xv + vv
        elif A_BCAST:
            res = vv + xv * ALPHA
        else:
            res = xv + vv * ALPHA
        tl.store(out_ptr + idx, res)
    else:
        m = idx < n_elements
        xv = tl.load(x_ptr + idx, mask=m)
        vv = tl.load(v_ptr + col, mask=m)
        if ALPHA_ONE:
            res = xv + vv
        elif A_BCAST:
            res = vv + xv * ALPHA
        else:
            res = xv + vv * ALPHA
        tl.store(out_ptr + idx, res, mask=m)


@triton.jit
def _add_trans_row_bcast_kernel(
    A,
    B,
    O,
    M,
    N,
    A_SB,
    A_SN,
    B_SB,
    O_SB,
    ALPHA: tl.constexpr,
    ALPHA_ONE: tl.constexpr,
    TM: tl.constexpr,
    TN: tl.constexpr,
):
    pm = tl.program_id(0)
    b = tl.program_id(1)
    m = pm * TM + tl.arange(0, TM)
    n = tl.arange(0, TN)
    mm = m < M
    nm = n < N
    bv = tl.load(B + b * B_SB + n, mask=nm, other=0.0)
    if not ALPHA_ONE:
        bv = bv * ALPHA
    a_t = tl.load(
        A + b * A_SB + n[:, None] * A_SN + m[None, :],
        mask=nm[:, None] & mm[None, :],
        other=0.0,
    )
    out = tl.trans(a_t) + bv[None, :]
    tl.store(
        O + b * O_SB + m[:, None] * N + n[None, :],
        out,
        mask=mm[:, None] & nm[None, :],
    )


def add(a, b, *, alpha=1):
    logger.debug("GEMS_HYGON ADD")
    validate_alpha(a, b, alpha)
    a, b = normalize_binary_devices(a, b)
    if torch.is_grad_enabled() and (
        (isinstance(a, torch.Tensor) and a.requires_grad)
        or (isinstance(b, torch.Tensor) and b.requires_grad)
    ):
        return _generic_add(a, b, alpha=alpha)
    scalar = not isinstance(b, torch.Tensor)
    if (
        not isinstance(a, torch.Tensor)
        or a.is_complex()
        or a.dtype in (torch.bool, torch.uint8)
        or isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or (
            scalar
            and (
                isinstance(b, bool)
                or not isinstance(b, (int, float))
                or torch.result_type(a, b) != a.dtype
            )
        )
        or (not scalar and (b.device != a.device or b.dtype != a.dtype))
        or (not a.dtype.is_floating_point and not isinstance(alpha, int))
    ):
        return _legacy_add(a, b, alpha=alpha)
    try:
        shape = tuple(a.shape if scalar else broadcast(a.shape, b.shape))
    except ValueError:
        shape = tuple(torch.broadcast_shapes(a.shape, b.shape))
    av = a if a.shape == shape else a.broadcast_to(shape)
    bv = None if scalar else (b if b.shape == shape else b.broadcast_to(shape))
    views = None if scalar else (av, bv)
    size = math.prod(shape)
    # Fast vectorized streaming & broadcast paths on gfx938.
    if (
        not scalar
        and a.dtype in (torch.float32, torch.int64, torch.float64)
        and size >= 32768
        and not a.is_neg()
        and not b.is_neg()
        and not a._is_zerotensor()
        and not b._is_zerotensor()
        and get_hygon_arch(a.device) == "gfx938"
    ):
        row_strides = [1] * len(shape)
        for d in range(len(shape) - 2, -1, -1):
            row_strides[d] = row_strides[d + 1] * shape[d + 1]
        c_sh, c_a, c_b, c_o = _simplify_layout(
            shape, av.stride(), bv.stride(), tuple(row_strides), allow_reorder=False
        )
        use_i64 = _needs_int64(c_sh, c_a, c_b, c_o, size)
        alpha_one = alpha == 1
        # 1. Contiguous 1D tensor + 0-D device scalar (int64/fp64/fp32 streaming)
        if (
            len(c_sh) == 1
            and c_o[0] == 1
            and size * a.element_size() >= 4 * 1024 * 1024
            and ((c_a[0] == 1 and c_b[0] == 0) or (c_a[0] == 0 and c_b[0] == 1))
        ):
            out = torch.empty(shape, dtype=a.dtype, device=a.device)
            a_is_scalar = c_a[0] == 0
            x_t, s_t = (b, a) if a_is_scalar else (a, b)
            blk = 512 if a.element_size() >= 8 else 1024
            with torch_device_fn.device(a.device):
                _add_1d_scalar_ptr_kernel[(triton.cdiv(size, blk),)](
                    x_t,
                    s_t,
                    out,
                    size,
                    ALPHA=alpha,
                    ALPHA_ONE=alpha_one,
                    A_IS_SCALAR=a_is_scalar,
                    BLOCK=blk,
                    CACHE_LD=".cg",
                    CACHE_ST=".cs",
                    USE_INT64=use_i64,
                    num_warps=4,
                    num_stages=1,
                    enable_fp_fusion=False,
                )
            return out
        # 2. FP32 1D contiguous fast streaming paths
        if (
            a.dtype == torch.float32
            and len(c_sh) == 1
            and c_a[0] == 1
            and c_b[0] == 1
            and c_o[0] == 1
            and size >= 200000
        ):
            out = torch.empty(shape, dtype=a.dtype, device=a.device)
            with torch_device_fn.device(a.device):
                if not use_i64 and size < 1048576:
                    _add_1d_u4_kernel[(triton.cdiv(size, 1024),)](
                        a,
                        b,
                        out,
                        size,
                        ALPHA=alpha,
                        ALPHA_ONE=alpha_one,
                        BLOCK=256,
                        CACHE_LD=".cg",
                        CACHE_ST=".cs",
                        num_warps=4,
                        num_stages=1,
                        enable_fp_fusion=False,
                    )
                elif not use_i64 and size <= 2097152 and size % 1024 != 0:
                    _add_1d_gridstride_kernel[(512,)](
                        a,
                        b,
                        out,
                        size,
                        ALPHA=alpha,
                        ALPHA_ONE=alpha_one,
                        BLOCK=512,
                        CACHE_LD=".cg",
                        CACHE_ST=".cs",
                        num_warps=2,
                        num_stages=1,
                        enable_fp_fusion=False,
                    )
                else:
                    blk, warps = 1024, 4
                    _add_1d_contig_kernel[(triton.cdiv(size, blk),)](
                        a,
                        b,
                        out,
                        size,
                        ALPHA=alpha,
                        ALPHA_ONE=alpha_one,
                        BLOCK=blk,
                        CACHE_LD=".cg",
                        CACHE_ST=".cs",
                        USE_INT64=use_i64,
                        num_warps=warps,
                        num_stages=1,
                        enable_fp_fusion=False,
                    )
            return out
        # 3. FP32 2D row-broadcast (both large-rows and small-rows e.g. 2x705565, 267x281)
        if (
            a.dtype == torch.float32
            and len(c_sh) == 2
            and c_o == (c_sh[1], 1)
            and (
                (c_a == (c_sh[1], 1) and c_b == (0, 1))
                or (c_a == (0, 1) and c_b == (c_sh[1], 1))
            )
        ):
            rows, cols = c_sh
            a_bcast = c_a == (0, 1)
            x_t, v_t = (b, a) if a_bcast else (a, b)
            if rows >= 32 and cols >= 64 and size < 1048576 and cols <= 4096 and cols % 32 != 0 and size >= 32768 and not use_i64:
                out = torch.empty(shape, dtype=a.dtype, device=a.device)
                sh = (cols - 1).bit_length()
                mul = ((1 << (32 + sh)) + cols - 1) // cols - (1 << 32)
                blk = 512
                with torch_device_fn.device(a.device):
                    _add_1d_row_bcast_magic_kernel[(triton.cdiv(size, blk),)](
                        x_t,
                        v_t,
                        out,
                        size,
                        cols,
                        mul,
                        sh,
                        ALPHA=alpha,
                        ALPHA_ONE=alpha_one,
                        A_BCAST=a_bcast,
                        BLOCK=blk,
                        num_warps=2,
                        num_stages=1,
                        enable_fp_fusion=False,
                    )
                return out
            if rows >= 32 and cols >= 64 and size >= 1048576:
                out = torch.empty(shape, dtype=a.dtype, device=a.device)
                bn, warps, rows_per_cta = 256, 1, 16
                with torch_device_fn.device(a.device):
                    _add_2d_row_bcast_kernel[
                        (triton.cdiv(cols, bn), triton.cdiv(rows, rows_per_cta))
                    ](
                        x_t,
                        v_t,
                        out,
                        rows,
                        cols,
                        ALPHA=alpha,
                        ALPHA_ONE=alpha_one,
                        A_BCAST=a_bcast,
                        BN=bn,
                        ROWS_PER_CTA=rows_per_cta,
                        CACHE_LD=".cg",
                        CACHE_ST=".cs",
                        USE_INT64=use_i64,
                        num_warps=warps,
                        num_stages=1,
                        enable_fp_fusion=False,
                    )
                return out
            if 2 <= rows <= 8 and cols >= 65536 and size >= 524288:
                out = torch.empty(shape, dtype=a.dtype, device=a.device)
                bn, warps = 1024, 4
                with torch_device_fn.device(a.device):
                    _add_2d_row_bcast_kernel[(triton.cdiv(cols, bn), 1)](
                        x_t,
                        v_t,
                        out,
                        rows,
                        cols,
                        ALPHA=alpha,
                        ALPHA_ONE=alpha_one,
                        A_BCAST=a_bcast,
                        BN=bn,
                        ROWS_PER_CTA=rows,
                        CACHE_LD="",
                        CACHE_ST=".cs",
                        USE_INT64=use_i64,
                        num_warps=warps,
                        num_stages=1,
                        enable_fp_fusion=False,
                    )
                return out
        # 4. FP32 transposed-A + row-broadcast-B (coalesced transpose load + VGPR vector reuse)
        if (
            a.dtype == torch.float32
            and not use_i64
            and len(shape) >= 2
            and size < 1048576
            and 16 <= shape[-1] <= 64
            and shape[-2] >= 64
            and av.stride(-2) == 1
            and av.stride(-1) >= shape[-2]
            and bv.stride(-2) == 0
            and bv.stride(-1) == 1
        ):
            lead = [
                (shape[d], av.stride(d), bv.stride(d))
                for d in range(len(shape) - 2)
                if shape[d] > 1
            ]
            if len(lead) <= 1:
                batch = lead[0][0] if lead else 1
                a_sb = lead[0][1] if lead else 0
                b_sb = lead[0][2] if lead else 0
                m, n = shape[-2], shape[-1]
                out = torch.empty(shape, dtype=a.dtype, device=a.device)
                tm, tn = 32, triton.next_power_of_2(n)
                with torch_device_fn.device(a.device):
                    _add_trans_row_bcast_kernel[(triton.cdiv(m, tm), batch)](
                        a,
                        b,
                        out,
                        m,
                        n,
                        a_sb,
                        av.stride(-1),
                        b_sb,
                        m * n,
                        ALPHA=alpha,
                        ALPHA_ONE=alpha_one,
                        TM=tm,
                        TN=tn,
                        num_warps=2,
                        num_stages=1,
                        enable_fp_fusion=False,
                    )
                return out
    irregular = not av.is_contiguous() or (bv is not None and not bv.is_contiguous())
    if size > 8388608 and av.is_contiguous():
        return _legacy_add(a, b, alpha=alpha, views=views)
    if (
        size > 128
        and not (
            a.dtype == torch.float32 and 2097152 <= size <= 8388608 and not irregular
        )
        and (
            size < 262144
            or (size % 256 == 0 and not irregular and a.dtype != torch.int64)
        )
    ):
        return _legacy_add(a, b, alpha=alpha, views=views)
    order = sorted(
        range(len(shape)),
        key=lambda d: (
            av.stride(d)
            if av.stride(d) > 0
            else (bv.stride(d) if bv is not None and bv.stride(d) > 0 else 0)
        ),
        reverse=True,
    )
    strides = [0] * len(shape)
    dense_size = 1
    for d in reversed(order):
        strides[d] = dense_size
        dense_size *= shape[d]
    out = torch.empty_strided(shape, tuple(strides), dtype=a.dtype, device=a.device)
    if not size:
        return out
    axes = [d for d in order if shape[d] > 1]
    sh = tuple(shape[d] for d in axes)
    ast = tuple(av.stride(d) for d in axes)
    bst = () if scalar else tuple(bv.stride(d) for d in axes)
    ost = tuple(strides[d] for d in axes)
    aline = ast == ost
    bline = not scalar and bst == ost
    transpose = (
        len(shape) >= 2
        and av.stride(-2) == 1
        and av.stride(-1) >= shape[-2]
        and bv is not None
        and bv.stride(-1) == 1
    )
    with torch_device_fn.device(a.device):
        if transpose and 2097152 <= size <= 8388608:
            _ordered_tile[
                (
                    triton.cdiv(shape[-2], 128),
                    triton.cdiv(shape[-1], 16),
                    math.prod(shape[:-2]),
                )
            ](
                a,
                b,
                out,
                *shape[-2:],
                shape[:-2],
                tuple(av.stride()[:-2]),
                tuple(bv.stride()[:-2]),
                tuple(strides[:-2]),
                *av.stride()[-2:],
                *bv.stride()[-2:],
                *strides[-2:],
                alpha,
                128,
                16,
                num_warps=4,
                enable_fp_fusion=False,
            )
        elif (
            not scalar
            and axes
            and a.dtype == torch.float32
            and not transpose
            and ast[-1] == bst[-1] == 1
            and len(axes) > 1
            and (not aline or not bline)
            and 64 <= sh[-1] <= 128
        ):
            # Short rows let one program reuse broadcast data across many rows.
            rows = math.prod(sh[:-1])
            cols = sh[-1]
            small_period = all(st == 0 for st in bst[:-2]) and sh[-2] <= 16
            tm, tn = (16, 128) if small_period else (4, 256)
            _ordered_matrix[(triton.cdiv(rows, tm), triton.cdiv(cols, tn))](
                a,
                b,
                out,
                rows,
                cols,
                sh[:-1],
                ast[:-1],
                bst[:-1],
                ast[-1],
                bst[-1],
                alpha,
                tm,
                tn,
                num_warps=4,
                enable_fp_fusion=False,
            )
        elif (
            not scalar
            and axes
            and a.dtype == torch.float32
            and not transpose
            and ast[-1] == bst[-1] == 1
            and not aline
            and size < 1500000
        ):
            _ordered_row[(math.prod(sh[:-1]), triton.cdiv(sh[-1], 1024))](
                a,
                b,
                out,
                sh[-1],
                sh[:-1],
                ast[:-1],
                bst[:-1],
                ast[-1],
                bst[-1],
                alpha,
                1024,
                num_warps=4,
                enable_fp_fusion=False,
            )
        else:
            if size <= 128:
                block, warps = 64, 1
            elif transpose:
                block, warps = (4096, 8) if size < 2097152 else (1024, 4)
            elif a.dtype == torch.int64:
                block, warps = 256, 4
            elif size >= 2000000 and aline and bline:
                block, warps = 512, 8
            elif (
                a.dtype == torch.float32
                and ast
                and (ast[-1] != 0 and not bline)
                and (not aline or (bst and bst[-1] == 1 and sh[-1] > 128))
            ):
                block, warps = 512, 8
            elif a.dtype == torch.float32 and aline and bline:
                block, warps = 2048, 4
            else:
                block, warps = 1024, 4
            _ordered_flat[(triton.cdiv(size, block),)](
                a,
                b,
                out,
                size,
                sh,
                ast,
                bst,
                aline,
                bline,
                scalar,
                alpha,
                block,
                num_warps=warps,
                enable_fp_fusion=False,
            )
    return out
