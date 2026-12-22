# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compact boolean prefix masks directly, without materializing coordinates."""

import math

import torch
import triton
import triton.language as tl

from flag_gems.ops.index import index as _generic_index
from flag_gems.runtime import torch_device_fn


@triton.jit
def _gather_tiles(
    X,
    INDEX,
    OUT,
    COUNT: tl.constexpr,
    ROWS: tl.constexpr,
    SUFFIX: tl.constexpr,
    SHAPE: tl.constexpr,
    STRIDE: tl.constexpr,
    TILE_ROWS: tl.constexpr,
    TILE_COLS: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * TILE_ROWS + tl.arange(0, TILE_ROWS)
    row = tl.load(INDEX + i, i < COUNT, other=0).to(tl.int64)
    tl.device_assert(
        (i >= COUNT) | ((row >= -ROWS) & (row < ROWS)), "index out of bounds"
    )
    row = tl.where(row < 0, row + ROWS, row)
    j = tl.arange(0, TILE_COLS)
    cur = j.to(tl.int64)
    offset = tl.full((TILE_COLS,), 0, tl.int64)
    for d in tl.static_range(len(SHAPE) - 1, 0, -1):
        offset += cur % SHAPE[d] * STRIDE[d]
        cur = cur // SHAPE[d]
    valid = (i[:, None] < COUNT) & (j[None, :] < SUFFIX)
    value = tl.load(
        X + row[:, None] * STRIDE[0] + offset[None, :],
        valid & (row[:, None] >= 0) & (row[:, None] < ROWS),
        other=0,
    )
    tl.store(OUT + i[:, None] * SUFFIX + j[None, :], value, valid)


@triton.jit
def _gather_rows(
    X,
    INDEX,
    OUT,
    SIZE: tl.constexpr,
    ROWS: tl.constexpr,
    SUFFIX: tl.constexpr,
    SHAPE: tl.constexpr,
    STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = i < SIZE
    row = tl.load(INDEX + i // SUFFIX, valid, other=0).to(tl.int64)
    tl.device_assert((~valid) | ((row >= -ROWS) & (row < ROWS)), "index out of bounds")
    row = tl.where(row < 0, row + ROWS, row)
    cur = i % SUFFIX
    offset = row * STRIDE[0]
    for d in tl.static_range(len(SHAPE) - 1, 0, -1):
        offset += cur % SHAPE[d] * STRIDE[d]
        cur = cur // SHAPE[d]
    value = tl.load(X + offset, valid & (row >= 0) & (row < ROWS), other=0)
    tl.store(OUT + i, value, valid)


@triton.jit
def _mask_counts(MASK, COUNTS, SIZE: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    take = tl.load(MASK + i, i < SIZE, other=0).to(tl.int32)
    tl.store(COUNTS + tl.program_id(0), tl.sum(take, 0))


@triton.jit
def _scan_counts(COUNTS, PREFIX, TOTAL, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    count = tl.load(COUNTS + i, i < N, other=0)
    prefix = tl.cumsum(count, 0)
    tl.store(PREFIX + i, prefix - count, i < N)
    tl.store(TOTAL, tl.sum(count, 0))


@triton.jit
def _compact_mask(
    X,
    MASK,
    PREFIX,
    OUT,
    SIZE: tl.constexpr,
    SHAPE: tl.constexpr,
    STRIDE: tl.constexpr,
    SUFFIX_SHAPE: tl.constexpr,
    SUFFIX_STRIDE: tl.constexpr,
    SUFFIX: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    take = tl.load(MASK + i, i < SIZE, other=0).to(tl.int32)
    rank = tl.cumsum(take, 0) - 1 + tl.load(PREFIX + tl.program_id(0))
    cur = i.to(tl.int64)
    offset = tl.full((BLOCK,), 0, tl.int64)
    for d in tl.static_range(len(SHAPE) - 1, -1, -1):
        offset += cur % SHAPE[d] * STRIDE[d]
        cur = cur // SHAPE[d]
    if SUFFIX == 1:
        value = tl.load(X + offset, (i < SIZE) & (take != 0), other=0)
        tl.store(OUT + rank, value, (i < SIZE) & (take != 0))
    else:
        j = tl.arange(0, triton.next_power_of_2(SUFFIX))
        cur_j = j.to(tl.int64)
        offset_j = tl.full((triton.next_power_of_2(SUFFIX),), 0, tl.int64)
        for d in tl.static_range(len(SUFFIX_SHAPE) - 1, -1, -1):
            offset_j += cur_j % SUFFIX_SHAPE[d] * SUFFIX_STRIDE[d]
            cur_j = cur_j // SUFFIX_SHAPE[d]
        valid = (i[:, None] < SIZE) & (take[:, None] != 0) & (j[None, :] < SUFFIX)
        value = tl.load(X + offset[:, None] + offset_j[None, :], valid, other=0)
        tl.store(OUT + rank[:, None] * SUFFIX + j[None, :], value, valid)


def _legacy_index(inp, indices):
    if len(indices) != 1 or indices[0] is None:
        return _generic_index(inp, indices)
    mask = indices[0]
    if (
        mask.dtype in (torch.int32, torch.int64)
        and mask.ndim == 1
        and mask.is_contiguous()
        and mask.device == inp.device
        and inp.ndim
        and inp.shape[0]
        and not inp.is_complex()
    ):
        suffix = math.prod(inp.shape[1:])
        if 0 < suffix <= 128:
            out = torch.empty(
                (mask.numel(), *inp.shape[1:]), dtype=inp.dtype, device=inp.device
            )
            if out.numel():
                with torch_device_fn.device(inp.device):
                    if suffix > 16:
                        tile_rows = (
                            1
                            if mask.numel() <= 300
                            else 2 if mask.numel() <= 2048 else 16
                        )
                        _gather_tiles[(triton.cdiv(mask.numel(), tile_rows),)](
                            inp,
                            mask,
                            out,
                            mask.numel(),
                            inp.shape[0],
                            suffix,
                            tuple(inp.shape),
                            tuple(inp.stride()),
                            tile_rows,
                            triton.next_power_of_2(suffix),
                            num_warps=1 if tile_rows <= 2 else 4,
                            debug=True,
                        )
                        return out
                    block = 256 if out.numel() <= 16384 else 1024
                    _gather_rows[(triton.cdiv(out.numel(), block),)](
                        inp,
                        mask,
                        out,
                        out.numel(),
                        inp.shape[0],
                        suffix,
                        tuple(inp.shape),
                        tuple(inp.stride()),
                        block,
                        num_warps=1 if out.numel() <= 16384 else 4,
                        debug=True,
                    )
            return out
    if (
        mask.dtype != torch.bool
        or mask.ndim == 0
        or not mask.is_contiguous()
        or mask.device != inp.device
        or inp.is_complex()
        or tuple(mask.shape) != tuple(inp.shape[: mask.ndim])
    ):
        return _generic_index(inp, indices)
    suffix_shape = tuple(inp.shape[mask.ndim :])
    suffix = math.prod(suffix_shape)
    if suffix > 16 or mask.numel() > 2**30:
        return _generic_index(inp, indices)
    size = mask.numel()
    if size == 0:
        return torch.empty((0, *suffix_shape), dtype=inp.dtype, device=inp.device)
    block = 1024
    n = triton.cdiv(size, block)
    counts = torch.empty((n,), dtype=torch.int32, device=inp.device)
    prefix = torch.empty_like(counts)
    total = torch.empty((), dtype=torch.int32, device=inp.device)
    with torch_device_fn.device(inp.device):
        _mask_counts[(n,)](mask, counts, size, block, num_warps=4)
        _scan_counts[(1,)](
            counts, prefix, total, n, triton.next_power_of_2(n), num_warps=4
        )
        # Only the output length crosses to the host; compaction stays on device.
        selected = total.item()
        out = torch.empty((selected, *suffix_shape), dtype=inp.dtype, device=inp.device)
        if selected and suffix:
            _compact_mask[(n,)](
                inp,
                mask,
                prefix,
                out,
                size,
                tuple(mask.shape),
                tuple(inp.stride()[: mask.ndim]),
                suffix_shape,
                tuple(inp.stride()[mask.ndim :]),
                suffix,
                block,
                num_warps=4,
            )
    return out


# Additional layouts: strided/column gathers and wide or broadcast masks.
@triton.jit
def _offset(i, SHAPE: tl.constexpr, STRIDE: tl.constexpr):
    # Promote before multiplying by strides, including for int32 index tensors.
    i = i.to(tl.int64)
    out = tl.full(i.shape, 0, tl.int64)
    for d in tl.static_range(len(SHAPE) - 1, -1, -1):
        out += (i % SHAPE[d]) * STRIDE[d]
        i = i // SHAPE[d]
    return out


@triton.jit
def _axis_gather(
    X,
    I,
    O,
    SIZE: tl.constexpr,
    COUNT: tl.constexpr,
    ROWS: tl.constexpr,
    SUFFIX: tl.constexpr,
    PS: tl.constexpr,
    PST: tl.constexpr,
    SS: tl.constexpr,
    SST: tl.constexpr,
    AXIS_STRIDE: tl.constexpr,
    INDEX_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = i < SIZE
    row = tl.load(I + ((i // SUFFIX) % COUNT) * INDEX_STRIDE, valid, other=0).to(
        tl.int64
    )
    tl.device_assert((~valid) | ((row >= -ROWS) & (row < ROWS)), "index out of bounds")
    row = tl.where(row < 0, row + ROWS, row)
    offset = (
        _offset(i // (COUNT * SUFFIX), PS, PST)
        + row * AXIS_STRIDE
        + _offset(i % SUFFIX, SS, SST)
    )
    value = tl.load(X + offset, valid & (row >= 0) & (row < ROWS), other=0)
    tl.store(O + i, value, valid)


@triton.jit
def _counts(
    M, C, N: tl.constexpr, SH: tl.constexpr, ST: tl.constexpr, BLOCK: tl.constexpr
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(M + _offset(i, SH, ST), i < N, other=0).to(tl.int32)
    tl.store(C + tl.program_id(0), tl.sum(v, 0))


@triton.jit
def _prefix(C, P, T, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    c = tl.load(C + i, i < N, other=0)
    p = tl.cumsum(c, 0)
    tl.store(P + i, p - c, i < N)
    tl.store(T, tl.sum(c, 0))


@triton.jit
def _compact(
    X,
    M,
    P,
    O,
    N: tl.constexpr,
    SH: tl.constexpr,
    MST: tl.constexpr,
    XST: tl.constexpr,
    SS: tl.constexpr,
    SST: tl.constexpr,
    SUFFIX: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    take = tl.load(M + _offset(i, SH, MST), i < N, other=0).to(tl.int32)
    rank = tl.cumsum(take, 0) - 1 + tl.load(P + tl.program_id(0))
    offset = _offset(i, SH, XST)
    if SUFFIX == 1:
        valid = (i < N) & (take != 0)
        v = tl.load(X + offset, valid, other=0)
        tl.store(O + rank, v, valid)
    else:
        j = tl.arange(0, triton.next_power_of_2(SUFFIX))
        sj = _offset(j, SS, SST)
        valid = (i[:, None] < N) & (take[:, None] != 0) & (j[None, :] < SUFFIX)
        v = tl.load(X + offset[:, None] + sj[None, :], valid, other=0)
        tl.store(O + rank[:, None] * SUFFIX + j[None, :], v, valid)


@triton.jit
def _gather_1d_tiny_kernel(
    X,
    I,
    O,
    count,
    rows,
    src_stride,
    idx_stride,
    BLOCK: tl.constexpr,
    IDX_CONTIG: tl.constexpr,
    IDX_STRIDE2: tl.constexpr,
    SRC_CONTIG: tl.constexpr,
):
    """Single-CTA branchless 1D gather for tiny index counts (count <= 64, int32-safe)."""
    offs = tl.arange(0, BLOCK)
    omask = offs < count
    if IDX_CONTIG:
        row = tl.load(I + offs, mask=omask, other=0).to(tl.int32)
    elif IDX_STRIDE2:
        row = tl.load(I + offs * 2, mask=omask, other=0).to(tl.int32)
    else:
        row = tl.load(I + offs * idx_stride, mask=omask, other=0).to(tl.int32)
    row = tl.where(row < 0, row + rows, row)
    valid = omask & (row >= 0) & (row < rows)
    if SRC_CONTIG:
        val = tl.load(X + row, mask=valid, other=0)
    else:
        val = tl.load(X + row * src_stride, mask=valid, other=0)
    tl.store(O + offs, val, mask=omask)


@triton.jit
def _gather_1d_flat_kernel(
    X,
    I,
    O,
    count,
    rows,
    n_full_blocks,
    src_stride,
    idx_stride,
    BLOCK: tl.constexpr,
    IDX_CONTIG: tl.constexpr,
    IDX_STRIDE2: tl.constexpr,
    SRC_CONTIG: tl.constexpr,
    ROWS_IS_1: tl.constexpr,
    INT_DTYPE: tl.constexpr,
    COALESCE_S2: tl.constexpr = False,
    CACHE_O: tl.constexpr = "",
):
    """Peeled 1D gather for axis=0, suffix=1 (zero divisions, int32 fast addressing)."""
    pid = tl.program_id(0).to(INT_DTYPE)
    base = pid * BLOCK
    offs = base + tl.arange(0, BLOCK).to(INT_DTYPE)
    if pid < n_full_blocks:
        tl.multiple_of(offs, 8)
        if ROWS_IS_1:
            # Broadcast single element directly from register with coalesced 128-bit stores.
            val = tl.load(X)
            if CACHE_O != "":
                tl.store(
                    O + offs,
                    tl.full((BLOCK,), val, X.dtype.element_ty),
                    cache_modifier=CACHE_O,
                )
            else:
                tl.store(O + offs, tl.full((BLOCK,), val, X.dtype.element_ty))
        else:
            if IDX_CONTIG:
                row = tl.load(I + offs).to(INT_DTYPE)
            elif IDX_STRIDE2 and COALESCE_S2:
                offs2 = base * 2 + tl.arange(0, 2 * BLOCK).to(INT_DTYPE)
                raw = tl.load(I + offs2)
                row_even, _ = tl.split(tl.reshape(raw, (BLOCK, 2)))
                row = row_even.to(INT_DTYPE)
            elif IDX_STRIDE2:
                row = tl.load(I + offs * 2).to(INT_DTYPE)
            else:
                row = tl.load(I + offs * idx_stride).to(INT_DTYPE)
            row = tl.where(row < 0, row + rows, row)
            valid = (row >= 0) & (row < rows)
            if SRC_CONTIG:
                val = tl.load(X + row, mask=valid, other=0)
            else:
                val = tl.load(X + row * src_stride, mask=valid, other=0)
            if CACHE_O != "":
                tl.store(O + offs, val, cache_modifier=CACHE_O)
            else:
                tl.store(O + offs, val)
    else:
        omask = offs < count
        if ROWS_IS_1:
            val = tl.load(X)
            tl.store(O + offs, tl.full((BLOCK,), val, X.dtype.element_ty), mask=omask)
        else:
            if IDX_CONTIG:
                row = tl.load(I + offs, mask=omask, other=0).to(INT_DTYPE)
            elif IDX_STRIDE2:
                row = tl.load(I + offs * 2, mask=omask, other=0).to(INT_DTYPE)
            else:
                row = tl.load(I + offs * idx_stride, mask=omask, other=0).to(INT_DTYPE)
            row = tl.where(row < 0, row + rows, row)
            valid = omask & (row >= 0) & (row < rows)
            if SRC_CONTIG:
                val = tl.load(X + row, mask=valid, other=0)
            else:
                val = tl.load(X + row * src_stride, mask=valid, other=0)
            tl.store(O + offs, val, mask=omask)


@triton.jit
def _transpose_2d_col_gather_kernel(
    X,
    XT,
    P,
    R,
    P_pad,
    x_s0,
    BP: tl.constexpr,
    BR: tl.constexpr,
):
    """Coalesced 2D transpose X[P, R] -> XT[R, P_pad] with clamped P tail and 128-bit aligned stores."""
    pid_p = tl.program_id(0)
    pid_r = tl.program_id(1)
    tl.multiple_of(P_pad, 16)
    rp = pid_p * BP + tl.arange(0, BP)
    rr = pid_r * BR + tl.arange(0, BR)
    tl.multiple_of(rp, 16)
    tl.multiple_of(rr, 16)
    rp_safe = tl.minimum(rp, P - 1)
    if (pid_r + 1) * BR <= R:
        tile = tl.load(X + rp_safe[:, None] * x_s0 + rr[None, :])
        tl.store(XT + rr[:, None] * P_pad + rp[None, :], tl.trans(tile))
    else:
        mr = rr < R
        tile = tl.load(X + rp_safe[:, None] * x_s0 + rr[None, :], mask=mr[None, :], other=0)
        tl.store(XT + rr[:, None] * P_pad + rp[None, :], tl.trans(tile), mask=mr[:, None])


@triton.jit
def _gather_transpose_2d_col_kernel(
    XT,
    I,
    O,
    P,
    R,
    C,
    P_pad,
    idx_stride,
    BP: tl.constexpr,
    BC: tl.constexpr,
    IDX_CONTIG: tl.constexpr,
):
    """Fused coalesced gather + LDS transpose XT[I[c], p] -> O[p, c] eliminating random single-element L2 lookups."""
    pid_c = tl.program_id(0)
    pid_p = tl.program_id(1)
    tl.multiple_of(P_pad, 16)
    rc = pid_c * BC + tl.arange(0, BC)
    rp = pid_p * BP + tl.arange(0, BP)
    tl.multiple_of(rp, 16)
    tl.multiple_of(rc, 16)
    full_c = (pid_c + 1) * BC <= C
    full_p = (pid_p + 1) * BP <= P
    if full_c:
        if IDX_CONTIG:
            col = tl.load(I + rc).to(tl.int32)
        else:
            col = tl.load(I + rc * idx_stride).to(tl.int32)
        col = tl.where(col < 0, col + R, col)
        cvalid = (col >= 0) & (col < R)
        col_safe = tl.where(cvalid, col, 0)
        tile = tl.load(XT + col_safe[:, None] * P_pad + rp[None, :])
        tile = tl.where(cvalid[:, None], tile, 0)
        out_t = tl.trans(tile)
        if full_p:
            tl.store(O + rp[:, None] * C + rc[None, :], out_t, cache_modifier=".cs")
        else:
            mp = rp < P
            tl.store(
                O + rp[:, None] * C + rc[None, :],
                out_t,
                mask=mp[:, None],
                cache_modifier=".cs",
            )
    else:
        mc = rc < C
        mp = rp < P
        if IDX_CONTIG:
            col = tl.load(I + rc, mask=mc, other=0).to(tl.int32)
        else:
            col = tl.load(I + rc * idx_stride, mask=mc, other=0).to(tl.int32)
        col = tl.where(col < 0, col + R, col)
        cvalid = mc & (col >= 0) & (col < R)
        tile = tl.load(
            XT + col[:, None] * P_pad + rp[None, :],
            mask=cvalid[:, None],
            other=0,
        )
        tl.store(
            O + rp[:, None] * C + rc[None, :],
            tl.trans(tile),
            mask=mp[:, None] & mc[None, :],
        )


@triton.jit
def _gather_col_2d_kernel(
    X,
    I,
    O,
    P,
    rows,
    count,
    x_stride0,
    x_stride1,
    idx_stride,
    BLOCK_C: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    IDX_CONTIG: tl.constexpr,
    X_STRIDE1_IS_1: tl.constexpr,
    INT_DTYPE: tl.constexpr,
):
    """Peeled 2D column gather for x[:, idx]: loads idx once per CTA and reuses across ROWS_PER_CTA rows."""
    pid_c = tl.program_id(0).to(INT_DTYPE)
    pid_r = tl.program_id(1).to(INT_DTYPE)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(INT_DTYPE)
    tl.multiple_of(c_offs, 8)
    full_c = (pid_c + 1) * BLOCK_C <= count
    r_base = pid_r * ROWS_PER_CTA

    if full_c:
        if IDX_CONTIG:
            col = tl.load(I + c_offs).to(INT_DTYPE)
        else:
            col = tl.load(I + c_offs * idx_stride).to(INT_DTYPE)
        col = tl.where(col < 0, col + rows, col)
        cvalid = (col >= 0) & (col < rows)
        col_off = col if X_STRIDE1_IS_1 else col * x_stride1
        if r_base + ROWS_PER_CTA <= P:
            for dr in tl.static_range(ROWS_PER_CTA):
                r = r_base + dr
                val = tl.load(X + r * x_stride0 + col_off, mask=cvalid, other=0)
                tl.store(O + r * count + c_offs, val)
        else:
            for dr in tl.static_range(ROWS_PER_CTA):
                r = r_base + dr
                if r < P:
                    val = tl.load(X + r * x_stride0 + col_off, mask=cvalid, other=0)
                    tl.store(O + r * count + c_offs, val)
    else:
        cmask = c_offs < count
        if IDX_CONTIG:
            col = tl.load(I + c_offs, mask=cmask, other=0).to(INT_DTYPE)
        else:
            col = tl.load(I + c_offs * idx_stride, mask=cmask, other=0).to(INT_DTYPE)
        col = tl.where(col < 0, col + rows, col)
        cvalid = cmask & (col >= 0) & (col < rows)
        col_off = col if X_STRIDE1_IS_1 else col * x_stride1
        for dr in tl.static_range(ROWS_PER_CTA):
            r = r_base + dr
            if r < P:
                val = tl.load(X + r * x_stride0 + col_off, mask=cvalid, other=0)
                tl.store(O + r * count + c_offs, val, mask=cmask)


@triton.jit
def _compact_small_mask_kernel(
    X,
    M,
    O,
    TOTAL,
    size,
    SH: tl.constexpr,
    MST: tl.constexpr,
    XST: tl.constexpr,
    SUFFIX: tl.constexpr,
    BLOCK: tl.constexpr,
    MASK_CONTIG: tl.constexpr,
    X_CONTIG: tl.constexpr,
):
    """Single-launch compaction for small bool masks (size <= 1024, suffix <= 16)."""
    i = tl.arange(0, BLOCK)
    in_bounds = i < size
    if MASK_CONTIG:
        take = tl.load(M + i, mask=in_bounds, other=0).to(tl.int32)
    else:
        take = tl.load(M + _offset(i, SH, MST), mask=in_bounds, other=0).to(tl.int32)
    take = tl.where(in_bounds, tl.where(take != 0, 1, 0), 0)
    total = tl.sum(take, 0)
    tl.store(TOTAL, total)
    rank = tl.cumsum(take, 0) - 1
    if SUFFIX == 1:
        valid = in_bounds & (take != 0)
        x_off = i.to(tl.int64) if X_CONTIG else _offset(i, SH, XST)
        val = tl.load(X + x_off, mask=valid, other=0)
        tl.store(O + rank.to(tl.int64), val, mask=valid)
    else:
        j = tl.arange(0, triton.next_power_of_2(SUFFIX))
        valid = in_bounds[:, None] & (take[:, None] != 0) & (j[None, :] < SUFFIX)
        val = tl.load(
            X + i[:, None].to(tl.int64) * SUFFIX + j[None, :].to(tl.int64),
            mask=valid,
            other=0,
        )
        tl.store(
            O + rank[:, None].to(tl.int64) * SUFFIX + j[None, :].to(tl.int64),
            val,
            mask=valid,
        )


def index(x, indices):
    nonnull = [(d, v) for d, v in enumerate(indices) if v is not None]
    if len(nonnull) == 1 and len(indices) <= x.ndim:
        axis, ix = nonnull[0]
        if (
            ix.dtype in (torch.int32, torch.int64)
            and ix.ndim == 1
            and axis < x.ndim
            and x.shape[axis] > 0
            and ix.device == x.device
            and not x.is_complex()
        ):
            shape = (*x.shape[:axis], ix.numel(), *x.shape[axis + 1 :])
            output_size = math.prod(shape)
            suffix_size = math.prod(x.shape[axis + 1 :])
            # Fast path 1: axis == 0, suffix_size == 1 (1D or [R, 1] gather, any index stride).
            if axis == 0 and suffix_size == 1:
                out = torch.empty(shape, dtype=x.dtype, device=x.device)
                count = ix.numel()
                if count > 0:
                    rows = x.shape[0]
                    x_st0 = x.stride(0)
                    ix_st0 = ix.stride(0)
                    use_i32 = (
                        count * max(abs(ix_st0), 1) < (2**31 - 2048)
                        and rows * max(abs(x_st0), 1) < (2**31 - 2048)
                        and count < (2**31 - 2048)
                        and rows < (2**31 - 2048)
                    )
                    idx_contig = ix.is_contiguous()
                    idx_s2 = (not idx_contig) and (ix_st0 == 2)
                    src_contig = x_st0 == 1
                    with torch_device_fn.device(x.device):
                        if count <= 64 and rows > 1 and use_i32:
                            _gather_1d_tiny_kernel[(1,)](
                                x,
                                ix,
                                out,
                                count,
                                rows,
                                x_st0,
                                ix_st0,
                                BLOCK=64,
                                IDX_CONTIG=idx_contig,
                                IDX_STRIDE2=idx_s2,
                                SRC_CONTIG=src_contig,
                                num_warps=2,
                                num_stages=1,
                            )
                            return out
                        coalesce_s2 = False
                        cache_o = ""
                        if rows == 1:
                            block = (
                                64
                                if count <= 256
                                else 2048
                                if x.element_size() == 1
                                else 1024
                            )
                            warps = 1 if block == 64 else 4
                        elif count <= 256:
                            block, warps = 64, 1
                        elif count >= 262144:
                            block, warps = 512, 4
                            cache_o = ".cs"
                            coalesce_s2 = idx_s2
                        else:
                            # High-occupancy 1-elem/thread config maximizes L1->L2 gather throughput.
                            block, warps = 256, 4
                        n_full = (count - 1) // block if coalesce_s2 else (count // block)
                        grid = (triton.cdiv(count, block),)
                        _gather_1d_flat_kernel[grid](
                            x,
                            ix,
                            out,
                            count,
                            rows,
                            n_full,
                            x_st0,
                            ix_st0,
                            BLOCK=block,
                            IDX_CONTIG=idx_contig,
                            IDX_STRIDE2=idx_s2,
                            SRC_CONTIG=src_contig,
                            ROWS_IS_1=(rows == 1),
                            INT_DTYPE=tl.int32 if use_i32 else tl.int64,
                            COALESCE_S2=coalesce_s2,
                            CACHE_O=cache_o,
                            num_warps=warps,
                            num_stages=1,
                        )
                return out
            # Fast path 2: 2D column gather x[:, idx].
            if axis == 1 and x.ndim == 2 and suffix_size == 1:
                out = torch.empty(shape, dtype=x.dtype, device=x.device)
                count = ix.numel()
                p_rows = x.shape[0]
                if count > 0 and p_rows > 0:
                    rows = x.shape[1]
                    x_st0, x_st1 = x.stride(0), x.stride(1)
                    ix_st0 = ix.stride(0)
                    use_i32 = (
                        p_rows * max(abs(x_st0), 1) + rows * max(abs(x_st1), 1)
                        < (2**31 - 2048)
                        and p_rows * count < (2**31 - 2048)
                        and count * max(abs(ix_st0), 1) < (2**31 - 2048)
                    )
                    # High row-reuse 2D column gather: 2-pass coalesced transpose + gather-transpose
                    # converts millions of uncoalesced L2 lookups into 128-bit coalesced HBM bursts.
                    p_pad = triton.cdiv(p_rows, 32) * 32
                    if (
                        x_st1 == 1
                        and p_rows >= 32
                        and rows >= 4096
                        and count >= 4096
                        and x.element_size() >= 4
                        and use_i32
                        and rows * p_pad < (2**31 - 2048)
                    ):
                        xt_buf = torch.empty((rows, p_pad), dtype=x.dtype, device=x.device)
                        bp, br, bc = 32, 64, 64
                        with torch_device_fn.device(x.device):
                            _transpose_2d_col_gather_kernel[
                                (triton.cdiv(p_rows, bp), triton.cdiv(rows, br))
                            ](
                                x,
                                xt_buf,
                                p_rows,
                                rows,
                                p_pad,
                                x_st0,
                                BP=bp,
                                BR=br,
                                num_warps=8,
                                num_stages=1,
                            )
                            _gather_transpose_2d_col_kernel[
                                (triton.cdiv(count, bc), triton.cdiv(p_rows, bp))
                            ](
                                xt_buf,
                                ix,
                                out,
                                p_rows,
                                rows,
                                count,
                                p_pad,
                                ix_st0,
                                BP=bp,
                                BC=bc,
                                IDX_CONTIG=ix.is_contiguous(),
                                num_warps=8,
                                num_stages=1,
                            )
                        return out
                    if count <= 256:
                        block_c = 64
                        rows_per_cta = 1 if p_rows <= 4 else 8
                        warps = 1
                    else:
                        block_c = 512
                        rows_per_cta = 1 if p_rows <= 4 else 4
                        warps = 8
                    grid = (
                        triton.cdiv(count, block_c),
                        triton.cdiv(p_rows, rows_per_cta),
                    )
                    with torch_device_fn.device(x.device):
                        _gather_col_2d_kernel[grid](
                            x,
                            ix,
                            out,
                            p_rows,
                            rows,
                            count,
                            x_st0,
                            x_st1,
                            ix_st0,
                            BLOCK_C=block_c,
                            ROWS_PER_CTA=rows_per_cta,
                            IDX_CONTIG=ix.is_contiguous(),
                            X_STRIDE1_IS_1=(x_st1 == 1),
                            INT_DTYPE=tl.int32 if use_i32 else tl.int64,
                            num_warps=warps,
                            num_stages=1,
                        )
                return out
            # On Hygon these dense gathers are faster in the generic index
            # kernel: tiny row tails, large outputs and highly reused int64
            # scalar inputs. Keep layout/negative-index handling there intact.
            if axis == 0 and ix.is_contiguous() and x.is_contiguous():
                tiny_tail = 1 < suffix_size <= 16 and output_size <= 1024
                large_output = suffix_size >= 32 and output_size >= 2**23
                compact_rows = (
                    64 <= suffix_size <= 128
                    and x.shape[0] <= 1024
                    and 2**16 <= output_size <= 2**18
                )
                if tiny_tail or large_output or compact_rows:
                    return _generic_index(x, indices)
            if (
                ix.is_contiguous()
                and axis == 0
                and (output_size < 1048576 or suffix_size > 16)
                and not (output_size <= 16384 and suffix_size <= 16)
            ):
                return _legacy_index(x, indices)
            out = torch.empty(shape, dtype=x.dtype, device=x.device)
            size = out.numel()
            suffix = math.prod(x.shape[axis + 1 :])
            if size:
                block, warps = (64, 1) if size <= 16384 and suffix <= 16 else (256, 4)
                with torch_device_fn.device(x.device):
                    _axis_gather[(triton.cdiv(size, block),)](
                        x,
                        ix,
                        out,
                        size,
                        ix.numel(),
                        x.shape[axis],
                        suffix,
                        tuple(x.shape[:axis]),
                        tuple(x.stride()[:axis]),
                        tuple(x.shape[axis + 1 :]),
                        tuple(x.stride()[axis + 1 :]),
                        x.stride(axis),
                        ix.stride(0),
                        block,
                        num_warps=warps,
                        debug=True,
                    )
            return out
    if len(indices) == 1 and indices[0] is not None:
        mask = indices[0]
        rank = mask.ndim
        suffix = math.prod(x.shape[rank:])
        # Fast path 3: single-launch compaction for small bool masks (size <= 1024, suffix <= 16).
        x_contig = x.is_contiguous()
        if (
            mask.dtype == torch.bool
            and mask.device == x.device
            and rank
            and tuple(mask.shape) == tuple(x.shape[:rank])
            and (x_contig or suffix == 1)
            and not x.is_complex()
            and 0 < mask.numel() <= 1024
            and 0 < suffix <= 16
        ):
            size = mask.numel()
            suffix_shape = tuple(x.shape[rank:])
            block = max(64, triton.next_power_of_2(size))
            warps = 1 if block <= 256 else 4
            buf = torch.empty((size, *suffix_shape), dtype=x.dtype, device=x.device)
            total = torch.empty((), dtype=torch.int32, device=x.device)
            with torch_device_fn.device(x.device):
                _compact_small_mask_kernel[(1,)](
                    x,
                    mask,
                    buf,
                    total,
                    size,
                    tuple(mask.shape),
                    tuple(mask.stride()),
                    tuple(x.stride()[:rank]),
                    suffix,
                    BLOCK=block,
                    MASK_CONTIG=mask.is_contiguous(),
                    X_CONTIG=x_contig,
                    num_warps=warps,
                    num_stages=1,
                )
            selected = total.item()
            return buf[:selected]
        if (
            mask.dtype == torch.bool
            and mask.device == x.device
            and rank
            and tuple(mask.shape) == tuple(x.shape[:rank])
            and suffix <= 128
            and not x.is_complex()
            and (suffix > 16 or not mask.is_contiguous())
        ):
            n = mask.numel()
            if not n:
                return torch.empty((0, *x.shape[rank:]), dtype=x.dtype, device=x.device)
            block, warps = (32, 4) if suffix > 16 else (2048, 4)
            groups = triton.cdiv(n, block)
            if groups > 8192:
                return _legacy_index(x, indices)
            counts = torch.empty((groups,), dtype=torch.int32, device=x.device)
            prefix = torch.empty_like(counts)
            total = torch.empty((), dtype=torch.int32, device=x.device)
            with torch_device_fn.device(x.device):
                _counts[(groups,)](
                    mask,
                    counts,
                    n,
                    tuple(mask.shape),
                    tuple(mask.stride()),
                    block,
                    num_warps=warps,
                )
                _prefix[(1,)](
                    counts,
                    prefix,
                    total,
                    groups,
                    triton.next_power_of_2(groups),
                    num_warps=4,
                )
                selected = total.item()
                out = torch.empty(
                    (selected, *x.shape[rank:]), dtype=x.dtype, device=x.device
                )
                if selected and suffix:
                    _compact[(groups,)](
                        x,
                        mask,
                        prefix,
                        out,
                        n,
                        tuple(mask.shape),
                        tuple(mask.stride()),
                        tuple(x.stride()[:rank]),
                        tuple(x.shape[rank:]),
                        tuple(x.stride()[rank:]),
                        suffix,
                        block,
                        num_warps=warps,
                    )
            return out
    return _legacy_index(x, indices)
