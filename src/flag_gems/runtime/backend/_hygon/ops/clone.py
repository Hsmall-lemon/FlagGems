# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Single device kernel for dense and strided clone layouts."""

import torch
import triton
import triton.language as tl

from flag_gems.ops.clone import _is_fake_or_meta
from flag_gems.ops.clone import clone as _generic_clone
from flag_gems.runtime import torch_device_fn

from .copy import _merge_contiguous


@triton.jit
def _copy_flat_vec(X, Y, SIZE, BLOCK: tl.constexpr):
    base = tl.program_id(0) * BLOCK
    offs = base + tl.arange(0, BLOCK)
    if base + BLOCK <= SIZE:
        tl.store(Y + offs, tl.load(X + offs))
    else:
        m = offs < SIZE
        tl.store(Y + offs, tl.load(X + offs, mask=m), mask=m)


@triton.jit
def _copy(
    X,
    Y,
    SIZE: tl.constexpr,
    SHAPE: tl.constexpr,
    XS: tl.constexpr,
    YS: tl.constexpr,
    FLAT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if FLAT:
        x, y = i, i
    else:
        cur = i
        x = tl.full((BLOCK,), 0, tl.int64)
        y = tl.full((BLOCK,), 0, tl.int64)
        for d in tl.static_range(len(SHAPE) - 1, -1, -1):
            coord = cur % SHAPE[d]
            x += coord * XS[d]
            y += coord * YS[d]
            cur = cur // SHAPE[d]
    value = tl.load(X + x, i < SIZE, other=0)
    tl.store(Y + y, value, i < SIZE)


@triton.jit
def _copy_transposed_groups(
    X,
    Y,
    SIZE: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS_IN_GRID: tl.constexpr = False,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if ROWS_IN_GRID:
        matrix = tl.program_id(2)
        row = tl.program_id(1)
        col = i // GROUP
        y = (matrix * ROWS + row) * COLS * GROUP + i
        valid = i < COLS * GROUP
    else:
        group = i // GROUP
        matrix = group // (ROWS * COLS)
        row = group // COLS % ROWS
        col = group % COLS
        y = i
        valid = i < SIZE
    # Swap the matrix axes while keeping the elements in each group adjacent.
    src = ((matrix * COLS + col) * ROWS + row) * GROUP + i % GROUP
    value = tl.load(X + src, valid, other=0)
    tl.store(Y + y, value, valid)


@triton.jit
def _copy_permuted_tiles(
    X,
    Y,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    INNER: tl.constexpr,
    OUTER: tl.constexpr,
    TILES: tl.constexpr,
    BATCH_STRIDE: tl.constexpr = 0,
    TILE_COLS: tl.constexpr = 4,
):
    # Read adjacent physical rows and write adjacent columns.
    if BATCH_STRIDE:
        batch = tl.program_id(1).to(tl.int64)
        X += batch * BATCH_STRIDE
        Y += batch * ROWS * COLS

    TILE_ROWS: tl.constexpr = 16
    TILE_SIZE: tl.constexpr = TILE_ROWS * TILE_COLS
    col_tiles = tl.cdiv(COLS, TILE_COLS)
    tile = tl.program_id(0) * TILES + tl.arange(0, TILES)
    first_row = tile // col_tiles * TILE_ROWS
    first_col = tile % col_tiles * TILE_COLS
    lane = tl.arange(0, TILE_SIZE)

    row = first_row[:, None] + lane[None, :] % TILE_ROWS
    col = first_col[:, None] + lane[None, :] // TILE_ROWS
    value = tl.load(
        X + col.to(tl.int64) * ROWS + row,
        (row < ROWS) & (col < COLS),
        other=0,
    )

    # Gather from column-major lane order before storing in row-major order.
    source_lane = lane % TILE_COLS * TILE_ROWS + lane // TILE_COLS
    value = tl.gather(
        value, tl.broadcast_to(source_lane[None, :], (TILES, TILE_SIZE)), 1
    )
    row = first_row[:, None] + lane[None, :] // TILE_COLS
    col = first_col[:, None] + lane[None, :] % TILE_COLS
    # A physical row (outer, inner) becomes a logical row (inner, outer).
    out_row = row % INNER * OUTER + row // INNER
    tl.store(
        Y + out_row.to(tl.int64) * COLS + col,
        value,
        (row < ROWS) & (col < COLS),
    )


@triton.jit
def _copy_narrow_transpose(
    X, Y, ROWS: tl.constexpr, COLS: tl.constexpr, TILE_COLS: tl.constexpr
):
    batch = tl.program_id(0)
    row = tl.arange(0, ROWS)
    col = tl.arange(0, TILE_COLS)
    base = batch * ROWS * COLS
    tile = tl.load(
        X + base + col[:, None] * ROWS + row[None, :], col[:, None] < COLS, other=0
    )
    tl.store(
        Y + base + row[:, None] * COLS + col[None, :],
        tl.trans(tile),
        col[None, :] < COLS,
    )


@triton.jit
def _copy_grouped_transpose(
    X,
    Y,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    GROUP: tl.constexpr,
    TILE_COLS: tl.constexpr,
    TILE_LANES: tl.constexpr,
):
    first_col = tl.program_id(0) * TILE_COLS
    lanes = tl.arange(0, TILE_LANES)
    src = first_col * ROWS * GROUP + lanes
    valid = lanes < TILE_COLS * ROWS * GROUP
    values = tl.load(X + src, valid & (src < COLS * ROWS * GROUP), other=0)

    # Gather in output order after reading the complete contiguous input tile.
    row = lanes // (TILE_COLS * GROUP)
    col = lanes // GROUP % TILE_COLS
    member = lanes % GROUP
    indexes = tl.where(valid, (col * ROWS + row) * GROUP + member, 0)
    values = tl.gather(values, indexes, 0)
    dst = (row * COLS + first_col + col) * GROUP + member
    tl.store(Y + dst, values, valid & (first_col + col < COLS))


@triton.jit
def _copy_padded_transpose(
    X,
    Y,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    BATCH_STRIDE: tl.constexpr,
    TILE_COLS: tl.constexpr,
    TILE_ROWS: tl.constexpr = 8,
):
    batch = tl.program_id(1)
    lane = tl.arange(0, TILE_ROWS * TILE_COLS)
    row = lane // TILE_COLS
    col = tl.program_id(0) * TILE_COLS + lane % TILE_COLS
    src = batch.to(tl.int64) * BATCH_STRIDE + col * ROWS + row
    dst = (batch * ROWS + row) * COLS + col
    value = tl.load(X + src, row < ROWS)
    tl.store(Y + dst, value, row < ROWS)


def _transpose_plan(inp):
    """Recognize FP64 layout conversions that can write a contiguous result."""
    sizes, strides = _merge_contiguous(inp.shape, inp.stride())
    if len(sizes) == 3 and strides == [1, sizes[0], sizes[0] * sizes[1]]:
        return ("permuted", *sizes)
    if len(sizes) in (3, 4):
        rows, cols, group = sizes[-3:]
        batch_dense = len(sizes) == 3 or strides[0] == rows * cols * group
        if group == 16 and batch_dense and strides[-3:] == [group, rows * group, 1]:
            return ("groups", rows, cols, group)
        if (
            group == 7
            and len(sizes) == 3
            and rows <= 65535
            and inp.numel() >= 2**20
            and strides == [group, rows * group, 1]
        ):
            return ("groups", rows, cols, group)
    if len(sizes) != 3:
        return None
    batches, rows, cols = sizes
    batch_stride, row_stride, col_stride = strides
    if row_stride != 1 or col_stride != rows:
        return None
    if (
        3 <= rows <= 8
        and cols % 128 == 0
        and batch_stride > rows * cols
        and batches <= 65535
        and inp.numel() >= 2**20
    ):
        return ("padded", batches, rows, cols, batch_stride)
    if batch_stride == rows * cols and inp.numel() >= 2**20:
        if rows == 128 and 3 <= cols <= 7:
            return ("narrow", batches, rows, cols)
        if min(rows, cols) < 16:
            return ("groups", rows, cols, 1)
        if rows % 16 == 0 and 64 <= cols < 128 and batches <= 65535:
            return ("batched", batches, rows, cols, batch_stride)
    return None


def _launch_transpose(inp, out, plan):
    if plan[0] == "narrow":
        _, batches, rows, cols = plan
        _copy_narrow_transpose[(batches,)](
            inp, out, rows, cols, triton.next_power_of_2(cols), num_warps=2
        )
        return
    if plan[0] == "permuted":
        _, inner, outer, cols = plan
        rows = inner * outer
        tiles = 8 if inp.numel() < 2**20 or rows <= 16 else 16
        grid = (triton.cdiv(triton.cdiv(rows, 16) * triton.cdiv(cols, 4), tiles),)
        _copy_permuted_tiles[grid](
            inp, out, rows, cols, inner, outer, tiles, num_warps=4
        )
        return
    if plan[0] == "batched":
        _, batches, rows, cols, batch_stride = plan
        tiles = 8
        tile_cols = 8
        grid = (
            triton.cdiv(triton.cdiv(rows, 16) * triton.cdiv(cols, tile_cols), tiles),
            batches,
        )
        _copy_permuted_tiles[grid](
            inp,
            out,
            rows,
            cols,
            rows,
            1,
            tiles,
            BATCH_STRIDE=batch_stride,
            TILE_COLS=tile_cols,
            num_warps=4,
        )
        return
    if plan[0] == "padded":
        _, batches, rows, cols, batch_stride = plan
        tile_cols = 128
        _copy_padded_transpose[(cols // tile_cols, batches)](
            inp,
            out,
            rows,
            cols,
            batch_stride,
            tile_cols,
            TILE_ROWS=triton.next_power_of_2(rows),
            num_warps=4,
        )
        return
    _, rows, cols, group = plan
    if rows == 5 and group == 7:
        tile_cols = 16
        _copy_grouped_transpose[(triton.cdiv(cols, tile_cols),)](
            inp,
            out,
            rows,
            cols,
            group,
            tile_cols,
            triton.next_power_of_2(rows * tile_cols * group),
            num_warps=4,
        )
        return
    row_grid = group == 7
    if row_grid:
        block = 512
        grid = (triton.cdiv(cols * group, block), rows)
    else:
        block = 1024
        grid = (triton.cdiv(inp.numel(), block),)
    _copy_transposed_groups[grid](
        inp,
        out,
        inp.numel(),
        rows,
        cols,
        group,
        block,
        ROWS_IN_GRID=row_grid,
        num_warps=4,
    )


class _Clone(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, memory_format, plan):
        out = torch.empty_like(inp, memory_format=memory_format)
        if plan is not None:
            with torch_device_fn.device(inp.device):
                _launch_transpose(inp, out, plan)
            return out
        if inp.numel():
            flat = tuple(inp.stride()) == tuple(
                out.stride()
            ) and torch.ops.aten.is_non_overlapping_and_dense(inp)
            small_transpose = (
                inp.ndim >= 2
                and inp.shape[-2] * inp.shape[-1] <= 32
                and inp.stride(-2) == 1
                and inp.stride(-1) == inp.shape[-2]
            )
            if flat and inp.numel() <= 65536:
                block = 256 if inp.numel() > 512 else 64
                with torch_device_fn.device(inp.device):
                    _copy_flat_vec[(triton.cdiv(inp.numel(), block),)](
                        inp,
                        out,
                        inp.numel(),
                        BLOCK=block,
                        num_warps=1,
                        num_stages=1,
                    )
                return out
            block = (
                256
                if inp.numel() < 4096
                else (512 if small_transpose and not flat else 1024)
            )
            with torch_device_fn.device(inp.device):
                _copy[(triton.cdiv(inp.numel(), block),)](
                    inp,
                    out,
                    inp.numel(),
                    tuple(inp.shape),
                    tuple(inp.stride()),
                    tuple(out.stride()),
                    flat,
                    block,
                    num_warps=4,
                )
        return out

    @staticmethod
    def backward(ctx, grad):
        return grad, None, None


def clone(inp, memory_format=None):
    if inp.is_complex() or inp.is_conj() or inp.is_neg():
        return _generic_clone(inp, memory_format=memory_format)

    if (
        inp.dtype == torch.float64
        and memory_format == torch.contiguous_format
        and not inp.is_contiguous()
    ):
        size = inp.numel()
        if (
            65536 <= size < 2**31 - 1024
            and inp.layout == torch.strided
            and inp.device.type in ("cuda", "flagos")
            and not _is_fake_or_meta(inp)
            and not inp._is_zerotensor()
        ):
            plan = _transpose_plan(inp)
            if plan is not None:
                return _Clone.apply(inp, memory_format, plan)
        if size >= 2**20:
            return _generic_clone(inp, memory_format=memory_format)
    return _Clone.apply(inp, memory_format or torch.preserve_format, None)
