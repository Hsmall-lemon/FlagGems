# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl

from flag_gems.ops.mean import mean_dim as general_mean_dim
from flag_gems.runtime import torch_device_fn

from ..arch import get_hygon_arch


@triton.jit
def _mean_fp32_last_dim_kernel(
    inp,
    out,
    rows: tl.constexpr,
    width: tl.constexpr,
    height: tl.constexpr,
    heads: tl.constexpr,
    block_rows: tl.constexpr,
    block_cols: tl.constexpr,
    cache: tl.constexpr,
):
    row = tl.program_id(0) * block_rows + tl.arange(0, block_rows)
    col = tl.arange(0, block_cols)
    # Visit contiguous physical rows. For [1, heads, height, width] views
    # backed by [1, height, heads, width], write in logical output order.
    if heads == 1:
        out_row = row
    else:
        out_row = row % heads * height + row // heads

    ptrs = inp + row[:, None] * width + col[None, :]
    row_mask = row[:, None] < rows
    if block_cols < width:
        acc = tl.load(ptrs, row_mask, 0, cache_modifier=cache)
        for step in tl.static_range(1, width // block_cols):
            acc += tl.load(ptrs + step * block_cols, row_mask, 0, cache_modifier=cache)
        if width % block_cols:
            tail = width // block_cols * block_cols
            acc += tl.load(
                ptrs + tail,
                row_mask & (col[None, :] < width - tail),
                0,
                cache_modifier=cache,
            )
    else:
        acc = tl.load(ptrs, row_mask & (col[None, :] < width), 0, cache_modifier=cache)
    tl.store(out + out_row, tl.sum(acc, axis=1) * (1.0 / width), row < rows)


def _choose_tile(width, rows):
    if width == 2560:
        if rows <= 512:
            return 1, 2048, 1, ""
        if rows <= 8192:
            return 2, 2048, 1, ".cg"
        return 2, 2048, 4, ".cg"
    if rows <= 2048:
        return 2, 256, 1, ""
    if rows <= 16384:
        return 16, 256, 4, ""
    return 32, 256, 8, ".cg"


def _fast_layout(inp, dim, dtype):
    if inp.ndim < 2 or inp.dtype != torch.float32 or dtype not in (None, torch.float32):
        return None
    dims = (dim,) if isinstance(dim, int) else dim
    if not isinstance(dims, (list, tuple)) or len(dims) != 1:
        return None
    if not isinstance(dims[0], int) or dims[0] not in (-1, inp.ndim - 1):
        return None
    if inp.is_neg() or (inp.requires_grad and torch.is_grad_enabled()):
        return None

    width = inp.shape[-1]
    if width not in (256, 2560) or not 0 < inp.numel() < 2**31 - 32768:
        return None
    rows = inp.numel() // width
    if inp.is_contiguous():
        return rows, width, 1, 1
    if inp.ndim == 4 and inp.shape[0] == 1 and width == 256:
        _, heads, height, _ = inp.shape
        if inp.stride()[1:] == (width, heads * width, 1):
            return rows, width, height, heads
    return None


def mean_dim(inp, dim=None, keepdim=False, *, dtype=None):
    layout = _fast_layout(inp, dim, dtype)
    if layout is None or get_hygon_arch(inp.device) != "gfx938":
        return general_mean_dim(inp, dim, keepdim, dtype=dtype)

    rows, width, height, heads = layout
    block_rows, block_cols, warps, cache = _choose_tile(width, rows)
    shape = (*inp.shape[:-1], 1) if keepdim else inp.shape[:-1]
    out = torch.empty(shape, dtype=inp.dtype, device=inp.device)
    with torch_device_fn.device(inp.device):
        _mean_fp32_last_dim_kernel[(triton.cdiv(rows, block_rows),)](
            inp,
            out,
            rows,
            width,
            height,
            heads,
            block_rows,
            block_cols,
            cache,
            num_warps=warps,
        )
    return out
