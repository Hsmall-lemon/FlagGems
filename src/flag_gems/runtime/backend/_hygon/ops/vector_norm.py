# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl

from flag_gems.ops.vector_norm import vector_norm as general_vector_norm
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import tl_extra_shim

from ..arch import get_hygon_arch


@triton.jit
def _fp64_short_row_l2_kernel(
    inp,
    out,
    rows: tl.constexpr,
    width: tl.constexpr,
    block_rows: tl.constexpr,
    block_cols: tl.constexpr,
):
    row = tl.program_id(0) * block_rows + tl.arange(0, block_rows)
    col = tl.arange(0, block_cols)
    ptr = inp + row[:, None] * width + col[None, :]
    row_mask = row[:, None] < rows
    acc = tl.full((block_rows, block_cols), 0, tl.float64)
    # Accumulate a few columns per lane so more rows share each wave.
    for step in tl.static_range(0, width // block_cols):
        values = tl.load(ptr + step * block_cols, row_mask, 0.0)
        acc = tl.fma(values, values, acc)
    if width % block_cols:
        values = tl.load(
            ptr + width // block_cols * block_cols,
            row_mask & (col[None, :] < width % block_cols),
            0.0,
        )
        acc = tl.fma(values, values, acc)
    total = tl.sum(acc, axis=1)
    tl.store(out + row, tl_extra_shim.sqrt(total), row < rows)


def _supports_short_row_l2(x, ord, dim, dtype):
    return (
        x.ndim == 2
        and x.dtype == torch.float64
        and dtype in (None, torch.float64)
        and ord == 2
        and isinstance(dim, (list, tuple))
        and len(dim) == 1
        and isinstance(dim[0], int)
        and dim[0] in (-1, 1)
        and x.shape[1] in (19, 38)
        and x.shape[0] >= 1024
        and x.numel() < 2**31 - 4096
        and x.is_contiguous()
        and not x.is_neg()
        and not (torch.is_grad_enabled() and x.requires_grad)
        and get_hygon_arch(x.device) == "gfx938"
    )


def vector_norm(x, ord=2, dim=None, keepdim=False, dtype=None):
    if not _supports_short_row_l2(x, ord, dim, dtype):
        return general_vector_norm(x, ord, dim, keepdim, dtype)

    rows, width = x.shape
    block_rows, block_cols, warps = (32, 4, 1) if width == 19 else (64, 16, 4)
    out = torch.empty((rows, 1) if keepdim else (rows,), dtype=x.dtype, device=x.device)
    with torch_device_fn.device(x.device):
        _fp64_short_row_l2_kernel[(triton.cdiv(rows, block_rows),)](
            x, out, rows, width, block_rows, block_cols, num_warps=warps
        )
    return out
