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

import torch
import triton
import triton.language as tl

from flag_gems.ops.sum import sum_dim as general_sum_dim
from flag_gems.ops.sum import sum_kernel_1, sum_kernel_2
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def sum_dense_pairs_kernel(inp, out, M, BLOCK_M: tl.constexpr):
    row_start = tl.program_id(0) * BLOCK_M
    rows = row_start + tl.arange(0, BLOCK_M)
    offsets = row_start * 2 + tl.arange(0, BLOCK_M * 2)
    data = tl.load(inp + offsets, offsets < M * 2, 0)
    left, right = tl.split(tl.reshape(data, (BLOCK_M, 2)))
    tl.store(out + rows, left + right, rows < M)


@libentry()
@triton.jit
def sum_streaming_rows_kernel(inp, out, N: tl.constexpr, BLOCK: tl.constexpr):
    # Each element is read once. Avoid filling the per-CU cache with the input.
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    base = inp + row * N + offsets
    values = tl.load(base, cache_modifier=".cg").to(tl.float64)
    for step in tl.static_range(1, N // BLOCK):
        values += tl.load(base + step * BLOCK, cache_modifier=".cg").to(tl.float64)
    if N % BLOCK:
        tail = (N // BLOCK) * BLOCK
        values += tl.load(base + tail, offsets < N - tail, 0, cache_modifier=".cg").to(
            tl.float64
        )
    tl.store(out + row, tl.sum(values, axis=0))


@libentry()
@triton.jit
def sum_bool_wide_rows_kernel(inp, out, N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, 4096)
    base = inp + row * N + cols
    count = tl.load(base).to(tl.int32) + tl.load(base + 4096).to(tl.int32)
    count += tl.load(base + 8192, cols < N - 8192, 0).to(tl.int32)
    tl.store(out + row, tl.sum(count, axis=0))


@libentry()
@triton.jit
def sum_short_rows_kernel(
    inp,
    out,
    M: tl.constexpr,
    N: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    COL_STRIDE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N).to(tl.int64)
    values = tl.load(
        inp + rows[:, None] * ROW_STRIDE + cols[None, :] * COL_STRIDE,
        (rows[:, None] < M) & (cols[None, :] < N),
        other=0,
    )
    totals = tl.sum(values, axis=1)
    tl.store(out + rows, totals, rows < M)


@libentry()
@triton.jit
def sum_bool_rows_kernel(inp, out, N: tl.constexpr, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    values = tl.load(inp + row * N + cols, cols < N, other=0)
    # A row has at most 16,384 elements, so its count fits in int32.
    tl.store(out + row, tl.sum(values.to(tl.int32), axis=0))


@libentry()
@triton.jit
def sum_packed_short_rows_kernel(
    inp,
    out,
    M: tl.constexpr,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    values = tl.load(
        inp + rows[:, None] * N + cols[None, :],
        (rows[:, None] < M) & (cols[None, :] < N),
        other=0,
    )
    tl.store(out + rows, tl.sum(values, axis=1), rows < M)


@libentry()
@triton.jit
def sum_unrolled_short_rows_kernel(
    inp, out, M: tl.constexpr, N: tl.constexpr, BLOCK_M: tl.constexpr
):
    # Assign one row to each lane, with no inter-lane reduction.
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    offset = rows * N
    total = tl.load(inp + offset, rows < M, other=0)
    for col in tl.static_range(1, N):
        total += tl.load(inp + offset + col, rows < M, other=0)
    tl.store(out + rows, total, rows < M)


@libentry()
@triton.jit
def sum_hygon_tail_kernel(inp, out, N: tl.constexpr, BLOCK_N: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    values = tl.load(inp + row * N + cols, cols < N, other=0).to(tl.float64)
    tl.store(out + row, tl.sum(values, axis=0))


def _unrolled_rows_config(n, m, dtype):
    if n == 2 and m >= 256:
        if m < 4096:
            return 32, 1
        return (128, 2) if m < 65536 else (256, 4)
    if n == 3 and (m >= 256 or (m > 0 and dtype == torch.float64)):
        if m < 4096:
            return 64, 1
        return (256, 4) if m < 262144 else (512, 4)
    if m >= 65536:
        if n == 5 and dtype == torch.float64:
            return 256, 4
        if (n in (10, 15) and dtype == torch.float64) or (
            n == 13 and dtype == torch.float32
        ):
            return 128, 2
    return None


def sum_dim(inp, dim=None, keepdim=False, *, dtype=None):
    """Specialize boolean and short rows, trailing pairs and one long row."""
    dims = [dim] if isinstance(dim, int) else dim
    if (
        inp.ndim > 0
        and isinstance(dims, (list, tuple))
        and len(dims) == 1
        and dims[0] in (-1, inp.ndim - 1)
        and inp.is_contiguous()
        and inp.dtype == torch.bool
        and (dtype is None or dtype == torch.int64)
        and 0 < inp.shape[-1] <= 16384
        and 0 < inp.numel() <= 2**31 - 16384
        and inp.numel() // inp.shape[-1] <= 65535
    ):
        logger.debug("GEMS_HYGON SUM_DIM BOOL_ROWS")
        n = inp.shape[-1]
        m = inp.numel() // n
        shape = (*inp.shape[:-1], 1) if keepdim else inp.shape[:-1]
        out = torch.empty(shape, dtype=torch.int64, device=inp.device)
        with torch_device_fn.device(inp.device):
            if 8192 < n <= 12288:
                sum_bool_wide_rows_kernel[(m,)](inp, out, n, num_warps=8)
            else:
                sum_bool_rows_kernel[(m,)](
                    inp,
                    out,
                    n,
                    triton.next_power_of_2(n),
                    num_warps=1 if n <= 128 else 4,
                )
        return out
    if (
        inp.ndim >= 3
        and isinstance(dims, (list, tuple))
        and len(dims) == 2
        and all(d in (-2, -1, inp.ndim - 2, inp.ndim - 1) for d in dims)
        and len({d % inp.ndim for d in dims}) == 2
        and inp.is_contiguous()
        and inp.dtype == torch.float32
        and (dtype is None or dtype == inp.dtype)
        and inp.numel() > 0
    ):
        n = inp.shape[-2] * inp.shape[-1]
        m = inp.numel() // n
        single_wave = 1024 <= n <= 2048 and 64 <= m <= 256
        if single_wave or 4096 <= n <= 16384:
            logger.debug("GEMS_HYGON SUM_DIM TRAILING_PAIR")
            shape = (*inp.shape[:-2], 1, 1) if keepdim else inp.shape[:-2]
            out = torch.empty(shape, dtype=inp.dtype, device=inp.device)
            with torch_device_fn.device(inp.device):
                block_n = 1024
                if (
                    8192 < n <= 12288
                    and inp.numel() + block_n <= 2**31 // inp.element_size()
                ):
                    sum_streaming_rows_kernel[(m,)](inp, out, n, block_n, num_warps=1)
                else:
                    sum_hygon_tail_kernel[(m,)](
                        inp,
                        out,
                        n,
                        triton.next_power_of_2(n),
                        num_warps=1 if single_wave else 4,
                    )
            return out
    if (
        inp.ndim > 0
        and isinstance(dims, (list, tuple))
        and len(dims) == 1
        and dims[0] in (-1, inp.ndim - 1)
        and inp.is_contiguous()
        and inp.dtype in (torch.float32, torch.float64)
        and (dtype is None or dtype == inp.dtype)
        # Bound the second pass to at most 4096 partial sums, and keep
        # the shared first-pass kernel's 32-bit indexing in range.
        and 16384 <= inp.shape[-1] <= 2**24
        and inp.numel() == inp.shape[-1]
    ):
        logger.debug("GEMS_HYGON SUM_DIM SPLIT_ROW")
        n = inp.numel()
        block_n = 4096
        parts = triton.cdiv(n, block_n)
        mid = torch.empty((parts,), dtype=inp.dtype, device=inp.device)
        shape = (*inp.shape[:-1], 1) if keepdim else inp.shape[:-1]
        out = torch.empty(shape, dtype=inp.dtype, device=inp.device)
        with torch_device_fn.device(inp.device):
            sum_kernel_1[(parts,)](inp, mid, n, block_n, num_warps=8)
            sum_kernel_2[(1,)](mid, out, parts, triton.next_power_of_2(parts))
        return out
    if (
        inp.ndim > 0
        and isinstance(dims, (list, tuple))
        and len(dims) == 1
        and dims[0] in (-1, inp.ndim - 1)
        and (inp.is_contiguous() or inp.ndim == 2)
        and inp.dtype in (torch.float32, torch.float64)
        and (dtype is None or dtype == inp.dtype)
        and inp.shape[-1] in (2, 3, 5, 7, 10, 13, 15, 32)
    ):
        n = inp.shape[-1]
        m = inp.numel() // n
        contiguous = inp.is_contiguous()
        # Bound byte offsets even for masked lanes of the largest tile.
        can_use_dense_rows = (
            contiguous and inp.numel() + 512 * n <= 2**31 // inp.element_size()
        )
        unrolled = (
            _unrolled_rows_config(n, m, inp.dtype) if can_use_dense_rows else None
        )
        if unrolled is None and m < (1024 if n == 2 else 8192):
            return general_sum_dim(inp, dim, keepdim, dtype=dtype)
        row_stride = inp.stride(0) if inp.ndim == 2 else n
        col_stride = inp.stride(-1)
        shape = (*inp.shape[:-1], 1) if keepdim else inp.shape[:-1]
        out = torch.empty(shape, dtype=inp.dtype, device=inp.device)
        # Small row counts need more workgroups; larger inputs amortize launch
        # and scheduling overhead by reducing multiple rows in each workgroup.
        if n == 3:
            block_m = 256
        elif n == 32 and m < 65536:
            block_m = 16
        else:
            block_m = 64
        with torch_device_fn.device(inp.device):
            if (
                can_use_dense_rows
                and n == 2
                and m >= 1024
                and inp.dtype == torch.float32
            ):
                logger.debug("GEMS_HYGON SUM_DIM DENSE_PAIRS")
                block_m = 256
                sum_dense_pairs_kernel[(triton.cdiv(m, block_m),)](
                    inp, out, m, block_m, num_warps=4
                )
                return out
            if unrolled is not None:
                logger.debug("GEMS_HYGON SUM_DIM UNROLLED_SHORT_ROWS")
                block_m, num_warps = unrolled
                sum_unrolled_short_rows_kernel[(triton.cdiv(m, block_m),)](
                    inp, out, m, n, block_m, num_warps=num_warps
                )
                return out
            if contiguous and n in (5, 15) and inp.numel() <= 2**31 - block_m * n:
                logger.debug("GEMS_HYGON SUM_DIM PACKED_SHORT_ROWS")
                num_warps = (
                    4
                    if can_use_dense_rows and n == 15 and inp.dtype == torch.float64
                    else 1
                )
                sum_packed_short_rows_kernel[(triton.cdiv(m, block_m),)](
                    inp,
                    out,
                    m,
                    n,
                    block_m,
                    triton.next_power_of_2(n),
                    num_warps=num_warps,
                )
                return out
            logger.debug("GEMS_HYGON SUM_DIM SHORT_ROWS")
            sum_short_rows_kernel[(triton.cdiv(m, block_m),)](
                inp,
                out,
                m,
                n,
                row_stride,
                col_stride,
                block_m,
                triton.next_power_of_2(n),
                num_warps=4,
            )
        return out
    return general_sum_dim(inp, dim, keepdim, dtype=dtype)
