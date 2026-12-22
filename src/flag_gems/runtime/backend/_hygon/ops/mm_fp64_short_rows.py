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

"""Reuse FP64 right-hand values across rows for short reductions."""

import torch
import triton
import triton.language as tl


@triton.jit
def mm_short_rows(
    a, b, out, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    ROWS: tl.constexpr, COLS: tl.constexpr, UNROLL: tl.constexpr,
    STORE: tl.constexpr, SWAP_GRID: tl.constexpr, EVEN_M: tl.constexpr = False,
):
    tile_row = tl.program_id(1 if SWAP_GRID else 0)
    tile_col = tl.program_id(0 if SWAP_GRID else 1)
    cols = tile_col * COLS + tl.arange(0, COLS)
    tl.multiple_of(cols, 2)
    b = b + cols * K
    b0 = tl.load(b)
    b1 = tl.load(b + 1)
    b2 = tl.load(b + 2)
    b3 = tl.load(b + 3)
    if K == 6:
        b4 = tl.load(b + 4)
        b5 = tl.load(b + 5)

    for i in tl.range(ROWS, loop_unroll_factor=UNROLL):
        row = tile_row * ROWS + i
        a_row = a + row * K
        if EVEN_M:
            a0 = tl.load(a_row)
            a1 = tl.load(a_row + 1)
            a2 = tl.load(a_row + 2)
            a3 = tl.load(a_row + 3)
        else:
            a0 = tl.load(a_row, row < M, 0.0)
            a1 = tl.load(a_row + 1, row < M, 0.0)
            a2 = tl.load(a_row + 2, row < M, 0.0)
            a3 = tl.load(a_row + 3, row < M, 0.0)
        value = tl.fma(a1, b1, a0 * b0)
        value = tl.fma(a2, b2, value)
        value = tl.fma(a3, b3, value)
        if K == 6:
            if EVEN_M:
                a4 = tl.load(a_row + 4)
                a5 = tl.load(a_row + 5)
            else:
                a4 = tl.load(a_row + 4, row < M, 0.0)
                a5 = tl.load(a_row + 5, row < M, 0.0)
            value = tl.fma(a4, b4, value)
            value = tl.fma(a5, b5, value)
        if EVEN_M:
            tl.store(out + row * N + cols, value, cache_modifier=STORE)
        else:
            tl.store(out + row * N + cols, value, row < M, cache_modifier=STORE)


def short_rows(a, b, config):
    m, k = a.shape
    n = b.shape[1]
    rows, cols, warps, unroll = config
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    mm_short_rows[(triton.cdiv(n, cols), triton.cdiv(m, rows))](
        a, b, out, m, n, k, rows, cols, unroll, ".cs", True,
        EVEN_M=(m % rows == 0),
        num_warps=warps,
    )
    return out
