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

"""Paired FP64 column tiles for short-K gfx938 matrix multiplies."""

import torch
import triton
import triton.language as tl

from .mm_mmac_peel import consume_acc


@triton.jit
def fp64_wave(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, GROUP_ROWS: tl.constexpr):
    # Each wave owns a 16 x 32 output tile with adjacent columns paired.
    col_tiles: tl.constexpr = N // 32
    prefetch: tl.constexpr = 4
    tl.static_assert(M % (16 * GROUP_ROWS) == 0 and N % 32 == 0)
    program = tl.program_id(0)
    tile_m = (program // (GROUP_ROWS * col_tiles)) * GROUP_ROWS + program % GROUP_ROWS
    tile_n = program % (GROUP_ROWS * col_tiles) // GROUP_ROWS

    lane = tl.arange(0, 64)
    paired_lane = tl.arange(0, 128)
    a_row = tile_m * 16 + lane % 16
    col = tile_n * 32 + paired_lane % 32
    accumulators = ()
    for _ in tl.static_range(8):
        accumulators += (tl.full((64,), 0, tl.float64),)

    for step in range(tl.cdiv(K, 4 * prefetch)):
        left = ()
        right = ()
        for fragment in tl.static_range(prefetch):
            start = (step * prefetch + fragment) * 4
            a_depth = start + lane // 16
            b_depth = start + paired_lane // 32
            left += (tl.load(A + a_row * K + a_depth, a_depth < K, 0),)
            values = tl.load(B + b_depth * N + col, b_depth < K, 0)
            low, high = tl.split(tl.reshape(values, (64, 2)))
            right += (low, high)
        for fragment in tl.static_range(prefetch):
            for column in tl.static_range(2):
                accumulators = consume_acc(right, left, accumulators, fragment, column, 0, 2, 1)

    for slot in tl.static_range(4):
        row = tile_m * 16 + paired_lane // 32 + slot * 4
        values = tl.interleave(accumulators[slot], accumulators[4 + slot])
        tl.store(C + row * N + col, values, cache_modifier=".cs")


@triton.jit
def fp64_paired(a, b, out, M: tl.constexpr, PREFETCH: tl.constexpr, GROUP: tl.constexpr):
    program = tl.program_id(0)
    base = program // (GROUP * 8) * GROUP
    group_rows = tl.minimum(M // 16 - base, GROUP)
    tile_m = base + (program % (GROUP * 8)) % group_rows
    tile_n = (program % (GROUP * 8)) // group_rows

    lane = tl.arange(0, 64)
    pair_lane = tl.arange(0, 128)
    input_row = tile_m * 16 + pair_lane // 8
    a_depth = (pair_lane // 2 % 4) * 2 + pair_lane % 2
    source_lane = (lane % 16) * 4 + lane // 16
    col = tile_n * 16 + lane % 16
    zero = tl.full((64,), 0, tl.float64)
    acc = (zero, zero, zero, zero)

    for step in tl.range(0, 128 // (4 * PREFETCH), loop_unroll_factor=1):
        lhs = ()
        rhs = ()
        for pair in tl.static_range(PREFETCH // 2):
            a_k = (step * PREFETCH + 2 * pair) * 4 + a_depth
            vector = tl.load(a + input_row * 128 + a_k, a_k < 128, 0)
            a0, a1 = tl.split(tl.reshape(vector, (64, 2)))
            lhs += (tl.gather(a0, source_lane, 0), tl.gather(a1, source_lane, 0))
        for item in tl.static_range(PREFETCH):
            b_k = (step * PREFETCH + (item // 2) * 2) * 4 + 2 * (lane // 16) + item % 2
            rhs += (tl.load(b + b_k * 128 + col, b_k < 128, 0),)
        for item in tl.static_range(PREFETCH):
            acc = consume_acc(rhs, lhs, acc, item, 0, 0, 1, 1)

    for slot in tl.static_range(4):
        row = tile_m * 16 + lane // 16 + slot * 4
        tl.store(out + row * 128 + col, acc[slot], cache_modifier=".cs")


def fp64_paired_mm(a, b):
    rows = a.shape[0]
    out = torch.empty((rows, 128), dtype=a.dtype, device=a.device)
    fp64_paired[(rows // 16 * 8,)](a, b, out, rows, 8, 2, num_warps=1, num_stages=1)
    return out
