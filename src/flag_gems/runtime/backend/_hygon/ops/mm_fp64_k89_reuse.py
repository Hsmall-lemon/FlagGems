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

"""FP64 paired-column MMAC tiles that reuse B across output rows."""

from triton.experimental import gluon as g
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import BlockedLayout

from .mm_mmac_swizzle import consume


@g.jit
def fp64_k89_reuse(
    A, B, C, M: gl.constexpr, N: gl.constexpr, ROW_TILES: gl.constexpr,
):
    # One wave reuses each adjacent pair of B fragments across several 16-row tiles.
    DEPTH: gl.constexpr = 89
    PREFETCH: gl.constexpr = 4
    ROWS: gl.constexpr = 16 * ROW_TILES
    M_TILES: gl.constexpr = M // ROWS
    N_TILES: gl.constexpr = N // 32
    GROUP: gl.constexpr = 4
    LANES: gl.constexpr = BlockedLayout([1], [64], [1], [0])
    PAIRS: gl.constexpr = BlockedLayout([2], [64], [1], [0])
    gl.static_assert(M % ROWS == 0 and N % 32 == 0)

    program = gl.program_id(0)
    group_start = program // (GROUP * N_TILES) * GROUP
    group_rows = GROUP if M_TILES % GROUP == 0 else gl.minimum(GROUP, M_TILES - group_start)
    local_tile = program % (GROUP * N_TILES)
    row_start = (group_start + local_tile % group_rows) * ROWS
    col_start = local_tile // group_rows * 32
    lane = gl.arange(0, 64, layout=LANES)
    pair_lane = gl.arange(0, 128, layout=PAIRS)
    col = col_start + pair_lane % 32
    row = row_start + lane % 16

    acc = ()
    for _ in gl.static_range(8 * ROW_TILES):
        acc += (gl.full((64,), 0, gl.float64, LANES),)

    for step in range((DEPTH + 4 * PREFETCH - 1) // (4 * PREFETCH)):
        lhs = ()
        rhs = ()
        for fragment in gl.static_range(PREFETCH):
            k_start = (step * PREFETCH + fragment) * 4
            a_depth = k_start + lane // 16
            b_depth = k_start + pair_lane // 32
            for row_tile in gl.static_range(ROW_TILES):
                a_row = row + row_tile * 16
                lhs += (gl.load(A + a_row * DEPTH + a_depth, a_depth < DEPTH, 0),)
            b_pair = gl.load(B + b_depth * N + col, b_depth < DEPTH, 0)
            low, high = gl.split(gl.reshape(b_pair, (64, 2)))
            rhs += (gl.convert_layout(low, LANES), gl.convert_layout(high, LANES))
        for fragment in gl.static_range(PREFETCH):
            for column in gl.static_range(2):
                for row_tile in gl.static_range(ROW_TILES):
                    acc = consume(rhs, lhs, acc, fragment, column, row_tile, 2, ROW_TILES)

    for row_tile in gl.static_range(ROW_TILES):
        for slot in gl.static_range(4):
            out_row = row_start + 16 * row_tile + pair_lane // 32 + 4 * slot
            low = acc[4 * row_tile + slot]
            high = acc[4 * (ROW_TILES + row_tile) + slot]
            pair = gl.convert_layout(gl.reshape(gl.join(low, high), (128,)), PAIRS)
            gl.store(C + out_row * N + col, pair, cache_modifier=".cs")
