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

"""Cooperatively load B panels and share them between FP64 MMAC waves."""

from triton.experimental import gluon as g
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import BlockedLayout, SwizzledSharedLayout

from .mm_mmac_swizzle import consume
from .mm_specialized.mm_mmac_swizzle import parts, rev


@g.jit
def fp64_k89_shared_deep(
    A, B, C, M: gl.constexpr, N: gl.constexpr, K: gl.constexpr,
    AM: gl.constexpr, BK: gl.constexpr, BN: gl.constexpr, W: gl.constexpr, ROWS_PER_WAVE: gl.constexpr, P: gl.constexpr,
    SWIZZLE: gl.constexpr, PIPE: gl.constexpr, GROUP: gl.constexpr, STORE: gl.constexpr, SKIP: gl.constexpr, BCACHE: gl.constexpr, PACKA: gl.constexpr,
):
    ROWS: gl.constexpr = W * ROWS_PER_WAVE * 16
    L: gl.constexpr = BlockedLayout([1], [64], [W], [0])
    C2: gl.constexpr = BlockedLayout([2], [64], [W], [0])
    BP: gl.constexpr = BlockedLayout([1, 1, 2], [1, 1, 64], [W, 1, 1], [2, 1, 0])
    SM: gl.constexpr = SwizzledSharedLayout(2, 1, SWIZZLE, [2, 1, 0])
    M_TILES: gl.constexpr = (M + ROWS - 1) // ROWS
    N_TILES: gl.constexpr = (N + 31) // 32
    if GROUP < 0:
        cta_row = gl.program_id(1)
        cta_col = gl.program_id(0)
    elif GROUP == 0:
        cta_row = gl.program_id(0)
        cta_col = gl.program_id(1)
    else:
        gl.static_assert(N_TILES % GROUP == 0)
        linear = gl.program_id(0)
        cta_row = linear // GROUP % M_TILES
        cta_col = linear // (GROUP * M_TILES) * GROUP + linear % GROUP
    row_base = cta_row * ROWS
    col_base = cta_col * 32
    x = gl.arange(0, W * 64, layout=L)
    lane = x % 64
    warp = x // 64
    row = row_base + warp * ROWS_PER_WAVE * 16 + lane % 16
    x2 = gl.arange(0, W * 128, layout=C2)
    b_idx = gl.arange(0, P * 128, layout=C2)
    b_col = gl.minimum(col_base + b_idx % 32, N - 1)
    b_d = b_idx // 32

    if PACKA:
        ROW_DEPTH: gl.constexpr = BlockedLayout([1, PACKA], [16, 4], [W, 1], [1, 0])
        gl.static_assert(ROWS_PER_WAVE == 1)
        panel_row = row_base + gl.arange(0, 16 * W, layout=gl.SliceLayout(1, ROW_DEPTH))
        panel_k = gl.arange(0, 4 * P, layout=gl.SliceLayout(0, ROW_DEPTH))

    acc = ()
    for _ in gl.static_range(8 * ROWS_PER_WAVE):
        acc += (gl.full((W * 64,), 0, gl.float64, L),)

    b_layout: gl.constexpr = BlockedLayout([2, 1], [32, 2], [1, W], [0, 1])
    panels: gl.constexpr = (K + 4 * P - 1) // (4 * P)
    depth = gl.arange(0, 4 * P * panels, layout=gl.SliceLayout(1, b_layout))
    cols = gl.minimum(col_base + gl.arange(0, 32, layout=gl.SliceLayout(0, b_layout)), N - 1)
    b = gl.load(B + depth[:, None] * BK + cols[None, :] * BN,
                depth[:, None] < K, 0, cache_modifier=BCACHE)
    shared_b_panels = gl.allocate_shared_memory(
        gl.float64, (1, P * panels, 128), SM, value=gl.reshape(b, (1, P * panels, 128))
    )
    for step in gl.static_range(panels):
        base = step * 4 * P
        shared = shared_b_panels.slice(step * P, P, dim=1)
        loaded = shared.load(BP).to(gl.uint64, bitcast=True)
        shared_b = (loaded | gl.full((W, P, 128), 0, gl.uint64, BP)).to(gl.float64, bitcast=True)
        z = gl.reshape(shared_b, (W, P, 64, 2))
        z = gl.reshape(gl.permute(z, (0, 2, 1, 3)), (W * 64, P, 2))
        low, high = gl.split(z)
        right_low = parts(low, W, P)
        right_high = parts(high, W, P)
        if PACKA:
            depth_a = base + panel_k
            ptr_a = A + gl.minimum(panel_row[:, None], M - 1) * AM + depth_a[None, :]
            if (step + 1) * 4 * P <= K:
                val_a = gl.load(ptr_a)
            else:
                val_a = gl.load(ptr_a, depth_a[None, :] < K, 0)
            val_a = gl.permute(gl.reshape(val_a, (W, 16, P, 4)), (0, 3, 1, 2))
            fragments = gl.reshape(val_a, (W * 64, P))
            packed_layout: gl.constexpr = BlockedLayout([1, P], [64, 1], [W, 1], [1, 0])
            li = parts(gl.convert_layout(fragments, packed_layout), W, P)
        lhs = ()
        rhs = ()
        for fragment in gl.static_range(P):
            depth = base + fragment * 4 + lane // 16
            for row_tile in gl.static_range(ROWS_PER_WAVE):
                address = A + gl.minimum(row + row_tile * 16, M - 1) * AM + depth
                if PACKA:
                    lhs += (gl.convert_layout(gl.reshape(li[rev(fragment, P)], (W * 64,)), L),)
                elif (step * P + fragment + 1) * 4 <= K:
                    lhs += (gl.load(address),)
                else:
                    lhs += (gl.load(address, depth < K, 0),)
            rhs += (gl.convert_layout(gl.reshape(right_low[rev(fragment, P)], (W * 64,)), L),
                    gl.convert_layout(gl.reshape(right_high[rev(fragment, P)], (W * 64,)), L))
        for fragment in gl.static_range(P):
            if not SKIP or (step * P + fragment) * 4 < K:
                for column in gl.static_range(2):
                    for row_tile in gl.static_range(ROWS_PER_WAVE):
                        acc = consume(rhs, lhs, acc, fragment, column, row_tile, 2, ROWS_PER_WAVE)

    for row_tile in gl.static_range(ROWS_PER_WAVE):
        for slot in gl.static_range(4):
            out_row = row_base + (x2 // 128 * ROWS_PER_WAVE + row_tile) * 16 + x2 % 128 // 32 + slot * 4
            out_col = col_base + x2 % 32
            lo = acc[4 * row_tile + slot]
            hi = acc[4 * (ROWS_PER_WAVE + row_tile) + slot]
            pair = gl.convert_layout(gl.reshape(gl.join(lo, hi), (W * 128,)), C2)
            gl.store(C + out_row * N + out_col, pair, (out_row < M) & (out_col < N), cache_modifier=STORE)
