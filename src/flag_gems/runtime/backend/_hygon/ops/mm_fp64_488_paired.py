"""Independent FP64 MMAC tiles with explicit per-wave Gluon layouts."""

import torch
from triton.experimental import gluon as g
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import BlockedLayout

from flag_gems.runtime.backend._hygon.ops.mm_mmac_swizzle import pack64, unpack64
from .mm_fp64_488_accumulate import accumulate_panel


@g.jit
def packed_shuffle(left0, left1, lane):
    address = (((lane % 16) * 4 + lane // 16) * 4).to(gl.uint32)
    a0, a1 = unpack64(left0)
    b0, b1 = unpack64(left1)
    x0, x1, y0, y1 = gl.inline_asm_elementwise(
        "ds_bpermute_b32 $0, $4, $5\n\t"
        "ds_bpermute_b32 $1, $4, $6\n\t"
        "ds_bpermute_b32 $2, $4, $7\n\t"
        "ds_bpermute_b32 $3, $4, $8\n\t"
        "s_waitcnt lgkmcnt(0)",
        "=&v,=&v,=&v,=&v,v,v,v,v,v", [address, a0, a1, b0, b1],
        dtype=(gl.uint32, gl.uint32, gl.uint32, gl.uint32), is_pure=True, pack=1,
    )
    return pack64(x0, x1), pack64(y0, y1)


@g.jit
def load_panel(
    a, b, left_row, left_depth, col, pair_lane, lane, step,
    K: gl.constexpr, N: gl.constexpr, TM: gl.constexpr,
    WAVES: gl.constexpr, PREFETCH: gl.constexpr,
):
    LAYOUT: gl.constexpr = BlockedLayout([1], [64], [WAVES], [0])
    lhs = ()
    rhs = ()
    for depth_pair in gl.static_range(PREFETCH // 2):
        start = (step * PREFETCH + 2 * depth_pair) * 4
        values = ()
        for row in gl.static_range(TM):
            vector = gl.load(a + (left_row + row * 16) * K + start + left_depth)
            x0, x1 = gl.split(gl.reshape(vector, (WAVES * 64, 2)))
            values += packed_shuffle(gl.convert_layout(x0, LAYOUT), gl.convert_layout(x1, LAYOUT), lane)
        for half in gl.static_range(2):
            for row in gl.static_range(TM):
                lhs += (values[2 * row + half],)
            vector = gl.load(b + (start + half + 2 * (pair_lane // 32)) * N + col)
            x0, x1 = gl.split(gl.reshape(vector, (WAVES * 64, 2)))
            rhs += (gl.convert_layout(x0, LAYOUT), gl.convert_layout(x1, LAYOUT))
    return lhs, rhs


@g.jit
def fp64_paired(
    a, b, out, M: gl.constexpr, N: gl.constexpr, K: gl.constexpr,
    TM: gl.constexpr, PREFETCH: gl.constexpr, GROUP: gl.constexpr,
    WAVES: gl.constexpr, STORE: gl.constexpr, PIPE: gl.constexpr,
):
    LAYOUT: gl.constexpr = BlockedLayout([1], [64], [WAVES], [0])
    PAIRS: gl.constexpr = BlockedLayout([2], [64], [WAVES], [0])
    MTILES: gl.constexpr = M // (16 * TM)
    NTILES: gl.constexpr = N // 32
    gl.static_assert(M % (16 * TM) == 0 and N % 32 == 0 and K % (4 * PREFETCH) == 0)
    gl.static_assert((MTILES * NTILES) % WAVES == 0 and PREFETCH % 2 == 0)

    lane = gl.arange(0, WAVES * 64, layout=LAYOUT) % 64
    packed = gl.arange(0, WAVES * 128, layout=PAIRS)
    pair_lane = packed % 128
    tile = gl.program_id(0) * WAVES + packed // 128
    group_start = (tile // (GROUP * NTILES)) * GROUP
    group_rows = GROUP if MTILES % GROUP == 0 else gl.minimum(GROUP, MTILES - group_start)
    within = tile % (GROUP * NTILES)
    row_start = (group_start + within % group_rows) * (16 * TM)
    col_start = (within // group_rows) * 32
    col = col_start + pair_lane % 32
    left_row = row_start + pair_lane // 8
    left_depth = 2 * (pair_lane // 2 % 4) + pair_lane % 2

    zero = gl.full((WAVES * 64,), 0, gl.float64, LAYOUT)
    acc = ()
    for _ in gl.static_range(8 * TM):
        acc += (zero,)

    STEPS: gl.constexpr = K // (4 * PREFETCH)
    if PIPE:
        lhs, rhs = load_panel(a, b, left_row, left_depth, col, pair_lane, lane, 0, K, N, TM, WAVES, PREFETCH)
        for step in range(1, STEPS):
            next_lhs, next_rhs = load_panel(a, b, left_row, left_depth, col, pair_lane, lane, step, K, N, TM, WAVES, PREFETCH)
            acc = accumulate_panel(lhs, rhs, acc, TM, PREFETCH)
            lhs, rhs = next_lhs, next_rhs
        acc = accumulate_panel(lhs, rhs, acc, TM, PREFETCH)
    else:
        for step in range(STEPS):
            lhs, rhs = load_panel(a, b, left_row, left_depth, col, pair_lane, lane, step, K, N, TM, WAVES, PREFETCH)
            acc = accumulate_panel(lhs, rhs, acc, TM, PREFETCH)

    for row in gl.static_range(TM):
        for slot in gl.static_range(4):
            even = acc[4 * row + slot]
            odd = acc[4 * (TM + row) + slot]
            pair = gl.reshape(gl.join(even, odd), (WAVES * 128,))
            pair = gl.convert_layout(pair, PAIRS)
            out_row = row_start + 16 * row + pair_lane // 32 + 4 * slot
            gl.store(out + out_row * N + col, pair, cache_modifier=STORE)


def fp64_paired_mm(a, b):
    out = torch.empty((2208, 1280), dtype=a.dtype, device=a.device)
    fp64_paired[(2208 // (16 * 2) * (1280 // 32) // 4,)](
        a, b, out, 2208, 1280, 64, 2, 8, 1, 4, '.cs', False,
        num_warps=4, num_stages=1,
    )
    return out
