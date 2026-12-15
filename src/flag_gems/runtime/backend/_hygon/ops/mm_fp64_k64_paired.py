"""Paired FP64 output columns with explicit Triton MMAC fragments."""

import torch
import triton
import triton.language as tl

from flag_gems.runtime.backend._hygon.ops.mm_mmac_peel import consume_acc
from .mm_fp64_k64_accumulate import accumulate_panel


@triton.jit
def fp64_paired(
    a, b, out, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    TM: tl.constexpr, PREFETCH: tl.constexpr, GROUP: tl.constexpr,
    UNROLL: tl.constexpr, COALESCE_A: tl.constexpr, PAIRED_B: tl.constexpr,
    STORE: tl.constexpr, ACACHE: tl.constexpr, BCACHE: tl.constexpr, FUSED: tl.constexpr, TN: tl.constexpr, PACK_K: tl.constexpr,
):
    tl.static_assert(M % (16 * TM) == 0 and N % (16 * TN) == 0 and K % (4 * PREFETCH) == 0)
    MTILES: tl.constexpr = M // (16 * TM)
    NTILES: tl.constexpr = N // (16 * TN)
    program = tl.program_id(0)
    row_start = (program // (GROUP * NTILES)) * GROUP
    group_rows = GROUP if MTILES % GROUP == 0 else tl.minimum(GROUP, MTILES - row_start)
    within = program % (GROUP * NTILES)
    row_start = (row_start + within % group_rows) * (16 * TM)
    col_start = (within // group_rows) * (16 * TN)

    lane = tl.arange(0, 64)
    pair_lane = tl.arange(0, 64 * TN)
    select_a = (lane % 16) * 4 + lane // 16
    pair_col = col_start + pair_lane % (16 * TN)
    col0 = col_start + TN * (lane % 16)
    zero = tl.full((64,), 0, tl.float64)
    acc = ()
    for _ in tl.static_range(4 * TM * TN):
        acc += (zero,)

    for step in tl.range(K // (4 * PREFETCH), loop_unroll_factor=UNROLL):
        lhs = ()
        rhs = ()
        if PACK_K:
            tl.static_assert(PREFETCH % 2 == 0)
            packed_a = tl.arange(0, 128)
            packed_row = row_start + packed_a // 8
            packed_depth = 2 * (packed_a // 2 % 4) + packed_a % 2
            for depth_pair in tl.static_range(PREFETCH // 2):
                values = ()
                start = (step * PREFETCH + 2 * depth_pair) * 4
                for i in tl.static_range(TM):
                    vector = tl.load(a + (packed_row + i * 16) * K + start + packed_depth, cache_modifier=ACACHE)
                    values += tl.split(tl.reshape(vector, (64, 2)))
                for half in tl.static_range(2):
                    for i in tl.static_range(TM):
                        lhs += (tl.gather(values[2 * i + half], select_a, 0),)
        for fragment in tl.static_range(PREFETCH):
            if PACK_K:
                k = (step * PREFETCH + 2 * (fragment // 2)) * 4 + fragment % 2
                k_lane = k + 2 * (lane // 16)
                pair_k_lane = k + 2 * (pair_lane // (16 * TN))
            else:
                k = (step * PREFETCH + fragment) * 4
                k_lane = k + lane // 16
                pair_k_lane = k + pair_lane // (16 * TN)
                for i in tl.static_range(TM):
                    if COALESCE_A:
                        row = row_start + i * 16 + lane // 4
                        tile = tl.load(a + row * K + k + lane % 4, cache_modifier=ACACHE)
                        lhs += (tl.gather(tile, select_a, 0),)
                    else:
                        row = row_start + i * 16 + lane % 16
                        lhs += (tl.load(a + row * K + k_lane),)
            if PAIRED_B:
                right = tl.load(b + pair_k_lane * N + pair_col, cache_modifier=BCACHE)
                if TN == 2:
                    rhs += tl.split(tl.reshape(right, (64, 2)))
                else:
                    b02, b13 = tl.split(tl.reshape(right, (64, 2, 2)))
                    b0, b2 = tl.split(b02)
                    b1, b3 = tl.split(b13)
                    rhs += (b0, b1, b2, b3)
            else:
                bptr = b + k_lane * N + col0
                for j in tl.static_range(TN):
                    rhs += (tl.load(bptr + j),)
        if FUSED:
            acc = accumulate_panel(lhs, rhs, acc, TM, TN, PREFETCH)
        else:
            for fragment in tl.static_range(PREFETCH):
                for j in tl.static_range(TN):
                    for i in tl.static_range(TM):
                        acc = consume_acc(rhs, lhs, acc, fragment, j, i, TN, TM)

    for i in tl.static_range(TM):
        for slot in tl.static_range(4):
            x0 = acc[4 * i + slot]
            x1 = acc[4 * (TM + i) + slot]
            if TN == 2:
                packed = tl.interleave(x0, x1)
            else:
                x2 = acc[4 * (2 * TM + i) + slot]
                x3 = acc[4 * (3 * TM + i) + slot]
                packed = tl.interleave(tl.interleave(x0, x2), tl.interleave(x1, x3))
            row = row_start + 16 * i + pair_lane // (16 * TN) + 4 * slot
            tl.store(out + row * N + pair_col, packed, cache_modifier=STORE)


def fp64_paired_mm(a, b):
    out = torch.empty((2208, 512), dtype=a.dtype, device=a.device)
    fp64_paired[(2208 // 32 * (512 // 32),)](
        a, b, out, 2208, 512, 64, 2, 4, 1, 2, True, True, '.cs', '', '', True, 2, True,
        num_warps=1, num_stages=1,
    )
    return out
