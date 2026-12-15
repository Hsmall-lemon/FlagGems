"""Triton GEMM with each wave reusing B across multiple output row tiles."""

import triton
import triton.language as tl
import torch

from .mm_mmac_peel import consume_acc, pack64, unpack64


@triton.constexpr_function
def _two_rows_constraints():
    return ",".join([f"={{v{i}}}" for i in range(16)]
                    + [f"{{v{i}}}" for i in range(16, 22)]
                    + [str(i) for i in range(16)])


@triton.jit
def _two_rows(a0, a1, b, acc):
    args = unpack64(b) + unpack64(a0) + unpack64(a1)
    for i in tl.static_range(8):
        args += unpack64(acc[i])
    words = tl.inline_asm_elementwise(
        "v_mmac_16x16x4_f64 v[0:7], v[16:17], v[18:19], v[0:7]\n\t"
        "v_mmac_16x16x4_f64 v[8:15], v[16:17], v[20:21], v[8:15]",
        _two_rows_constraints(), args,
        dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32,
               tl.uint32, tl.uint32, tl.uint32, tl.uint32,
               tl.uint32, tl.uint32, tl.uint32, tl.uint32,
               tl.uint32, tl.uint32, tl.uint32, tl.uint32),
        is_pure=True, pack=1,
    )
    result = ()
    for i in tl.static_range(8):
        result += (pack64(words[2 * i], words[2 * i + 1]),)
    return result


@triton.jit
def wave_reuse_b(
    a, b, out, M: tl.constexpr, K: tl.constexpr, ROW_TILES: tl.constexpr,
    P: tl.constexpr, UNROLL: tl.constexpr, GROUP: tl.constexpr, ROW_FIRST: tl.constexpr,
    CACHE_A: tl.constexpr = "", CACHE_B: tl.constexpr = "", STORE: tl.constexpr = ".cs",
    PAIR_MMAC: tl.constexpr = False, SLOT_FIRST: tl.constexpr = False,
    PACK_STORE: tl.constexpr = False,
):
    pid = tl.program_id(0)
    row_groups: tl.constexpr = M // (16 * ROW_TILES)
    tl.static_assert(M % (16 * ROW_TILES) == 0 and row_groups % GROUP == 0 and P % 2 == 0)
    if ROW_FIRST:
        tile_m = pid // 8
        tile_n = pid % 8
    else:
        tile_m = pid // (GROUP * 8) * GROUP + pid % GROUP
        tile_n = pid // GROUP % 8
    lane = tl.arange(0, 64)
    pair_lane = tl.arange(0, 128)
    column = tile_n * 16 + lane % 16
    depth_pair = 2 * (pair_lane // 2 % 4) + pair_lane % 2
    source_lane = (lane % 16) * 4 + lane // 16
    accumulators = ()
    for _ in tl.static_range(ROW_TILES * 4):
        accumulators += (tl.full((64,), 0, tl.float64),)
    for step in tl.range(0, tl.cdiv(K, 4 * P), loop_unroll_factor=UNROLL):
        left = ()
        right = ()
        for pair in tl.static_range(P // 2):
            start = (step * P + pair * 2) * 4
            even = ()
            odd = ()
            for tile in tl.static_range(ROW_TILES):
                row = 16 * (tile_m * ROW_TILES + tile) + pair_lane // 8
                offset = start + depth_pair
                data = tl.load(a + row * K + offset, offset < K, 0, cache_modifier=CACHE_A)
                lo, hi = tl.split(tl.reshape(data, (64, 2)))
                even += (tl.gather(lo, source_lane, 0),)
                odd += (tl.gather(hi, source_lane, 0),)
            left += even + odd
            depth = start + 2 * (lane // 16)
            right += (tl.load(b + depth * 128 + column, depth < K, 0, cache_modifier=CACHE_B),
                      tl.load(b + (depth + 1) * 128 + column, depth + 1 < K, 0, cache_modifier=CACHE_B))
        for step_in_block in tl.static_range(P):
            if PAIR_MMAC:
                tl.static_assert(ROW_TILES == 2)
                accumulators = _two_rows(left[2 * step_in_block], left[2 * step_in_block + 1],
                                         right[step_in_block], accumulators)
            else:
                for tile in tl.static_range(ROW_TILES):
                    accumulators = consume_acc(right, left, accumulators, step_in_block, 0, tile, 1, ROW_TILES)
    if PACK_STORE:
        tl.static_assert(ROW_TILES == 2)
        positions = tl.arange(0, 128)
        row_pair = positions // 32 + tl.where(positions % 32 < 16, 0, 16)
        col_pair = tile_n * 16 + positions % 16
        for slot in tl.static_range(4):
            values = tl.interleave(accumulators[slot], accumulators[slot + 4])
            values = tl.reshape(tl.trans(tl.reshape(values, (4, 16, 2)), (0, 2, 1)), (128,))
            row = 32 * tile_m + row_pair + slot * 4
            tl.store(out + row * 128 + col_pair, values, cache_modifier=STORE)
    elif SLOT_FIRST:
        for slot in tl.static_range(4):
            for tile in tl.static_range(ROW_TILES):
                row = 16 * (tile_m * ROW_TILES + tile) + lane // 16 + slot * 4
                tl.store(out + row * 128 + column, accumulators[tile * 4 + slot], cache_modifier=STORE)
    else:
        for tile in tl.static_range(ROW_TILES):
            for slot in tl.static_range(4):
                row = 16 * (tile_m * ROW_TILES + tile) + lane // 16 + slot * 4
                tl.store(out + row * 128 + column, accumulators[tile * 4 + slot], cache_modifier=STORE)


def mm_k128_row_reuse(a, b):
    output = torch.empty((960, 128), device=a.device, dtype=a.dtype)
    wave_reuse_b[(240,)](
        a, b, output, 960, 128, 2, 8, 1, 1, True, num_warps=1, num_stages=1,
    )
    return output
