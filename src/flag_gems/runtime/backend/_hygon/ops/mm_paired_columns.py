import triton
import triton.language as tl
from .mm_mmac_peel import consume_acc


@triton.jit
def paired_columns(a, b, out, K: tl.constexpr, N: tl.constexpr,
                   P: tl.constexpr, GROUP: tl.constexpr, UNROLL: tl.constexpr,
                   PACK_A: tl.constexpr):
    tl.static_assert(K % (4 * P) == 0 and P % 2 == 0 and N % 32 == 0)
    pid = tl.program_id(0)
    row_tile = pid // (GROUP * (N // 32)) * GROUP + pid % GROUP
    col_tile = pid // GROUP % (N // 32)
    lane = tl.arange(0, 64)
    pair = tl.arange(0, 128)
    col = col_tile * 32 + pair % 32
    acc = ()
    for i in tl.static_range(8):
        acc += (tl.full((64,), 0, tl.float64),)
    for block in tl.range(0, K // (4 * P), loop_unroll_factor=UNROLL):
        left = ()
        right = ()
        for i in tl.static_range(P // 2):
            start = block * (4 * P) + 8 * i
            if PACK_A:
                x = tl.load(a + (row_tile * 16 + pair // 8) * K + start + pair % 8)
                lo, hi = tl.split(tl.reshape(x, (64, 2)))
                source = lane % 16 * 4 + lane // 16
                left += (tl.gather(lo, source, 0), tl.gather(hi, source, 0))
            else:
                pos = (row_tile * 16 + lane % 16) * K + start + lane // 16
                left += (tl.load(a + pos), tl.load(a + pos + 4))
            for j in tl.static_range(2):
                if PACK_A:
                    depth = start + 2 * (pair // 32) + j
                else:
                    depth = start + pair // 32 + 4 * j
                y = tl.load(b + depth * N + col)
                even, odd = tl.split(tl.reshape(y, (64, 2)))
                right += (even, odd)
        for i in tl.static_range(P):
            for parity in tl.static_range(2):
                acc = consume_acc(right, left, acc, i, parity, 0, 2, 1)
    for slot in tl.static_range(4):
        row = row_tile * 16 + pair // 32 + slot * 4
        tl.store(out + row * N + col, tl.interleave(acc[slot], acc[slot + 4]))


@triton.jit
def paired_columns_safe(
    a,
    b,
    out,
    K: tl.constexpr,
    N: tl.constexpr,
    P: tl.constexpr,
    GROUP: tl.constexpr,
    UNROLL: tl.constexpr,
):
    """Single-wave FP64 MMAC waiting vmcnt(0) before ds_bpermute across HBM channels."""
    tl.static_assert(K % (4 * P) == 0 and P % 2 == 0 and N % 32 == 0)
    pid = tl.program_id(0)
    row_tile = pid // (GROUP * (N // 32)) * GROUP + pid % GROUP
    col_tile = pid // GROUP % (N // 32)
    lane = tl.arange(0, 64)
    pair = tl.arange(0, 128)
    col = col_tile * 32 + pair % 32
    source = lane % 16 * 4 + lane // 16
    acc = ()
    for _ in tl.static_range(8):
        acc += (tl.full((64,), 0, tl.float64),)
    for block in tl.range(0, K // (4 * P), loop_unroll_factor=UNROLL):
        raw_a = ()
        right = ()
        for i in tl.static_range(P // 2):
            start = block * (4 * P) + 8 * i
            x = tl.load(a + (row_tile * 16 + pair // 8) * K + start + pair % 8)
            raw_a += (x,)
            for j in tl.static_range(2):
                depth = start + 2 * (pair // 32) + j
                y = tl.load(b + depth * N + col)
                even, odd = tl.split(tl.reshape(y, (64, 2)))
                right += (even, odd)
        left = ()
        for i in tl.static_range(P // 2):
            lo, hi = tl.split(tl.reshape(raw_a[i], (64, 2)))
            if i == 0:
                lo = tl.inline_asm_elementwise(
                    "s_waitcnt vmcnt(0)", "=v,0", [lo], dtype=tl.float64, is_pure=False, pack=1
                )
            left += (tl.gather(lo, source, 0), tl.gather(hi, source, 0))
        for i in tl.static_range(P):
            for parity in tl.static_range(2):
                acc = consume_acc(right, left, acc, i, parity, 0, 2, 1)
    for slot in tl.static_range(4):
        row = row_tile * 16 + pair // 32 + slot * 4
        tl.store(out + row * N + col, tl.interleave(acc[slot], acc[slot + 4]))
