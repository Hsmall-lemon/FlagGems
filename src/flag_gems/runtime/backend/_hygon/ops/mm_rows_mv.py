import triton
import triton.language as tl


@triton.jit
def rows_mv(A, B, C, M: tl.constexpr, K: tl.constexpr, AM: tl.constexpr,
            BK: tl.constexpr, ROWS: tl.constexpr, BLOCK: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    acc = tl.zeros((ROWS, BLOCK), tl.float64)
    for step in tl.static_range((K + BLOCK - 1) // BLOCK):
        depth = step * BLOCK + tl.arange(0, BLOCK)
        av = tl.load(A + rows[:, None] * AM + depth[None, :],
                     (rows[:, None] < M) & (depth[None, :] < K), 0)
        bv = tl.load(B + depth * BK, depth < K, 0)
        acc = tl.fma(av, bv[None, :], acc)
    tl.store(C + rows, tl.sum(acc, 1), rows < M)


@triton.jit
def compact_mv(A, B, C, M: tl.constexpr, ROWS: tl.constexpr, WIDTH: tl.constexpr,
               CACHE: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    r = tl.minimum(rows, M - 1)
    lanes = tl.arange(0, WIDTH)
    acc = tl.zeros((ROWS, WIDTH), tl.float32)
    for i in tl.static_range(0, 120, WIDTH):
        k = lanes + i
        a = tl.load(A + r[:, None] * 120 + k[None, :], k[None, :] < 120, 0.,
                    cache_modifier=CACHE)
        b = tl.load(B + k, k < 120, 0.)
        acc += a * b[None, :]
    tl.store(C + rows, tl.sum(acc, 1), rows < M)
