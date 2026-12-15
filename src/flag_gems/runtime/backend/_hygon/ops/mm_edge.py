import triton
import triton.language as tl


@triton.jit
def edge_mm(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
            AM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr,
            TM: tl.constexpr, TN: tl.constexpr):
    rows = tl.program_id(0) * TM + tl.arange(0, TM)
    cols = tl.program_id(1) * TN + tl.arange(0, TN)
    arow = tl.where(rows < M, rows, 0)
    bcol = tl.where(cols < N, cols, 0)
    acc = tl.zeros((TM, TN), tl.float32)
    for block in tl.static_range(K // 16):
        depth = block * 16 + tl.arange(0, 16)
        left = tl.load(A + arow[:, None] * AM + depth[None, :])
        right = tl.load(B + depth[:, None] * BK + bcol[None, :] * BN)
        acc = tl.dot(left, right, acc, input_precision="ieee")
    for tail in tl.static_range(K % 16):
        idx = K // 16 * 16 + tail
        av = tl.load(A + arow * AM + idx)
        bv = tl.load(B + idx * BK + bcol * BN)
        acc = tl.fma(av[:, None], bv[None, :], acc)
    tl.store(C + rows[:, None] * N + cols[None, :], acc, (rows[:, None] < M) & (cols[None, :] < N))
