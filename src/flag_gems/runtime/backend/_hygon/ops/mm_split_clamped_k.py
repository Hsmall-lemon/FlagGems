import triton
import triton.language as tl
from .mm_mmac_rawclamp import mmac_tiled as rawpipe

@triton.jit
def split_part(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
               AM: tl.constexpr, AK: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr,
               CHUNK: tl.constexpr, TM: tl.constexpr, TN: tl.constexpr,
               WM: tl.constexpr, WARPS: tl.constexpr, DEPTH: tl.constexpr,
               GROUP: tl.constexpr = 1, KERNEL: tl.constexpr = rawpipe, UNROLL: tl.constexpr = 1,
               ATOMIC: tl.constexpr = False):
    part = tl.program_id(2)
    start = part * CHUNK
    lhs = A + start * AK
    rhs = B + start * BK
    dst = C if ATOMIC else C + part * M * N
    if K % CHUNK and K // CHUNK == 0:
        KERNEL(lhs, rhs, dst, M, N, K, AM, AK, BK, BN, TM, TN, WARPS, WM, DEPTH, GROUP, 1, False, UNROLL)
    elif K % CHUNK:
        if part < K // CHUNK:
            KERNEL(lhs, rhs, dst, M, N, CHUNK, AM, AK, BK, BN, TM, TN, WARPS, WM, DEPTH, GROUP, 1, False, UNROLL)
        else:
            KERNEL(lhs, rhs, dst, M, N, K % CHUNK, AM, AK, BK, BN, TM, TN, WARPS, WM, DEPTH, GROUP, 1, False, UNROLL)
    else:
        KERNEL(lhs, rhs, dst, M, N, CHUNK, AM, AK, BK, BN, TM, TN, WARPS, WM, DEPTH, GROUP, 1, False, UNROLL)
