# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Full-precision BMM for the measured SFNO contraction layouts."""

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from .sfno_tiled import target_arch


def matches_real(a, b):
    if a.ndim != 3 or b.ndim != 3 or a.dtype != torch.float32 or b.dtype != a.dtype:
        return False
    batch, m, k = a.shape
    n = b.shape[2]
    return (
        (batch, m) == (240, 384)
        and (n, k) in ((240, 240), (721, 240), (240, 721))
        and b.shape[:2] == (batch, k)
        and a.stride() == (k, batch * k, 1)
        and b.stride() == (n * k, 1, k)
        and a.storage_offset() == b.storage_offset() == 0
        and a.device == b.device
        and not (a.is_conj() or b.is_conj() or a.is_neg() or b.is_neg())
        and not (torch.is_grad_enabled() and (a.requires_grad or b.requires_grad))
        and target_arch(a) in ("gfx936", "gfx938")
    )


@libentry()
@triton.jit
def _sfno_fp32_bmm_kernel(
    A,
    B,
    C,
    X: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    TAIL: tl.constexpr,
):
    x = tl.program_id(1)
    tile = tl.program_id(0)
    tiles_n: tl.constexpr = (N + BN - 1) // BN
    m = tile // tiles_n * BM + tl.arange(0, BM)
    n0 = tile % tiles_n * BN
    # Tail tile overlaps the preceding tile for reads only. This keeps all
    # input addresses valid without predicating the B loads in the hot loop.
    n = tl.minimum(n0, N - BN) + tl.arange(0, BN)
    ap = A + (m[:, None] * X + x) * K
    bp = B + (x * N + n[None, :]) * K
    rk = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    main_k: tl.constexpr = K - K % 16
    for step in tl.range(main_k // BK, loop_unroll_factor=1):
        k = step * BK + rk
        a = tl.load(ap + k[None, :])
        b = tl.load(bp + k[:, None])
        acc = tl.dot(a, b, acc, input_precision="ieee")
    if main_k % BK:
        r = main_k // BK * BK + tl.arange(0, TAIL)
        a = tl.load(ap + r[None, :], r[None, :] < main_k, other=0)
        b = tl.load(bp + r[:, None], r[:, None] < main_k, other=0)
        acc = tl.dot(a, b, acc, input_precision="ieee")
    if K % 16 == 1:
        # K=721: the first 720 terms have gone through MMAC. Do not
        # issue another matrix tile when only the last scalar is left.
        a = tl.load(ap + K - 1)
        b = tl.load(bp + K - 1)
        acc = tl.fma(a, b, acc)
    tl.store(C + (x * M + m[:, None]) * N + n[None, :], acc, n[None, :] >= n0)


def real_bmm(a, b):
    x, m, k = a.shape
    n = b.shape[2]
    bm = 64
    if k == 721:
        # Fewer N tiles reduce reloads of the longer K rows of A.
        bn, bk, tail = 128, 32, 16
    elif n == 721 or target_arch(a) == "gfx938":
        bn, bk, tail = 64, 32, 16
    else:
        bn, bk, tail = 64, 64, 64
    out = torch.empty((x, m, n), dtype=a.dtype, device=a.device)
    with torch_device_fn.device(a.device):
        _sfno_fp32_bmm_kernel[(triton.cdiv(m, bm) * triton.cdiv(n, bn), x)](
            a,
            b,
            out,
            x,
            m,
            n,
            k,
            bm,
            bn,
            bk,
            tail,
            num_warps=4,
            num_stages=1,
            kpack=1,
            matrix_instr_nonkdim=0,
            async_copy_use_single_buffer=False,
            enable_fp_fusion=True,
            allow_flush_denorm=False,
        )
    return out
