# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Full-precision BMM for the measured SFNO contraction layouts."""

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from .sfno import is_small_real
from .sfno_tiled import target_arch


def matches_real(a, b):
    if a.ndim != 3 or b.ndim != 3 or a.dtype != torch.float32 or b.dtype != a.dtype:
        return False
    batch, m, k = a.shape
    n = b.shape[2]
    if (
        batch < 1
        or m < 2
        or n < 2
        or k < 2
        or b.shape[:2] != (batch, k)
        or a.stride() != (k, batch * k, 1)
        or b.stride() != (n * k, 1, k)
        or a.storage_offset() != 0
        or b.storage_offset() != 0
        or a.device != b.device
        or a.is_conj()
        or b.is_conj()
        or a.is_neg()
        or b.is_neg()
        or (torch.is_grad_enabled() and (a.requires_grad or b.requires_grad))
    ):
        return False
    arch = target_arch(a)
    if arch == "gfx938":
        return not is_small_real(batch, m, n, k)
    if arch == "gfx936":
        return (batch, m) == (240, 384) and (n, k) in (
            (240, 240),
            (721, 240),
            (240, 721),
        )
    return False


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
    EVEN_M: tl.constexpr = True,
    N_GE_BN: tl.constexpr = True,
    K_MODE: tl.constexpr = 0,  # 0: K%16==0, 1: K%16==1 (K>=17), 2: general K%BK!=0
    USE_INT64: tl.constexpr = False,
):
    x = tl.program_id(1)
    tile = tl.program_id(0)
    tiles_n: tl.constexpr = (N + BN - 1) // BN
    m = tile // tiles_n * BM + tl.arange(0, BM)
    n0 = tile % tiles_n * BN
    if N_GE_BN:
        # Tail tile overlaps the preceding tile for reads only. This keeps all
        # input addresses valid without predicating the B loads in the hot loop.
        n = tl.minimum(n0, N - BN) + tl.arange(0, BN)
    else:
        n = n0 + tl.arange(0, BN)

    if USE_INT64:
        x_idx = x.to(tl.int64)
        m_idx = m.to(tl.int64)
        n_idx = n.to(tl.int64)
        ap = A + (m_idx[:, None] * X + x_idx) * K
        bp = B + (x_idx * N + n_idx[None, :]) * K
    else:
        ap = A + (m[:, None] * X + x) * K
        bp = B + (x * N + n[None, :]) * K

    mask_m = None if EVEN_M else (m[:, None] < M)
    mask_n_b = None if N_GE_BN else (n[None, :] < N)

    rk = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)

    if K_MODE == 0 or K_MODE == 1:
        main_k: tl.constexpr = K - K % 16
        for step in tl.range(main_k // BK, loop_unroll_factor=1):
            k = step * BK + rk
            a = (
                tl.load(ap + k[None, :])
                if EVEN_M
                else tl.load(ap + k[None, :], mask_m, other=0.0)
            )
            b = (
                tl.load(bp + k[:, None])
                if N_GE_BN
                else tl.load(bp + k[:, None], mask_n_b, other=0.0)
            )
            acc = tl.dot(a, b, acc, input_precision="ieee")
        if main_k % BK:
            r = main_k // BK * BK + tl.arange(0, TAIL)
            ma = (
                (r[None, :] < main_k)
                if EVEN_M
                else ((m[:, None] < M) & (r[None, :] < main_k))
            )
            mb = (
                (r[:, None] < main_k)
                if N_GE_BN
                else ((r[:, None] < main_k) & (n[None, :] < N))
            )
            a = tl.load(ap + r[None, :], ma, other=0.0)
            b = tl.load(bp + r[:, None], mb, other=0.0)
            acc = tl.dot(a, b, acc, input_precision="ieee")
        if K_MODE == 1:
            # K % 16 == 1 (e.g. K=721): peel the final scalar term with tl.fma
            # instead of issuing another padded 16-wide MMAC tile.
            a_last = (
                tl.load(ap + K - 1)
                if EVEN_M
                else tl.load(ap + K - 1, mask_m, other=0.0)
            )
            b_last = (
                tl.load(bp + K - 1)
                if N_GE_BN
                else tl.load(bp + K - 1, mask_n_b, other=0.0)
            )
            acc = tl.fma(a_last, b_last, acc)
    else:
        full_steps: tl.constexpr = K // BK
        for step in tl.range(full_steps, loop_unroll_factor=1):
            k = step * BK + rk
            a = (
                tl.load(ap + k[None, :])
                if EVEN_M
                else tl.load(ap + k[None, :], mask_m, other=0.0)
            )
            b = (
                tl.load(bp + k[:, None])
                if N_GE_BN
                else tl.load(bp + k[:, None], mask_n_b, other=0.0)
            )
            acc = tl.dot(a, b, acc, input_precision="ieee")
        if K % BK:
            r = full_steps * BK + tl.arange(0, TAIL)
            ma = (
                (r[None, :] < K)
                if EVEN_M
                else ((m[:, None] < M) & (r[None, :] < K))
            )
            mb = (
                (r[:, None] < K)
                if N_GE_BN
                else ((r[:, None] < K) & (n[None, :] < N))
            )
            a = tl.load(ap + r[None, :], ma, other=0.0)
            b = tl.load(bp + r[:, None], mb, other=0.0)
            acc = tl.dot(a, b, acc, input_precision="ieee")

    if USE_INT64:
        cp = C + (x_idx * M + m_idx[:, None]) * N + n_idx[None, :]
    else:
        cp = C + (x * M + m[:, None]) * N + n[None, :]

    if N_GE_BN:
        smask = (
            (n[None, :] >= n0)
            if EVEN_M
            else ((m[:, None] < M) & (n[None, :] >= n0))
        )
    else:
        smask = (
            (n[None, :] < N) if EVEN_M else ((m[:, None] < M) & (n[None, :] < N))
        )
    tl.store(cp, acc, smask)


def _select_real_tile(x, m, n, k, arch):
    if arch == "gfx938":
        # Empirically tuned on gfx938 (BW1101) across 53 SFNO real FP32 shapes:
        # - Long K (>=512) with low-waste BN=128 reduces A reloads (e.g. K=721, N=240)
        # - Long K with high BN=128 waste or low batch uses 64x64x64 (e.g. N=180, X<=8)
        # - Small M (<=48) or under-saturated CTA grid shrinks M/N tiles to fill CUs
        if (
            k >= 512
            and n >= 128
            and (n >= 224 or n % 128 == 0 or n % 128 >= 96)
            and x * triton.cdiv(m, 64) * triton.cdiv(n, 128) >= 128
        ):
            return 64, 128, 32, 4
        if k >= 512 and n >= 128:
            return 64, 64, 64, 4
        if m <= 48 or (
            x * triton.cdiv(m, 64) * triton.cdiv(n, 64) < 128 and m >= 32
        ):
            if n <= 48:
                return 32, 32, 32, 2
            return 32, 64, 32, 4
        return 64, 64, 32, 4

    # gfx936 canonical tuning preserved verbatim.
    if k == 721:
        return 64, 128, 32, 4
    if n == 721:
        return 64, 64, 32, 4
    return 64, 64, 64, 4


def real_bmm(a, b):
    x, m, k = a.shape
    n = b.shape[2]
    arch = target_arch(a)
    bm, bn, bk, warps = _select_real_tile(x, m, n, k, arch)

    if k % 16 == 0 and k >= 16:
        k_mode = 0
        rem = k % bk
    elif k % 16 == 1 and k >= 17:
        k_mode = 1
        rem = (k - 1) % bk
    else:
        k_mode = 2
        rem = k % bk
    tail = max(16, triton.next_power_of_2(rem)) if rem else 16
    use_int64 = max(x * m * k, x * n * k, x * m * n) >= (1 << 30)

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
            EVEN_M=(m % bm == 0),
            N_GE_BN=(n >= bn),
            K_MODE=k_mode,
            USE_INT64=use_int64,
            num_warps=warps,
            num_stages=1,
            kpack=1,
            matrix_instr_nonkdim=0,
            async_copy_use_single_buffer=False,
            enable_fp_fusion=True,
            allow_flush_denorm=False,
        )
    return out
