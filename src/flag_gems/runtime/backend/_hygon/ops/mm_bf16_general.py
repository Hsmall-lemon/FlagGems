# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""General BF16 MMAC GEMM kernels (peeled K-loop, dynamic Split-K, dual-M single-pass B) for Hygon gfx938."""

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

from .mmac_gfx938_gluon import try_gluon_bf16_nt_mm


@triton.jit
def _bf16_mm_peeled_kernel(
    A,
    B,
    C,
    M,
    N,
    K,
    AM,
    AK,
    BK_S,
    BN_S,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP: tl.constexpr,
    SPLIT_K: tl.constexpr,
    USE_INT64: tl.constexpr,
    CACHE_B: tl.constexpr,
    CACHE_C: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_k = tl.program_id(1)
    nm = tl.cdiv(M, BM)
    nn = tl.cdiv(N, BN)
    num_pid_in_group = GROUP * nn
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP
    gs = tl.minimum(nm - first_pid_m, GROUP)
    pm = first_pid_m + (pid % num_pid_in_group) % gs
    pn = (pid % num_pid_in_group) // gs

    offs_m = pm * BM + tl.arange(0, BM)
    offs_n = pn * BN + tl.arange(0, BN)
    rm = tl.max_contiguous(tl.multiple_of(offs_m % M, BM), BM)
    rn = tl.max_contiguous(tl.multiple_of(offs_n % N, BN), BN)
    if USE_INT64:
        rm = rm.to(tl.int64)
        rn = rn.to(tl.int64)

    k_tiles_total = tl.cdiv(K, BK)
    k_tiles_per_split = tl.cdiv(k_tiles_total, SPLIT_K)
    k_start = pid_k * k_tiles_per_split * BK
    k_end = tl.minimum(k_start + k_tiles_per_split * BK, K)
    full_tiles = tl.maximum((k_end - k_start) // BK, 0)

    offs_k = tl.arange(0, BK)
    ok = (k_start + offs_k).to(tl.int64) if USE_INT64 else (k_start + offs_k)
    a_ptrs = A + rm[:, None] * AM + ok[None, :] * AK
    b_ptrs = B + ok[:, None] * BK_S + rn[None, :] * BN_S

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, full_tiles):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs, cache_modifier=CACHE_B)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK * AK
        b_ptrs += BK * BK_S

    rem = (k_end - k_start) - full_tiles * BK
    if rem > 0:
        kmask = offs_k < rem
        a = tl.load(a_ptrs, mask=kmask[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=kmask[:, None], other=0.0, cache_modifier=CACHE_B)
        acc = tl.dot(a, b, acc)

    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    om = offs_m[:, None].to(tl.int64) if USE_INT64 else offs_m[:, None]
    on = offs_n[None, :].to(tl.int64) if USE_INT64 else offs_n[None, :]
    if SPLIT_K == 1:
        tl.store(
            C + om * N + on,
            acc.to(C.dtype.element_ty),
            mask=c_mask,
            cache_modifier=CACHE_C,
        )
    else:
        base = pid_k.to(tl.int64) * M * N
        tl.store(C + base + om * N + on, acc, mask=c_mask)


@triton.jit
def _bf16_mm_dual_m_kernel(
    A,
    B,
    C,
    M,
    N,
    K,
    AM,
    AK,
    BK_S,
    BN_S,
    BM0: tl.constexpr,
    BM1: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SPLIT_K: tl.constexpr,
    USE_INT64: tl.constexpr,
    CACHE_B: tl.constexpr,
    CACHE_C: tl.constexpr,
):
    """Single-pass over B for BM0 < M <= BM0 + BM1, halving B HBM traffic."""
    pn = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m0 = tl.arange(0, BM0)
    offs_m1 = BM0 + tl.arange(0, BM1)
    offs_n = pn * BN + tl.arange(0, BN)

    rm0 = tl.max_contiguous(tl.multiple_of(offs_m0, BM0), BM0)
    rm1 = tl.max_contiguous(tl.multiple_of(offs_m1 % M, BM1), BM1)
    rn = tl.max_contiguous(tl.multiple_of(offs_n % N, BN), BN)
    if USE_INT64:
        rm0 = rm0.to(tl.int64)
        rm1 = rm1.to(tl.int64)
        rn = rn.to(tl.int64)

    k_tiles_total = tl.cdiv(K, BK)
    k_tiles_per_split = tl.cdiv(k_tiles_total, SPLIT_K)
    k_start = pid_k * k_tiles_per_split * BK
    k_end = tl.minimum(k_start + k_tiles_per_split * BK, K)
    full_tiles = tl.maximum((k_end - k_start) // BK, 0)

    offs_k = tl.arange(0, BK)
    ok = (k_start + offs_k).to(tl.int64) if USE_INT64 else (k_start + offs_k)
    a0_ptrs = A + rm0[:, None] * AM + ok[None, :] * AK
    a1_ptrs = A + rm1[:, None] * AM + ok[None, :] * AK
    b_ptrs = B + ok[:, None] * BK_S + rn[None, :] * BN_S

    acc0 = tl.zeros((BM0, BN), dtype=tl.float32)
    acc1 = tl.zeros((BM1, BN), dtype=tl.float32)
    for _ in range(0, full_tiles):
        b = tl.load(b_ptrs, cache_modifier=CACHE_B)
        a0 = tl.load(a0_ptrs)
        a1 = tl.load(a1_ptrs)
        acc0 = tl.dot(a0, b, acc0)
        acc1 = tl.dot(a1, b, acc1)
        a0_ptrs += BK * AK
        a1_ptrs += BK * AK
        b_ptrs += BK * BK_S

    rem = (k_end - k_start) - full_tiles * BK
    if rem > 0:
        kmask = offs_k < rem
        b = tl.load(b_ptrs, mask=kmask[:, None], other=0.0, cache_modifier=CACHE_B)
        a0 = tl.load(a0_ptrs, mask=kmask[None, :], other=0.0)
        a1 = tl.load(a1_ptrs, mask=kmask[None, :], other=0.0)
        acc0 = tl.dot(a0, b, acc0)
        acc1 = tl.dot(a1, b, acc1)

    om0 = offs_m0[:, None].to(tl.int64) if USE_INT64 else offs_m0[:, None]
    om1 = offs_m1[:, None].to(tl.int64) if USE_INT64 else offs_m1[:, None]
    on = offs_n[None, :].to(tl.int64) if USE_INT64 else offs_n[None, :]
    cm0 = (offs_m0[:, None] < M) & (offs_n[None, :] < N)
    cm1 = (offs_m1[:, None] < M) & (offs_n[None, :] < N)
    if SPLIT_K == 1:
        tl.store(
            C + om0 * N + on,
            acc0.to(C.dtype.element_ty),
            mask=cm0,
            cache_modifier=CACHE_C,
        )
        tl.store(
            C + om1 * N + on,
            acc1.to(C.dtype.element_ty),
            mask=cm1,
            cache_modifier=CACHE_C,
        )
    else:
        base = pid_k.to(tl.int64) * M * N
        tl.store(C + base + om0 * N + on, acc0, mask=cm0)
        tl.store(C + base + om1 * N + on, acc1, mask=cm1)


@triton.jit
def _bf16_skinny_vec_kernel(
    A,
    B,
    C,
    M,
    N,
    K,
    AM,
    BN_S,
    BM_PAD: tl.constexpr,
    BK: tl.constexpr,
):
    """Single-kernel skinny-M BF16 NT GEMM (grid=(N,), zero Split-K reduce)."""
    col = tl.program_id(0)
    rows = tl.arange(0, BM_PAD)
    rm = rows < M
    ks = tl.arange(0, BK)
    acc = tl.zeros((BM_PAD, BK), dtype=tl.float32)
    b_base = B + col.to(tl.int64) * BN_S
    for k0 in range(0, K, BK):
        kk = k0 + ks
        km = kk < K
        bv = tl.load(b_base + kk, mask=km, other=0.0).to(tl.float32)
        av = tl.load(
            A + rows[:, None].to(tl.int64) * AM + kk[None, :],
            mask=rm[:, None] & km[None, :],
            other=0.0,
        ).to(tl.float32)
        acc = tl.fma(av, bv[None, :], acc)
    out_v = tl.sum(acc, axis=1)
    tl.store(C + rows.to(tl.int64) * N + col, out_v.to(C.dtype.element_ty), mask=rm)


@triton.jit
def _bf16_splitk_reduce_kernel(P, C, SIZE, SPLIT_K: tl.constexpr, BLOCK: tl.constexpr):
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = x < SIZE
    s64 = SIZE.to(tl.int64)
    x64 = x.to(tl.int64)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in tl.static_range(SPLIT_K):
        acc += tl.load(P + s * s64 + x64, mask=mask, other=0.0)
    tl.store(C + x64, acc.to(C.dtype.element_ty), mask=mask)


def try_bf16_general_mm(a: torch.Tensor, b: torch.Tensor):
    if (
        a.dtype != torch.bfloat16
        or b.dtype != torch.bfloat16
        or a.device != b.device
        or a.device.type not in ("cuda", "flagos")
        or a.is_neg()
        or b.is_neg()
        or a._is_zerotensor()
        or b._is_zerotensor()
    ):
        return None
    m, k = a.shape
    n = b.shape[1]
    if m <= 0 or n <= 0 or k < 32:
        return None
    s_a0, s_a1 = a.stride(0), a.stride(1)
    s_b0, s_b1 = b.stride(0), b.stride(1)
    if s_a0 < 0 or s_a1 < 0 or s_b0 < 0 or s_b1 < 0:
        return None
    if s_a1 != 1 or (s_b0 != 1 and s_b1 != 1):
        return None

    if s_b0 == 1:
        gluon_out = try_gluon_bf16_nt_mm(a, b)
        if gluon_out is not None:
            return gluon_out

    use_int64 = (
        (m - 1) * s_a0 + (k - 1) * s_a1 >= 2**30
        or (k - 1) * s_b0 + (n - 1) * s_b1 >= 2**30
        or m * n >= 2**30
    )

    with torch_device_fn.device(a.device):
        # 1. Dual-M single-pass B path when M sits just above 128 and B or K is large.
        if 128 < m <= 160 and (n >= 4096 or k >= 4096) and k >= 512:
            bn = 128 if n >= 4096 else 64
            bk = 64
            nn = triton.cdiv(n, bn)
            if nn >= 128:
                sk = 1
            elif nn >= 64:
                sk = 2
            elif k >= 4096:
                sk = 8
            else:
                sk = 4
            cache_b = ".cg" if (sk == 1 and n >= 32768) else ""
            cache_c = ".cs" if (sk == 1 and n >= 32768) else ""
            c = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
            dst = (
                c
                if sk == 1
                else torch.empty((sk, m, n), dtype=torch.float32, device=a.device)
            )
            _bf16_mm_dual_m_kernel[(nn, sk)](
                a,
                b,
                dst,
                m,
                n,
                k,
                s_a0,
                s_a1,
                s_b0,
                s_b1,
                BM0=128,
                BM1=32,
                BN=bn,
                BK=bk,
                SPLIT_K=sk,
                USE_INT64=use_int64,
                CACHE_B=cache_b,
                CACHE_C=cache_c,
                num_warps=4,
                num_stages=1,
                kpack=2,
                matrix_instr_nonkdim=16,
                async_copy_use_single_buffer=True,
            )
            if sk > 1:
                sz = m * n
                _bf16_splitk_reduce_kernel[(triton.cdiv(sz, 2048),)](
                    dst, c, sz, SPLIT_K=sk, BLOCK=2048, num_warps=4
                )
            return c

        # 1b. Skinny-M BF16 NT fast paths (M <= 16): avoid 32x64 tile waste & Split-K reduce overhead.
        if s_b0 == 1 and m <= 16 and not use_int64:
            if m <= 8 and 32 < n <= 256 and 128 <= k <= 1024:
                bm_pad = triton.next_power_of_2(m)
                bk_v = 512 if k > 256 else 256
                w_v = 2 if bk_v == 512 else 1
                c = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
                _bf16_skinny_vec_kernel[(n,)](
                    a,
                    b,
                    c,
                    m,
                    n,
                    k,
                    s_a0,
                    s_b1,
                    BM_PAD=bm_pad,
                    BK=bk_v,
                    num_warps=w_v,
                    num_stages=1,
                )
                return c
            if m <= 8 and n <= 32 and k <= 128:
                bm_pad = triton.next_power_of_2(m)
                bk_v = triton.next_power_of_2(max(64, k))
                c = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
                _bf16_skinny_vec_kernel[(n,)](
                    a,
                    b,
                    c,
                    m,
                    n,
                    k,
                    s_a0,
                    s_b1,
                    BM_PAD=bm_pad,
                    BK=bk_v,
                    num_warps=1,
                    num_stages=1,
                )
                return c
            if n <= 32 and k <= 128:
                c = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
                _bf16_mm_peeled_kernel[(triton.cdiv(n, 16), 1)](
                    a,
                    b,
                    c,
                    m,
                    n,
                    k,
                    s_a0,
                    s_a1,
                    s_b0,
                    s_b1,
                    BM=16,
                    BN=16,
                    BK=32,
                    GROUP=4,
                    SPLIT_K=1,
                    USE_INT64=False,
                    CACHE_B="",
                    CACHE_C="",
                    num_warps=1,
                    num_stages=1,
                    kpack=2,
                    matrix_instr_nonkdim=16,
                    async_copy_use_single_buffer=True,
                )
                return c

        # 2. General BF16 MMAC path with dynamic Split-K for low-CTA shapes.
        bm = 32 if m <= 48 else (64 if m <= 256 else 128)
        bn = 32 if (m <= 32 and n <= 1024) else (64 if n <= 1024 else 128)
        bk = 64
        nm = triton.cdiv(m, bm)
        nn = triton.cdiv(n, bn)
        base_ctas = nm * nn
        sk = 1
        if base_ctas < 96 and k >= 512:
            want = triton.next_power_of_2(triton.cdiv(192, base_ctas))
            max_sk = max(1, k // 256)
            sk = min(8, want)
            while sk > max_sk and sk > 1:
                sk //= 2
        cache_b = ".cg" if (sk == 1 and n * k >= 32 * 1024 * 1024) else ""
        cache_c = ".cs" if (sk == 1 and m * n >= 16 * 1024 * 1024) else ""
        c = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
        dst = (
            c
            if sk == 1
            else torch.empty((sk, m, n), dtype=torch.float32, device=a.device)
        )
        _bf16_mm_peeled_kernel[(base_ctas, sk)](
            a,
            b,
            dst,
            m,
            n,
            k,
            s_a0,
            s_a1,
            s_b0,
            s_b1,
            BM=bm,
            BN=bn,
            BK=bk,
            GROUP=4,
            SPLIT_K=sk,
            USE_INT64=use_int64,
            CACHE_B=cache_b,
            CACHE_C=cache_c,
            num_warps=4,
            num_stages=1,
            kpack=2,
            matrix_instr_nonkdim=16,
            async_copy_use_single_buffer=True,
        )
        if sk > 1:
            sz = m * n
            red_blk = 256 if sz <= 32768 else 2048
            red_w = 2 if sz <= 32768 else 4
            _bf16_splitk_reduce_kernel[(triton.cdiv(sz, red_blk),)](
                dst, c, sz, SPLIT_K=sk, BLOCK=red_blk, num_warps=red_w
            )
        return c
