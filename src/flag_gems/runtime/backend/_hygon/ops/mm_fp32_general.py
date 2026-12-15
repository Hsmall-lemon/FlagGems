# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""General FP32 IEEE MMAC GEMM kernels (peeled K-loop, 2x2 subtile, dynamic Split-K) for Hygon gfx938."""

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn


@triton.jit
def _fp32_mm_peeled_kernel(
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
    UNROLL: tl.constexpr,
    USE_INT64: tl.constexpr,
    CACHE_A: tl.constexpr,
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
    for _ in tl.range(0, full_tiles, loop_unroll_factor=UNROLL):
        a = tl.load(a_ptrs, cache_modifier=CACHE_A)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc, input_precision="ieee")
        a_ptrs += BK * AK
        b_ptrs += BK * BK_S

    rem = (k_end - k_start) - full_tiles * BK
    if rem > 0:
        kmask = offs_k < rem
        a = tl.load(a_ptrs, mask=kmask[None, :], other=0.0, cache_modifier=CACHE_A)
        b = tl.load(b_ptrs, mask=kmask[:, None], other=0.0)
        acc = tl.dot(a, b, acc, input_precision="ieee")

    cm = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    om = offs_m[:, None].to(tl.int64) if USE_INT64 else offs_m[:, None]
    on = offs_n[None, :].to(tl.int64) if USE_INT64 else offs_n[None, :]
    if SPLIT_K == 1:
        tl.store(C + om * N + on, acc, mask=cm, cache_modifier=CACHE_C)
    else:
        base = pid_k.to(tl.int64) * M * N
        tl.store(C + base + om * N + on, acc, mask=cm)


@triton.jit
def _fp32_mm_sub2x2_kernel(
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
    USE_INT64: tl.constexpr,
    CACHE_A: tl.constexpr,
    CACHE_C: tl.constexpr,
):
    """2x2 subtile FP32 MMAC kernel for tall-M streaming GEMM (keeps small B hot in L2)."""
    HM: tl.constexpr = BM // 2
    HN: tl.constexpr = BN // 2
    pid = tl.program_id(0)
    nm = tl.cdiv(M, BM)
    nn = tl.cdiv(N, BN)
    ng = GROUP * nn
    gid = pid // ng
    fm = gid * GROUP
    gs = tl.minimum(nm - fm, GROUP)
    pm = fm + (pid % ng) % gs
    pn = (pid % ng) // gs

    om0 = pm * BM + tl.arange(0, HM)
    om1 = om0 + HM
    on0 = pn * BN + tl.arange(0, HN)
    on1 = on0 + HN
    rm0 = tl.max_contiguous(tl.multiple_of(om0 % M, HM), HM)
    rm1 = tl.max_contiguous(tl.multiple_of(om1 % M, HM), HM)
    rn0 = tl.max_contiguous(tl.multiple_of(on0 % N, HN), HN)
    rn1 = tl.max_contiguous(tl.multiple_of(on1 % N, HN), HN)
    if USE_INT64:
        rm0 = rm0.to(tl.int64)
        rm1 = rm1.to(tl.int64)
        rn0 = rn0.to(tl.int64)
        rn1 = rn1.to(tl.int64)

    ok_raw = tl.arange(0, BK)
    ok = ok_raw.to(tl.int64) if USE_INT64 else ok_raw
    a0_p = A + rm0[:, None] * AM + ok[None, :] * AK
    a1_p = A + rm1[:, None] * AM + ok[None, :] * AK
    b0_p = B + ok[:, None] * BK_S + rn0[None, :] * BN_S
    b1_p = B + ok[:, None] * BK_S + rn1[None, :] * BN_S

    acc00 = tl.zeros((HM, HN), dtype=tl.float32)
    acc01 = tl.zeros((HM, HN), dtype=tl.float32)
    acc10 = tl.zeros((HM, HN), dtype=tl.float32)
    acc11 = tl.zeros((HM, HN), dtype=tl.float32)
    full = K // BK
    for _ in range(0, full):
        a0 = tl.load(a0_p, cache_modifier=CACHE_A)
        a1 = tl.load(a1_p, cache_modifier=CACHE_A)
        b0 = tl.load(b0_p)
        b1 = tl.load(b1_p)
        acc00 = tl.dot(a0, b0, acc00, input_precision="ieee")
        acc01 = tl.dot(a0, b1, acc01, input_precision="ieee")
        acc10 = tl.dot(a1, b0, acc10, input_precision="ieee")
        acc11 = tl.dot(a1, b1, acc11, input_precision="ieee")
        a0_p += BK * AK
        a1_p += BK * AK
        b0_p += BK * BK_S
        b1_p += BK * BK_S

    rem = K - full * BK
    if rem > 0:
        km = ok_raw < rem
        a0 = tl.load(a0_p, mask=km[None, :], other=0.0, cache_modifier=CACHE_A)
        a1 = tl.load(a1_p, mask=km[None, :], other=0.0, cache_modifier=CACHE_A)
        b0 = tl.load(b0_p, mask=km[:, None], other=0.0)
        b1 = tl.load(b1_p, mask=km[:, None], other=0.0)
        acc00 = tl.dot(a0, b0, acc00, input_precision="ieee")
        acc01 = tl.dot(a0, b1, acc01, input_precision="ieee")
        acc10 = tl.dot(a1, b0, acc10, input_precision="ieee")
        acc11 = tl.dot(a1, b1, acc11, input_precision="ieee")

    cm0 = om0[:, None] < M
    cm1 = om1[:, None] < M
    cn0 = on0[None, :] < N
    cn1 = on1[None, :] < N
    o0 = om0[:, None].to(tl.int64) if USE_INT64 else om0[:, None]
    o1 = om1[:, None].to(tl.int64) if USE_INT64 else om1[:, None]
    c0 = on0[None, :].to(tl.int64) if USE_INT64 else on0[None, :]
    c1 = on1[None, :].to(tl.int64) if USE_INT64 else on1[None, :]
    tl.store(C + o0 * N + c0, acc00, mask=cm0 & cn0, cache_modifier=CACHE_C)
    tl.store(C + o0 * N + c1, acc01, mask=cm0 & cn1, cache_modifier=CACHE_C)
    tl.store(C + o1 * N + c0, acc10, mask=cm1 & cn0, cache_modifier=CACHE_C)
    tl.store(C + o1 * N + c1, acc11, mask=cm1 & cn1, cache_modifier=CACHE_C)


@triton.jit
def _fp32_splitk_reduce_kernel(P, C, SIZE, SPLIT_K: tl.constexpr, BLOCK: tl.constexpr):
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = x < SIZE
    s64 = SIZE.to(tl.int64)
    x64 = x.to(tl.int64)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in tl.static_range(SPLIT_K):
        acc += tl.load(P + s * s64 + x64, mask=mask, other=0.0)
    tl.store(C + x64, acc, mask=mask)


def _check_fp32_layout(a: torch.Tensor, b: torch.Tensor):
    if (
        a.dtype != torch.float32
        or b.dtype != torch.float32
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
    if m <= 0 or n <= 0 or k < 16:
        return None
    s_a0, s_a1 = a.stride(0), a.stride(1)
    s_b0, s_b1 = b.stride(0), b.stride(1)
    if s_a0 < 0 or s_a1 < 0 or s_b0 < 0 or s_b1 < 0:
        return None
    if s_a1 != 1 or (s_b0 != 1 and s_b1 != 1):
        return None
    use_int64 = (
        (m - 1) * s_a0 + (k - 1) * s_a1 >= 2**30
        or (k - 1) * s_b0 + (n - 1) * s_b1 >= 2**30
        or m * n >= 2**30
    )
    return m, n, k, s_a0, s_a1, s_b0, s_b1, use_int64


def _launch_peeled(a, b, m, n, k, s_a0, s_a1, s_b0, s_b1, use_int64, bm, bn, bk, grp, sk, warps, stages, unroll, wpe, ca, cc):
    c = torch.empty((m, n), dtype=torch.float32, device=a.device)
    dst = c if sk == 1 else torch.empty((sk, m, n), dtype=torch.float32, device=a.device)
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn), sk)
    ex = {"async_copy_use_single_buffer": True}
    if wpe > 0:
        ex["waves_per_eu"] = wpe
    with torch_device_fn.device(a.device):
        _fp32_mm_peeled_kernel[grid](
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
            GROUP=grp,
            SPLIT_K=sk,
            UNROLL=unroll,
            USE_INT64=use_int64,
            CACHE_A=ca,
            CACHE_C=("" if sk > 1 else cc),
            num_warps=warps,
            num_stages=stages,
            **ex,
        )
        if sk > 1:
            sz = m * n
            _fp32_splitk_reduce_kernel[(triton.cdiv(sz, 1024),)](
                dst, c, sz, SPLIT_K=sk, BLOCK=1024, num_warps=4
            )
    return c


def _launch_sub2x2(a, b, m, n, k, s_a0, s_a1, s_b0, s_b1, use_int64, bm, bn, bk, grp, warps, ca, cc):
    c = torch.empty((m, n), dtype=torch.float32, device=a.device)
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    with torch_device_fn.device(a.device):
        _fp32_mm_sub2x2_kernel[grid](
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
            BM=bm,
            BN=bn,
            BK=bk,
            GROUP=grp,
            USE_INT64=use_int64,
            CACHE_A=ca,
            CACHE_C=cc,
            num_warps=warps,
            num_stages=1,
            async_copy_use_single_buffer=True,
        )
    return c


def try_fp32_fast_override(a: torch.Tensor, b: torch.Tensor):
    """High-confidence general FP32 NT regimes that outperform legacy single-stage tiled paths."""
    info = _check_fp32_layout(a, b)
    if info is None:
        return None
    m, n, k, s_a0, s_a1, s_b0, s_b1, use_int64 = info
    if s_b0 != 1:
        return None

    # 1. Tall-M streaming NT GEMM (M >= 32768, small/moderate N): stream A/C and keep B hot in L2.
    if m >= 32768 and 64 <= n <= 512 and 128 <= k <= 512:
        if n <= 128:
            return _launch_peeled(a, b, m, n, k, s_a0, s_a1, s_b0, s_b1, use_int64, 128, 128, 32, 8, 1, 4, 1, 1, 0, ".cg", ".cs")
        return _launch_sub2x2(a, b, m, n, k, s_a0, s_a1, s_b0, s_b1, use_int64, 128, 128, 32, 8, 4, ".cg", ".cs")

    # 2. Medium-M/N, large-K low-CTA NT GEMM: Split-K=4 saturates all CUs.
    if 256 <= m <= 640 and 256 <= n <= 640 and k >= 1024:
        return _launch_peeled(a, b, m, n, k, s_a0, s_a1, s_b0, s_b1, use_int64, 64, 64, 64, 8, 4, 4, 1, 1, 0, "", "")

    return None


def try_fp32_general_mm(a: torch.Tensor, b: torch.Tensor):
    """General FP32 MMAC fallback replacing legacy mm_kernel for all shapes not matched by specialized dispatch."""
    info = _check_fp32_layout(a, b)
    if info is None:
        return None
    m, n, k, s_a0, s_a1, s_b0, s_b1, use_int64 = info

    # Small-N narrow matrix (e.g. N <= 32, K >= 16)
    if n <= 32:
        if m >= 128:
            return _launch_peeled(a, b, m, n, k, s_a0, s_a1, s_b0, s_b1, use_int64, 64, 32, 32, 4, 1, 4, 1, 1, 0, "", "")
        return None

    # Tall-M moderate-N streaming GEMM (e.g. Aurora linear M=16348..140000, N<=512, K<=512)
    if m >= 8192 and n <= 512 and k <= 512:
        if n <= 128 and m >= 32768:
            return _launch_peeled(a, b, m, n, k, s_a0, s_a1, s_b0, s_b1, use_int64, 128, 128, 32, 8, 1, 4, 1, 1, 0, ".cg", ".cs")
        return _launch_sub2x2(a, b, m, n, k, s_a0, s_a1, s_b0, s_b1, use_int64, 128, 128, 32, 8, 4, ".cg", ".cs")

    # Large-K or Large-N general GEMM (e.g. SFNO 1024x768x1024, Aurora 5000x1024x2048, 20000x1024x512)
    base_ctas = triton.cdiv(m, 64) * triton.cdiv(n, 64)
    if base_ctas <= 64 and k >= 768:
        sk = 4 if k >= 1024 else 2
        bk = 64 if k >= 1024 else 32
        return _launch_peeled(a, b, m, n, k, s_a0, s_a1, s_b0, s_b1, use_int64, 64, 64, bk, 8, sk, 4, 1, 1, 0, "", "")

    if k >= 512 or n >= 1024:
        return _launch_peeled(a, b, m, n, k, s_a0, s_a1, s_b0, s_b1, use_int64, 64, 64, 32, 8, 1, 4, 1, 2, 2, "", "")

    return _launch_peeled(a, b, m, n, k, s_a0, s_a1, s_b0, s_b1, use_int64, 64, 64, 32, 8, 1, 4, 1, 1, 0, "", "")
