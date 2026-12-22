# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""General FP32 IEEE MMAC GEMM kernels (peeled K-loop, 2x2 subtile, dynamic Split-K) for Hygon gfx938."""

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

try:
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
    import triton.experimental.gluon.language.amd._layouts as _amd_layouts
    from triton.experimental.gluon.language.amd.cdna3 import mfma as _gluon_mfma

    if not hasattr(_amd_layouts, "HCUMFMALayout"):
        _amd_layouts.HCUMFMALayout = _amd_layouts.AMDMFMALayout
    if not hasattr(_amd_layouts, "HCUWMMALayout"):
        _amd_layouts.HCUWMMALayout = _amd_layouts.AMDWMMALayout
    _HAS_GLUON_FP32 = True
except ImportError:
    _HAS_GLUON_FP32 = False


if _HAS_GLUON_FP32:

    @gluon.jit
    def _gluon_fp32_nt_peeled(
        A,
        B,
        Out,
        M,
        N,
        K,
        AM,
        BN_S,
        BM: gl.constexpr,
        BN: gl.constexpr,
        BK: gl.constexpr,
        WARPS: gl.constexpr,
        WM: gl.constexpr,
        GROUP: gl.constexpr,
    ):
        """Software-pipelined Gluon v_mmac_16x16x8_f32 FP32 NT GEMM (2x FP32 MFMA peak)."""
        WN: gl.constexpr = WARPS // WM
        TPW_M: gl.constexpr = BM // (16 * WM)
        TPW_N: gl.constexpr = BN // (16 * WN)

        pid = gl.program_id(0)
        nm = gl.cdiv(M, BM)
        nn = gl.cdiv(N, BN)
        ng = GROUP * nn
        gid = pid // ng
        fm = gid * GROUP
        gs = gl.minimum(nm - fm, GROUP)
        pm = fm + (pid % ng) % gs
        pn = (pid % ng) // gs

        KT_A: gl.constexpr = BK // 4
        MT_A: gl.constexpr = 64 // KT_A
        SPT_A: gl.constexpr = BM // (MT_A * WARPS)
        LA: gl.constexpr = gl.BlockedLayout([SPT_A, 4], [MT_A, KT_A], [WARPS, 1], [1, 0])

        KT_B: gl.constexpr = BK // 4
        MT_B: gl.constexpr = 64 // KT_B
        SPT_B: gl.constexpr = BN // (MT_B * WARPS)
        LB: gl.constexpr = gl.BlockedLayout([SPT_B, 4], [MT_B, KT_B], [WARPS, 1], [1, 0])

        SA_LAYOUT: gl.constexpr = gl.SwizzledSharedLayout(2, 1, 16, [1, 0])
        SB_T_LAYOUT: gl.constexpr = gl.SwizzledSharedLayout(2, 1, 16, [0, 1])

        MFMA_C: gl.constexpr = _amd_layouts.AMDMFMALayout(
            version=3,
            instr_shape=[16, 16, 8],
            transposed=False,
            warps_per_cta=[WM, WN],
            tiles_per_warp=[TPW_M, TPW_N],
        )
        OP_A: gl.constexpr = gl.DotOperandLayout(0, MFMA_C, k_width=2)
        OP_B: gl.constexpr = gl.DotOperandLayout(1, MFMA_C, k_width=2)

        am64 = ((AM >> 2) << 2).to(gl.int64)
        bn64 = ((BN_S >> 2) << 2).to(gl.int64)

        ra = gl.minimum(pm * BM + gl.arange(0, BM, layout=gl.SliceLayout(1, LA)), M - 1).to(gl.int64)
        ka = gl.arange(0, BK, layout=gl.SliceLayout(0, LA)).to(gl.int64)
        rb = gl.minimum(pn * BN + gl.arange(0, BN, layout=gl.SliceLayout(1, LB)), N - 1).to(gl.int64)
        kb = gl.arange(0, BK, layout=gl.SliceLayout(0, LB)).to(gl.int64)

        pa = gl.max_contiguous(gl.multiple_of(A + ra[:, None] * am64 + ka[None, :], [1, 4]), [1, 4])
        pb = gl.max_contiguous(gl.multiple_of(B + rb[:, None] * bn64 + kb[None, :], [1, 4]), [1, 4])

        sa = gl.allocate_shared_memory(gl.float32, [BM, BK], SA_LAYOUT)
        sb = gl.allocate_shared_memory(gl.float32, [BK, BN], SB_T_LAYOUT)
        acc = gl.zeros([BM, BN], dtype=gl.float32, layout=MFMA_C)

        steps = K // BK
        cur_a = gl.load(pa)
        cur_b = gl.load(pb)
        sa.store(cur_a)
        sb.store(gl.permute(cur_b, [1, 0]))
        if WARPS > 1:
            gl.thread_barrier()

        for _ in range(steps - 1):
            pa = gl.max_contiguous(gl.multiple_of(pa + BK, [1, 4]), [1, 4])
            pb = gl.max_contiguous(gl.multiple_of(pb + BK, [1, 4]), [1, 4])
            nxt_a = gl.load(pa)
            nxt_b = gl.load(pb)
            fa = sa.load(OP_A)
            fb = sb.load(OP_B)
            acc = gl.inline_asm_elementwise("", "=v,0", [acc], dtype=gl.float32, is_pure=False, pack=1)
            acc = _gluon_mfma(fa, fb, acc)
            if WARPS > 1:
                gl.thread_barrier()
            sa.store(nxt_a)
            sb.store(gl.permute(nxt_b, [1, 0]))
            if WARPS > 1:
                gl.thread_barrier()

        fa = sa.load(OP_A)
        fb = sb.load(OP_B)
        acc = _gluon_mfma(fa, fb, acc)

        VEC_OUT: gl.constexpr = 4 if BN >= 64 else (2 if BN >= 32 else 1)
        TN_OUT: gl.constexpr = BN // VEC_OUT
        TM_OUT: gl.constexpr = 64 // TN_OUT
        L_OUT: gl.constexpr = gl.BlockedLayout(
            [BM // (TM_OUT * WARPS), VEC_OUT], [TM_OUT, TN_OUT], [WARPS, 1], [1, 0]
        )
        out_c = gl.convert_layout(acc, L_OUT)
        om_c = pm * BM + gl.arange(0, BM, layout=gl.SliceLayout(1, L_OUT))
        on_c = pn * BN + gl.arange(0, BN, layout=gl.SliceLayout(0, L_OUT))
        out_mask = (om_c[:, None] < M) & (on_c[None, :] < N)
        gl.store(Out + om_c[:, None].to(gl.int64) * N + on_c[None, :].to(gl.int64), out_c, mask=out_mask)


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
    A_COL_MAJOR: tl.constexpr = False,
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
    if A_COL_MAJOR:
        a_ptrs = A + ok[:, None] * AK + rm[None, :] * AM
    else:
        a_ptrs = A + rm[:, None] * AM + ok[None, :] * AK
    b_ptrs = B + ok[:, None] * BK_S + rn[None, :] * BN_S

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in tl.range(0, full_tiles, loop_unroll_factor=UNROLL):
        if A_COL_MAJOR:
            a = tl.trans(tl.load(a_ptrs, cache_modifier=CACHE_A))
        else:
            a = tl.load(a_ptrs, cache_modifier=CACHE_A)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc, input_precision="ieee")
        a_ptrs += BK * AK
        b_ptrs += BK * BK_S

    rem = (k_end - k_start) - full_tiles * BK
    if rem > 0:
        kmask = offs_k < rem
        if A_COL_MAJOR:
            a = tl.trans(tl.load(a_ptrs, mask=kmask[:, None], other=0.0, cache_modifier=CACHE_A))
        else:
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
    A_COL_MAJOR: tl.constexpr = False,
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
    a_col_major = s_a0 == 1 and s_a1 >= m and s_a1 > 1
    if (s_a1 != 1 and not a_col_major) or (s_b0 != 1 and s_b1 != 1):
        return None
    use_int64 = (
        (m - 1) * s_a0 + (k - 1) * s_a1 >= 2**30
        or (k - 1) * s_b0 + (n - 1) * s_b1 >= 2**30
        or m * n >= 2**30
    )
    return m, n, k, s_a0, s_a1, s_b0, s_b1, use_int64, a_col_major


def _launch_peeled(
    a, b, m, n, k, s_a0, s_a1, s_b0, s_b1, use_int64,
    bm, bn, bk, grp, sk, warps, stages, unroll, wpe, ca, cc, a_col_major=False,
):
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
            A_COL_MAJOR=a_col_major,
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


def _launch_tiled_unrolled(a, b, m, n, k, bm, bn, bk, unroll, tail, swap, warps, stages):
    from .mm_kernels import tiled_unrolled

    c = torch.empty((m, n), dtype=torch.float32, device=a.device)
    if swap:
        aa, bb = b, a
        gm, gn = n, m
        strides = (b.stride(1), b.stride(0), a.stride(1), a.stride(0))
    else:
        aa, bb = a, b
        gm, gn = m, n
        strides = (*a.stride(), *b.stride())
    with torch_device_fn.device(a.device):
        tiled_unrolled[(triton.cdiv(gm, bm), triton.cdiv(gn, bn))](
            aa,
            bb,
            c,
            gm,
            gn,
            k,
            *strides,
            BM=bm,
            BN=bn,
            BK=bk,
            UNROLL=unroll,
            TAIL=tail,
            TRANS=swap,
            num_warps=warps,
            num_stages=stages,
            async_copy_use_single_buffer=False,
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
    """High-confidence general FP32 NT/NN regimes that outperform legacy single-stage tiled paths."""
    info = _check_fp32_layout(a, b)
    if info is None:
        return None
    m, n, k, s_a0, s_a1, s_b0, s_b1, use_int64, a_col_major = info

    # 0. Column-major A with NT B (e.g. transposed 3D linear [1, M, K] forwarded from bmm).
    if a_col_major and s_b0 == 1:
        if m >= 8192 and n >= 512 and k >= 64:
            return _launch_peeled(a, b, m, n, k, s_a0, s_a1, s_b0, s_b1, use_int64, 128, 128, 32, 8, 1, 4, 1, 1, 0, "", ".cs", a_col_major=True)
        if m >= 2048 and n >= 256 and k >= 64:
            return _launch_peeled(a, b, m, n, k, s_a0, s_a1, s_b0, s_b1, use_int64, 64, 64, 32, 8, 1, 4, 1, 1, 0, "", ".cs", a_col_major=True)
        if m >= 512 and n <= 256 and k >= 16:
            return _launch_peeled(a, b, m, n, k, s_a0, s_a1, s_b0, s_b1, use_int64, 64, 32, 32, 8, 1, 4, 1, 1, 0, "", "", a_col_major=True)
        return None

    if a_col_major:
        return None

    # 0b. Native v_mmac_16x16x8_f32 (2x IEEE FP32 MFMA peak) for tall-M medium-N NN FP32 GEMM.
    if (
        s_b1 == 1
        and s_b0 == n
        and s_a0 >= k
        and not use_int64
        and m >= 4000
        and 192 <= n <= 1024
        and 96 <= k <= 1024
    ):
        from .mm_native_fp32_kernels import mmac_tiled

        c = torch.empty((m, n), dtype=torch.float32, device=a.device)
        with torch_device_fn.device(a.device):
            mmac_tiled[(triton.cdiv(n, 128), triton.cdiv(m, 64))](
                b,
                a,
                c,
                n,
                m,
                k,
                b.stride(1),
                b.stride(0),
                a.stride(1),
                a.stride(0),
                WARPS=4,
                WM=4,
                TM=2,
                TN=4,
                PREFETCH=2,
                GROUP=4,
                PIPE=True,
                SWIZZLE=False,
                TRANS=True,
                num_warps=4,
                num_stages=1,
            )
        return c

    # 0c. Small/medium NN FP32 GEMM with 2-stage unrolled K-tail (e.g. 226x290x290, 453x145x145).
    if (
        s_b1 == 1
        and s_b0 == n
        and not use_int64
        and 128 <= m <= 512
        and 128 <= n <= 384
        and 128 <= k <= 384
    ):
        if n > m:
            return _launch_tiled_unrolled(a, b, m, n, k, 64, 32, 32, 2, True, False, 4, 2)
        return _launch_tiled_unrolled(a, b, m, n, k, 32, 64, 32, 2, True, True, 4, 2)

    if s_b0 != 1:
        return None

    # 0d. Gluon v_mmac_16x16x8_f32 aligned NT FP32 regimes (1024..4096 M, K multiple of 32/64).
    if (
        _HAS_GLUON_FP32
        and not use_int64
        and s_a0 % 4 == 0
        and s_b1 % 4 == 0
        and a.data_ptr() % 16 == 0
        and b.data_ptr() % 16 == 0
    ):
        g_cfg = None
        if 512 <= m <= 4096 and 1 <= n <= 16 and k >= 128 and k % 64 == 0:
            g_cfg = (32, 16, 64, 2, 2)
        elif 256 <= m < 1024 and 32 <= n <= 128 and k >= 256 and k % 32 == 0:
            g_cfg = (32, 32, 32, 2, 1)
        elif 1024 <= m <= 4096 and 128 < n <= 384 and 64 <= k <= 192 and k % 32 == 0:
            g_cfg = (64, 64, 32, 4, 2)
        elif 1024 <= m <= 4096 and 64 <= n <= 128 and 192 <= k <= 512 and k % 32 == 0:
            g_cfg = (32, 64, 32, 4, 2)
        if g_cfg is not None:
            bm, bn, bk, warps, wm = g_cfg
            c = torch.empty((m, n), dtype=torch.float32, device=a.device)
            with torch_device_fn.device(a.device):
                _gluon_fp32_nt_peeled[(triton.cdiv(m, bm) * triton.cdiv(n, bn),)](
                    a,
                    b,
                    c,
                    m,
                    n,
                    k,
                    s_a0,
                    s_b1,
                    BM=bm,
                    BN=bn,
                    BK=bk,
                    WARPS=warps,
                    WM=wm,
                    GROUP=8,
                    num_warps=warps,
                    num_stages=1,
                )
            return c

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
    m, n, k, s_a0, s_a1, s_b0, s_b1, use_int64, a_col_major = info
    if a_col_major:
        return _launch_peeled(a, b, m, n, k, s_a0, s_a1, s_b0, s_b1, use_int64, 64, 64, 32, 8, 1, 4, 1, 1, 0, "", "", a_col_major=True)

    # Small-N narrow matrix (e.g. N <= 32, K >= 16)
    if n <= 32:
        if m >= 128 and k <= 64:
            return _launch_peeled(a, b, m, n, k, s_a0, s_a1, s_b0, s_b1, use_int64, 32, 32, 64, 4, 1, 2, 1, 1, 0, "", "")
        if m >= 128 and k <= 128:
            return _launch_peeled(a, b, m, n, k, s_a0, s_a1, s_b0, s_b1, use_int64, 32, 32, 32, 4, 1, 2, 1, 1, 0, "", "")
        if m >= 128:
            return _launch_peeled(a, b, m, n, k, s_a0, s_a1, s_b0, s_b1, use_int64, 64, 32, 32, 4, 1, 4, 1, 1, 0, "", "")
        return None

    # Medium-M NT with moderate N/K (e.g. 4525x232x116): swapped unrolled K-tail avoids masked tail waste.
    if s_b0 == 1 and not use_int64 and 2048 <= m < 8192 and 64 <= n <= 192 and 128 <= k <= 384:
        return _launch_tiled_unrolled(a, b, m, n, k, 32, 64, 32, 2, True, True, 4, 1)

    # Tall-M moderate-N streaming GEMM (e.g. Aurora linear M=16348..140000, N<=512, K<=512)
    if m >= 8192 and n <= 512 and k <= 512:
        if s_b0 == 1 and not use_int64 and m < 32768 and n <= 128 and k <= 256:
            return _launch_tiled_unrolled(a, b, m, n, k, 64, 128, 32, 2, True, True, 4, 1)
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
