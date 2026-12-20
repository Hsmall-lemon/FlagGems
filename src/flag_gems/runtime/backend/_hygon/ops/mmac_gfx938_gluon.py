# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Software-pipelined Gluon MMAC NT GEMM kernels for Hygon gfx938 (BF16 and FP32)."""

import torch
import triton

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from ..arch import get_hygon_arch

try:
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
    import triton.experimental.gluon.language.amd._layouts as amd_layouts
    from triton.experimental.gluon.language.amd.cdna3 import mfma

    if not hasattr(amd_layouts, "HCUMFMALayout"):
        amd_layouts.HCUMFMALayout = amd_layouts.AMDMFMALayout
    if not hasattr(amd_layouts, "HCUWMMALayout"):
        amd_layouts.HCUWMMALayout = amd_layouts.AMDWMMALayout
    _HAS_GLUON_MMAC = True
except ImportError:
    _HAS_GLUON_MMAC = False


if _HAS_GLUON_MMAC:

    @libentry()
    @gluon.jit
    def _gluon_bf16_nt_gemm(
        A,
        B,
        Bias,
        Out,
        M,
        N,
        K,
        AM,
        BN_S,
        IM,
        IN,
        OM,
        BM: gl.constexpr,
        BN: gl.constexpr,
        BK: gl.constexpr,
        WARPS: gl.constexpr,
        WM: gl.constexpr,
        GROUP: gl.constexpr,
        HAS_BIAS: gl.constexpr,
        BIAS_1D: gl.constexpr,
        UNIT_SCALE: gl.constexpr,
        ALPHA: gl.constexpr,
        BETA: gl.constexpr,
    ):
        WN: gl.constexpr = WARPS // WM
        pid = gl.program_id(0)
        nm = gl.cdiv(M, BM)
        nn = gl.cdiv(N, BN)
        ng = GROUP * nn
        gid = pid // ng
        fm = gid * GROUP
        gs = gl.minimum(nm - fm, GROUP)
        pm = fm + (pid % ng) % gs
        pn = (pid % ng) // gs

        VEC_A: gl.constexpr = 8 if BM * BK >= 64 * WARPS * 8 else (BM * BK) // (64 * WARPS)
        KT_A: gl.constexpr = BK // VEC_A
        MT_A: gl.constexpr = 64 // KT_A
        SPT_A: gl.constexpr = BM // (MT_A * WARPS)

        VEC_B: gl.constexpr = 8 if BN * BK >= 64 * WARPS * 8 else (BN * BK) // (64 * WARPS)
        KT_B: gl.constexpr = BK // VEC_B
        MT_B: gl.constexpr = 64 // KT_B
        SPT_B: gl.constexpr = BN // (MT_B * WARPS)

        LA: gl.constexpr = gl.BlockedLayout([SPT_A, VEC_A], [MT_A, KT_A], [WARPS, 1], [1, 0])
        LB: gl.constexpr = gl.BlockedLayout([SPT_B, VEC_B], [MT_B, KT_B], [WARPS, 1], [1, 0])

        SA_LAYOUT: gl.constexpr = gl.SwizzledSharedLayout(8, 1, 8, [1, 0])
        SB_T_LAYOUT: gl.constexpr = gl.SwizzledSharedLayout(8, 1, 8, [0, 1])

        MFMA_C: gl.constexpr = amd_layouts.AMDMFMALayout(
            version=3, instr_shape=[16, 16, 16], transposed=False, warps_per_cta=[WM, WN]
        )
        OP_A: gl.constexpr = gl.DotOperandLayout(0, MFMA_C, k_width=4)
        OP_B: gl.constexpr = gl.DotOperandLayout(1, MFMA_C, k_width=4)

        am64 = ((AM >> 3) << 3).to(gl.int64)
        bn64 = ((BN_S >> 3) << 3).to(gl.int64)
        ra = gl.minimum(pm * BM + gl.arange(0, BM, layout=gl.SliceLayout(1, LA)), M - 1).to(
            gl.int64
        )
        ka = gl.arange(0, BK, layout=gl.SliceLayout(0, LA)).to(gl.int64)
        rb = gl.minimum(pn * BN + gl.arange(0, BN, layout=gl.SliceLayout(1, LB)), N - 1).to(
            gl.int64
        )
        kb = gl.arange(0, BK, layout=gl.SliceLayout(0, LB)).to(gl.int64)

        pa = gl.max_contiguous(
            gl.multiple_of(A + ra[:, None] * am64 + ka[None, :], [1, VEC_A]), [1, VEC_A]
        )
        pb = gl.max_contiguous(
            gl.multiple_of(B + rb[:, None] * bn64 + kb[None, :], [1, VEC_B]), [1, VEC_B]
        )

        sa = gl.allocate_shared_memory(gl.bfloat16, [BM, BK], SA_LAYOUT)
        sb = gl.allocate_shared_memory(gl.bfloat16, [BK, BN], SB_T_LAYOUT)

        acc = gl.zeros([BM, BN], dtype=gl.float32, layout=MFMA_C)
        steps = K // BK

        cur_a = gl.load(pa)
        cur_b = gl.load(pb)
        sa.store(cur_a)
        sb.store(gl.permute(cur_b, [1, 0]))
        gl.thread_barrier()

        for _ in range(steps - 1):
            pa = gl.max_contiguous(gl.multiple_of(pa + BK, [1, VEC_A]), [1, VEC_A])
            pb = gl.max_contiguous(gl.multiple_of(pb + BK, [1, VEC_B]), [1, VEC_B])
            nxt_a = gl.load(pa)
            nxt_b = gl.load(pb)
            fa = sa.load(OP_A)
            fb = sb.load(OP_B)
            acc = mfma(fa, fb, acc)
            gl.thread_barrier()
            sa.store(nxt_a)
            sb.store(gl.permute(nxt_b, [1, 0]))
            gl.thread_barrier()

        fa = sa.load(OP_A)
        fb = sb.load(OP_B)
        acc = mfma(fa, fb, acc)

        val = acc if UNIT_SCALE else (acc * ALPHA)
        if HAS_BIAS and BIAS_1D:
            on = pn * BN + gl.arange(0, BN, layout=gl.SliceLayout(0, MFMA_C))
            bias = gl.load(Bias + on.to(gl.int64) * IN, mask=on < N, other=0.0).to(gl.float32)
            val = val + (bias[None, :] if UNIT_SCALE else (bias[None, :] * BETA))

        VEC_OUT: gl.constexpr = 8 if BN >= 128 else (4 if BN >= 64 else (2 if BN >= 32 else 1))
        TN_OUT: gl.constexpr = BN // VEC_OUT
        TM_OUT: gl.constexpr = 64 // TN_OUT
        L_OUT: gl.constexpr = gl.BlockedLayout(
            [BM // (TM_OUT * WARPS), VEC_OUT], [TM_OUT, TN_OUT], [WARPS, 1], [1, 0]
        )
        om_c = pm * BM + gl.arange(0, BM, layout=gl.SliceLayout(1, L_OUT))
        on_c = pn * BN + gl.arange(0, BN, layout=gl.SliceLayout(0, L_OUT))
        out_mask = (om_c[:, None] < M) & (on_c[None, :] < N)

        if HAS_BIAS and not BIAS_1D:
            val_c = gl.convert_layout(val, L_OUT)
            bias2d = gl.load(
                Bias + om_c[:, None].to(gl.int64) * IM + on_c[None, :].to(gl.int64) * IN,
                mask=out_mask,
                other=0.0,
            ).to(gl.float32)
            val_c = val_c + (bias2d if UNIT_SCALE else (bias2d * BETA))
            out_c = val_c.to(gl.bfloat16)
        else:
            out_c = gl.convert_layout(val.to(gl.bfloat16), L_OUT)

        gl.store(
            Out + om_c[:, None].to(gl.int64) * OM + on_c[None, :].to(gl.int64),
            out_c,
            mask=out_mask,
        )

    @libentry()
    @gluon.jit
    def _gluon_fp32_nt_gemm(
        A,
        B,
        Bias,
        Out,
        M,
        N,
        K,
        AM,
        BN_S,
        IM,
        IN,
        OM,
        BM: gl.constexpr,
        BN: gl.constexpr,
        BK: gl.constexpr,
        WARPS: gl.constexpr,
        WM: gl.constexpr,
        GROUP: gl.constexpr,
        HAS_BIAS: gl.constexpr,
        BIAS_1D: gl.constexpr,
        UNIT_SCALE: gl.constexpr,
        ALPHA: gl.constexpr,
        BETA: gl.constexpr,
    ):
        WN: gl.constexpr = WARPS // WM
        pid = gl.program_id(0)
        nm = gl.cdiv(M, BM)
        nn = gl.cdiv(N, BN)
        ng = GROUP * nn
        gid = pid // ng
        fm = gid * GROUP
        gs = gl.minimum(nm - fm, GROUP)
        pm = fm + (pid % ng) % gs
        pn = (pid % ng) // gs

        VEC_A: gl.constexpr = 4 if BM * BK >= 64 * WARPS * 4 else (BM * BK) // (64 * WARPS)
        KT_A: gl.constexpr = BK // VEC_A
        MT_A: gl.constexpr = 64 // KT_A
        SPT_A: gl.constexpr = BM // (MT_A * WARPS)

        VEC_B: gl.constexpr = 4 if BN * BK >= 64 * WARPS * 4 else (BN * BK) // (64 * WARPS)
        KT_B: gl.constexpr = BK // VEC_B
        MT_B: gl.constexpr = 64 // KT_B
        SPT_B: gl.constexpr = BN // (MT_B * WARPS)

        LA: gl.constexpr = gl.BlockedLayout([SPT_A, VEC_A], [MT_A, KT_A], [WARPS, 1], [1, 0])
        LB: gl.constexpr = gl.BlockedLayout([SPT_B, VEC_B], [MT_B, KT_B], [WARPS, 1], [1, 0])

        SA_LAYOUT: gl.constexpr = gl.SwizzledSharedLayout(4, 1, 8, [1, 0])
        SB_T_LAYOUT: gl.constexpr = gl.SwizzledSharedLayout(4, 1, 8, [0, 1])

        MFMA_C: gl.constexpr = amd_layouts.AMDMFMALayout(
            version=3, instr_shape=[16, 16, 8], transposed=False, warps_per_cta=[WM, WN]
        )
        OP_A: gl.constexpr = gl.DotOperandLayout(0, MFMA_C, k_width=2)
        OP_B: gl.constexpr = gl.DotOperandLayout(1, MFMA_C, k_width=2)

        am64 = ((AM >> 2) << 2).to(gl.int64)
        bn64 = ((BN_S >> 2) << 2).to(gl.int64)
        ra = gl.minimum(pm * BM + gl.arange(0, BM, layout=gl.SliceLayout(1, LA)), M - 1).to(
            gl.int64
        )
        ka = gl.arange(0, BK, layout=gl.SliceLayout(0, LA)).to(gl.int64)
        rb = gl.minimum(pn * BN + gl.arange(0, BN, layout=gl.SliceLayout(1, LB)), N - 1).to(
            gl.int64
        )
        kb = gl.arange(0, BK, layout=gl.SliceLayout(0, LB)).to(gl.int64)

        pa = gl.max_contiguous(
            gl.multiple_of(A + ra[:, None] * am64 + ka[None, :], [1, VEC_A]), [1, VEC_A]
        )
        pb = gl.max_contiguous(
            gl.multiple_of(B + rb[:, None] * bn64 + kb[None, :], [1, VEC_B]), [1, VEC_B]
        )

        sa = gl.allocate_shared_memory(gl.float32, [BM, BK], SA_LAYOUT)
        sb = gl.allocate_shared_memory(gl.float32, [BK, BN], SB_T_LAYOUT)

        acc = gl.zeros([BM, BN], dtype=gl.float32, layout=MFMA_C)
        steps = K // BK

        cur_a = gl.load(pa)
        cur_b = gl.load(pb)
        sa.store(cur_a)
        sb.store(gl.permute(cur_b, [1, 0]))
        gl.thread_barrier()

        for _ in range(steps - 1):
            pa = gl.max_contiguous(gl.multiple_of(pa + BK, [1, VEC_A]), [1, VEC_A])
            pb = gl.max_contiguous(gl.multiple_of(pb + BK, [1, VEC_B]), [1, VEC_B])
            nxt_a = gl.load(pa)
            nxt_b = gl.load(pb)
            fa = sa.load(OP_A)
            fb = sb.load(OP_B)
            acc = mfma(fa, fb, acc)
            gl.thread_barrier()
            sa.store(nxt_a)
            sb.store(gl.permute(nxt_b, [1, 0]))
            gl.thread_barrier()

        fa = sa.load(OP_A)
        fb = sb.load(OP_B)
        acc = mfma(fa, fb, acc)

        val = acc if UNIT_SCALE else (acc * ALPHA)
        if HAS_BIAS and BIAS_1D:
            on = pn * BN + gl.arange(0, BN, layout=gl.SliceLayout(0, MFMA_C))
            bias = gl.load(Bias + on.to(gl.int64) * IN, mask=on < N, other=0.0)
            val = val + (bias[None, :] if UNIT_SCALE else (bias[None, :] * BETA))

        VEC_OUT: gl.constexpr = 4 if BN >= 64 else (2 if BN >= 32 else 1)
        TN_OUT: gl.constexpr = BN // VEC_OUT
        TM_OUT: gl.constexpr = 64 // TN_OUT
        L_OUT: gl.constexpr = gl.BlockedLayout(
            [BM // (TM_OUT * WARPS), VEC_OUT], [TM_OUT, TN_OUT], [WARPS, 1], [1, 0]
        )
        out_c = gl.convert_layout(val, L_OUT)
        om_c = pm * BM + gl.arange(0, BM, layout=gl.SliceLayout(1, L_OUT))
        on_c = pn * BN + gl.arange(0, BN, layout=gl.SliceLayout(0, L_OUT))
        out_mask = (om_c[:, None] < M) & (on_c[None, :] < N)

        if HAS_BIAS and not BIAS_1D:
            bias2d = gl.load(
                Bias + om_c[:, None].to(gl.int64) * IM + on_c[None, :].to(gl.int64) * IN,
                mask=out_mask,
                other=0.0,
            )
            out_c = out_c + (bias2d if UNIT_SCALE else (bias2d * BETA))

        gl.store(
            Out + om_c[:, None].to(gl.int64) * OM + on_c[None, :].to(gl.int64),
            out_c,
            mask=out_mask,
        )


def _select_bf16_nt_tile(m: int, n: int):
    if 128 < m <= 256:
        # Single-pass over B covering all M rows in one macro-tile.
        if n <= 1024:
            return 256, 16, 32, 4, 4, 1, 2
        if n <= 3072:
            return 256, 32, 32, 4, 4, 1, 2
        if n <= 16384:
            return 256, 64, 32, 4, 4, 1, 2
        return 256, 128, 32, 8, 4, 1, 1
    if 64 < m <= 128:
        if n <= 1024:
            return 128, 16, 32, 2, 2, 1, 2
        if n <= 3072:
            return 128, 32, 32, 4, 2, 1, 2
        if n <= 8192:
            return 128, 64, 32, 4, 2, 1, 2
        return 128, 128, 32, 4, 2, 4, 2
    # Large-M (m > 256):
    if n >= 512 and m >= 512:
        if n >= 1024:
            return 128, 256, 32, 8, 2, 8, 1
        return 256, 128, 32, 8, 4, 8, 1
    return 128, 128, 32, 4, 2, 8, 2


def try_gluon_bf16_nt_addmm(bias_view: torch.Tensor, a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, alpha, beta) -> bool:
    if not _HAS_GLUON_MMAC:
        return False
    if (
        a.dtype != torch.bfloat16
        or b.dtype != torch.bfloat16
        or out.dtype != torch.bfloat16
        or bias_view.dtype != torch.bfloat16
        or a.device != b.device
        or a.device != out.device
        or a.device != bias_view.device
        or any(x.is_neg() or x._is_zerotensor() for x in (a, b, bias_view, out))
    ):
        return False
    m, k = a.shape
    n = b.shape[1]
    if m < 65 or n < 256 or k < 128 or (k % 32 != 0):
        return False
    am, ak = a.stride()
    bk_s, bn_s = b.stride()
    im, in_s = bias_view.stride()
    om, on_s = out.stride()
    if (
        ak != 1
        or bk_s != 1
        or on_s != 1
        or am < k
        or bn_s < k
        or om < n
        or im < 0
        or in_s < 0
        or (am % 8 != 0)
        or (bn_s % 8 != 0)
        or (a.data_ptr() % 16 != 0)
        or (b.data_ptr() % 16 != 0)
    ):
        return False
    with torch_device_fn.device(a.device):
        if get_hygon_arch(a.device) != "gfx938":
            return False
        bm, bn, bk, warps, wm, group, wpe = _select_bf16_nt_tile(m, n)
        has_bias = beta != 0
        bias_1d = im == 0
        unit_scale = (alpha == 1) and (beta == 1 or beta == 0)
        grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
        _gluon_bf16_nt_gemm[grid](
            a,
            b,
            bias_view if has_bias else out,
            out,
            m,
            n,
            k,
            am,
            bn_s,
            im,
            in_s,
            om,
            BM=bm,
            BN=bn,
            BK=bk,
            WARPS=warps,
            WM=wm,
            GROUP=group,
            HAS_BIAS=has_bias,
            BIAS_1D=bias_1d,
            UNIT_SCALE=unit_scale,
            ALPHA=float(alpha),
            BETA=float(beta),
            num_warps=warps,
            num_stages=1,
            waves_per_eu=wpe,
        )
    return True


def try_gluon_bf16_nt_mm(a: torch.Tensor, b: torch.Tensor):
    if not _HAS_GLUON_MMAC:
        return None
    if (
        a.dtype != torch.bfloat16
        or b.dtype != torch.bfloat16
        or a.device != b.device
        or a.is_neg()
        or b.is_neg()
        or a._is_zerotensor()
        or b._is_zerotensor()
    ):
        return None
    m, k = a.shape
    n = b.shape[1]
    if m < 65 or n < 256 or k < 128 or (k % 32 != 0):
        return None
    am, ak = a.stride()
    bk_s, bn_s = b.stride()
    if (
        ak != 1
        or bk_s != 1
        or am < k
        or bn_s < k
        or (am % 8 != 0)
        or (bn_s % 8 != 0)
        or (a.data_ptr() % 16 != 0)
        or (b.data_ptr() % 16 != 0)
    ):
        return None
    with torch_device_fn.device(a.device):
        if get_hygon_arch(a.device) != "gfx938":
            return None
        bm, bn, bk, warps, wm, group, wpe = _select_bf16_nt_tile(m, n)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
        grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
        _gluon_bf16_nt_gemm[grid](
            a,
            b,
            out,
            out,
            m,
            n,
            k,
            am,
            bn_s,
            0,
            1,
            n,
            BM=bm,
            BN=bn,
            BK=bk,
            WARPS=warps,
            WM=wm,
            GROUP=group,
            HAS_BIAS=False,
            BIAS_1D=True,
            UNIT_SCALE=True,
            ALPHA=1.0,
            BETA=0.0,
            num_warps=warps,
            num_stages=1,
            waves_per_eu=wpe,
        )
        return out


def try_gluon_fp32_nt_addmm(bias_view: torch.Tensor, a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, alpha, beta) -> bool:
    if not _HAS_GLUON_MMAC:
        return False
    if (
        a.dtype != torch.float32
        or b.dtype != torch.float32
        or out.dtype != torch.float32
        or bias_view.dtype != torch.float32
        or a.device != b.device
        or a.device != out.device
        or a.device != bias_view.device
        or any(x.is_neg() or x._is_zerotensor() for x in (a, b, bias_view, out))
    ):
        return False
    m, k = a.shape
    n = b.shape[1]
    if not (16 <= m <= 64 and n >= 768 and k >= 64 and (k % 32 == 0)):
        return False
    am, ak = a.stride()
    bk_s, bn_s = b.stride()
    im, in_s = bias_view.stride()
    om, on_s = out.stride()
    if (
        ak != 1
        or bk_s != 1
        or on_s != 1
        or am < k
        or bn_s < k
        or om < n
        or im < 0
        or in_s < 0
        or (am % 4 != 0)
        or (bn_s % 4 != 0)
        or (a.data_ptr() % 16 != 0)
        or (b.data_ptr() % 16 != 0)
    ):
        return False
    with torch_device_fn.device(a.device):
        if get_hygon_arch(a.device) != "gfx938":
            return False
        if m <= 16:
            bm, bn, bk, warps, wm, group = 16, 16, 32, 1, 1, 1
        elif m <= 32:
            bm, bn, bk, warps, wm, group = 32, 16, 32, 2, 2, 1
        else:
            bm, bn, bk, warps, wm, group = 64, 32, 32, 4, 2, 2
        has_bias = beta != 0
        bias_1d = im == 0
        unit_scale = (alpha == 1) and (beta == 1 or beta == 0)
        grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
        _gluon_fp32_nt_gemm[grid](
            a,
            b,
            bias_view if has_bias else out,
            out,
            m,
            n,
            k,
            am,
            bn_s,
            im,
            in_s,
            om,
            BM=bm,
            BN=bn,
            BK=bk,
            WARPS=warps,
            WM=wm,
            GROUP=group,
            HAS_BIAS=has_bias,
            BIAS_1D=bias_1d,
            UNIT_SCALE=unit_scale,
            ALPHA=float(alpha),
            BETA=float(beta),
            num_warps=warps,
            num_stages=1,
            waves_per_eu=2,
        )
    return True
