# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Software-pipelined Gluon MMAC NT GEMM kernels for Hygon gfx938 (BF16 and FP32)."""

import functools
import os
import tempfile
import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from ..arch import get_hygon_arch
from .mmac_gfx938_native import (
    try_native_bf16_nt_addmm,
    try_native_bf16_nt_mm,
    try_native_fp32_nt_addmm,
)

try:
    from triton._C.libtriton import ir as _tl_ir
    from triton.backends.hcu.compiler_hcu import HIPBackend as _HIPBackend
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon.language import (
        BlockedLayout as _BlockedLayout,
        SwizzledSharedLayout as _SwizzledSharedLayout,
        _core as _gc,
    )
    import triton.experimental.gluon.language.amd._layouts as amd_layouts
    from triton.experimental.gluon.language.amd.cdna3 import mfma

    if not hasattr(amd_layouts, "HCUMFMALayout"):
        amd_layouts.HCUMFMALayout = amd_layouts.AMDMFMALayout
    if not hasattr(amd_layouts, "HCUWMMALayout"):
        amd_layouts.HCUWMMALayout = amd_layouts.AMDWMMALayout

    if not getattr(_HIPBackend, "_fg_vgpr768_patched", False):
        _orig_get_clang_args = _HIPBackend._get_clang_args

        def _fg_get_clang_args(metadata, options):
            args = list(_orig_get_clang_args(metadata, options))
            if options.arch in ("gfx936", "gfx938") and _HIPBackend._clang_major_version() == 17:
                if "-mllvm=-enable-num-vgprs-768=true" not in args:
                    args.append("-mllvm=-enable-num-vgprs-768=true")
            return args

        _HIPBackend._get_clang_args = staticmethod(_fg_get_clang_args)
        _HIPBackend._fg_vgpr768_patched = True

    if not getattr(_HIPBackend, "_fg_wgr12_patched", False):
        _orig_make_llir = _HIPBackend.make_llir

        def _fg_make_llir(src, metadata, options):
            llir = _orig_make_llir(src, metadata, options)
            if "_fg_wgr12_" in llir:
                metadata["num_warps"] = 12
                llir = llir.replace(
                    '"amdgpu-flat-work-group-size"="1,1024"',
                    '"amdgpu-flat-work-group-size"="1,768"',
                )
            return llir

        _HIPBackend.make_llir = staticmethod(_fg_make_llir)
        _HIPBackend._fg_wgr12_patched = True

    if not getattr(_HIPBackend, "_fg_hash_patched", False):
        _orig_hip_hash = _HIPBackend.hash

        @functools.lru_cache()
        def _fg_hip_hash(self):
            return f"{_orig_hip_hash(self)}-fg-vgpr768-wgr12-v1"

        _HIPBackend.hash = _fg_hip_hash
        _HIPBackend._fg_hash_patched = True

    if not getattr(_HIPBackend, "_fg_gluon_mmac_force_patched", False):
        _orig_gluon_to_ttgir = _HIPBackend.gluon_to_ttgir

        def _fg_gluon_to_ttgir(src, metadata, options):
            mod = _orig_gluon_to_ttgir(src, metadata, options)
            force = getattr(options, "mmac_layout_force", -1)
            if force > 0:
                txt = mod.str()
                new_txt = txt.replace("mmacLayout = 1", f"mmacLayout = {force}")
                if new_txt != txt:
                    ctx = mod.context
                    fd, path = tempfile.mkstemp(suffix=".ttgir")
                    try:
                        with os.fdopen(fd, "w") as f:
                            f.write(new_txt)
                        mod = _tl_ir.parse_mlir_module(path, ctx)
                        mod.context = ctx
                    finally:
                        try:
                            os.unlink(path)
                        except OSError:
                            pass
            return mod

        _HIPBackend.gluon_to_ttgir = staticmethod(_fg_gluon_to_ttgir)
        _HIPBackend._fg_gluon_mmac_force_patched = True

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
        PINGPONG: gl.constexpr,
        HAS_BIAS: gl.constexpr,
        BIAS_1D: gl.constexpr,
        UNIT_SCALE: gl.constexpr,
        ALPHA: gl.constexpr,
        BETA: gl.constexpr,
    ):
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

        PER_PH: gl.constexpr = 2 if BK == 32 else 1
        MAX_PH: gl.constexpr = 4 if BK == 32 else 8
        SA_LAYOUT: gl.constexpr = gl.SwizzledSharedLayout(8, PER_PH, MAX_PH, [1, 0])
        SB_T_LAYOUT: gl.constexpr = gl.SwizzledSharedLayout(8, PER_PH, MAX_PH, [0, 1])

        MFMA_C: gl.constexpr = amd_layouts.AMDMFMALayout(
            version=3,
            instr_shape=[16, 16, 16],
            transposed=False,
            warps_per_cta=[WM, WN],
            tiles_per_warp=[TPW_M, TPW_N],
        )
        OP_A: gl.constexpr = gl.DotOperandLayout(0, MFMA_C, k_width=8)
        OP_B: gl.constexpr = gl.DotOperandLayout(1, MFMA_C, k_width=8)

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

        acc = gl.zeros([BM, BN], dtype=gl.float32, layout=MFMA_C)

        if PINGPONG:
            sa0 = gl.allocate_shared_memory(gl.bfloat16, [BM, BK], SA_LAYOUT)
            sb0 = gl.allocate_shared_memory(gl.bfloat16, [BK, BN], SB_T_LAYOUT)
            sa1 = gl.allocate_shared_memory(gl.bfloat16, [BM, BK], SA_LAYOUT)
            sb1 = gl.allocate_shared_memory(gl.bfloat16, [BK, BN], SB_T_LAYOUT)
            pairs = K // (2 * BK)

            cur_a = gl.load(pa)
            cur_b = gl.load(pb)
            sa0.store(cur_a)
            sb0.store(gl.permute(cur_b, [1, 0]))
            gl.thread_barrier()

            for _ in range(pairs - 1):
                pa = gl.max_contiguous(gl.multiple_of(pa + BK, [1, VEC_A]), [1, VEC_A])
                pb = gl.max_contiguous(gl.multiple_of(pb + BK, [1, VEC_B]), [1, VEC_B])
                nxt_a1 = gl.load(pa)
                nxt_b1 = gl.load(pb)
                fa0 = sa0.load(OP_A)
                fb0 = sb0.load(OP_B)
                acc = gl.inline_asm_elementwise(
                    "", "=v,0", [acc], dtype=gl.float32, is_pure=False, pack=1
                )
                acc = mfma(fa0, fb0, acc)
                sa1.store(nxt_a1)
                sb1.store(gl.permute(nxt_b1, [1, 0]))
                gl.thread_barrier()

                pa = gl.max_contiguous(gl.multiple_of(pa + BK, [1, VEC_A]), [1, VEC_A])
                pb = gl.max_contiguous(gl.multiple_of(pb + BK, [1, VEC_B]), [1, VEC_B])
                nxt_a0 = gl.load(pa)
                nxt_b0 = gl.load(pb)
                fa1 = sa1.load(OP_A)
                fb1 = sb1.load(OP_B)
                acc = gl.inline_asm_elementwise(
                    "", "=v,0", [acc], dtype=gl.float32, is_pure=False, pack=1
                )
                acc = mfma(fa1, fb1, acc)
                sa0.store(nxt_a0)
                sb0.store(gl.permute(nxt_b0, [1, 0]))
                gl.thread_barrier()

            pa = gl.max_contiguous(gl.multiple_of(pa + BK, [1, VEC_A]), [1, VEC_A])
            pb = gl.max_contiguous(gl.multiple_of(pb + BK, [1, VEC_B]), [1, VEC_B])
            last_a1 = gl.load(pa)
            last_b1 = gl.load(pb)
            fa0 = sa0.load(OP_A)
            fb0 = sb0.load(OP_B)
            acc = gl.inline_asm_elementwise(
                "", "=v,0", [acc], dtype=gl.float32, is_pure=False, pack=1
            )
            acc = mfma(fa0, fb0, acc)
            sa1.store(last_a1)
            sb1.store(gl.permute(last_b1, [1, 0]))
            gl.thread_barrier()

            fa1 = sa1.load(OP_A)
            fb1 = sb1.load(OP_B)
            acc = mfma(fa1, fb1, acc)
        else:
            sa = gl.allocate_shared_memory(gl.bfloat16, [BM, BK], SA_LAYOUT)
            sb = gl.allocate_shared_memory(gl.bfloat16, [BK, BN], SB_T_LAYOUT)
            steps = K // BK

            cur_a = gl.load(pa)
            cur_b = gl.load(pb)
            sa.store(cur_a)
            sb.store(gl.permute(cur_b, [1, 0]))
            if WARPS > 1:
                gl.thread_barrier()

            for _ in range(steps - 1):
                pa = gl.max_contiguous(gl.multiple_of(pa + BK, [1, VEC_A]), [1, VEC_A])
                pb = gl.max_contiguous(gl.multiple_of(pb + BK, [1, VEC_B]), [1, VEC_B])
                nxt_a = gl.load(pa)
                nxt_b = gl.load(pb)
                fa = sa.load(OP_A)
                fb = sb.load(OP_B)
                acc = gl.inline_asm_elementwise(
                    "", "=v,0", [acc], dtype=gl.float32, is_pure=False, pack=1
                )
                acc = mfma(fa, fb, acc)
                if WARPS > 1:
                    gl.thread_barrier()
                sa.store(nxt_a)
                sb.store(gl.permute(nxt_b, [1, 0]))
                if WARPS > 1:
                    gl.thread_barrier()

            fa = sa.load(OP_A)
            fb = sb.load(OP_B)
            acc = mfma(fa, fb, acc)

        val = acc if UNIT_SCALE else (acc * ALPHA)
        if HAS_BIAS:
            if BIAS_1D:
                on_b = pn * BN + gl.arange(0, BN, layout=gl.SliceLayout(0, MFMA_C))
                bias = gl.load(Bias + on_b.to(gl.int64) * IN, mask=on_b < N, other=0.0).to(
                    gl.float32
                )
                val = val + (bias[None, :] if UNIT_SCALE else (bias[None, :] * BETA))
            else:
                om_b = pm * BM + gl.arange(0, BM, layout=gl.SliceLayout(1, MFMA_C))
                on_b = pn * BN + gl.arange(0, BN, layout=gl.SliceLayout(0, MFMA_C))
                b_mask = (om_b[:, None] < M) & (on_b[None, :] < N)
                bias2d = gl.load(
                    Bias + om_b[:, None].to(gl.int64) * IM + on_b[None, :].to(gl.int64) * IN,
                    mask=b_mask,
                    other=0.0,
                ).to(gl.float32)
                val = val + (bias2d if UNIT_SCALE else (bias2d * BETA))

        VEC_OUT: gl.constexpr = 8 if BN >= 128 else (4 if BN >= 64 else (2 if BN >= 32 else 1))
        TN_OUT: gl.constexpr = BN // VEC_OUT
        TM_OUT: gl.constexpr = 64 // TN_OUT
        L_OUT: gl.constexpr = gl.BlockedLayout(
            [BM // (TM_OUT * WARPS), VEC_OUT], [TM_OUT, TN_OUT], [WARPS, 1], [1, 0]
        )
        om_c = pm * BM + gl.arange(0, BM, layout=gl.SliceLayout(1, L_OUT))
        on_c = pn * BN + gl.arange(0, BN, layout=gl.SliceLayout(0, L_OUT))
        out_mask = (om_c[:, None] < M) & (on_c[None, :] < N)
        out_c = gl.convert_layout(val.to(gl.bfloat16), L_OUT)

        gl.store(
            Out + om_c[:, None].to(gl.int64) * OM + on_c[None, :].to(gl.int64),
            out_c,
            mask=out_mask,
        )

    @libentry()
    @gluon.jit
    def _gluon_bf16_nt_dual160_gemm(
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
        BN: gl.constexpr,
        BK: gl.constexpr,
        WARPS: gl.constexpr,
        WM: gl.constexpr,
        PINGPONG: gl.constexpr,
        HAS_BIAS: gl.constexpr,
        BIAS_1D: gl.constexpr,
        UNIT_SCALE: gl.constexpr,
        ALPHA: gl.constexpr,
        BETA: gl.constexpr,
    ):
        """Dual-M (128 + 32 = 160 rows) BF16 NT GEMM sharing B across both M tiles."""
        BM0: gl.constexpr = 128
        BM1: gl.constexpr = 32
        WN: gl.constexpr = WARPS // WM
        TPW_M0: gl.constexpr = BM0 // (16 * WM)
        TPW_M1: gl.constexpr = BM1 // (16 * WM)
        TPW_N: gl.constexpr = BN // (16 * WN)
        pn = gl.program_id(0)

        VEC_A0: gl.constexpr = 8
        KT_A0: gl.constexpr = BK // VEC_A0
        MT_A0: gl.constexpr = 64 // KT_A0
        SPT_A0: gl.constexpr = BM0 // (MT_A0 * WARPS)

        VEC_A1: gl.constexpr = 8 if BM1 * BK >= 64 * WARPS * 8 else (BM1 * BK) // (64 * WARPS)
        KT_A1: gl.constexpr = BK // VEC_A1
        MT_A1: gl.constexpr = 64 // KT_A1
        SPT_A1: gl.constexpr = BM1 // (MT_A1 * WARPS)

        VEC_B: gl.constexpr = 8 if BN * BK >= 64 * WARPS * 8 else (BN * BK) // (64 * WARPS)
        KT_B: gl.constexpr = BK // VEC_B
        MT_B: gl.constexpr = 64 // KT_B
        SPT_B: gl.constexpr = BN // (MT_B * WARPS)

        LA0: gl.constexpr = gl.BlockedLayout([SPT_A0, VEC_A0], [MT_A0, KT_A0], [WARPS, 1], [1, 0])
        LA1: gl.constexpr = gl.BlockedLayout([SPT_A1, VEC_A1], [MT_A1, KT_A1], [WARPS, 1], [1, 0])
        LB: gl.constexpr = gl.BlockedLayout([SPT_B, VEC_B], [MT_B, KT_B], [WARPS, 1], [1, 0])

        PER_PH: gl.constexpr = 2 if BK == 32 else 1
        MAX_PH: gl.constexpr = 4 if BK == 32 else 8
        SA_LAYOUT: gl.constexpr = gl.SwizzledSharedLayout(8, PER_PH, MAX_PH, [1, 0])
        SB_T_LAYOUT: gl.constexpr = gl.SwizzledSharedLayout(8, PER_PH, MAX_PH, [0, 1])

        MFMA_C0: gl.constexpr = amd_layouts.AMDMFMALayout(
            version=3,
            instr_shape=[16, 16, 16],
            transposed=False,
            warps_per_cta=[WM, WN],
            tiles_per_warp=[TPW_M0, TPW_N],
        )
        MFMA_C1: gl.constexpr = amd_layouts.AMDMFMALayout(
            version=3,
            instr_shape=[16, 16, 16],
            transposed=False,
            warps_per_cta=[WM, WN],
            tiles_per_warp=[TPW_M1, TPW_N],
        )
        OP_A0: gl.constexpr = gl.DotOperandLayout(0, MFMA_C0, k_width=8)
        OP_B0: gl.constexpr = gl.DotOperandLayout(1, MFMA_C0, k_width=8)
        OP_A1: gl.constexpr = gl.DotOperandLayout(0, MFMA_C1, k_width=8)
        OP_B1: gl.constexpr = gl.DotOperandLayout(1, MFMA_C1, k_width=8)

        am64 = ((AM >> 3) << 3).to(gl.int64)
        bn64 = ((BN_S >> 3) << 3).to(gl.int64)
        ra0 = gl.arange(0, BM0, layout=gl.SliceLayout(1, LA0)).to(gl.int64)
        ka0 = gl.arange(0, BK, layout=gl.SliceLayout(0, LA0)).to(gl.int64)
        ra1 = gl.minimum(BM0 + gl.arange(0, BM1, layout=gl.SliceLayout(1, LA1)), M - 1).to(gl.int64)
        ka1 = gl.arange(0, BK, layout=gl.SliceLayout(0, LA1)).to(gl.int64)
        rb = gl.minimum(pn * BN + gl.arange(0, BN, layout=gl.SliceLayout(1, LB)), N - 1).to(gl.int64)
        kb = gl.arange(0, BK, layout=gl.SliceLayout(0, LB)).to(gl.int64)

        pa0 = gl.max_contiguous(
            gl.multiple_of(A + ra0[:, None] * am64 + ka0[None, :], [1, VEC_A0]), [1, VEC_A0]
        )
        pa1 = gl.max_contiguous(
            gl.multiple_of(A + ra1[:, None] * am64 + ka1[None, :], [1, VEC_A1]), [1, VEC_A1]
        )
        pb = gl.max_contiguous(
            gl.multiple_of(B + rb[:, None] * bn64 + kb[None, :], [1, VEC_B]), [1, VEC_B]
        )

        acc0 = gl.zeros([BM0, BN], dtype=gl.float32, layout=MFMA_C0)
        acc1 = gl.zeros([BM1, BN], dtype=gl.float32, layout=MFMA_C1)

        if PINGPONG:
            sa0_hi = gl.allocate_shared_memory(gl.bfloat16, [BM0, BK], SA_LAYOUT)
            sa0_lo = gl.allocate_shared_memory(gl.bfloat16, [BM1, BK], SA_LAYOUT)
            sb0 = gl.allocate_shared_memory(gl.bfloat16, [BK, BN], SB_T_LAYOUT)
            sa1_hi = gl.allocate_shared_memory(gl.bfloat16, [BM0, BK], SA_LAYOUT)
            sa1_lo = gl.allocate_shared_memory(gl.bfloat16, [BM1, BK], SA_LAYOUT)
            sb1 = gl.allocate_shared_memory(gl.bfloat16, [BK, BN], SB_T_LAYOUT)
            pairs = K // (2 * BK)

            c_a0 = gl.load(pa0)
            c_a1 = gl.load(pa1)
            c_b = gl.load(pb)
            sa0_hi.store(c_a0)
            sa0_lo.store(c_a1)
            sb0.store(gl.permute(c_b, [1, 0]))
            gl.thread_barrier()

            for _ in range(pairs - 1):
                pa0 = gl.max_contiguous(gl.multiple_of(pa0 + BK, [1, VEC_A0]), [1, VEC_A0])
                pa1 = gl.max_contiguous(gl.multiple_of(pa1 + BK, [1, VEC_A1]), [1, VEC_A1])
                pb = gl.max_contiguous(gl.multiple_of(pb + BK, [1, VEC_B]), [1, VEC_B])
                n_a0 = gl.load(pa0)
                n_a1 = gl.load(pa1)
                n_b = gl.load(pb)
                fa0_hi = sa0_hi.load(OP_A0)
                fb0_hi = sb0.load(OP_B0)
                fa0_lo = sa0_lo.load(OP_A1)
                fb0_lo = sb0.load(OP_B1)
                acc0 = gl.inline_asm_elementwise(
                    "", "=v,0", [acc0], dtype=gl.float32, is_pure=False, pack=1
                )
                acc0 = mfma(fa0_hi, fb0_hi, acc0)
                acc1 = mfma(fa0_lo, fb0_lo, acc1)
                sa1_hi.store(n_a0)
                sa1_lo.store(n_a1)
                sb1.store(gl.permute(n_b, [1, 0]))
                gl.thread_barrier()

                pa0 = gl.max_contiguous(gl.multiple_of(pa0 + BK, [1, VEC_A0]), [1, VEC_A0])
                pa1 = gl.max_contiguous(gl.multiple_of(pa1 + BK, [1, VEC_A1]), [1, VEC_A1])
                pb = gl.max_contiguous(gl.multiple_of(pb + BK, [1, VEC_B]), [1, VEC_B])
                m_a0 = gl.load(pa0)
                m_a1 = gl.load(pa1)
                m_b = gl.load(pb)
                fa1_hi = sa1_hi.load(OP_A0)
                fb1_hi = sb1.load(OP_B0)
                fa1_lo = sa1_lo.load(OP_A1)
                fb1_lo = sb1.load(OP_B1)
                acc0 = gl.inline_asm_elementwise(
                    "", "=v,0", [acc0], dtype=gl.float32, is_pure=False, pack=1
                )
                acc0 = mfma(fa1_hi, fb1_hi, acc0)
                acc1 = mfma(fa1_lo, fb1_lo, acc1)
                sa0_hi.store(m_a0)
                sa0_lo.store(m_a1)
                sb0.store(gl.permute(m_b, [1, 0]))
                gl.thread_barrier()

            pa0 = gl.max_contiguous(gl.multiple_of(pa0 + BK, [1, VEC_A0]), [1, VEC_A0])
            pa1 = gl.max_contiguous(gl.multiple_of(pa1 + BK, [1, VEC_A1]), [1, VEC_A1])
            pb = gl.max_contiguous(gl.multiple_of(pb + BK, [1, VEC_B]), [1, VEC_B])
            l_a0 = gl.load(pa0)
            l_a1 = gl.load(pa1)
            l_b = gl.load(pb)
            fa0_hi = sa0_hi.load(OP_A0)
            fb0_hi = sb0.load(OP_B0)
            fa0_lo = sa0_lo.load(OP_A1)
            fb0_lo = sb0.load(OP_B1)
            acc0 = gl.inline_asm_elementwise(
                "", "=v,0", [acc0], dtype=gl.float32, is_pure=False, pack=1
            )
            acc0 = mfma(fa0_hi, fb0_hi, acc0)
            acc1 = mfma(fa0_lo, fb0_lo, acc1)
            sa1_hi.store(l_a0)
            sa1_lo.store(l_a1)
            sb1.store(gl.permute(l_b, [1, 0]))
            gl.thread_barrier()

            fa1_hi = sa1_hi.load(OP_A0)
            fb1_hi = sb1.load(OP_B0)
            fa1_lo = sa1_lo.load(OP_A1)
            fb1_lo = sb1.load(OP_B1)
            acc0 = mfma(fa1_hi, fb1_hi, acc0)
            acc1 = mfma(fa1_lo, fb1_lo, acc1)
        else:
            sa_hi = gl.allocate_shared_memory(gl.bfloat16, [BM0, BK], SA_LAYOUT)
            sa_lo = gl.allocate_shared_memory(gl.bfloat16, [BM1, BK], SA_LAYOUT)
            sb = gl.allocate_shared_memory(gl.bfloat16, [BK, BN], SB_T_LAYOUT)
            steps = K // BK

            c_a0 = gl.load(pa0)
            c_a1 = gl.load(pa1)
            c_b = gl.load(pb)
            sa_hi.store(c_a0)
            sa_lo.store(c_a1)
            sb.store(gl.permute(c_b, [1, 0]))
            gl.thread_barrier()

            for _ in range(steps - 1):
                pa0 = gl.max_contiguous(gl.multiple_of(pa0 + BK, [1, VEC_A0]), [1, VEC_A0])
                pa1 = gl.max_contiguous(gl.multiple_of(pa1 + BK, [1, VEC_A1]), [1, VEC_A1])
                pb = gl.max_contiguous(gl.multiple_of(pb + BK, [1, VEC_B]), [1, VEC_B])
                n_a0 = gl.load(pa0)
                n_a1 = gl.load(pa1)
                n_b = gl.load(pb)
                fa_hi = sa_hi.load(OP_A0)
                fb_hi = sb.load(OP_B0)
                fa_lo = sa_lo.load(OP_A1)
                fb_lo = sb.load(OP_B1)
                acc0 = gl.inline_asm_elementwise(
                    "", "=v,0", [acc0], dtype=gl.float32, is_pure=False, pack=1
                )
                acc0 = mfma(fa_hi, fb_hi, acc0)
                acc1 = mfma(fa_lo, fb_lo, acc1)
                gl.thread_barrier()
                sa_hi.store(n_a0)
                sa_lo.store(n_a1)
                sb.store(gl.permute(n_b, [1, 0]))
                gl.thread_barrier()

            fa_hi = sa_hi.load(OP_A0)
            fb_hi = sb.load(OP_B0)
            fa_lo = sa_lo.load(OP_A1)
            fb_lo = sb.load(OP_B1)
            acc0 = mfma(fa_hi, fb_hi, acc0)
            acc1 = mfma(fa_lo, fb_lo, acc1)

        val0 = acc0 if UNIT_SCALE else (acc0 * ALPHA)
        val1 = acc1 if UNIT_SCALE else (acc1 * ALPHA)
        if HAS_BIAS:
            if BIAS_1D:
                on0 = pn * BN + gl.arange(0, BN, layout=gl.SliceLayout(0, MFMA_C0))
                b0 = gl.load(Bias + on0.to(gl.int64) * IN, mask=on0 < N, other=0.0).to(gl.float32)
                val0 = val0 + (b0[None, :] if UNIT_SCALE else (b0[None, :] * BETA))
                on1 = pn * BN + gl.arange(0, BN, layout=gl.SliceLayout(0, MFMA_C1))
                b1 = gl.load(Bias + on1.to(gl.int64) * IN, mask=on1 < N, other=0.0).to(gl.float32)
                val1 = val1 + (b1[None, :] if UNIT_SCALE else (b1[None, :] * BETA))
            else:
                om0_b = gl.arange(0, BM0, layout=gl.SliceLayout(1, MFMA_C0))
                on0_b = pn * BN + gl.arange(0, BN, layout=gl.SliceLayout(0, MFMA_C0))
                b2d_0 = gl.load(
                    Bias + om0_b[:, None].to(gl.int64) * IM + on0_b[None, :].to(gl.int64) * IN,
                    mask=(om0_b[:, None] < M) & (on0_b[None, :] < N),
                    other=0.0,
                ).to(gl.float32)
                val0 = val0 + (b2d_0 if UNIT_SCALE else (b2d_0 * BETA))

                om1_b = BM0 + gl.arange(0, BM1, layout=gl.SliceLayout(1, MFMA_C1))
                on1_b = pn * BN + gl.arange(0, BN, layout=gl.SliceLayout(0, MFMA_C1))
                b2d_1 = gl.load(
                    Bias + om1_b[:, None].to(gl.int64) * IM + on1_b[None, :].to(gl.int64) * IN,
                    mask=(om1_b[:, None] < M) & (on1_b[None, :] < N),
                    other=0.0,
                ).to(gl.float32)
                val1 = val1 + (b2d_1 if UNIT_SCALE else (b2d_1 * BETA))

        VEC_OUT: gl.constexpr = 4
        TN_OUT: gl.constexpr = BN // VEC_OUT
        TM_OUT: gl.constexpr = 64 // TN_OUT
        L_OUT0: gl.constexpr = gl.BlockedLayout(
            [BM0 // (TM_OUT * WARPS), VEC_OUT], [TM_OUT, TN_OUT], [WARPS, 1], [1, 0]
        )
        L_OUT1: gl.constexpr = gl.BlockedLayout(
            [BM1 // (TM_OUT * WARPS), VEC_OUT], [TM_OUT, TN_OUT], [WARPS, 1], [1, 0]
        )
        om_c0 = gl.arange(0, BM0, layout=gl.SliceLayout(1, L_OUT0))
        on_c0 = pn * BN + gl.arange(0, BN, layout=gl.SliceLayout(0, L_OUT0))
        mask0 = (om_c0[:, None] < M) & (on_c0[None, :] < N)

        om_c1 = BM0 + gl.arange(0, BM1, layout=gl.SliceLayout(1, L_OUT1))
        on_c1 = pn * BN + gl.arange(0, BN, layout=gl.SliceLayout(0, L_OUT1))
        mask1 = (om_c1[:, None] < M) & (on_c1[None, :] < N)

        out0_c = gl.convert_layout(val0.to(gl.bfloat16), L_OUT0)
        out1_c = gl.convert_layout(val1.to(gl.bfloat16), L_OUT1)

        gl.store(
            Out + om_c0[:, None].to(gl.int64) * OM + on_c0[None, :].to(gl.int64),
            out0_c,
            mask=mask0,
        )
        gl.store(
            Out + om_c1[:, None].to(gl.int64) * OM + on_c1[None, :].to(gl.int64),
            out1_c,
            mask=mask1,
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

        SA_LAYOUT: gl.constexpr = gl.SwizzledSharedLayout(2, 1, 16, [1, 0])
        SB_T_LAYOUT: gl.constexpr = gl.SwizzledSharedLayout(2, 1, 16, [0, 1])

        MFMA_C: gl.constexpr = amd_layouts.AMDMFMALayout(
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
        if WARPS > 1:
            gl.thread_barrier()

        for _ in range(steps - 1):
            pa = gl.max_contiguous(gl.multiple_of(pa + BK, [1, VEC_A]), [1, VEC_A])
            pb = gl.max_contiguous(gl.multiple_of(pb + BK, [1, VEC_B]), [1, VEC_B])
            nxt_a = gl.load(pa)
            nxt_b = gl.load(pb)
            fa = sa.load(OP_A)
            fb = sb.load(OP_B)
            acc = gl.inline_asm_elementwise(
                "", "=v,0", [acc], dtype=gl.float32, is_pure=False, pack=1
            )
            acc = mfma(fa, fb, acc)
            if WARPS > 1:
                gl.thread_barrier()
            sa.store(nxt_a)
            sb.store(gl.permute(nxt_b, [1, 0]))
            if WARPS > 1:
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

    @libentry()
    @gluon.jit
    def _gluon_fp32_nt_splitk_gemm(
        A,
        B,
        Partial,
        M,
        N,
        K_SLICE: gl.constexpr,
        AM,
        BN_S,
        BM: gl.constexpr,
        BN: gl.constexpr,
        BK: gl.constexpr,
        WARPS: gl.constexpr,
        WM: gl.constexpr,
    ):
        WN: gl.constexpr = WARPS // WM
        TPW_M: gl.constexpr = BM // (16 * WM)
        TPW_N: gl.constexpr = BN // (16 * WN)
        pid = gl.program_id(0)
        sk = gl.program_id(1)
        nn = gl.cdiv(N, BN)
        pm = pid // nn
        pn = pid % nn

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

        SA_LAYOUT: gl.constexpr = gl.SwizzledSharedLayout(2, 1, 16, [1, 0])
        SB_T_LAYOUT: gl.constexpr = gl.SwizzledSharedLayout(2, 1, 16, [0, 1])

        MFMA_C: gl.constexpr = amd_layouts.AMDMFMALayout(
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
        k_base = (sk * K_SLICE).to(gl.int64)
        ra = gl.minimum(pm * BM + gl.arange(0, BM, layout=gl.SliceLayout(1, LA)), M - 1).to(
            gl.int64
        )
        ka = k_base + gl.arange(0, BK, layout=gl.SliceLayout(0, LA)).to(gl.int64)
        rb = gl.minimum(pn * BN + gl.arange(0, BN, layout=gl.SliceLayout(1, LB)), N - 1).to(
            gl.int64
        )
        kb = k_base + gl.arange(0, BK, layout=gl.SliceLayout(0, LB)).to(gl.int64)

        pa = gl.max_contiguous(
            gl.multiple_of(A + ra[:, None] * am64 + ka[None, :], [1, VEC_A]), [1, VEC_A]
        )
        pb = gl.max_contiguous(
            gl.multiple_of(B + rb[:, None] * bn64 + kb[None, :], [1, VEC_B]), [1, VEC_B]
        )

        sa = gl.allocate_shared_memory(gl.float32, [BM, BK], SA_LAYOUT)
        sb = gl.allocate_shared_memory(gl.float32, [BK, BN], SB_T_LAYOUT)
        acc = gl.zeros([BM, BN], dtype=gl.float32, layout=MFMA_C)
        steps: gl.constexpr = K_SLICE // BK

        cur_a = gl.load(pa)
        cur_b = gl.load(pb)
        sa.store(cur_a)
        sb.store(gl.permute(cur_b, [1, 0]))
        if WARPS > 1:
            gl.thread_barrier()

        for _ in range(steps - 1):
            pa = gl.max_contiguous(gl.multiple_of(pa + BK, [1, VEC_A]), [1, VEC_A])
            pb = gl.max_contiguous(gl.multiple_of(pb + BK, [1, VEC_B]), [1, VEC_B])
            nxt_a = gl.load(pa)
            nxt_b = gl.load(pb)
            fa = sa.load(OP_A)
            fb = sb.load(OP_B)
            acc = gl.inline_asm_elementwise(
                "", "=v,0", [acc], dtype=gl.float32, is_pure=False, pack=1
            )
            acc = mfma(fa, fb, acc)
            if WARPS > 1:
                gl.thread_barrier()
            sa.store(nxt_a)
            sb.store(gl.permute(nxt_b, [1, 0]))
            if WARPS > 1:
                gl.thread_barrier()

        fa = sa.load(OP_A)
        fb = sb.load(OP_B)
        acc = mfma(fa, fb, acc)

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
        p_off = (
            sk.to(gl.int64) * (M * N)
            + om_c[:, None].to(gl.int64) * N
            + on_c[None, :].to(gl.int64)
        )
        gl.store(Partial + p_off, out_c, mask=out_mask)

    @libentry()
    @triton.jit
    def _fp32_splitk_bias_reduce(
        Partial,
        Bias,
        Out,
        M,
        N,
        IM,
        IN,
        OM,
        SPLIT_K: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BIAS_1D: tl.constexpr,
        UNIT_SCALE: tl.constexpr,
        ALPHA: tl.constexpr,
        BETA: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        total = M * N
        mask = idx < total
        idx64 = idx.to(tl.int64)
        stride64 = total.to(tl.int64)
        acc = tl.load(Partial + idx64, mask=mask, other=0.0)
        for s in tl.static_range(1, SPLIT_K):
            acc += tl.load(Partial + s * stride64 + idx64, mask=mask, other=0.0)
        if not UNIT_SCALE:
            acc = acc * ALPHA
        r = (idx // N).to(tl.int64)
        c = (idx % N).to(tl.int64)
        if HAS_BIAS:
            b_off = c * IN if BIAS_1D else (r * IM + c * IN)
            b = tl.load(Bias + b_off, mask=mask, other=0.0)
            acc = acc + (b if UNIT_SCALE else (b * BETA))
        tl.store(Out + r * OM + c, acc, mask=mask)


def _select_bf16_nt_dual160_tile(n: int, k: int):
    can_pp = (k >= 64) and (k % 64 == 0)
    if n <= 1024:
        return 16, 32, 2, 2, can_pp
    if n <= 3072:
        return 32, 32, 4, 2, can_pp
    return 64, 32, 4, 2, can_pp


def _select_bf16_nt_tile(m: int, n: int, k: int):
    can_pp = (k >= 64) and (k % 64 == 0)
    if 160 < m <= 256:
        if n <= 1024:
            return 256, 16, 32, 2, 2, 1, 1, can_pp
        if n <= 3072:
            return 256, 32, 32, 2, 2, 1, 1, can_pp
        return 256, 64, 32, 4, 4, 1, 1, can_pp
    if 64 < m <= 128:
        if n <= 1024:
            return 128, 16, 32, 2, 2, 1, 1, can_pp
        if n <= 3072:
            return 128, 32, 32, 2, 2, 1, 1, can_pp
        return 128, 64, 32, 4, 2, 1, 1, can_pp
    # Large-M (m > 256):
    if n >= 1024 and m >= 512:
        return 128, 256, 32, 8, 2, 8, 1, False
    if n >= 512 and m >= 512:
        return 256, 128, 32, 8, 4, 8, 1, False
    return 128, 128, 32, 8, 2, 8, 1, can_pp


def try_gluon_bf16_nt_addmm(
    bias_view: torch.Tensor, a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, alpha, beta
) -> bool:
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
        has_bias = beta != 0
        bias_1d = im == 0
        unit_scale = (alpha == 1) and (beta == 1 or beta == 0)
        if try_native_bf16_nt_addmm(
            bias_view, a, b, out, m, n, k, am, bn_s, om, in_s, has_bias, bias_1d, unit_scale
        ):
            return True
        if 128 < m <= 160:
            bn, bk, warps, wm, pingpong = _select_bf16_nt_dual160_tile(n, k)
            grid = (triton.cdiv(n, bn),)
            _gluon_bf16_nt_dual160_gemm[grid](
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
                BN=bn,
                BK=bk,
                WARPS=warps,
                WM=wm,
                PINGPONG=pingpong,
                HAS_BIAS=has_bias,
                BIAS_1D=bias_1d,
                UNIT_SCALE=unit_scale,
                ALPHA=float(alpha),
                BETA=float(beta),
                num_warps=warps,
                num_stages=1,
                waves_per_eu=1,
                mmac_layout_force=2,
            )
            return True
        bm, bn, bk, warps, wm, group, wpe, pingpong = _select_bf16_nt_tile(m, n, k)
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
            PINGPONG=pingpong,
            HAS_BIAS=has_bias,
            BIAS_1D=bias_1d,
            UNIT_SCALE=unit_scale,
            ALPHA=float(alpha),
            BETA=float(beta),
            num_warps=warps,
            num_stages=1,
            waves_per_eu=wpe,
            mmac_layout_force=2,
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
        out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
        if try_native_bf16_nt_mm(a, b, out, m, n, k, am, bn_s):
            return out
        if 128 < m <= 160:
            bn, bk, warps, wm, pingpong = _select_bf16_nt_dual160_tile(n, k)
            grid = (triton.cdiv(n, bn),)
            _gluon_bf16_nt_dual160_gemm[grid](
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
                BN=bn,
                BK=bk,
                WARPS=warps,
                WM=wm,
                PINGPONG=pingpong,
                HAS_BIAS=False,
                BIAS_1D=True,
                UNIT_SCALE=True,
                ALPHA=1.0,
                BETA=0.0,
                num_warps=warps,
                num_stages=1,
                waves_per_eu=1,
                mmac_layout_force=2,
            )
            return out
        bm, bn, bk, warps, wm, group, wpe, pingpong = _select_bf16_nt_tile(m, n, k)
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
            PINGPONG=pingpong,
            HAS_BIAS=False,
            BIAS_1D=True,
            UNIT_SCALE=True,
            ALPHA=1.0,
            BETA=0.0,
            num_warps=warps,
            num_stages=1,
            waves_per_eu=wpe,
            mmac_layout_force=2,
        )
        return out


def try_gluon_fp32_nt_addmm(
    bias_view: torch.Tensor, a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, alpha, beta
) -> bool:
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
        has_bias = beta != 0
        bias_1d = im == 0
        unit_scale = (alpha == 1) and (beta == 1 or beta == 0)
        if try_native_fp32_nt_addmm(
            bias_view, a, b, out, m, n, k, am, bn_s, om, in_s, has_bias, bias_1d, unit_scale
        ):
            return True

        splits = 1
        if k >= 512 and m <= 32:
            for cand_s in (3, 4, 2):
                if k % (cand_s * 32) == 0:
                    splits = cand_s
                    break

        if splits > 1:
            bm = 16 if m <= 16 else 32
            bn = 32
            bk = 32
            warps = 1
            wm = 1
            k_slice = k // splits
            partial = torch.empty((splits, m, n), dtype=torch.float32, device=a.device)
            grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn), splits)
            _gluon_fp32_nt_splitk_gemm[grid](
                a,
                b,
                partial,
                m,
                n,
                k_slice,
                am,
                bn_s,
                BM=bm,
                BN=bn,
                BK=bk,
                WARPS=warps,
                WM=wm,
                num_warps=warps,
                num_stages=1,
                waves_per_eu=1,
                mmac_layout_force=2,
            )
            _fp32_splitk_bias_reduce[(triton.cdiv(m * n, 512),)](
                partial,
                bias_view if has_bias else out,
                out,
                m,
                n,
                im,
                in_s,
                om,
                SPLIT_K=splits,
                HAS_BIAS=has_bias,
                BIAS_1D=bias_1d,
                UNIT_SCALE=unit_scale,
                ALPHA=float(alpha),
                BETA=float(beta),
                BLOCK=512,
                num_warps=4,
                num_stages=1,
            )
            return True

        if m <= 16:
            bm, bn, bk, warps, wm, group = 16, 16, 32, 1, 1, 1
        elif m <= 32:
            bm, bn, bk, warps, wm, group = 32, 16, 32, 1, 1, 1
        else:
            bm, bn, bk, warps, wm, group = 64, 32, 32, 2, 2, 2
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
            waves_per_eu=1,
            mmac_layout_force=2,
        )
    return True
