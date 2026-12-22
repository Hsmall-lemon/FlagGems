# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Native gfx938 (Hygon BW1100/BW1101) inline-ASM Gluon MMAC kernels for FP32 and BF16 NT GEMM."""

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry

try:
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon.language import (
        BlockedLayout as _BlockedLayout,
        SwizzledSharedLayout as _SwizzledSharedLayout,
        _core as _gc,
    )

    _HAS_NATIVE_GLUON = True
except ImportError:
    _HAS_NATIVE_GLUON = False


if _HAS_NATIVE_GLUON:

    @_gc.builtin
    def _shared_pointer(desc, rows, cols, _semantic=None):
        ptr = _gc.pointer_type(gl.float32, 3)
        ty = _gc.distributed_type(ptr, rows.shape, rows.type.layout)
        op = _semantic.builder.create_local_pointers(
            ty.to_ir(_semantic.builder), desc.handle, rows.handle, cols.handle
        )
        integer_ty = _gc.distributed_type(gl.uint64, rows.shape, rows.type.layout)
        value = _semantic.builder.create_ptr_to_int(
            op.get_result(0), integer_ty.to_ir(_semantic.builder)
        )
        return _gc.tensor(value, integer_ty)

    # ==================================================================
    # 1. FP32 NT addmm: 1-warp 8KB single-buf HW-DMA 16x16x64 (0 barriers, 0 reduce!)
    # ==================================================================
    @triton.constexpr_function
    def _fp32_dma_1buf_opt_asm(bk, k_steps, stride_k_bytes, stride_n_bytes):
        n_ks = bk // 16
        n_dma = bk // 16
        a_bytes = 16 * bk * 4
        v_b_base = 8 + n_ks * 4
        voff_base = v_b_base + n_ks * 4
        k_step_bytes = bk * 4

        def emit_dma_A():
            ins = []
            for h in range(n_dma):
                m0_imm = (h * 1024) | (h << 17)
                ins.append(f"s_add_u32 m0, s43, {m0_imm}")
                ins.append(f"buffer_load_dwordx4 v{voff_base + h}, s[32:35], 0 offen lds")
            return ins

        def emit_dma_B():
            ins = []
            for h in range(n_dma):
                m0_imm = (a_bytes + h * 1024) | (h << 17)
                ins.append(f"s_add_u32 m0, s43, {m0_imm}")
                ins.append(f"buffer_load_dwordx4 v{voff_base + n_dma + h}, s[36:39], 0 offen lds")
            return ins

        def emit_reads_A():
            return [f"ds_read_b128 v[{8 + ks*4}:{8 + ks*4 + 3}], ${7 + ks}" for ks in range(n_ks)]

        def emit_reads_B():
            return [
                f"ds_read_b128 v[{v_b_base + ks*4}:{v_b_base + ks*4 + 3}], ${7 + ks} offset:{a_bytes}"
                for ks in range(n_ks)
            ]

        def emit_mmacs():
            ins = []
            for ks in range(n_ks):
                for ksub in (0, 2):
                    ar = 8 + ks * 4 + ksub
                    br = v_b_base + ks * 4 + ksub
                    ins.append(f"v_mmac_16x16x8_f32 v[0:3], v[{br}:{br+1}], v[{ar}:{ar+1}], v[0:3]")
            return ins

        code = [
            "s_mov_b64 s[32:33], $1",
            "s_mov_b32 s34, 0xfffffffe",
            "s_mov_b32 s35, 0x20000",
            "s_mov_b64 s[36:37], $2",
            "s_mov_b32 s38, 0xfffffffe",
            "s_mov_b32 s39, 0x20000",
            "s_mov_b64 s[40:41], $3",
            "s_mov_b64 s[44:45], $4",
            "v_readfirstlane_b32 s43, $13",
            f"s_mov_b32 s46, {stride_k_bytes}",
            f"v_mov_b32 v{voff_base}, $5",
        ]
        for h in range(1, n_dma):
            code.append(f"v_add_u32 v{voff_base + h}, s46, v{voff_base + h - 1}")
        code.append(f"v_mov_b32 v{voff_base + n_dma}, $6")
        for h in range(1, n_dma):
            code.append(f"v_add_u32 v{voff_base + n_dma + h}, s46, v{voff_base + n_dma + h - 1}")

        code += emit_dma_A()
        code += emit_dma_B()
        code += ["v_mov_b32 v0, 0", "v_mov_b32 v1, 0", "v_mov_b32 v2, 0", "v_mov_b32 v3, 0"]
        code += [
            "v_lshlrev_b32 v4, 2, $12",
            f"s_mov_b32 s48, {stride_n_bytes}",
            f"s_mov_b32 s49, {stride_n_bytes * 4}",
            "v_mul_lo_u32 v6, $11, s48",
            "v_add_u32 v6, v6, v4",
        ]

        for step in range(k_steps):
            code.append(f"s_waitcnt vmcnt({n_dma})")
            code += emit_reads_A()
            code.append("s_waitcnt vmcnt(0)")
            code += emit_reads_B()
            if step < k_steps - 1:
                code.append(f"s_waitcnt lgkmcnt({n_ks})")
                code += [f"s_add_u32 s32, s32, {k_step_bytes}", "s_addc_u32 s33, s33, 0"]
                code += emit_dma_A()
                code.append("s_waitcnt lgkmcnt(0)")
                code += [f"s_add_u32 s36, s36, {k_step_bytes}", "s_addc_u32 s37, s37, 0"]
                code += emit_dma_B()
            else:
                code.append("global_load_dword v5, v4, s[44:45]")
                code.append("s_waitcnt lgkmcnt(0)")
            code += emit_mmacs()

        code += ["s_mov_b32 s42, 0xfffffffe", "s_mov_b32 s43, 0x20000", "s_waitcnt vmcnt(0)"]
        for r in range(4):
            code.append(f"v_add_f32 v{r}, v{r}, v5")
            code.append(f"buffer_store_dword v{r}, v6, s[40:43], 0 offen")
            if r < 3:
                code.append("v_add_u32 v6, s49, v6")
        code.append("v_mov_b32 $0, 0")
        return "\n".join(code)

    @triton.constexpr_function
    def _fp32_dma_1buf_opt_constraints(bk):
        n_v = 48 if bk == 64 else 32
        return ",".join(
            ["=v"] + ["s"] * 4 + ["v"] * 9
            + [f"~{{v{i}}}" for i in range(n_v)]
            + [f"~{{s{i}}}" for i in range(32, 50)]
            + ["~{memory}", "~{m0}", "~{scc}", "~{vcc}"]
        )

    @gluon.jit
    def _native_fp32_dma_1buf_opt(
        A, B, Bias, Out,
        M: gl.constexpr, N: gl.constexpr, K: gl.constexpr, BK: gl.constexpr,
    ):
        pid = gl.program_id(0)
        nn: gl.constexpr = N // 16
        pm = pid // nn
        pn = pid % nn
        k_steps: gl.constexpr = K // BK

        L: gl.constexpr = _BlockedLayout([1], [64], [1], [0])
        lane = gl.arange(0, 64, layout=L)

        lds_rows: gl.constexpr = 8 if BK == 64 else 4
        lds = gl.allocate_shared_memory(
            gl.float32, (lds_rows, 256), _SwizzledSharedLayout(1, 1, 1, [1, 0])
        )
        zero = gl.full((64,), 0, gl.int32, L)
        base = _shared_pointer(lds, zero, zero).to(gl.uint32)

        r16 = lane % 16
        k_grp = lane // 16
        t_dma = lane // 16
        c_dma = lane % 16
        v_ao0 = ((t_dma * 4) * K + c_dma * 4) * 4
        v_bo0 = ((t_dma * 4) * K + c_dma * 4) * 4
        h_r = r16 % 4
        t_r = r16 // 4
        ra0 = base + h_r * 1024 + ((t_r * 256 + (0 + k_grp) * 16 + h_r * 32) % 1024)
        ra1 = base + h_r * 1024 + ((t_r * 256 + (4 + k_grp) * 16 + h_r * 32) % 1024)
        ra2 = base + h_r * 1024 + ((t_r * 256 + (8 + k_grp) * 16 + h_r * 32) % 1024)
        ra3 = base + h_r * 1024 + ((t_r * 256 + (12 + k_grp) * 16 + h_r * 32) % 1024)

        a_cta = A + (pm * 16).to(gl.int64) * K
        b_cta = B + (pn * 16).to(gl.int64) * K
        out_cta = Out + (pm * 16).to(gl.int64) * N + (pn * 16).to(gl.int64)
        bias_cta = Bias + (pn * 16).to(gl.int64)

        _ = gl.inline_asm_elementwise(
            asm=_fp32_dma_1buf_opt_asm(BK, k_steps, K * 4, N * 4),
            constraints=_fp32_dma_1buf_opt_constraints(BK),
            args=(
                a_cta.to(gl.uint64), b_cta.to(gl.uint64), out_cta.to(gl.uint64), bias_cta.to(gl.uint64),
                v_ao0.to(gl.uint32), v_bo0.to(gl.uint32),
                ra0.to(gl.uint32), ra1.to(gl.uint32), ra2.to(gl.uint32), ra3.to(gl.uint32),
                k_grp.to(gl.uint32), r16.to(gl.uint32), base.to(gl.uint32),
            ),
            dtype=gl.int32, is_pure=False, pack=1,
        )

    # ==================================================================
    # 2. BF16 NT mm (MedGemma M=145): 64x64x64 2-CTA/CU Both-in-LDS + idxen_csw + lgkmcnt(4)
    # ==================================================================
    @triton.constexpr_function
    def _bf16_bothlds_64x64_csw_asm(k_steps, stride_k_bytes, stride_n_bytes):
        stage_bytes = 16384
        pairs = k_steps // 2
        srd_w1_or = (stride_k_bytes << 16) | 0x40000000
        lbl = f".Lfg64csw_{k_steps}"

        def emit_dma(m0_reg):
            return [
                f"s_mov_b32 m0, {m0_reg}",
                "buffer_load_dwordx4 v[52:53], s[32:35], 0 idxen offen lds",
                "s_add_u32 m0, m0, 0x1000",
                "buffer_load_dwordx4 v[54:55], s[32:35], 0 idxen offen lds",
                "s_add_u32 m0, m0, 0x1000",
                "buffer_load_dwordx4 v[56:57], s[36:39], 0 idxen offen lds",
                "s_add_u32 m0, m0, 0x1000",
                "buffer_load_dwordx4 v[58:59], s[36:39], 0 idxen offen lds",
                "s_add_u32 s32, s32, 128", "s_addc_u32 s33, s33, 0",
                "s_add_u32 s36, s36, 128", "s_addc_u32 s37, s37, 0",
            ]

        def emit_read_and_mmac(buf_idx, next_dma_m0=None):
            bo = buf_idx * stage_bytes
            o0 = "" if bo == 0 else f" offset:{bo}"
            ins = [
                f"ds_read_b128 v[16:19], $9{o0}",
                f"ds_read_b128 v[20:23], $10{o0}",
                f"ds_read_b128 v[24:27], $13{o0}",
                f"ds_read_b128 v[28:31], $14{o0}",
                f"ds_read_b128 v[32:35], $11{o0}",
                f"ds_read_b128 v[36:39], $12{o0}",
                f"ds_read_b128 v[40:43], $15{o0}",
                f"ds_read_b128 v[44:47], $16{o0}",
                "s_waitcnt lgkmcnt(4)",
                "s_setprio 1",
            ]
            for ksub in (0, 2):
                for j in range(2):
                    br = 24 + j * 4 + ksub
                    for m in range(2):
                        ar = 16 + m * 4 + ksub
                        dst = (j * 2 + m) * 4
                        ins.append(
                            f"v_mmac_f32_16x16x16_bf16 v[{dst}:{dst+3}], v[{br}:{br+1}], v[{ar}:{ar+1}], v[{dst}:{dst+3}]"
                        )
            if next_dma_m0 is not None:
                ins += ["s_setprio 0", "s_waitcnt lgkmcnt(0)", "s_barrier"] + emit_dma(next_dma_m0) + ["s_setprio 1"]
            else:
                ins.append("s_waitcnt lgkmcnt(0)")
            for ksub in (0, 2):
                for j in range(2):
                    br = 40 + j * 4 + ksub
                    for m in range(2):
                        ar = 32 + m * 4 + ksub
                        dst = (j * 2 + m) * 4
                        ins.append(
                            f"v_mmac_f32_16x16x16_bf16 v[{dst}:{dst+3}], v[{br}:{br+1}], v[{ar}:{ar+1}], v[{dst}:{dst+3}]"
                        )
            ins.append("s_setprio 0")
            return ins

        code = [
            "s_mov_b64 s[32:33], $1", f"s_or_b32 s33, s33, {srd_w1_or}", "s_mov_b32 s34, $4", "s_mov_b32 s35, 0x20000",
            "s_mov_b64 s[36:37], $2", f"s_or_b32 s37, s37, {srd_w1_or}", "s_mov_b32 s38, 64", "s_mov_b32 s39, 0x20000",
            "s_mov_b64 s[40:41], $3", "s_mov_b32 s52, $4",
            "v_readfirstlane_b32 s43, $8",
            f"s_add_u32 s44, s43, {stage_bytes}",
            "v_mov_b32 v52, $5", "v_mov_b32 v53, $19",
            "v_mov_b32 v54, $6", "v_mov_b32 v55, $19",
            "v_mov_b32 v56, $7", "v_mov_b32 v57, $19",
            "v_add_u32 v58, 32, $7", "v_mov_b32 v59, $19",
            f"s_mov_b32 s42, {pairs}",
        ]
        code += emit_dma("s43")
        code += [f"v_mov_b32 v{i}, 0" for i in range(16)]
        code += emit_dma("s44")
        code.append(f"{lbl}_loop:")
        code += ["s_waitcnt vmcnt(4)", "s_barrier", "s_cmp_gt_u32 s42, 1", f"s_cbranch_scc0 {lbl}_last"]
        code += emit_read_and_mmac(0, "s43")
        code += ["s_waitcnt vmcnt(4)", "s_barrier"]
        code += emit_read_and_mmac(1, "s44")
        code += ["s_sub_u32 s42, s42, 1", f"s_branch {lbl}_loop", f"{lbl}_last:"]
        code += emit_read_and_mmac(0, None)
        code += ["s_waitcnt vmcnt(0)", "s_barrier"]
        code += emit_read_and_mmac(1, None)

        code += [
            "s_mov_b32 s42, 0xfffffffe", "s_mov_b32 s43, 0x20000",
            "v_mov_b32 v48, 0x7fff0000", "v_mov_b32 v49, 0x7fff",
            f"s_mov_b32 s44, {stride_n_bytes}", f"s_mov_b32 s45, {stride_n_bytes * 4}",
            "v_lshlrev_b32 v50, 1, $18",
        ]
        for j in range(2):
            if j > 0:
                code.append("v_add_u32 v50, 32, v50")
            code.append("v_mov_b32 v51, $17")
            for m in range(2):
                if m > 0:
                    code.append("v_add_u32 v51, 16, v51")
                code += ["v_mul_lo_u32 v52, v51, s44", "v_add_u32 v52, v52, v50"]
                for r in range(4):
                    vr = (j * 2 + m) * 4 + r
                    code += [
                        f"v_cmp_u_f32_e64 s[46:47], v{vr}, v{vr}",
                        f"v_bfe_u32 v53, v{vr}, 16, 1",
                        f"v_add3_u32 v53, v{vr}, v53, v49",
                        f"v_cndmask_b32_e64 v{vr}, v53, v48, s[46:47]",
                        f"v_lshrrev_b32 v{vr}, 16, v{vr}",
                        f"v_add_u32 v54, {r * 4}, v51" if r > 0 else "v_mov_b32 v54, v51",
                        "v_cmp_lt_u32_e64 s[48:49], v54, s52",
                        "s_and_saveexec_b64 s[50:51], s[48:49]",
                        f"buffer_store_short v{vr}, v52, s[40:43], 0 offen",
                        "s_mov_b64 exec, s[50:51]",
                    ]
                    if r < 3:
                        code.append("v_add_u32 v52, s45, v52")
        code.append("v_mov_b32 $0, 0")
        return "\n".join(code)

    @triton.constexpr_function
    def _bf16_bothlds_64x64_csw_constraints():
        return ",".join(
            ["=v"] + ["s"] * 4 + ["v"] * 15
            + [f"~{{v{i}}}" for i in range(60)]
            + [f"~{{s{i}}}" for i in range(32, 54)]
            + ["~{memory}", "~{m0}", "~{scc}", "~{vcc}"]
        )

    @gluon.jit
    def _native_bf16_bothlds_64x64_csw(A, B, Out, M: gl.constexpr, N: gl.constexpr, K: gl.constexpr):
        pid_m = gl.program_id(0)
        pid_n = gl.program_id(1)
        k_steps: gl.constexpr = K // 64
        L: gl.constexpr = _BlockedLayout([1], [64], [4], [0])
        tid = gl.arange(0, 256, layout=L)
        lane = tid % 64
        warp = tid // 64
        lds = gl.allocate_shared_memory(gl.float32, (32, 256), _SwizzledSharedLayout(1, 1, 1, [1, 0]))
        zero = gl.full((256,), 0, gl.int32, L)
        base = _shared_pointer(lds, zero, zero).to(gl.uint32)

        h_p = warp
        t_dma = lane // 8
        c_dma = lane % 8
        r0 = gl.minimum(pid_m * 64 + t_dma * 4 + h_p, M - 1)
        r1 = gl.minimum(pid_m * 64 + 32 + t_dma * 4 + h_p, M - 1)
        br0 = t_dma * 4 + h_p
        v_coff = c_dma * 16
        v_m0_s0 = (base + h_p * 1024) | (h_p << 17)

        warp_m = warp % 2
        warp_n = warp // 2
        m16 = lane % 16
        k_grp = lane // 16
        h_r = m16 % 4
        t_e = m16 // 4
        t_o = 4 + t_e
        a_blk = base + warp_m * 4096
        b_blk = base + 8192 + warp_n * 4096
        ra_e0 = a_blk + h_r * 1024 + ((t_e * 128 + k_grp * 16 + h_r * 32) % 1024)
        ra_o0 = a_blk + h_r * 1024 + ((t_o * 128 + k_grp * 16 + h_r * 32) % 1024)
        ra_e1 = a_blk + h_r * 1024 + ((t_e * 128 + (k_grp + 4) * 16 + h_r * 32) % 1024)
        ra_o1 = a_blk + h_r * 1024 + ((t_o * 128 + (k_grp + 4) * 16 + h_r * 32) % 1024)
        rb_e0 = b_blk + h_r * 1024 + ((t_e * 128 + k_grp * 16 + h_r * 32) % 1024)
        rb_o0 = b_blk + h_r * 1024 + ((t_o * 128 + k_grp * 16 + h_r * 32) % 1024)
        rb_e1 = b_blk + h_r * 1024 + ((t_e * 128 + (k_grp + 4) * 16 + h_r * 32) % 1024)
        rb_o1 = b_blk + h_r * 1024 + ((t_o * 128 + (k_grp + 4) * 16 + h_r * 32) % 1024)

        v_row0 = pid_m * 64 + warp_m * 32 + k_grp
        v_col0 = warp_n * 32 + m16
        b_cta = B + (pid_n * 64).to(gl.int64) * K
        out_cta = Out + (pid_n * 64).to(gl.int64)

        _ = gl.inline_asm_elementwise(
            asm=_bf16_bothlds_64x64_csw_asm(k_steps, K * 2, N * 2),
            constraints=_bf16_bothlds_64x64_csw_constraints(),
            args=(
                A.to(gl.uint64), b_cta.to(gl.uint64), out_cta.to(gl.uint64), M,
                r0.to(gl.uint32), r1.to(gl.uint32), br0.to(gl.uint32), v_m0_s0.to(gl.uint32),
                ra_e0.to(gl.uint32), ra_o0.to(gl.uint32), ra_e1.to(gl.uint32), ra_o1.to(gl.uint32),
                rb_e0.to(gl.uint32), rb_o0.to(gl.uint32), rb_e1.to(gl.uint32), rb_o1.to(gl.uint32),
                v_row0.to(gl.uint32), v_col0.to(gl.uint32), v_coff.to(gl.uint32),
            ),
            dtype=gl.int32, is_pure=False, pack=1,
        )

    # ==================================================================
    # 3. BF16 NT mm (MedGemma M=144..160): Producer-DMA 160xBNx64 (1.0x B reuse!)
    # ==================================================================
    @triton.constexpr_function
    def _bf16_medgemma_v3_asm(bm, bn, wn, k_steps, stride_k_bytes, stride_n_bytes, is_splitk):
        n_comp = wn
        n_active = n_comp + 4
        tm = bm // 16
        n_acc = tm * 4
        n_a_blks = 5
        buf_stride = n_a_blks * 4096
        blk32_stride = 32 * stride_k_bytes
        pairs = k_steps // 2
        lbl = f".Lfgmg3_{bm}_{bn}_{wn}_{k_steps}_{is_splitk}"

        def emit_prod_dma(m0_reg):
            ins = [f"s_mov_b32 m0, {m0_reg}"]
            for b in range(n_a_blks):
                if b > 0:
                    ins.append("s_add_u32 m0, m0, 0x1000")
                ins.append(f"buffer_load_dwordx4 v{b}, s[32:35], 0 offen lds")
            return ins

        def emit_load_B(b_base, k_byte_off):
            off_s = f" offset:{k_byte_off}" if k_byte_off > 0 else ""
            return [f"buffer_load_dwordx4 v[{b_base}:{b_base+3}], $5, s[36:39], 0 offen{off_s}"]

        def emit_read_2(bo, r0, r1, m_start, dst_base):
            ins = []
            for dm in range(2):
                m = m_start + dm
                ra = r0 if (m % 2 == 0) else r1
                off = bo + (m // 2) * 4096
                da = dst_base + dm * 4
                ins.append(
                    f"ds_read_b128 v[{da}:{da+3}], {ra}"
                    if off == 0
                    else f"ds_read_b128 v[{da}:{da+3}], {ra} offset:{off}"
                )
            return ins

        def emit_mmac_2(b_cur, m_start, a_base, set_p1=False, clr_p0=False):
            ins = []
            first = True
            for ksub in (0, 2):
                br = b_cur + ksub
                for dm in range(2):
                    m = m_start + dm
                    ar = a_base + dm * 4 + ksub
                    dst = m * 4
                    ins.append(
                        f"v_mmac_f32_16x16x16_bf16 v[{dst}:{dst+3}], v[{br}:{br+1}], v[{ar}:{ar+1}], v[{dst}:{dst+3}]"
                    )
                    if first and set_p1:
                        ins.append("s_setprio 1")
                        first = False
            if clr_p0:
                ins.append("s_setprio 0")
            return ins

        def emit_half(buf_idx, half_idx, b_cur, b_nxt_load=None):
            bo = buf_idx * buf_stride
            r0 = "$7" if half_idx == 0 else "$9"
            r1 = "$8" if half_idx == 0 else "$10"
            ins = emit_read_2(bo, r0, r1, 0, 80) + emit_read_2(bo, r0, r1, 2, 88)
            if b_nxt_load:
                ins += b_nxt_load
            ins.append(f"s_waitcnt vmcnt({1 if b_nxt_load else 0}) lgkmcnt(2)")
            ins += emit_mmac_2(b_cur, 0, 80, set_p1=True)
            ins += emit_read_2(bo, r0, r1, 4, 80)
            ins.append("s_waitcnt lgkmcnt(2)")
            ins += emit_mmac_2(b_cur, 2, 88)
            ins += emit_read_2(bo, r0, r1, 6, 88)
            ins.append("s_waitcnt lgkmcnt(2)")
            ins += emit_mmac_2(b_cur, 4, 80)
            ins += emit_read_2(bo, r0, r1, 8, 80)
            ins.append("s_waitcnt lgkmcnt(2)")
            ins += emit_mmac_2(b_cur, 6, 88)
            ins.append("s_waitcnt lgkmcnt(0)")
            ins += emit_mmac_2(b_cur, 8, 80, clr_p0=True)
            return ins

        code = [
            "v_readfirstlane_b32 s45, $13",
            f"s_cmp_ge_u32 s45, {n_active}",
            f"s_cbranch_scc1 {lbl}_instant_exit",
            "s_mov_b64 s[32:33], $1", "s_mov_b32 s34, 0xfffffffe", "s_mov_b32 s35, 0x20000",
            "s_mov_b64 s[36:37], $2", "s_mov_b32 s38, 0xfffffffe", "s_mov_b32 s39, 0x20000",
            "s_mov_b64 s[40:41], $3", "s_mov_b32 s52, $4",
            f"s_cmp_ge_u32 s45, {n_comp}",
            f"s_cbranch_scc1 {lbl}_producer",
            f"s_mov_b32 s42, {pairs}",
        ]
        code += emit_load_B(96, 0)
        code += [f"v_mov_b32 v{i}, 0" for i in range(n_acc)]
        code += ["s_barrier", f"{lbl}_c_loop:"]
        code += emit_half(0, 0, 96, emit_load_B(104, 64))
        code += ["s_barrier", "s_add_u32 s36, s36, 128", "s_addc_u32 s37, s37, 0"]
        code += emit_half(0, 1, 104, emit_load_B(96, 0))
        code.append("s_barrier")
        code += emit_half(1, 0, 96, emit_load_B(104, 64))
        code += ["s_cmp_gt_u32 s42, 1", f"s_cbranch_scc0 {lbl}_c_last_h1"]
        code += ["s_barrier", "s_add_u32 s36, s36, 128", "s_addc_u32 s37, s37, 0"]
        code += emit_half(1, 1, 104, emit_load_B(96, 0))
        code += [
            "s_barrier",
            "s_sub_u32 s42, s42, 1",
            "s_cmp_lg_u32 s42, 0",
            f"s_cbranch_scc1 {lbl}_c_loop",
            f"{lbl}_c_last_h1:",
        ]
        code += emit_half(1, 1, 104, None)

        elem_shift = 2 if is_splitk else 1
        row_b = stride_n_bytes * 2 if is_splitk else stride_n_bytes
        code += [
            "s_mov_b32 s42, 0xfffffffe", "s_mov_b32 s43, 0x20000",
            "v_mov_b32 v113, 0x7fff0000", "v_mov_b32 v114, 0x7fff",
            f"s_mov_b32 s44, {row_b}", f"s_mov_b32 s45, {row_b * 4}",
            f"v_lshlrev_b32 v115, {elem_shift}, $12",
            "v_mov_b32 v116, $11",
        ]
        for m in range(tm):
            base_idx = m * 4
            if m > 0:
                code.append("v_add_u32 v116, 16, v116")
            code += ["v_mul_lo_u32 v117, v116, s44", "v_add_u32 v117, v117, v115"]
            for r in range(4):
                vr = base_idx + r
                if not is_splitk:
                    code += [
                        f"v_cmp_u_f32_e64 s[46:47], v{vr}, v{vr}",
                        f"v_bfe_u32 v118, v{vr}, 16, 1",
                        f"v_add3_u32 v118, v{vr}, v118, v114",
                        f"v_cndmask_b32_e64 v{vr}, v118, v113, s[46:47]",
                        f"v_lshrrev_b32 v{vr}, 16, v{vr}",
                    ]
                if m == tm - 1:
                    code += [
                        f"v_add_u32 v119, {r * 4}, v116" if r > 0 else "v_mov_b32 v119, v116",
                        "v_cmp_lt_u32_e64 s[48:49], v119, s52",
                        "s_and_saveexec_b64 s[50:51], s[48:49]",
                    ]
                code.append(
                    f"buffer_store_dword v{vr}, v117, s[40:43], 0 offen"
                    if is_splitk
                    else f"buffer_store_short v{vr}, v117, s[40:43], 0 offen"
                )
                if m == tm - 1:
                    code.append("s_mov_b64 exec, s[50:51]")
                if r < 3:
                    code.append("v_add_u32 v117, s45, v117")
        code += ["v_mov_b32 $0, 0", f"s_branch {lbl}_done"]

        code += [
            f"{lbl}_producer:",
            "v_readfirstlane_b32 s43, $11",
            f"s_add_u32 s44, s43, {buf_stride}",
            f"s_mov_b32 s46, {blk32_stride}",
            "v_mov_b32 v0, $5",
        ]
        for b in range(1, n_a_blks - 1):
            code.append(f"v_add_u32 v{b}, s46, v{b-1}")
        code += [f"v_mov_b32 v{n_a_blks - 1}, $6", f"s_mov_b32 s42, {pairs}"]
        code += emit_prod_dma("s43")
        code += ["s_waitcnt vmcnt(0)", "s_barrier", f"{lbl}_p_loop:"]
        code += ["s_add_u32 s32, s32, 128", "s_addc_u32 s33, s33, 0"]
        code += emit_prod_dma("s44")
        code += ["s_barrier", "s_waitcnt vmcnt(0)", "s_barrier"]
        code += [
            "s_cmp_gt_u32 s42, 1",
            f"s_cbranch_scc0 {lbl}_instant_exit",
            "s_add_u32 s32, s32, 128", "s_addc_u32 s33, s33, 0",
        ]
        code += emit_prod_dma("s43")
        code += [
            "s_barrier", "s_waitcnt vmcnt(0)", "s_barrier",
            "s_sub_u32 s42, s42, 1",
            f"s_branch {lbl}_p_loop",
            f"{lbl}_instant_exit:",
            "s_endpgm",
            f"{lbl}_done:",
        ]
        return "\n".join(code)

    @triton.constexpr_function
    def _bf16_medgemma_v3_constraints():
        return ",".join(
            ["=v"] + ["s"] * 4 + ["v"] * 9
            + [f"~{{v{i}}}" for i in range(120)]
            + [f"~{{s{i}}}" for i in range(32, 54)]
            + ["~{memory}", "~{m0}", "~{scc}", "~{vcc}"]
        )

    @gluon.jit
    def _native_bf16_medgemma_v3(
        A, B, Out,
        M: gl.constexpr, N: gl.constexpr, K: gl.constexpr,
        BN: gl.constexpr, WN: gl.constexpr, SPLIT_K: gl.constexpr, NWARPS: gl.constexpr,
    ):
        pid_n = gl.program_id(0)
        pid_k = gl.program_id(1)
        k_per_split: gl.constexpr = K // SPLIT_K
        k_steps: gl.constexpr = k_per_split // 64
        k_base = (pid_k * k_per_split).to(gl.int64)

        L: gl.constexpr = _BlockedLayout([1], [64], [NWARPS], [0])
        tid = gl.arange(0, 64 * NWARPS, layout=L)
        lane = tid % 64
        warp = tid // 64
        is_prod = warp >= WN

        lds = gl.allocate_shared_memory(gl.float32, (64, 256), _SwizzledSharedLayout(1, 1, 1, [1, 0]))
        zero = gl.full((64 * NWARPS,), 0, gl.int32, L)
        base = _shared_pointer(lds, zero, zero).to(gl.uint32)

        h_p = (warp - WN) & 3
        t_dma = lane // 8
        c_dma = lane % 8
        row0 = t_dma * 4 + h_p
        row_last = gl.minimum(128 + t_dma * 4 + h_p, M - 1)
        v_ao0 = (row0 * K + c_dma * 8) * 2
        v_ao_last = (row_last * K + c_dma * 8) * 2
        v_m0_p0 = (base + h_p * 1024) | (h_p << 17)

        warp_n = gl.minimum(warp, WN - 1)
        m16 = lane % 16
        k_grp = lane // 16
        h_r = m16 % 4
        t_e = m16 // 4
        t_o = 4 + t_e
        e0 = base + h_r * 1024 + ((t_e * 128 + k_grp * 16 + h_r * 32) % 1024)
        o0 = base + h_r * 1024 + ((t_o * 128 + k_grp * 16 + h_r * 32) % 1024)
        e1 = base + h_r * 1024 + ((t_e * 128 + (k_grp + 4) * 16 + h_r * 32) % 1024)
        o1 = base + h_r * 1024 + ((t_o * 128 + (k_grp + 4) * 16 + h_r * 32) % 1024)

        col0 = warp_n * 16 + m16
        v_bo0 = (col0 * K + k_grp * 8) * 2
        v_ab0 = gl.where(is_prod, v_ao0, v_bo0)
        v_m0_or_row = gl.where(is_prod, v_m0_p0, k_grp)

        a_ptr = A + k_base
        b_cta = B + (pid_n * BN).to(gl.int64) * K + k_base
        if SPLIT_K == 1:
            out_cta = Out + (pid_n * BN).to(gl.int64)
        else:
            out_cta = Out + pid_k.to(gl.int64) * (M * N) + (pid_n * BN).to(gl.int64)

        _ = gl.inline_asm_elementwise(
            asm=_bf16_medgemma_v3_asm(160, BN, WN, k_steps, K * 2, N * 2, 1 if SPLIT_K > 1 else 0),
            constraints=_bf16_medgemma_v3_constraints(),
            args=(
                a_ptr.to(gl.uint64), b_cta.to(gl.uint64), out_cta.to(gl.uint64), M,
                v_ab0.to(gl.uint32), v_ao_last.to(gl.uint32),
                e0.to(gl.uint32), o0.to(gl.uint32), e1.to(gl.uint32), o1.to(gl.uint32),
                v_m0_or_row.to(gl.uint32), col0.to(gl.uint32), warp.to(gl.uint32),
            ),
            dtype=gl.int32, is_pure=False, pack=1,
        )

    @libentry()
    @triton.jit
    def _reduce_bf16_1d(Part, Out, TOTAL: tl.constexpr, SPLIT_K: tl.constexpr, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < TOTAL
        acc = tl.load(Part + offs, mask=mask, other=0.0)
        for s in tl.static_range(1, SPLIT_K):
            acc += tl.load(Part + s * TOTAL + offs, mask=mask, other=0.0)
        tl.store(Out + offs, acc.to(tl.bfloat16), mask=mask)

    # ==================================================================
    # 4. BF16 NT addmm (Large-M): wgr=768 12-wave G0/G1 PingPong + idxen_csw + Tail8 Split
    # ==================================================================
    @triton.constexpr_function
    def _bf16_state_wgr12_csw_asm(k_steps, stride_k_bytes, stride_n_bytes):
        blk32_stride = 32 * stride_k_bytes
        pairs = k_steps // 2
        srd_w1_or = (stride_k_bytes << 16) | 0x40000000
        lbl = f".Lfgst12_{k_steps}"

        def emit_prod_dma(m0_reg):
            ins = [f"s_mov_b32 m0, {m0_reg}"]
            for i in range(8):
                if i > 0:
                    ins.append("s_add_u32 m0, m0, 0x1000")
                ins.append(f"buffer_load_dwordx4 v{i}, s[32:35], 0 offen lds")
            return ins

        def emit_load_B_full(b_base):
            return [
                f"buffer_load_dwordx4 v[{b_base}:{b_base+3}], v[224:225], s[36:39], 0 idxen offen",
                f"buffer_load_dwordx4 v[{b_base+4}:{b_base+7}], v[224:225], s[36:39], 0 idxen offen offset:64",
                f"buffer_load_dwordx4 v[{b_base+8}:{b_base+11}], v[226:227], s[36:39], 0 idxen offen",
                f"buffer_load_dwordx4 v[{b_base+12}:{b_base+15}], v[226:227], s[36:39], 0 idxen offen offset:64",
            ]

        def emit_read_A16(buf_idx, half_idx, interleave_B=None):
            base_off = buf_idx * 32768
            ra_e = "$6" if half_idx == 0 else "$8"
            ra_o = "$7" if half_idx == 0 else "$9"
            ins = []
            for blk in range(8):
                off = base_off + blk * 4096
                d_e = 128 + (blk * 2) * 4
                d_o = 128 + (blk * 2 + 1) * 4
                ins.append(
                    f"ds_read_b128 v[{d_e}:{d_e+3}], {ra_e}"
                    if off == 0
                    else f"ds_read_b128 v[{d_e}:{d_e+3}], {ra_e} offset:{off}"
                )
                ins.append(
                    f"ds_read_b128 v[{d_o}:{d_o+3}], {ra_o}"
                    if off == 0
                    else f"ds_read_b128 v[{d_o}:{d_o+3}], {ra_o} offset:{off}"
                )
                if interleave_B and blk == 3:
                    ins += interleave_B
            return ins

        def emit_mmac64(b_base, half_idx):
            ins = []
            first = True
            for ksub in (0, 2):
                for j in range(2):
                    br = b_base + j * 8 + half_idx * 4 + ksub
                    for m in range(16):
                        ar = 128 + m * 4 + ksub
                        dst = (j * 16 + m) * 4
                        ins.append(
                            f"v_mmac_f32_16x16x16_bf16 v[{dst}:{dst+3}], v[{br}:{br+1}], v[{ar}:{ar+1}], v[{dst}:{dst+3}]"
                        )
                        if first:
                            ins.append("s_setprio 1")
                            first = False
            ins.append("s_setprio 0")
            return ins

        def emit_g0_step(buf_idx, b_cur, b_nxt=None):
            ins = emit_read_A16(buf_idx, 0) + ["s_waitcnt lgkmcnt(0)"] + emit_mmac64(b_cur, 0) + ["s_barrier"]
            if b_nxt is not None:
                ins += emit_read_A16(buf_idx, 1, emit_load_B_full(b_nxt))
                ins += ["s_add_u32 s36, s36, 128", "s_addc_u32 s37, s37, 0", "s_waitcnt lgkmcnt(0)"]
                ins += emit_mmac64(b_cur, 1) + ["s_barrier", "s_waitcnt vmcnt(0)"]
            else:
                ins += emit_read_A16(buf_idx, 1) + ["s_waitcnt lgkmcnt(0)"] + emit_mmac64(b_cur, 1) + ["s_barrier"]
            return ins

        def emit_g1_step(buf_idx, b_cur, b_nxt=None):
            ins = emit_read_A16(buf_idx, 0) + ["s_waitcnt lgkmcnt(0)", "s_barrier"] + emit_mmac64(b_cur, 0)
            if b_nxt is not None:
                ins += emit_read_A16(buf_idx, 1, emit_load_B_full(b_nxt))
                ins += ["s_add_u32 s36, s36, 128", "s_addc_u32 s37, s37, 0", "s_waitcnt lgkmcnt(0)", "s_barrier"]
                ins += emit_mmac64(b_cur, 1) + ["s_waitcnt vmcnt(0)"]
            else:
                ins += emit_read_A16(buf_idx, 1) + ["s_waitcnt lgkmcnt(0)", "s_barrier"] + emit_mmac64(b_cur, 1)
            return ins

        code = [
            "v_readfirstlane_b32 s45, $12",
            "s_cmp_ge_u32 s45, 12",
            f"s_cbranch_scc1 {lbl}_prod_exit",
            "s_mov_b64 s[32:33], $1", "s_mov_b32 s34, 0xfffffffe", "s_mov_b32 s35, 0x20000",
            "s_mov_b64 s[36:37], $2", "s_mov_b32 s38, 0xfffffffe", "s_mov_b32 s39, 0x20000",
            "s_mov_b64 s[40:41], $3", "s_mov_b64 s[52:53], $4",
            "s_cmp_ge_u32 s45, 8",
            f"s_cbranch_scc1 {lbl}_producer",
            f"s_or_b32 s37, s37, {srd_w1_or}", "s_mov_b32 s38, 256",
            "v_mov_b32 v224, $11", "v_lshlrev_b32 v225, 4, $10",
            "v_add_u32 v226, 16, $11", "v_mov_b32 v227, v225",
            f"s_mov_b32 s42, {pairs}",
        ]
        code += emit_load_B_full(192)
        code += [f"v_mov_b32 v{i}, 0" for i in range(128)]
        code += ["s_add_u32 s36, s36, 128", "s_addc_u32 s37, s37, 0", "s_waitcnt vmcnt(0)", "s_barrier"]
        code += ["s_cmp_ge_u32 s45, 4", f"s_cbranch_scc1 {lbl}_g1_loop"]
        code.append(f"{lbl}_g0_loop:")
        code += emit_g0_step(0, 192, 208)
        code += ["s_cmp_gt_u32 s42, 1", f"s_cbranch_scc0 {lbl}_g0_last"]
        code += emit_g0_step(1, 208, 192)
        code += ["s_sub_u32 s42, s42, 1", f"s_branch {lbl}_g0_loop", f"{lbl}_g0_last:"]
        code += emit_g0_step(1, 208, None)
        code.append(f"s_branch {lbl}_epilogue")
        code.append(f"{lbl}_g1_loop:")
        code += emit_g1_step(0, 192, 208)
        code += ["s_cmp_gt_u32 s42, 1", f"s_cbranch_scc0 {lbl}_g1_last"]
        code += emit_g1_step(1, 208, 192)
        code += ["s_sub_u32 s42, s42, 1", f"s_branch {lbl}_g1_loop", f"{lbl}_g1_last:"]
        code += emit_g1_step(1, 208, None)

        code += [
            f"{lbl}_epilogue:",
            "s_barrier",
            "s_mov_b32 s42, 0xfffffffe", "s_mov_b32 s43, 0x20000",
            "v_mov_b32 v130, 0x7fff0000", "v_mov_b32 v131, 0x7fff",
            "v_lshlrev_b32 v132, 1, $11",
            "global_load_ushort v128, v132, s[52:53]",
            "global_load_ushort v129, v132, s[52:53] offset:32",
            "s_waitcnt vmcnt(0)",
            "v_lshlrev_b32 v128, 16, v128", "v_lshlrev_b32 v129, 16, v129",
            "s_lshl_b32 s48, s45, 13",
            "v_and_b32 v133, 15, $11",
            "v_lshlrev_b32 v134, 6, $10",
            "v_lshlrev_b32 v135, 1, v133",
            "v_add_u32 v134, v134, v135",
            "v_add_u32 v134, s48, v134",
            "v_lshlrev_b32 v135, 4, $10",
            "v_or_b32 v135, v135, v133",
            "v_lshlrev_b32 v136, 4, v135",
            "v_add_u32 v136, s48, v136",
            "v_lshrrev_b32 v137, 2, v135",
            "v_and_b32 v138, 3, v135",
            f"s_mov_b32 s49, {stride_n_bytes}",
            f"s_mov_b32 s50, {stride_n_bytes * 16}",
            "v_mul_lo_u32 v137, v137, s49",
            "v_lshlrev_b32 v138, 4, v138",
            "v_add_u32 v137, v137, v138",
            "s_lshl_b32 s51, s45, 6",
            "v_add_u32 v137, s51, v137",
        ]
        for half_m in range(2):
            for j in range(2):
                vb = 128 + j
                for mi in range(8):
                    m = half_m * 8 + mi
                    base_idx = (j * 16 + m) * 4
                    for r in range(4):
                        vr = base_idx + r
                        code += [
                            f"v_add_f32 v{vr}, v{vr}, v{vb}",
                            f"v_cmp_u_f32_e64 s[46:47], v{vr}, v{vr}",
                            f"v_bfe_u32 v139, v{vr}, 16, 1",
                            f"v_add3_u32 v139, v{vr}, v139, v131",
                            f"v_cndmask_b32_e64 v{vr}, v139, v130, s[46:47]",
                            f"v_lshrrev_b32 v{vr}, 16, v{vr}",
                        ]
                        lds_off = mi * 1024 + r * 256 + j * 32
                        code.append(
                            f"ds_write_b16 v134, v{vr}"
                            if lds_off == 0
                            else f"ds_write_b16 v134, v{vr} offset:{lds_off}"
                        )
            code.append("s_waitcnt lgkmcnt(0)")
            for st in range(8):
                dst = 140 + st * 4
                off = st * 1024
                code.append(
                    f"ds_read_b128 v[{dst}:{dst+3}], v136"
                    if off == 0
                    else f"ds_read_b128 v[{dst}:{dst+3}], v136 offset:{off}"
                )
            code.append("s_waitcnt lgkmcnt(0)")
            for st in range(8):
                src = 140 + st * 4
                code.append(f"buffer_store_dwordx4 v[{src}:{src+3}], v137, s[40:43], 0 offen")
                if not (half_m == 1 and st == 7):
                    code.append("v_add_u32 v137, s50, v137")
        code += ["v_mov_b32 $0, 0", f"s_branch {lbl}_done"]

        code += [
            f"{lbl}_producer:",
            "v_readfirstlane_b32 s43, $10",
            "s_add_u32 s44, s43, 32768",
            f"s_mov_b32 s46, {blk32_stride}",
            "v_mov_b32 v0, $5",
            "v_add_u32 v1, s46, v0",
            "v_add_u32 v2, s46, v1",
            "v_add_u32 v3, s46, v2",
            "v_add_u32 v4, s46, v3",
            "v_add_u32 v5, s46, v4",
            "v_add_u32 v6, s46, v5",
            "v_add_u32 v7, s46, v6",
            f"s_mov_b32 s42, {pairs}",
        ]
        code += emit_prod_dma("s43")
        code += ["s_waitcnt vmcnt(0)", "s_barrier", f"{lbl}_p_loop:"]
        code += ["s_add_u32 s32, s32, 128", "s_addc_u32 s33, s33, 0"]
        code += emit_prod_dma("s44")
        code += ["s_barrier", "s_waitcnt vmcnt(0)", "s_barrier"]
        code += [
            "s_cmp_gt_u32 s42, 1",
            f"s_cbranch_scc0 {lbl}_prod_exit",
            "s_add_u32 s32, s32, 128", "s_addc_u32 s33, s33, 0",
        ]
        code += emit_prod_dma("s43")
        code += [
            "s_barrier", "s_waitcnt vmcnt(0)", "s_barrier",
            "s_sub_u32 s42, s42, 1",
            f"s_branch {lbl}_p_loop",
            f"{lbl}_prod_exit:",
            "s_endpgm",
            f"{lbl}_done:",
        ]
        return "\n".join(code)

    @triton.constexpr_function
    def _bf16_state_wgr12_csw_constraints():
        return ",".join(
            ["=v"] + ["s"] * 4 + ["v"] * 8
            + [f"~{{v{i}}}" for i in range(228)]
            + [f"~{{s{i}}}" for i in range(32, 54)]
            + ["~{memory}", "~{m0}", "~{scc}", "~{vcc}"]
        )

    @gluon.jit
    def _fg_wgr12_bf16_nt_addmm_256x256_csw(
        A, B, Bias, Out, M, N: gl.constexpr, K: gl.constexpr, GROUP: gl.constexpr
    ):
        pid = gl.program_id(0)
        nm = M // 256
        nn: gl.constexpr = N // 256
        ng = GROUP * nn
        gid = pid // ng
        fm = gid * GROUP
        gs = gl.minimum(nm - fm, GROUP)
        pm = fm + (pid % ng) % gs
        pn = (pid % ng) // gs

        L: gl.constexpr = _BlockedLayout([1], [64], [16], [0])
        tid = gl.arange(0, 1024, layout=L)
        lane = tid % 64
        warp = tid // 64
        h_p = warp % 4

        lds = gl.allocate_shared_memory(gl.float32, (64, 256), _SwizzledSharedLayout(1, 1, 1, [1, 0]))
        zero = gl.full((1024,), 0, gl.int32, L)
        base = _shared_pointer(lds, zero, zero).to(gl.uint32)

        t_dma = lane // 8
        c_dma = lane % 8
        v_ao0 = ((t_dma * 4 + h_p) * K + c_dma * 8) * 2
        v_m0_p0 = (base + h_p * 1024) | (h_p << 17)

        m16 = lane % 16
        k_grp = lane // 16
        h_r = m16 % 4
        t_e = m16 // 4
        t_o = 4 + t_e
        v_ra_e0 = base + h_r * 1024 + ((t_e * 128 + k_grp * 16 + h_r * 32) % 1024)
        v_ra_o0 = base + h_r * 1024 + ((t_o * 128 + k_grp * 16 + h_r * 32) % 1024)
        v_ra_e1 = base + h_r * 1024 + ((t_e * 128 + (k_grp + 4) * 16 + h_r * 32) % 1024)
        v_ra_o1 = base + h_r * 1024 + ((t_o * 128 + (k_grp + 4) * 16 + h_r * 32) % 1024)

        b_col0 = (warp % 8) * 32 + m16
        v_bo0 = (b_col0 * K + k_grp * 8) * 2

        a_cta = A + (pm * 256).to(gl.int64) * K
        b_cta = B + (pn * 256).to(gl.int64) * K
        out_cta = Out + (pm * 256).to(gl.int64) * N + (pn * 256).to(gl.int64)
        bias_cta = Bias + (pn * 256).to(gl.int64)

        is_prod = warp >= 8
        v_ab_off = gl.where(is_prod, v_ao0, v_bo0)
        v_m0_or_row = gl.where(is_prod, v_m0_p0, k_grp)

        _ = gl.inline_asm_elementwise(
            asm=_bf16_state_wgr12_csw_asm(K // 64, K * 2, N * 2),
            constraints=_bf16_state_wgr12_csw_constraints(),
            args=(
                a_cta.to(gl.uint64), b_cta.to(gl.uint64), out_cta.to(gl.uint64), bias_cta.to(gl.uint64),
                v_ab_off.to(gl.uint32),
                v_ra_e0.to(gl.uint32), v_ra_o0.to(gl.uint32), v_ra_e1.to(gl.uint32), v_ra_o1.to(gl.uint32),
                v_m0_or_row.to(gl.uint32), b_col0.to(gl.uint32), warp.to(gl.uint32),
            ),
            dtype=gl.int32, is_pure=False, pack=1,
        )

    @triton.constexpr_function
    def _bf16_tail8_mubuf_asm(k_steps, stride_n_bytes):
        pairs = k_steps // 2
        lbl = f".Lfgt8_{k_steps}"
        code = [
            "s_mov_b64 s[32:33], $1", "s_mov_b32 s34, 0xfffffffe", "s_mov_b32 s35, 0x20000",
            "s_mov_b64 s[36:37], $2", "s_mov_b32 s38, 0xfffffffe", "s_mov_b32 s39, 0x20000",
            "s_mov_b64 s[40:41], $3", "s_mov_b32 s42, 0xfffffffe", "s_mov_b32 s43, 0x20000",
            "s_mov_b32 s44, $4",
            f"s_mov_b32 s45, {pairs}",
            "buffer_load_dwordx4 v[4:7], $5, s[32:35], 0 offen",
            "buffer_load_dwordx4 v[12:15], $6, s[36:39], 0 offen",
            "v_mov_b32 v0, 0", "v_mov_b32 v1, 0", "v_mov_b32 v2, 0", "v_mov_b32 v3, 0",
            f"{lbl}_loop:",
            "buffer_load_dwordx4 v[8:11], $5, s[32:35], 0 offen offset:64",
            "buffer_load_dwordx4 v[16:19], $6, s[36:39], 0 offen offset:64",
            "s_waitcnt vmcnt(2)",
            "v_mmac_f32_16x16x16_bf16 v[0:3], v[12:13], v[4:5], v[0:3]",
            "v_mmac_f32_16x16x16_bf16 v[0:3], v[14:15], v[6:7], v[0:3]",
            "s_sub_u32 s45, s45, 1",
            "s_cmp_lg_u32 s45, 0",
            f"s_cbranch_scc0 {lbl}_last",
            "s_add_u32 s32, s32, 128", "s_addc_u32 s33, s33, 0",
            "s_add_u32 s36, s36, 128", "s_addc_u32 s37, s37, 0",
            "buffer_load_dwordx4 v[4:7], $5, s[32:35], 0 offen",
            "buffer_load_dwordx4 v[12:15], $6, s[36:39], 0 offen",
            "s_waitcnt vmcnt(2)",
            "v_mmac_f32_16x16x16_bf16 v[0:3], v[16:17], v[8:9], v[0:3]",
            "v_mmac_f32_16x16x16_bf16 v[0:3], v[18:19], v[10:11], v[0:3]",
            f"s_branch {lbl}_loop",
            f"{lbl}_last:",
            "s_waitcnt vmcnt(0)",
            "v_mmac_f32_16x16x16_bf16 v[0:3], v[16:17], v[8:9], v[0:3]",
            "v_mmac_f32_16x16x16_bf16 v[0:3], v[18:19], v[10:11], v[0:3]",
            f"s_mov_b32 s46, {stride_n_bytes * 2}",
            f"s_mov_b32 s47, {stride_n_bytes * 8}",
            "v_mul_lo_u32 v20, $7, s46",
            "v_lshlrev_b32 v21, 2, $8",
            "v_add_u32 v20, v20, v21",
        ]
        for r in range(2):
            code += [
                f"v_add_u32 v22, {r * 4}, $7" if r > 0 else "v_mov_b32 v22, $7",
                "v_cmp_lt_u32_e64 s[48:49], v22, s44",
                "s_and_saveexec_b64 s[50:51], s[48:49]",
                f"buffer_store_dword v{r}, v20, s[40:43], 0 offen",
                "s_mov_b64 exec, s[50:51]",
            ]
            if r == 0:
                code.append("v_add_u32 v20, s47, v20")
        code.append("v_mov_b32 $0, 0")
        return "\n".join(code)

    @triton.constexpr_function
    def _bf16_tail8_mubuf_constraints():
        return ",".join(
            ["=v"] + ["s"] * 4 + ["v"] * 4
            + [f"~{{v{i}}}" for i in range(24)]
            + [f"~{{s{i}}}" for i in range(32, 52)]
            + ["~{memory}", "~{scc}", "~{vcc}"]
        )

    @gluon.jit
    def _native_bf16_tail8_mubuf(
        A_tail, B, Part, M_tail: gl.constexpr, N: gl.constexpr, K: gl.constexpr, SPLIT_K: gl.constexpr
    ):
        pid_n = gl.program_id(0)
        pid_k = gl.program_id(1)
        k_per_split: gl.constexpr = K // SPLIT_K
        k_steps: gl.constexpr = k_per_split // 32
        k_base = (pid_k * k_per_split).to(gl.int64)
        L: gl.constexpr = _BlockedLayout([1], [64], [2], [0])
        tid = gl.arange(0, 128, layout=L)
        lane = tid % 64
        warp = tid // 64
        r16 = lane % 16
        k_grp = lane // 16
        row_a = gl.minimum(r16, M_tail - 1)
        v_ao = (row_a * K + k_grp * 8) * 2
        col_b = warp * 16 + r16
        v_bo = (col_b * K + k_grp * 8) * 2
        a_ptr = A_tail + k_base
        b_cta = B + (pid_n * 32).to(gl.int64) * K + k_base
        p_cta = Part + pid_k.to(gl.int64) * (M_tail * N) + (pid_n * 32).to(gl.int64)
        _ = gl.inline_asm_elementwise(
            asm=_bf16_tail8_mubuf_asm(k_steps, N * 2),
            constraints=_bf16_tail8_mubuf_constraints(),
            args=(
                a_ptr.to(gl.uint64), b_cta.to(gl.uint64), p_cta.to(gl.uint64), M_tail,
                v_ao.to(gl.uint32), v_bo.to(gl.uint32), k_grp.to(gl.uint32), col_b.to(gl.uint32),
            ),
            dtype=gl.int32, is_pure=False, pack=1,
        )

    @libentry()
    @triton.jit
    def _reduce_tail8_bias_1d(
        Part, Bias, Out, M_tail: tl.constexpr, N: tl.constexpr, SPLIT_K: tl.constexpr, BLOCK: tl.constexpr
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        total: tl.constexpr = M_tail * N
        mask = offs < total
        col = offs % N
        acc = tl.load(Bias + col, mask=mask, other=0.0).to(tl.float32)
        for s in tl.static_range(SPLIT_K):
            acc += tl.load(Part + s * total + offs, mask=mask, other=0.0)
        tl.store(Out + offs, acc.to(tl.bfloat16), mask=mask)


def try_native_fp32_nt_addmm(
    bias_view: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    m: int,
    n: int,
    k: int,
    am: int,
    bn_s: int,
    om: int,
    in_s: int,
    has_bias: bool,
    bias_1d: bool,
    unit_scale: bool,
) -> bool:
    if not _HAS_NATIVE_GLUON:
        return False
    if not (
        has_bias
        and bias_1d
        and unit_scale
        and in_s == 1
        and am == k
        and bn_s == k
        and om == n
        and m % 16 == 0
        and n % 16 == 0
        and k >= 64
        and k % 64 == 0
        and (m // 16) * (n // 16) >= 192
    ):
        return False
    bias_1d_vec = bias_view[0] if bias_view.ndim == 2 else bias_view
    grid = ((m // 16) * (n // 16),)
    _native_fp32_dma_1buf_opt[grid](a, b, bias_1d_vec, out, M=m, N=n, K=k, BK=64, num_warps=1)
    return True


def try_native_bf16_nt_mm(
    a: torch.Tensor, b: torch.Tensor, m: int, n: int, k: int, am: int, bn_s: int
):
    if not _HAS_NATIVE_GLUON:
        return None
    if not (144 <= m <= 160 and am == k and bn_s == k and k >= 128 and k % 128 == 0):
        return None
    if (
        n % 64 == 0
        and k * 2 <= 16383
        and k <= 2048
        and triton.cdiv(m, 64) * (n // 64) == 120
    ):
        out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
        _native_bf16_bothlds_64x64_csw[(triton.cdiv(m, 64), n // 64)](
            a, b, out, M=m, N=n, K=k, num_warps=4
        )
        return out
    if n > 10240:
        return None
    if n % 160 == 0 and (n // 160) >= 48:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
        _native_bf16_medgemma_v3[(n // 160, 1)](
            a, b, out, M=m, N=n, K=k, BN=160, WN=10, SPLIT_K=1, NWARPS=16, num_warps=16
        )
        return out
    cfg = None
    if n % 160 == 0 and (n // 160) * 4 == 64:
        cfg = (160, 10, 4, 16)
    elif n % 128 == 0 and (n // 128) * 4 == 64:
        cfg = (128, 8, 4, 16)
    elif n % 64 == 0 and (n // 64) * 4 == 64:
        cfg = (64, 4, 4, 8)
    if cfg is not None:
        bn, wn, sk, nw = cfg
        k_slice = k // sk
        if k % sk == 0 and k_slice >= 128 and k_slice % 128 == 0:
            out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
            part = torch.empty((sk, m, n), dtype=torch.float32, device=a.device)
            _native_bf16_medgemma_v3[(n // bn, sk)](
                a, b, part, M=m, N=n, K=k, BN=bn, WN=wn, SPLIT_K=sk, NWARPS=nw, num_warps=nw
            )
            _reduce_bf16_1d[(triton.cdiv(m * n, 1024),)](
                part, out, TOTAL=m * n, SPLIT_K=sk, BLOCK=1024, num_warps=4
            )
            return out
    return None


def try_native_bf16_nt_addmm(
    bias_view: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    m: int,
    n: int,
    k: int,
    am: int,
    bn_s: int,
    om: int,
    in_s: int,
    has_bias: bool,
    bias_1d: bool,
    unit_scale: bool,
) -> bool:
    if not _HAS_NATIVE_GLUON:
        return False
    if not (
        has_bias
        and bias_1d
        and unit_scale
        and in_s == 1
        and am == k
        and bn_s == k
        and om == n
        and m >= 256
        and n >= 2048
        and n % 256 == 0
        and k >= 128
        and k % 128 == 0
        and k * 2 <= 16383
    ):
        return False
    m_main = (m // 256) * 256
    m_tail = m - m_main
    sk = 4 if n == 2048 else 2
    if m_tail != 0:
        if not (1 <= m_tail <= 8 and k % (sk * 64) == 0):
            return False
    bias_1d_vec = bias_view[0] if bias_view.ndim == 2 else bias_view
    grid_main = ((m_main // 256) * (n // 256),)
    _fg_wgr12_bf16_nt_addmm_256x256_csw[grid_main](
        a, b, bias_1d_vec, out, m_main, N=n, K=k, GROUP=4, num_warps=16
    )
    if m_tail > 0:
        part = torch.empty((sk, m_tail, n), dtype=torch.float32, device=a.device)
        _native_bf16_tail8_mubuf[(n // 32, sk)](
            a[m_main:], b, part, M_tail=m_tail, N=n, K=k, SPLIT_K=sk, num_warps=2
        )
        _reduce_tail8_bias_1d[(triton.cdiv(m_tail * n, 512),)](
            part, bias_1d_vec, out[m_main:], M_tail=m_tail, N=n, SPLIT_K=sk, BLOCK=512, num_warps=4, num_stages=1
        )
    return True
