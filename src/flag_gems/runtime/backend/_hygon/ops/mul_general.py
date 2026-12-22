# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""General pure-Triton elementwise multiply kernels for Hygon HCU (gfx938).

Design principles:
1. 100% pure Triton with zero HIP/C++ kernels and zero shape lookup tables.
2. PyTorch-style TensorIterator dimension simplification:
   - Strip size-1 dimensions.
   - Sort dimensions by ascending output stride (when alias-safe) so stores are
     coalesced and compact permuted views (e.g. transposed tensors) collapse to
     1D contiguous memory accesses.
   - Coalesce adjacent contiguous or broadcast dimensions.
3. Fused on-the-fly dtype promotion inside every Triton kernel (zero extra
   ATen `_to_copy` / cast launches on mixed-dtype inputs) and zero-copy scalar
   extraction for 0-D CPU tensors.
4. Full-tile SGPR unmasked fast path (`if base + BLOCK <= n_elements`) with
   pointer specialization so HCU emits 128-bit `dwordx4` vectorized loads/stores
   even when `n_elements` is not a multiple of `BLOCK`, plus conditional 32-bit
   indexing (`USE_INT64`) and deterministic `num_stages=1` launch configs
   (avoiding `libtuner(use_cuda_graph=True)` failures on PrivateUse1/flagos).
"""

from contextlib import nullcontext

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry


@triton.jit
def _compute_mul(
    a,
    b,
    out_ty: tl.constexpr,
    IS_BOOL: tl.constexpr,
    CAST_FP32: tl.constexpr,
    A_IS_BOOL: tl.constexpr,
    B_IS_BOOL: tl.constexpr,
):
    if IS_BOOL:
        return ((a != 0) & (b != 0)).to(out_ty)
    if A_IS_BOOL:
        a = a != 0
    if B_IS_BOOL:
        b = b != 0
    if CAST_FP32:
        return (a.to(tl.float32) * b.to(tl.float32)).to(out_ty)
    return a.to(out_ty) * b.to(out_ty)


@libentry()
@triton.jit
def _mul_1d_contig_kernel(
    a_ptr,
    b_ptr,
    o_ptr,
    n_elements,
    BLOCK: tl.constexpr,
    IS_BOOL: tl.constexpr,
    CAST_FP32: tl.constexpr,
    A_IS_BOOL: tl.constexpr,
    B_IS_BOOL: tl.constexpr,
    CACHE_LD: tl.constexpr,
    CACHE_ST: tl.constexpr,
    USE_INT64: tl.constexpr,
):
    pid = tl.program_id(0)
    if USE_INT64:
        base = pid.to(tl.int64) * BLOCK
        offs = base + tl.arange(0, BLOCK).to(tl.int64)
    else:
        base = pid * BLOCK
        offs = base + tl.arange(0, BLOCK)
    out_ty: tl.constexpr = o_ptr.dtype.element_ty
    if base + BLOCK <= n_elements:
        if CACHE_LD != "":
            a = tl.load(a_ptr + offs, cache_modifier=CACHE_LD)
            b = tl.load(b_ptr + offs, cache_modifier=CACHE_LD)
        else:
            a = tl.load(a_ptr + offs)
            b = tl.load(b_ptr + offs)
        out = _compute_mul(a, b, out_ty, IS_BOOL, CAST_FP32, A_IS_BOOL, B_IS_BOOL)
        if CACHE_ST != "":
            tl.store(o_ptr + offs, out, cache_modifier=CACHE_ST)
        else:
            tl.store(o_ptr + offs, out)
    else:
        mask = offs < n_elements
        a = tl.load(a_ptr + offs, mask=mask)
        b = tl.load(b_ptr + offs, mask=mask)
        out = _compute_mul(a, b, out_ty, IS_BOOL, CAST_FP32, A_IS_BOOL, B_IS_BOOL)
        tl.store(o_ptr + offs, out, mask=mask)


@libentry()
@triton.jit
def _mul_1d_contig_u2_kernel(
    a_ptr,
    b_ptr,
    o_ptr,
    n_elements,
    BLOCK: tl.constexpr,
    IS_BOOL: tl.constexpr,
    CAST_FP32: tl.constexpr,
    A_IS_BOOL: tl.constexpr,
    B_IS_BOOL: tl.constexpr,
    CACHE_LD: tl.constexpr,
    CACHE_ST: tl.constexpr,
    USE_INT64: tl.constexpr,
):
    pid = tl.program_id(0)
    if USE_INT64:
        base = pid.to(tl.int64) * (2 * BLOCK)
        offs0 = base + tl.arange(0, BLOCK).to(tl.int64)
        offs1 = base + BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    else:
        base = pid * (2 * BLOCK)
        offs0 = base + tl.arange(0, BLOCK)
        offs1 = base + BLOCK + tl.arange(0, BLOCK)
    out_ty: tl.constexpr = o_ptr.dtype.element_ty
    if base + 2 * BLOCK <= n_elements:
        if CACHE_LD != "":
            a0 = tl.load(a_ptr + offs0, cache_modifier=CACHE_LD)
            b0 = tl.load(b_ptr + offs0, cache_modifier=CACHE_LD)
            a1 = tl.load(a_ptr + offs1, cache_modifier=CACHE_LD)
            b1 = tl.load(b_ptr + offs1, cache_modifier=CACHE_LD)
        else:
            a0 = tl.load(a_ptr + offs0)
            b0 = tl.load(b_ptr + offs0)
            a1 = tl.load(a_ptr + offs1)
            b1 = tl.load(b_ptr + offs1)
        o0 = _compute_mul(a0, b0, out_ty, IS_BOOL, CAST_FP32, A_IS_BOOL, B_IS_BOOL)
        o1 = _compute_mul(a1, b1, out_ty, IS_BOOL, CAST_FP32, A_IS_BOOL, B_IS_BOOL)
        if CACHE_ST != "":
            tl.store(o_ptr + offs0, o0, cache_modifier=CACHE_ST)
            tl.store(o_ptr + offs1, o1, cache_modifier=CACHE_ST)
        else:
            tl.store(o_ptr + offs0, o0)
            tl.store(o_ptr + offs1, o1)
    else:
        m0 = offs0 < n_elements
        m1 = offs1 < n_elements
        a0 = tl.load(a_ptr + offs0, mask=m0)
        b0 = tl.load(b_ptr + offs0, mask=m0)
        a1 = tl.load(a_ptr + offs1, mask=m1)
        b1 = tl.load(b_ptr + offs1, mask=m1)
        o0 = _compute_mul(a0, b0, out_ty, IS_BOOL, CAST_FP32, A_IS_BOOL, B_IS_BOOL)
        o1 = _compute_mul(a1, b1, out_ty, IS_BOOL, CAST_FP32, A_IS_BOOL, B_IS_BOOL)
        tl.store(o_ptr + offs0, o0, mask=m0)
        tl.store(o_ptr + offs1, o1, mask=m1)


@libentry()
@triton.jit(do_not_specialize=["scalar"])
def _mul_1d_scalar_val_kernel(
    a_ptr,
    o_ptr,
    scalar,
    n_elements,
    a_s0,
    o_s0,
    A_UNIT: tl.constexpr,
    O_UNIT: tl.constexpr,
    BLOCK: tl.constexpr,
    IS_BOOL: tl.constexpr,
    CAST_FP32: tl.constexpr,
    A_IS_BOOL: tl.constexpr,
    CACHE_LD: tl.constexpr,
    CACHE_ST: tl.constexpr,
    USE_INT64: tl.constexpr,
):
    pid = tl.program_id(0)
    if USE_INT64:
        base = pid.to(tl.int64) * BLOCK
        offs = base + tl.arange(0, BLOCK).to(tl.int64)
    else:
        base = pid * BLOCK
        offs = base + tl.arange(0, BLOCK)
    out_ty: tl.constexpr = o_ptr.dtype.element_ty
    a_offs = offs if A_UNIT else offs * a_s0
    o_offs = offs if O_UNIT else offs * o_s0
    if base + BLOCK <= n_elements:
        a = (
            tl.load(a_ptr + a_offs, cache_modifier=CACHE_LD)
            if CACHE_LD != ""
            else tl.load(a_ptr + a_offs)
        )
        if A_IS_BOOL:
            a = a != 0
        if IS_BOOL:
            s_val = scalar != 0
            out = ((a != 0) & s_val).to(out_ty)
        elif CAST_FP32:
            s_val = tl.full((), scalar, tl.float32)
            out = (a.to(tl.float32) * s_val).to(out_ty)
        else:
            s_val = tl.full((), scalar, out_ty)
            out = a.to(out_ty) * s_val
        if CACHE_ST != "":
            tl.store(o_ptr + o_offs, out, cache_modifier=CACHE_ST)
        else:
            tl.store(o_ptr + o_offs, out)
    else:
        mask = offs < n_elements
        a = tl.load(a_ptr + a_offs, mask=mask)
        if A_IS_BOOL:
            a = a != 0
        if IS_BOOL:
            s_val = scalar != 0
            out = ((a != 0) & s_val).to(out_ty)
        elif CAST_FP32:
            s_val = tl.full((), scalar, tl.float32)
            out = (a.to(tl.float32) * s_val).to(out_ty)
        else:
            s_val = tl.full((), scalar, out_ty)
            out = a.to(out_ty) * s_val
        tl.store(o_ptr + o_offs, out, mask=mask)


@libentry()
@triton.jit
def _mul_1d_scalar_ptr_kernel(
    a_ptr,
    s_ptr,
    o_ptr,
    n_elements,
    a_s0,
    o_s0,
    A_UNIT: tl.constexpr,
    O_UNIT: tl.constexpr,
    BLOCK: tl.constexpr,
    IS_BOOL: tl.constexpr,
    CAST_FP32: tl.constexpr,
    A_IS_BOOL: tl.constexpr,
    S_IS_BOOL: tl.constexpr,
    CACHE_LD: tl.constexpr,
    CACHE_ST: tl.constexpr,
    USE_INT64: tl.constexpr,
):
    pid = tl.program_id(0)
    if USE_INT64:
        base = pid.to(tl.int64) * BLOCK
        offs = base + tl.arange(0, BLOCK).to(tl.int64)
    else:
        base = pid * BLOCK
        offs = base + tl.arange(0, BLOCK)
    out_ty: tl.constexpr = o_ptr.dtype.element_ty
    s = tl.load(s_ptr)
    if S_IS_BOOL:
        s = s != 0
    a_offs = offs if A_UNIT else offs * a_s0
    o_offs = offs if O_UNIT else offs * o_s0
    if base + BLOCK <= n_elements:
        a = (
            tl.load(a_ptr + a_offs, cache_modifier=CACHE_LD)
            if CACHE_LD != ""
            else tl.load(a_ptr + a_offs)
        )
        out = _compute_mul(a, s, out_ty, IS_BOOL, CAST_FP32, A_IS_BOOL, False)
        if CACHE_ST != "":
            tl.store(o_ptr + o_offs, out, cache_modifier=CACHE_ST)
        else:
            tl.store(o_ptr + o_offs, out)
    else:
        mask = offs < n_elements
        a = tl.load(a_ptr + a_offs, mask=mask)
        out = _compute_mul(a, s, out_ty, IS_BOOL, CAST_FP32, A_IS_BOOL, False)
        tl.store(o_ptr + o_offs, out, mask=mask)


@libentry()
@triton.jit
def _mul_1d_strided_kernel(
    a_ptr,
    b_ptr,
    o_ptr,
    n_elements,
    a_s0,
    b_s0,
    o_s0,
    A_UNIT: tl.constexpr,
    B_UNIT: tl.constexpr,
    O_UNIT: tl.constexpr,
    BLOCK: tl.constexpr,
    IS_BOOL: tl.constexpr,
    CAST_FP32: tl.constexpr,
    A_IS_BOOL: tl.constexpr,
    B_IS_BOOL: tl.constexpr,
    USE_INT64: tl.constexpr,
):
    pid = tl.program_id(0)
    if USE_INT64:
        base = pid.to(tl.int64) * BLOCK
        offs = base + tl.arange(0, BLOCK).to(tl.int64)
    else:
        base = pid * BLOCK
        offs = base + tl.arange(0, BLOCK)
    out_ty: tl.constexpr = o_ptr.dtype.element_ty
    ao = offs if A_UNIT else offs * a_s0
    bo = offs if B_UNIT else offs * b_s0
    oo = offs if O_UNIT else offs * o_s0
    if base + BLOCK <= n_elements:
        a = tl.load(a_ptr + ao)
        b = tl.load(b_ptr + bo)
        out = _compute_mul(a, b, out_ty, IS_BOOL, CAST_FP32, A_IS_BOOL, B_IS_BOOL)
        tl.store(o_ptr + oo, out)
    else:
        mask = offs < n_elements
        a = tl.load(a_ptr + ao, mask=mask)
        b = tl.load(b_ptr + bo, mask=mask)
        out = _compute_mul(a, b, out_ty, IS_BOOL, CAST_FP32, A_IS_BOOL, B_IS_BOOL)
        tl.store(o_ptr + oo, out, mask=mask)


@libentry()
@triton.jit
def _mul_2d_tiled_kernel(
    a_ptr,
    b_ptr,
    o_ptr,
    M,
    N,
    a_s0,
    a_s1,
    b_s0,
    b_s1,
    o_s0,
    o_s1,
    A_ROW_BCAST: tl.constexpr,
    A_COL_BCAST: tl.constexpr,
    A_INNER_UNIT: tl.constexpr,
    B_ROW_BCAST: tl.constexpr,
    B_COL_BCAST: tl.constexpr,
    B_INNER_UNIT: tl.constexpr,
    O_INNER_UNIT: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    IS_BOOL: tl.constexpr,
    CAST_FP32: tl.constexpr,
    A_IS_BOOL: tl.constexpr,
    B_IS_BOOL: tl.constexpr,
    USE_INT64: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mm = rm < M
    mn = rn < N
    full_m = pid_m * BM + BM <= M
    full_n = pid_n * BN + BN <= N
    if USE_INT64:
        rm_i = rm.to(tl.int64)
        rn_i = rn.to(tl.int64)
    else:
        rm_i = rm
        rn_i = rn

    if A_COL_BCAST:
        a_1d = (
            tl.load(a_ptr + rm_i * a_s0)
            if full_m
            else tl.load(a_ptr + rm_i * a_s0, mask=mm)
        )
        a = a_1d[:, None]
    elif A_ROW_BCAST:
        a_rn = rn_i if A_INNER_UNIT else rn_i * a_s1
        a_1d = tl.load(a_ptr + a_rn) if full_n else tl.load(a_ptr + a_rn, mask=mn)
        a = a_1d[None, :]
    else:
        a_rn = rn_i if A_INNER_UNIT else rn_i * a_s1
        ap = a_ptr + rm_i[:, None] * a_s0 + a_rn[None, :]
        a = (
            tl.load(ap)
            if (full_m and full_n)
            else tl.load(ap, mask=mm[:, None] & mn[None, :])
        )

    if B_COL_BCAST:
        b_1d = (
            tl.load(b_ptr + rm_i * b_s0)
            if full_m
            else tl.load(b_ptr + rm_i * b_s0, mask=mm)
        )
        b = b_1d[:, None]
    elif B_ROW_BCAST:
        b_rn = rn_i if B_INNER_UNIT else rn_i * b_s1
        b_1d = tl.load(b_ptr + b_rn) if full_n else tl.load(b_ptr + b_rn, mask=mn)
        b = b_1d[None, :]
    else:
        b_rn = rn_i if B_INNER_UNIT else rn_i * b_s1
        bp = b_ptr + rm_i[:, None] * b_s0 + b_rn[None, :]
        b = (
            tl.load(bp)
            if (full_m and full_n)
            else tl.load(bp, mask=mm[:, None] & mn[None, :])
        )

    out_ty: tl.constexpr = o_ptr.dtype.element_ty
    out = _compute_mul(a, b, out_ty, IS_BOOL, CAST_FP32, A_IS_BOOL, B_IS_BOOL)

    o_rn = rn_i if O_INNER_UNIT else rn_i * o_s1
    op = o_ptr + rm_i[:, None] * o_s0 + o_rn[None, :]
    if full_m and full_n:
        tl.store(op, out)
    else:
        tl.store(op, out, mask=mm[:, None] & mn[None, :])


def _umulhi_magic_u32(d: int):
    """Exact unsigned 32-bit umulhi magic parameters for floor(u / d), d >= 2, 0 <= u < 2**32."""
    sh = (d - 1).bit_length()
    m = ((1 << (32 + sh)) + d - 1) // d - (1 << 32)
    return m, sh


@libentry()
@triton.jit
def _mul_3d_batched_outer_small_d2_kernel(
    a_ptr,
    b_ptr,
    o_ptr,
    n_elements,
    D1,
    d1_m,
    d1_s,
    a_sb,
    a_sm,
    b_sb,
    b_sn,
    D2: tl.constexpr,
    A_M_UNIT: tl.constexpr,
    B_N_UNIT: tl.constexpr,
    BLOCK: tl.constexpr,
    IS_BOOL: tl.constexpr,
    CAST_FP32: tl.constexpr,
    A_IS_BOOL: tl.constexpr,
    B_IS_BOOL: tl.constexpr,
    CACHE_ST: tl.constexpr,
):
    """Flat coalesced streaming outer product for 3D [B, M, 1] * [B, 1, N] (2 <= N < 32)."""
    pid = tl.program_id(0)
    base = pid * BLOCK
    offs = base + tl.arange(0, BLOCK)
    t = offs // D2
    d2 = offs - t * D2
    tu = t.to(tl.uint32)
    d0_hi = tl.umulhi(tu, d1_m.to(tl.uint32))
    d0 = ((d0_hi + ((tu - d0_hi) >> 1)) >> (d1_s - 1)).to(tl.int32)
    d1 = t - d0 * D1
    a_off = d0 * a_sb + (d1 if A_M_UNIT else d1 * a_sm)
    b_off = d0 * b_sb + (d2 if B_N_UNIT else d2 * b_sn)
    out_ty: tl.constexpr = o_ptr.dtype.element_ty
    if base + BLOCK <= n_elements:
        a = tl.load(a_ptr + a_off)
        b = tl.load(b_ptr + b_off)
        out = _compute_mul(a, b, out_ty, IS_BOOL, CAST_FP32, A_IS_BOOL, B_IS_BOOL)
        if CACHE_ST != "":
            tl.store(o_ptr + offs, out, cache_modifier=CACHE_ST)
        else:
            tl.store(o_ptr + offs, out)
    else:
        mask = offs < n_elements
        a = tl.load(a_ptr + a_off, mask=mask)
        b = tl.load(b_ptr + b_off, mask=mask)
        out = _compute_mul(a, b, out_ty, IS_BOOL, CAST_FP32, A_IS_BOOL, B_IS_BOOL)
        tl.store(o_ptr + offs, out, mask=mask)


@libentry()
@triton.jit
def _mul_3d_batched_outer_kernel(
    a_ptr,
    b_ptr,
    o_ptr,
    M,
    N,
    a_sb,
    a_sm,
    b_sb,
    b_sn,
    o_sb,
    o_sm,
    o_sn,
    A_M_UNIT: tl.constexpr,
    B_N_UNIT: tl.constexpr,
    O_N_UNIT: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    IS_BOOL: tl.constexpr,
    CAST_FP32: tl.constexpr,
    A_IS_BOOL: tl.constexpr,
    B_IS_BOOL: tl.constexpr,
    USE_INT64: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_b = tl.program_id(2)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mm = rm < M
    mn = rn < N
    full_m = pid_m * BM + BM <= M
    full_n = pid_n * BN + BN <= N
    if USE_INT64:
        b_i = pid_b.to(tl.int64)
        rm_i = rm.to(tl.int64)
        rn_i = rn.to(tl.int64)
    else:
        b_i = pid_b
        rm_i = rm
        rn_i = rn
    a_rm = rm_i if A_M_UNIT else rm_i * a_sm
    b_rn = rn_i if B_N_UNIT else rn_i * b_sn
    ap = a_ptr + b_i * a_sb + a_rm
    bp = b_ptr + b_i * b_sb + b_rn
    a = tl.load(ap) if full_m else tl.load(ap, mask=mm)
    b = tl.load(bp) if full_n else tl.load(bp, mask=mn)
    out_ty: tl.constexpr = o_ptr.dtype.element_ty
    out = _compute_mul(
        a[:, None], b[None, :], out_ty, IS_BOOL, CAST_FP32, A_IS_BOOL, B_IS_BOOL
    )
    o_rn = rn_i if O_N_UNIT else rn_i * o_sn
    op = o_ptr + b_i * o_sb + rm_i[:, None] * o_sm + o_rn[None, :]
    if full_m and full_n:
        tl.store(op, out)
    else:
        tl.store(op, out, mask=mm[:, None] & mn[None, :])


@libentry()
@triton.jit
def _mul_3d_inner_kernel(
    a_ptr,
    b_ptr,
    o_ptr,
    D0,
    D1,
    D2,
    a_s0,
    a_s1,
    a_s2,
    b_s0,
    b_s1,
    b_s2,
    o_s0,
    o_s1,
    o_s2,
    A_COL_BCAST: tl.constexpr,
    A_INNER_UNIT: tl.constexpr,
    B_COL_BCAST: tl.constexpr,
    B_INNER_UNIT: tl.constexpr,
    O_INNER_UNIT: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    IS_BOOL: tl.constexpr,
    CAST_FP32: tl.constexpr,
    A_IS_BOOL: tl.constexpr,
    B_IS_BOOL: tl.constexpr,
    USE_INT64: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_r = tl.program_id(1)
    n_rows = D0 * D1
    rows = pid_r * BM + tl.arange(0, BM)
    mr = rows < n_rows
    d0 = rows // D1
    d1 = rows - d0 * D1
    rn = pid_n * BN + tl.arange(0, BN)
    mn = rn < D2
    full_r = pid_r * BM + BM <= n_rows
    full_n = pid_n * BN + BN <= D2

    if USE_INT64:
        d0_i = d0.to(tl.int64)
        d1_i = d1.to(tl.int64)
        rn_i = rn.to(tl.int64)
    else:
        d0_i = d0
        d1_i = d1
        rn_i = rn

    a_row = d0_i * a_s0 + d1_i * a_s1
    b_row = d0_i * b_s0 + d1_i * b_s1
    o_row = d0_i * o_s0 + d1_i * o_s1

    if A_COL_BCAST:
        a = (tl.load(a_ptr + a_row) if full_r else tl.load(a_ptr + a_row, mask=mr))[
            :, None
        ]
    else:
        a_rn = rn_i if A_INNER_UNIT else rn_i * a_s2
        ap = a_ptr + a_row[:, None] + a_rn[None, :]
        a = (
            tl.load(ap)
            if (full_r and full_n)
            else tl.load(ap, mask=mr[:, None] & mn[None, :])
        )

    if B_COL_BCAST:
        b = (tl.load(b_ptr + b_row) if full_r else tl.load(b_ptr + b_row, mask=mr))[
            :, None
        ]
    else:
        b_rn = rn_i if B_INNER_UNIT else rn_i * b_s2
        bp = b_ptr + b_row[:, None] + b_rn[None, :]
        b = (
            tl.load(bp)
            if (full_r and full_n)
            else tl.load(bp, mask=mr[:, None] & mn[None, :])
        )

    out_ty: tl.constexpr = o_ptr.dtype.element_ty
    out = _compute_mul(a, b, out_ty, IS_BOOL, CAST_FP32, A_IS_BOOL, B_IS_BOOL)
    o_rn = rn_i if O_INNER_UNIT else rn_i * o_s2
    op = o_ptr + o_row[:, None] + o_rn[None, :]
    if full_r and full_n:
        tl.store(op, out)
    else:
        tl.store(op, out, mask=mr[:, None] & mn[None, :])


@libentry()
@triton.jit
def _mul_4d_inner_kernel(
    a_ptr,
    b_ptr,
    o_ptr,
    D0,
    D1,
    D2,
    D3,
    a_s0,
    a_s1,
    a_s2,
    a_s3,
    b_s0,
    b_s1,
    b_s2,
    b_s3,
    o_s0,
    o_s1,
    o_s2,
    o_s3,
    A_COL_BCAST: tl.constexpr,
    A_INNER_UNIT: tl.constexpr,
    B_COL_BCAST: tl.constexpr,
    B_INNER_UNIT: tl.constexpr,
    O_INNER_UNIT: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    IS_BOOL: tl.constexpr,
    CAST_FP32: tl.constexpr,
    A_IS_BOOL: tl.constexpr,
    B_IS_BOOL: tl.constexpr,
    USE_INT64: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_r = tl.program_id(1)
    n_rows = D0 * D1 * D2
    rows = pid_r * BM + tl.arange(0, BM)
    mr = rows < n_rows
    tmp = rows // D2
    d2 = rows - tmp * D2
    d0 = tmp // D1
    d1 = tmp - d0 * D1
    rn = pid_n * BN + tl.arange(0, BN)
    mn = rn < D3
    full_r = pid_r * BM + BM <= n_rows
    full_n = pid_n * BN + BN <= D3

    if USE_INT64:
        d0_i = d0.to(tl.int64)
        d1_i = d1.to(tl.int64)
        d2_i = d2.to(tl.int64)
        rn_i = rn.to(tl.int64)
    else:
        d0_i = d0
        d1_i = d1
        d2_i = d2
        rn_i = rn

    a_row = d0_i * a_s0 + d1_i * a_s1 + d2_i * a_s2
    b_row = d0_i * b_s0 + d1_i * b_s1 + d2_i * b_s2
    o_row = d0_i * o_s0 + d1_i * o_s1 + d2_i * o_s2

    if A_COL_BCAST:
        a = (tl.load(a_ptr + a_row) if full_r else tl.load(a_ptr + a_row, mask=mr))[
            :, None
        ]
    else:
        a_rn = rn_i if A_INNER_UNIT else rn_i * a_s3
        ap = a_ptr + a_row[:, None] + a_rn[None, :]
        a = (
            tl.load(ap)
            if (full_r and full_n)
            else tl.load(ap, mask=mr[:, None] & mn[None, :])
        )

    if B_COL_BCAST:
        b = (tl.load(b_ptr + b_row) if full_r else tl.load(b_ptr + b_row, mask=mr))[
            :, None
        ]
    else:
        b_rn = rn_i if B_INNER_UNIT else rn_i * b_s3
        bp = b_ptr + b_row[:, None] + b_rn[None, :]
        b = (
            tl.load(bp)
            if (full_r and full_n)
            else tl.load(bp, mask=mr[:, None] & mn[None, :])
        )

    out_ty: tl.constexpr = o_ptr.dtype.element_ty
    out = _compute_mul(a, b, out_ty, IS_BOOL, CAST_FP32, A_IS_BOOL, B_IS_BOOL)
    o_rn = rn_i if O_INNER_UNIT else rn_i * o_s3
    op = o_ptr + o_row[:, None] + o_rn[None, :]
    if full_r and full_n:
        tl.store(op, out)
    else:
        tl.store(op, out, mask=mr[:, None] & mn[None, :])


@libentry()
@triton.jit
def _mul_nd_meta_kernel(
    a_ptr,
    b_ptr,
    o_ptr,
    meta_ptr,
    n_elements,
    NDIM: tl.constexpr,
    BLOCK: tl.constexpr,
    IS_BOOL: tl.constexpr,
    CAST_FP32: tl.constexpr,
    A_IS_BOOL: tl.constexpr,
    B_IS_BOOL: tl.constexpr,
    USE_INT64: tl.constexpr,
):
    pid = tl.program_id(0)
    if USE_INT64:
        base = pid.to(tl.int64) * BLOCK
        offs = base + tl.arange(0, BLOCK).to(tl.int64)
        a_off = tl.zeros((BLOCK,), dtype=tl.int64)
        b_off = tl.zeros((BLOCK,), dtype=tl.int64)
        o_off = tl.zeros((BLOCK,), dtype=tl.int64)
    else:
        base = pid * BLOCK
        offs = base + tl.arange(0, BLOCK)
        a_off = tl.zeros((BLOCK,), dtype=tl.int32)
        b_off = tl.zeros((BLOCK,), dtype=tl.int32)
        o_off = tl.zeros((BLOCK,), dtype=tl.int32)
    mask = offs < n_elements
    linear = offs
    for dim in tl.static_range(NDIM - 1, -1, -1):
        s_d = tl.load(meta_ptr + dim)
        a_sd = tl.load(meta_ptr + NDIM + dim)
        b_sd = tl.load(meta_ptr + 2 * NDIM + dim)
        o_sd = tl.load(meta_ptr + 3 * NDIM + dim)
        if not USE_INT64:
            s_d = s_d.to(tl.int32)
            a_sd = a_sd.to(tl.int32)
            b_sd = b_sd.to(tl.int32)
            o_sd = o_sd.to(tl.int32)
        q = linear // s_d
        idx = linear - q * s_d
        linear = q
        a_off += idx * a_sd
        b_off += idx * b_sd
        o_off += idx * o_sd
    a = tl.load(a_ptr + a_off, mask=mask)
    b = tl.load(b_ptr + b_off, mask=mask)
    out_ty: tl.constexpr = o_ptr.dtype.element_ty
    out = _compute_mul(a, b, out_ty, IS_BOOL, CAST_FP32, A_IS_BOOL, B_IS_BOOL)
    tl.store(o_ptr + o_off, out, mask=mask)


def _magic_u32(d: int):
    """Exact unsigned magic multiplier for floor(x / d) for all 0 <= x < 2**31, d >= 1."""
    if d <= 1:
        return (1 << 32), 32
    sh = (d - 1).bit_length()
    m = ((1 << (32 + sh)) + d - 1) // d
    return m, 32 + sh


@libentry()
@triton.jit
def _mul_2d_magic_kernel(
    a_ptr,
    b_ptr,
    o_ptr,
    n_elements,
    N,
    n_mul,
    n_sh,
    a_s0,
    a_s1,
    b_s0,
    b_s1,
    o_s0,
    o_s1,
    A_CONTIG: tl.constexpr,
    B_CONTIG: tl.constexpr,
    O_CONTIG: tl.constexpr,
    BLOCK: tl.constexpr,
    IS_BOOL: tl.constexpr,
    CAST_FP32: tl.constexpr,
    A_IS_BOOL: tl.constexpr,
    B_IS_BOOL: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * BLOCK
    offs = base + tl.arange(0, BLOCK)
    row = ((offs.to(tl.uint64) * n_mul.to(tl.uint64)) >> n_sh).to(tl.int32)
    col = offs - row * N
    ao = offs if A_CONTIG else (row * a_s0 + col * a_s1)
    bo = offs if B_CONTIG else (row * b_s0 + col * b_s1)
    oo = offs if O_CONTIG else (row * o_s0 + col * o_s1)
    out_ty: tl.constexpr = o_ptr.dtype.element_ty
    if base + BLOCK <= n_elements:
        a = tl.load(a_ptr + ao)
        b = tl.load(b_ptr + bo)
        out = _compute_mul(a, b, out_ty, IS_BOOL, CAST_FP32, A_IS_BOOL, B_IS_BOOL)
        tl.store(o_ptr + oo, out)
    else:
        mask = offs < n_elements
        a = tl.load(a_ptr + ao, mask=mask)
        b = tl.load(b_ptr + bo, mask=mask)
        out = _compute_mul(a, b, out_ty, IS_BOOL, CAST_FP32, A_IS_BOOL, B_IS_BOOL)
        tl.store(o_ptr + oo, out, mask=mask)


@libentry()
@triton.jit
def _mul_3d_magic_kernel(
    a_ptr,
    b_ptr,
    o_ptr,
    n_elements,
    D1,
    D2,
    d1_mul,
    d1_sh,
    d2_mul,
    d2_sh,
    a_s0,
    a_s1,
    a_s2,
    b_s0,
    b_s1,
    b_s2,
    o_s0,
    o_s1,
    o_s2,
    O_CONTIG: tl.constexpr,
    BLOCK: tl.constexpr,
    IS_BOOL: tl.constexpr,
    CAST_FP32: tl.constexpr,
    A_IS_BOOL: tl.constexpr,
    B_IS_BOOL: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * BLOCK
    offs = base + tl.arange(0, BLOCK)
    t = ((offs.to(tl.uint64) * d2_mul.to(tl.uint64)) >> d2_sh).to(tl.int32)
    d2 = offs - t * D2
    d0 = ((t.to(tl.uint64) * d1_mul.to(tl.uint64)) >> d1_sh).to(tl.int32)
    d1 = t - d0 * D1
    ao = d0 * a_s0 + d1 * a_s1 + d2 * a_s2
    bo = d0 * b_s0 + d1 * b_s1 + d2 * b_s2
    oo = offs if O_CONTIG else (d0 * o_s0 + d1 * o_s1 + d2 * o_s2)
    out_ty: tl.constexpr = o_ptr.dtype.element_ty
    if base + BLOCK <= n_elements:
        a = tl.load(a_ptr + ao)
        b = tl.load(b_ptr + bo)
        out = _compute_mul(a, b, out_ty, IS_BOOL, CAST_FP32, A_IS_BOOL, B_IS_BOOL)
        tl.store(o_ptr + oo, out)
    else:
        mask = offs < n_elements
        a = tl.load(a_ptr + ao, mask=mask)
        b = tl.load(b_ptr + bo, mask=mask)
        out = _compute_mul(a, b, out_ty, IS_BOOL, CAST_FP32, A_IS_BOOL, B_IS_BOOL)
        tl.store(o_ptr + oo, out, mask=mask)


@libentry()
@triton.jit
def _mul_4d_magic_kernel(
    a_ptr,
    b_ptr,
    o_ptr,
    n_elements,
    D1,
    D2,
    D3,
    d1_mul,
    d1_sh,
    d2_mul,
    d2_sh,
    d3_mul,
    d3_sh,
    a_s0,
    a_s1,
    a_s2,
    a_s3,
    b_s0,
    b_s1,
    b_s2,
    b_s3,
    o_s0,
    o_s1,
    o_s2,
    o_s3,
    O_CONTIG: tl.constexpr,
    BLOCK: tl.constexpr,
    IS_BOOL: tl.constexpr,
    CAST_FP32: tl.constexpr,
    A_IS_BOOL: tl.constexpr,
    B_IS_BOOL: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * BLOCK
    offs = base + tl.arange(0, BLOCK)
    t1 = ((offs.to(tl.uint64) * d3_mul.to(tl.uint64)) >> d3_sh).to(tl.int32)
    d3 = offs - t1 * D3
    t2 = ((t1.to(tl.uint64) * d2_mul.to(tl.uint64)) >> d2_sh).to(tl.int32)
    d2 = t1 - t2 * D2
    d0 = ((t2.to(tl.uint64) * d1_mul.to(tl.uint64)) >> d1_sh).to(tl.int32)
    d1 = t2 - d0 * D1
    ao = d0 * a_s0 + d1 * a_s1 + d2 * a_s2 + d3 * a_s3
    bo = d0 * b_s0 + d1 * b_s1 + d2 * b_s2 + d3 * b_s3
    oo = offs if O_CONTIG else (d0 * o_s0 + d1 * o_s1 + d2 * o_s2 + d3 * o_s3)
    out_ty: tl.constexpr = o_ptr.dtype.element_ty
    if base + BLOCK <= n_elements:
        a = tl.load(a_ptr + ao)
        b = tl.load(b_ptr + bo)
        out = _compute_mul(a, b, out_ty, IS_BOOL, CAST_FP32, A_IS_BOOL, B_IS_BOOL)
        tl.store(o_ptr + oo, out)
    else:
        mask = offs < n_elements
        a = tl.load(a_ptr + ao, mask=mask)
        b = tl.load(b_ptr + bo, mask=mask)
        out = _compute_mul(a, b, out_ty, IS_BOOL, CAST_FP32, A_IS_BOOL, B_IS_BOOL)
        tl.store(o_ptr + oo, out, mask=mask)


# --- Complex Kernels (paired 2*BLOCK coalesced loads/stores + exact precision) ---


@libentry()
@triton.jit
def _mul_complex_1d_contig_kernel(
    af_ptr,
    bf_ptr,
    of_ptr,
    n_complex,
    BLOCK: tl.constexpr,
    CAST_FP32: tl.constexpr,
    CACHE_LD: tl.constexpr,
    CACHE_ST: tl.constexpr,
    USE_INT64: tl.constexpr,
):
    pid = tl.program_id(0)
    if USE_INT64:
        base = pid.to(tl.int64) * BLOCK
        offs2 = (base * 2) + tl.arange(0, 2 * BLOCK).to(tl.int64)
        limit = n_complex.to(tl.int64) * 2
    else:
        base = pid * BLOCK
        offs2 = (base * 2) + tl.arange(0, 2 * BLOCK)
        limit = n_complex * 2
    out_ty: tl.constexpr = of_ptr.dtype.element_ty
    if base + BLOCK <= n_complex:
        if CACHE_LD != "":
            a2 = tl.load(af_ptr + offs2, cache_modifier=CACHE_LD)
            b2 = tl.load(bf_ptr + offs2, cache_modifier=CACHE_LD)
        else:
            a2 = tl.load(af_ptr + offs2)
            b2 = tl.load(bf_ptr + offs2)
        ar, ai = tl.split(tl.reshape(a2, (BLOCK, 2)))
        br, bi = tl.split(tl.reshape(b2, (BLOCK, 2)))
        if CAST_FP32:
            ar = ar.to(tl.float32)
            ai = ai.to(tl.float32)
            br = br.to(tl.float32)
            bi = bi.to(tl.float32)
        orr = (ar * br - ai * bi).to(out_ty)
        oii = (ar * bi + ai * br).to(out_ty)
        o2 = tl.reshape(tl.join(orr, oii), (2 * BLOCK,))
        if CACHE_ST != "":
            tl.store(of_ptr + offs2, o2, cache_modifier=CACHE_ST)
        else:
            tl.store(of_ptr + offs2, o2)
    else:
        m2 = offs2 < limit
        a2 = tl.load(af_ptr + offs2, mask=m2, other=0.0)
        b2 = tl.load(bf_ptr + offs2, mask=m2, other=0.0)
        ar, ai = tl.split(tl.reshape(a2, (BLOCK, 2)))
        br, bi = tl.split(tl.reshape(b2, (BLOCK, 2)))
        if CAST_FP32:
            ar = ar.to(tl.float32)
            ai = ai.to(tl.float32)
            br = br.to(tl.float32)
            bi = bi.to(tl.float32)
        orr = (ar * br - ai * bi).to(out_ty)
        oii = (ar * bi + ai * br).to(out_ty)
        o2 = tl.reshape(tl.join(orr, oii), (2 * BLOCK,))
        tl.store(of_ptr + offs2, o2, mask=m2)


@libentry()
@triton.jit
def _mul_complex_3d_inner_kernel(
    af_ptr,
    bf_ptr,
    of_ptr,
    D2,
    a_s0,
    a_s1,
    b_s0,
    b_s1,
    o_s0,
    o_s1,
    BN: tl.constexpr,
    CAST_FP32: tl.constexpr,
    CACHE_ST: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_1 = tl.program_id(1)
    pid_0 = tl.program_id(2)
    base_n = pid_n * BN
    offs2 = (base_n * 2) + tl.arange(0, 2 * BN)
    a_off = (pid_0.to(tl.int64) * a_s0 + pid_1.to(tl.int64) * a_s1) * 2
    b_off = (pid_0.to(tl.int64) * b_s0 + pid_1.to(tl.int64) * b_s1) * 2
    o_off = (pid_0.to(tl.int64) * o_s0 + pid_1.to(tl.int64) * o_s1) * 2
    out_ty: tl.constexpr = of_ptr.dtype.element_ty
    if base_n + BN <= D2:
        a2 = tl.load(af_ptr + a_off + offs2)
        b2 = tl.load(bf_ptr + b_off + offs2)
        ar, ai = tl.split(tl.reshape(a2, (BN, 2)))
        br, bi = tl.split(tl.reshape(b2, (BN, 2)))
        if CAST_FP32:
            ar = ar.to(tl.float32)
            ai = ai.to(tl.float32)
            br = br.to(tl.float32)
            bi = bi.to(tl.float32)
        orr = (ar * br - ai * bi).to(out_ty)
        oii = (ar * bi + ai * br).to(out_ty)
        o2 = tl.reshape(tl.join(orr, oii), (2 * BN,))
        if CACHE_ST != "":
            tl.store(of_ptr + o_off + offs2, o2, cache_modifier=CACHE_ST)
        else:
            tl.store(of_ptr + o_off + offs2, o2)
    else:
        m2 = offs2 < (2 * D2)
        a2 = tl.load(af_ptr + a_off + offs2, mask=m2, other=0.0)
        b2 = tl.load(bf_ptr + b_off + offs2, mask=m2, other=0.0)
        ar, ai = tl.split(tl.reshape(a2, (BN, 2)))
        br, bi = tl.split(tl.reshape(b2, (BN, 2)))
        if CAST_FP32:
            ar = ar.to(tl.float32)
            ai = ai.to(tl.float32)
            br = br.to(tl.float32)
            bi = bi.to(tl.float32)
        orr = (ar * br - ai * bi).to(out_ty)
        oii = (ar * bi + ai * br).to(out_ty)
        o2 = tl.reshape(tl.join(orr, oii), (2 * BN,))
        tl.store(of_ptr + o_off + offs2, o2, mask=m2)


@libentry()
@triton.jit
def _mul_complex_3d_reuse_a_kernel(
    af_ptr,
    bf_ptr,
    of_ptr,
    D1,
    D2,
    a_s0,
    b_s0,
    b_s1,
    o_s0,
    o_s1,
    BN: tl.constexpr,
    CAST_FP32: tl.constexpr,
    CACHE_ST: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_0 = tl.program_id(1)
    base_n = pid_n * BN
    offs2 = (base_n * 2) + tl.arange(0, 2 * BN)
    full = base_n + BN <= D2
    a_off = pid_0.to(tl.int64) * a_s0 * 2
    if full:
        a2 = tl.load(af_ptr + a_off + offs2)
    else:
        m2 = offs2 < (2 * D2)
        a2 = tl.load(af_ptr + a_off + offs2, mask=m2, other=0.0)
    ar, ai = tl.split(tl.reshape(a2, (BN, 2)))
    if CAST_FP32:
        ar = ar.to(tl.float32)
        ai = ai.to(tl.float32)
    out_ty: tl.constexpr = of_ptr.dtype.element_ty
    b_base = pid_0.to(tl.int64) * b_s0 * 2
    o_base = pid_0.to(tl.int64) * o_s0 * 2
    for d1 in range(0, D1):
        b_off = b_base + d1.to(tl.int64) * b_s1 * 2
        o_off = o_base + d1.to(tl.int64) * o_s1 * 2
        if full:
            b2 = tl.load(bf_ptr + b_off + offs2, cache_modifier=".cg")
            br, bi = tl.split(tl.reshape(b2, (BN, 2)))
            if CAST_FP32:
                br = br.to(tl.float32)
                bi = bi.to(tl.float32)
            orr = (ar * br - ai * bi).to(out_ty)
            oii = (ar * bi + ai * br).to(out_ty)
            o2 = tl.reshape(tl.join(orr, oii), (2 * BN,))
            if CACHE_ST != "":
                tl.store(of_ptr + o_off + offs2, o2, cache_modifier=CACHE_ST)
            else:
                tl.store(of_ptr + o_off + offs2, o2)
        else:
            m2 = offs2 < (2 * D2)
            b2 = tl.load(bf_ptr + b_off + offs2, mask=m2, other=0.0)
            br, bi = tl.split(tl.reshape(b2, (BN, 2)))
            if CAST_FP32:
                br = br.to(tl.float32)
                bi = bi.to(tl.float32)
            orr = (ar * br - ai * bi).to(out_ty)
            oii = (ar * bi + ai * br).to(out_ty)
            o2 = tl.reshape(tl.join(orr, oii), (2 * BN,))
            tl.store(of_ptr + o_off + offs2, o2, mask=m2)


@libentry()
@triton.jit
def _mul_complex_2d_magic_kernel(
    af_ptr,
    bf_ptr,
    of_ptr,
    n_complex,
    d2,
    d2_mul,
    d2_sh,
    a_s0,
    b_s0,
    o_s0,
    B_CONTIG: tl.constexpr,
    O_CONTIG: tl.constexpr,
    BLOCK: tl.constexpr,
    CAST_FP32: tl.constexpr,
    CACHE_LD: tl.constexpr,
    CACHE_ST: tl.constexpr,
):
    base = tl.program_id(0) * BLOCK
    idx = base + tl.arange(0, BLOCK)
    u = idx.to(tl.uint32)
    t1 = tl.umulhi(u, d2_mul.to(tl.uint32))
    q = (((u - t1) >> 1) + t1) >> (d2_sh - 1)
    row = q.to(tl.int32)
    col = idx - row * d2
    a_c = (row * a_s0 + col) * 2
    b_c = idx * 2 if B_CONTIG else (row * b_s0 + col) * 2
    o_c = idx * 2 if O_CONTIG else (row * o_s0 + col) * 2
    out_ty: tl.constexpr = of_ptr.dtype.element_ty
    if base + BLOCK <= n_complex:
        ar = tl.load(af_ptr + a_c, cache_modifier=CACHE_LD) if CACHE_LD != "" else tl.load(af_ptr + a_c)
        ai = tl.load(af_ptr + a_c + 1, cache_modifier=CACHE_LD) if CACHE_LD != "" else tl.load(af_ptr + a_c + 1)
        br = tl.load(bf_ptr + b_c, cache_modifier=CACHE_LD) if CACHE_LD != "" else tl.load(bf_ptr + b_c)
        bi = tl.load(bf_ptr + b_c + 1, cache_modifier=CACHE_LD) if CACHE_LD != "" else tl.load(bf_ptr + b_c + 1)
        if CAST_FP32:
            ar, ai, br, bi = ar.to(tl.float32), ai.to(tl.float32), br.to(tl.float32), bi.to(tl.float32)
        orr = (ar * br - ai * bi).to(out_ty)
        oii = (ar * bi + ai * br).to(out_ty)
        if CACHE_ST != "":
            tl.store(of_ptr + o_c, orr, cache_modifier=CACHE_ST)
            tl.store(of_ptr + o_c + 1, oii, cache_modifier=CACHE_ST)
        else:
            tl.store(of_ptr + o_c, orr)
            tl.store(of_ptr + o_c + 1, oii)
    else:
        m = idx < n_complex
        ar = tl.load(af_ptr + a_c, mask=m)
        ai = tl.load(af_ptr + a_c + 1, mask=m)
        br = tl.load(bf_ptr + b_c, mask=m)
        bi = tl.load(bf_ptr + b_c + 1, mask=m)
        if CAST_FP32:
            ar, ai, br, bi = ar.to(tl.float32), ai.to(tl.float32), br.to(tl.float32), bi.to(tl.float32)
        tl.store(of_ptr + o_c, (ar * br - ai * bi).to(out_ty), mask=m)
        tl.store(of_ptr + o_c + 1, (ar * bi + ai * br).to(out_ty), mask=m)


@libentry()
@triton.jit
def _mul_3d_bcast1_tile_kernel(
    a_ptr,
    b_ptr,
    o_ptr,
    d1,
    d2,
    a_s0,
    a_s1,
    b_s0,
    o_s0,
    o_s1,
    BM: tl.constexpr,
    BN: tl.constexpr,
    IS_BOOL: tl.constexpr,
    CAST_FP32: tl.constexpr,
    A_IS_BOOL: tl.constexpr,
    B_IS_BOOL: tl.constexpr,
    CACHE_ST: tl.constexpr,
):
    """3D (D0, D1, D2) * (D0, 1, D2) tiled kernel: loads B[j, :] once into VGPRs."""
    p1 = tl.program_id(0)
    j = tl.program_id(1)
    rows = p1 * BM + tl.arange(0, BM)
    cols = tl.arange(0, BN)
    rm = rows < d1
    cm = cols < d2
    b_vec = tl.load(b_ptr + j * b_s0 + cols, mask=cm, other=0)
    a_tile = tl.load(
        a_ptr + j * a_s0 + rows[:, None] * a_s1 + cols[None, :],
        mask=rm[:, None] & cm[None, :],
        other=0,
    )
    out_ty: tl.constexpr = o_ptr.dtype.element_ty
    out = _compute_mul(
        a_tile, b_vec[None, :], out_ty, IS_BOOL, CAST_FP32, A_IS_BOOL, B_IS_BOOL
    )
    op = o_ptr + j * o_s0 + rows[:, None] * o_s1 + cols[None, :]
    if CACHE_ST != "":
        tl.store(op, out, mask=rm[:, None] & cm[None, :], cache_modifier=CACHE_ST)
    else:
        tl.store(op, out, mask=rm[:, None] & cm[None, :])


# --- Host-Side Dimension Simplification & Dispatch Helpers ---


def _device_guard(device):
    if torch_device_fn.current_device() == device.index:
        return nullcontext()
    return torch_device_fn.device(device)


def _broadcasted_stride(shape, stride, out_shape):
    if not out_shape:
        return ()
    offset = len(out_shape) - len(shape)
    res = []
    for out_dim, out_size in enumerate(out_shape):
        in_dim = out_dim - offset
        if in_dim < 0:
            res.append(0)
            continue
        size = shape[in_dim]
        res.append(0 if size == 1 and out_size != 1 else stride[in_dim])
    return tuple(res)


def _simplify_layout(out_shape, a_stride, b_stride, o_stride, allow_reorder=True):
    """Strip size-1 dims, optionally sort by ascending output stride, and coalesce adjacent dims."""
    dims = [
        (s, sa, sb, so)
        for s, sa, sb, so in zip(out_shape, a_stride, b_stride, o_stride)
        if s > 1
    ]
    if not dims:
        return (1,), (0,), (0,), (0,)
    if allow_reorder and len(dims) > 1:
        # Descending order so the innermost dimension (last index) has the smallest output stride.
        dims.sort(key=lambda x: (x[3], min(x[1], x[2]), max(x[1], x[2])), reverse=True)
    # Coalesce adjacent dimensions from right to left.
    coalesced = [list(dims[0])]
    for s, sa, sb, so in dims[1:]:
        prev = coalesced[-1]
        if prev[1] == sa * s and prev[2] == sb * s and prev[3] == so * s:
            prev[0] *= s
            prev[1] = sa
            prev[2] = sb
            prev[3] = so
        else:
            coalesced.append([s, sa, sb, so])
    c_shape = tuple(x[0] for x in coalesced)
    c_a = tuple(x[1] for x in coalesced)
    c_b = tuple(x[2] for x in coalesced)
    c_o = tuple(x[3] for x in coalesced)
    return c_shape, c_a, c_b, c_o


def _max_linear_index(shape, stride):
    return sum((s - 1) * st for s, st in zip(shape, stride) if s > 1 and st > 0)


def _needs_int64(shape, a_s, b_s, o_s, n_elements):
    limit = 2**30
    if n_elements >= limit:
        return True
    return (
        _max_linear_index(shape, a_s) >= limit
        or _max_linear_index(shape, b_s) >= limit
        or _max_linear_index(shape, o_s) >= limit
    )


def _choose_1d_config(n_elements, dtype, is_scalar=False):
    if n_elements <= 16384:
        return 64, 1, 1, "", ""
    if n_elements <= 32768:
        return 128, 1, 1, "", ""
    if n_elements <= 81920:
        if dtype == torch.float32:
            return 256, 1, 1, "", ""
        return 512, 4, 1, "", ""
    if dtype == torch.bool:
        if n_elements >= 524288:
            return 2048, 8, 1, "", ""
        return 1024, 4, 1, "", ""
    if dtype == torch.int64 or dtype == torch.float64:
        if n_elements >= 524288:
            return 512, 4, 1, "", ""
        return 1024, 4, 1, "", ""
    if n_elements <= 131072:
        return 1024, 4, 1, ".cg", ".cs"
    if dtype == torch.bfloat16:
        if not is_scalar and n_elements >= 1500000:
            return 1024, 4, 2, ".cg", ".cs"
        if n_elements >= 1500000:
            return 1024, 4, 1, ".cg", ".cs"
        if n_elements >= 1048576:
            if n_elements % 2048 == 0:
                return 2048, 4, 1, ".cg", ".cs"
            return 1024, 4, 1, "", ""
        return 1024, 4, 1, ".cg", ".cs"
    # float32 / float16 / int32 etc.
    if n_elements >= 1000000 or (is_scalar and dtype == torch.float32 and n_elements >= 262144):
        return 1024, 4, 1, ".cg", ".cs"
    if not is_scalar and n_elements <= 300000 and n_elements % 1024 != 0:
        return 512, 4, 1, "", ""
    return 1024, 4, 1, "", ""


def _choose_2d_tile(m, n):
    """Pick (BM, BN, warps) keeping BM*BN <= 1024 while matching inner dim N."""
    if n <= 32:
        bn = 32
    elif n <= 64:
        bn = 64
    elif n <= 128:
        bn = 128
    elif n <= 512:
        bn = 256 if m <= 2048 else 128
    else:
        bn = 256
    bm = min(32, max(1, 1024 // bn))
    if m < bm:
        bm = max(1, triton.next_power_of_2(m))
        if bm * bn < 1024 and n > bn:
            bn = min(1024, triton.next_power_of_2(n))
    return bm, bn, 4


def _choose_3d_tile(n_rows, d2):
    if d2 >= 2048:
        return 1, 1024, 4
    if d2 >= 512:
        return 4, 256, 4
    if d2 >= 128:
        return 8, 128, 4
    if d2 >= 64:
        return 16, 64, 4
    return 32, 32, 4


def _cast_fp32_flag(out_dtype, a_dtype, b_dtype):
    if out_dtype in (torch.bfloat16, torch.float16):
        return True
    if out_dtype == torch.float32 and (
        a_dtype != torch.float32 or b_dtype != torch.float32
    ):
        return True
    return False


def _launch_3d_batched_outer(a, b, output, shape, a_s, b_s, o_s, *, use_int64):
    batch, rows, cols = shape
    if rows >= 64 and cols >= 64:
        bm, bn = 32, 128
    elif cols >= 64:
        bm, bn = 16, 128
    else:
        bm, bn = 32, 64
    if rows * cols <= 16384 and batch <= 8:
        bm, bn = 64, 64
    grid = (triton.cdiv(cols, bn), triton.cdiv(rows, bm), batch)
    _mul_3d_batched_outer_kernel[grid](
        a,
        b,
        output,
        rows,
        cols,
        a_s[0],
        a_s[1],
        b_s[0],
        b_s[2],
        o_s[0],
        o_s[1],
        o_s[2],
        A_M_UNIT=a_s[1] == 1,
        B_N_UNIT=b_s[2] == 1,
        O_N_UNIT=o_s[2] == 1,
        BM=bm,
        BN=bn,
        IS_BOOL=output.dtype is torch.bool,
        CAST_FP32=_cast_fp32_flag(output.dtype, a.dtype, b.dtype),
        A_IS_BOOL=a.dtype is torch.bool,
        B_IS_BOOL=b.dtype is torch.bool,
        USE_INT64=use_int64,
        num_warps=4,
        num_stages=1,
    )
    return output


def try_hygon_dense_batched_outer(a, b):
    """Try the regular FP32 outer product with same-device inputs and a fresh output."""
    if a.ndim != 3 or b.ndim != 3:
        return None
    if a.shape[1] == 1 and b.shape[2] == 1:
        a, b = b, a
    batch, rows, a_cols = a.shape
    b_batch, b_rows, cols = b.shape
    if not (
        1 < batch == b_batch <= 65535
        and a_cols == b_rows == 1
        and rows >= 32
        and cols >= 32
        and batch * rows * cols < 2**30
        and a.is_contiguous()
        and b.is_contiguous()
    ):
        return None
    shape = (batch, rows, cols)
    output = torch.empty(shape, device=a.device, dtype=a.dtype)
    # Singleton dimensions broadcast with zero stride. The active strides of
    # the input and output are known from the contiguous layout.
    with _device_guard(output.device):
        return _launch_3d_batched_outer(
            a,
            b,
            output,
            shape,
            (rows, 1, 0),
            (cols, 0, 1),
            (rows * cols, cols, 1),
            use_int64=False,
        )


def _is_alias_unsafe_for_reorder(a, b, out):
    if out is None:
        return False
    for t in (a, b):
        if isinstance(t, torch.Tensor) and torch._C._is_alias_of(out, t):
            if (
                tuple(t.shape) != tuple(out.shape)
                or tuple(t.stride()) != tuple(out.stride())
                or t.storage_offset() != out.storage_offset()
            ):
                return True
    return False


def _cast_py_scalar_for_dtype(val, dtype):
    if dtype is torch.bool:
        return bool(val)
    if dtype in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64):
        return int(val)
    return float(val)


def try_hygon_general_real_mul(a, b, output, out_dtype, *, alias_unsafe=False):
    """Unified general pure-Triton path for all real-valued Hygon mul ops.

    Handles contiguous, permuted-compact, scalar (Python scalar, 0-D CPU tensor,
    or 1-element device tensor), mixed-dtype (fused on-the-fly cast), 2D/3D/4D/ND
    broadcast & strided layouts with zero ATen fallback.
    """
    n_elements = output.numel()
    if n_elements == 0:
        return output

    is_bool = out_dtype is torch.bool

    # 1. Normalize Python scalar OR 0-D CPU tensor into pure scalar value (zero H2D copy).
    scalar_val = None
    tensor_a = a
    if not isinstance(b, torch.Tensor):
        scalar_val = _cast_py_scalar_for_dtype(b, out_dtype)
    elif b.ndim == 0 and b.device.type == "cpu":
        scalar_val = _cast_py_scalar_for_dtype(b.item(), out_dtype)
    elif not isinstance(a, torch.Tensor):
        tensor_a = b
        scalar_val = _cast_py_scalar_for_dtype(a, out_dtype)
    elif a.ndim == 0 and a.device.type == "cpu":
        tensor_a = b
        scalar_val = _cast_py_scalar_for_dtype(a.item(), out_dtype)

    if scalar_val is not None:
        if tensor_a.device != output.device:
            return None
        out_shape = tuple(output.shape)
        a_s = _broadcasted_stride(
            tuple(tensor_a.shape), tuple(tensor_a.stride()), out_shape
        )
        o_s = tuple(output.stride()) if out_shape else ()
        if any(s < 0 for s in a_s) or any(s < 0 for s in o_s):
            return None
        c_sh, c_a, _, c_o = _simplify_layout(
            out_shape, a_s, (0,) * len(out_shape), o_s, allow_reorder=not alias_unsafe
        )
        if len(c_sh) == 1:
            blk, warps, _, cld, cst = _choose_1d_config(
                n_elements, out_dtype, is_scalar=True
            )
            use_i64 = _needs_int64(c_sh, c_a, (0,), c_o, n_elements)
            a_unit = c_a[0] == 1
            o_unit = c_o[0] == 1
            if not (a_unit and o_unit):
                cld, cst = "", ""
            cast_fp32 = _cast_fp32_flag(out_dtype, tensor_a.dtype, out_dtype)
            with _device_guard(output.device):
                _mul_1d_scalar_val_kernel[(triton.cdiv(n_elements, blk),)](
                    tensor_a,
                    output,
                    scalar_val,
                    n_elements,
                    c_a[0],
                    c_o[0],
                    A_UNIT=a_unit,
                    O_UNIT=o_unit,
                    BLOCK=blk,
                    IS_BOOL=is_bool,
                    CAST_FP32=cast_fp32,
                    A_IS_BOOL=tensor_a.dtype is torch.bool,
                    CACHE_LD=cld,
                    CACHE_ST=cst,
                    USE_INT64=use_i64,
                    num_warps=warps,
                    num_stages=1,
                )
            return output
        # Multi-dim strided scalar tensor: represent scalar as broadcast-0 tensor on device?
        # Even simpler: fall through to tensor-tensor only if non-1D (rare) or use 2D/3D?
        # For non-1D strided tensor * Python scalar, create 0-D device scalar (rare, 0-copy not needed).
        b = torch.tensor(scalar_val, device=output.device, dtype=out_dtype)
        a = tensor_a

    # 2. Both operands are accelerator tensors (same or different dtypes!).
    if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)):
        return None
    if a.device != output.device or b.device != output.device:
        return None

    out_shape = tuple(output.shape)
    a_stride = _broadcasted_stride(tuple(a.shape), tuple(a.stride()), out_shape)
    b_stride = _broadcasted_stride(tuple(b.shape), tuple(b.stride()), out_shape)
    o_stride = tuple(output.stride()) if out_shape else ()
    if any(s < 0 for s in a_stride + b_stride + o_stride):
        return None

    c_sh, c_a, c_b, c_o = _simplify_layout(
        out_shape, a_stride, b_stride, o_stride, allow_reorder=not alias_unsafe
    )
    ndim = len(c_sh)
    cast_fp32 = _cast_fp32_flag(out_dtype, a.dtype, b.dtype)
    a_is_bool = a.dtype is torch.bool
    b_is_bool = b.dtype is torch.bool
    use_i64 = _needs_int64(c_sh, c_a, c_b, c_o, n_elements)

    with _device_guard(output.device):
        # --- Path A: Collapsed 1D (covers contiguous, compact permuted, 1-elem scalar tensor, 1D strided) ---
        if ndim == 1:
            sa0, sb0, so0 = c_a[0], c_b[0], c_o[0]
            # A1: Both unit-stride 1D contiguous (including compact permuted same-layout!)
            if sa0 == 1 and sb0 == 1 and so0 == 1:
                blk, warps, unroll, cld, cst = _choose_1d_config(
                    n_elements, out_dtype, is_scalar=False
                )
                if unroll == 2:
                    _mul_1d_contig_u2_kernel[(triton.cdiv(n_elements, 2 * blk),)](
                        a,
                        b,
                        output,
                        n_elements,
                        BLOCK=blk,
                        IS_BOOL=is_bool,
                        CAST_FP32=cast_fp32,
                        A_IS_BOOL=a_is_bool,
                        B_IS_BOOL=b_is_bool,
                        CACHE_LD=cld,
                        CACHE_ST=cst,
                        USE_INT64=use_i64,
                        num_warps=warps,
                        num_stages=1,
                    )
                else:
                    _mul_1d_contig_kernel[(triton.cdiv(n_elements, blk),)](
                        a,
                        b,
                        output,
                        n_elements,
                        BLOCK=blk,
                        IS_BOOL=is_bool,
                        CAST_FP32=cast_fp32,
                        A_IS_BOOL=a_is_bool,
                        B_IS_BOOL=b_is_bool,
                        CACHE_LD=cld,
                        CACHE_ST=cst,
                        USE_INT64=use_i64,
                        num_warps=warps,
                        num_stages=1,
                    )
                return output

            # A2: One operand has stride 0 (0-D or 1-element broadcast tensor on device!)
            if sb0 == 0 or sa0 == 0:
                if sa0 == 0 and sb0 != 0:
                    a, b = b, a
                    sa0, sb0 = sb0, sa0
                    a_is_bool, b_is_bool = b_is_bool, a_is_bool
                blk, warps, _, cld, cst = _choose_1d_config(
                    n_elements, out_dtype, is_scalar=True
                )
                a_unit = sa0 == 1
                o_unit = so0 == 1
                if not (a_unit and o_unit):
                    cld, cst = "", ""
                _mul_1d_scalar_ptr_kernel[(triton.cdiv(n_elements, blk),)](
                    a,
                    b,
                    output,
                    n_elements,
                    sa0,
                    so0,
                    A_UNIT=a_unit,
                    O_UNIT=o_unit,
                    BLOCK=blk,
                    IS_BOOL=is_bool,
                    CAST_FP32=cast_fp32,
                    A_IS_BOOL=a_is_bool,
                    S_IS_BOOL=b_is_bool,
                    CACHE_LD=cld,
                    CACHE_ST=cst,
                    USE_INT64=use_i64,
                    num_warps=warps,
                    num_stages=1,
                )
                return output

            # A3: General 1D strided (e.g., stride=3 * stride=1, zero div/mod)
            blk, warps, _, _, _ = _choose_1d_config(
                n_elements, out_dtype, is_scalar=False
            )
            _mul_1d_strided_kernel[(triton.cdiv(n_elements, blk),)](
                a,
                b,
                output,
                n_elements,
                sa0,
                sb0,
                so0,
                A_UNIT=sa0 == 1,
                B_UNIT=sb0 == 1,
                O_UNIT=so0 == 1,
                BLOCK=blk,
                IS_BOOL=is_bool,
                CAST_FP32=cast_fp32,
                A_IS_BOOL=a_is_bool,
                B_IS_BOOL=b_is_bool,
                USE_INT64=use_i64,
                num_warps=warps,
                num_stages=1,
            )
            return output

        # --- Path B: Collapsed 2D (dense-row, col-bcast, 2D outer, 2D strided, transposed*row-major) ---
        if ndim == 2:
            m, n = c_sh
            a_col_b = c_a[1] == 0
            a_row_b = c_a[0] == 0 and not a_col_b
            b_col_b = c_b[1] == 0
            b_row_b = c_b[0] == 0 and not b_col_b
            is_trans_pair = (
                c_a[0] == 1 and c_b[1] == 1 and not a_col_b and not b_row_b
            ) or (c_b[0] == 1 and c_a[1] == 1 and not b_col_b and not a_row_b)
            is_bcast = a_col_b or a_row_b or b_col_b or b_row_b
            if not use_i64 and (
                n < 32 or (not is_bcast and not is_trans_pair and (n % 32 != 0))
            ):
                n_mul, n_sh = _magic_u32(n)
                blk = 512
                _mul_2d_magic_kernel[(triton.cdiv(n_elements, blk),)](
                    a,
                    b,
                    output,
                    n_elements,
                    n,
                    n_mul,
                    n_sh,
                    c_a[0],
                    c_a[1],
                    c_b[0],
                    c_b[1],
                    c_o[0],
                    c_o[1],
                    A_CONTIG=(c_a[0] == n and c_a[1] == 1),
                    B_CONTIG=(c_b[0] == n and c_b[1] == 1),
                    O_CONTIG=(c_o[0] == n and c_o[1] == 1),
                    BLOCK=blk,
                    IS_BOOL=is_bool,
                    CAST_FP32=cast_fp32,
                    A_IS_BOOL=a_is_bool,
                    B_IS_BOOL=b_is_bool,
                    num_warps=4,
                    num_stages=1,
                )
                return output
            if is_trans_pair:
                bm, bn, warps = 32, 64, 4
            else:
                bm, bn, warps = _choose_2d_tile(m, n)
            grid = (triton.cdiv(n, bn), triton.cdiv(m, bm))
            _mul_2d_tiled_kernel[grid](
                a,
                b,
                output,
                m,
                n,
                c_a[0],
                c_a[1],
                c_b[0],
                c_b[1],
                c_o[0],
                c_o[1],
                A_ROW_BCAST=a_row_b,
                A_COL_BCAST=a_col_b,
                A_INNER_UNIT=c_a[1] == 1,
                B_ROW_BCAST=b_row_b,
                B_COL_BCAST=b_col_b,
                B_INNER_UNIT=c_b[1] == 1,
                O_INNER_UNIT=c_o[1] == 1,
                BM=bm,
                BN=bn,
                IS_BOOL=is_bool,
                CAST_FP32=cast_fp32,
                A_IS_BOOL=a_is_bool,
                B_IS_BOOL=b_is_bool,
                USE_INT64=use_i64,
                num_warps=warps,
                num_stages=1,
            )
            return output

        # --- Path C: Collapsed 3D ---
        if ndim == 3:
            d0, d1, d2 = c_sh
            # C1: Genuine 2D Batched Outer Product [B, M, 1] * [B, 1, N] (M >= 32 and N >= 32)
            if (
                d1 >= 32
                and d2 >= 32
                and d0 <= 65535
                and ((c_a[2] == 0 and c_b[1] == 0) or (c_b[2] == 0 and c_a[1] == 0))
            ):
                if c_b[2] == 0 and c_a[1] == 0:
                    a, b = b, a
                    c_a, c_b = c_b, c_a
                return _launch_3d_batched_outer(
                    a, b, output, c_sh, c_a, c_b, c_o, use_int64=use_i64
                )

            # C1b: 3D Batched Outer Product with small inner dim (2 <= d2 < 32, contiguous out)
            if (
                not use_i64
                and d0 >= 256
                and d1 >= 16
                and 2 <= d2 < 32
                and n_elements >= 500000
                and c_o == (d1 * d2, d2, 1)
                and ((c_a[2] == 0 and c_b[1] == 0) or (c_b[2] == 0 and c_a[1] == 0))
            ):
                if c_b[2] == 0 and c_a[1] == 0:
                    a, b = b, a
                    c_a, c_b = c_b, c_a
                    a_is_bool, b_is_bool = b_is_bool, a_is_bool
                d1_m, d1_s = _umulhi_magic_u32(d1)
                blk = 2048 if n_elements >= 2000000 else 1024
                _mul_3d_batched_outer_small_d2_kernel[(triton.cdiv(n_elements, blk),)](
                    a,
                    b,
                    output,
                    n_elements,
                    d1,
                    d1_m,
                    d1_s,
                    c_a[0],
                    c_a[1],
                    c_b[0],
                    c_b[2],
                    D2=d2,
                    A_M_UNIT=c_a[1] == 1,
                    B_N_UNIT=c_b[2] == 1,
                    BLOCK=blk,
                    IS_BOOL=is_bool,
                    CAST_FP32=cast_fp32,
                    A_IS_BOOL=a_is_bool,
                    B_IS_BOOL=b_is_bool,
                    CACHE_ST=".cs" if n_elements >= 1000000 else "",
                    num_warps=4,
                    num_stages=1,
                )
                return output

            # C1c: 3D (D0, D1, D2) * (D0, 1, D2) tiled kernel (VGPR reuse of B[j, :])
            if (
                not use_i64
                and d0 >= 16
                and d1 >= 32
                and 16 <= d2 <= 64
                and d0 <= 65535
                and c_o[2] == 1
                and c_a[2] == 1
                and c_b[2] == 1
                and (
                    (c_b[1] == 0 and c_a[1] > 0)
                    or (c_a[1] == 0 and c_b[1] > 0)
                )
            ):
                if c_a[1] == 0 and c_b[1] > 0:
                    a, b = b, a
                    c_a, c_b = c_b, c_a
                    a_is_bool, b_is_bool = b_is_bool, a_is_bool
                bm, bn = 32, triton.next_power_of_2(d2)
                _mul_3d_bcast1_tile_kernel[(triton.cdiv(d1, bm), d0)](
                    a,
                    b,
                    output,
                    d1,
                    d2,
                    c_a[0],
                    c_a[1],
                    c_b[0],
                    c_o[0],
                    c_o[1],
                    BM=bm,
                    BN=bn,
                    IS_BOOL=is_bool,
                    CAST_FP32=cast_fp32,
                    A_IS_BOOL=a_is_bool,
                    B_IS_BOOL=b_is_bool,
                    CACHE_ST=".cs" if n_elements >= 1048576 else "",
                    num_warps=4,
                    num_stages=1,
                )
                return output

            # C2: Small or unaligned inner dim (d2 < 32, or d2 < 64 with d2 % 32 != 0):
            # zero-div magic-multiply 1D flat (100% lane utilization, coalesced stores!)
            if not use_i64 and (d2 < 32 or (d2 < 64 and d2 % 32 != 0)):
                d1_mul, d1_sh = _magic_u32(d1)
                d2_mul, d2_sh = _magic_u32(d2)
                blk = 1024 if (n_elements >= 1000000 and d2 <= 8) else 512
                _mul_3d_magic_kernel[(triton.cdiv(n_elements, blk),)](
                    a,
                    b,
                    output,
                    n_elements,
                    d1,
                    d2,
                    d1_mul,
                    d1_sh,
                    d2_mul,
                    d2_sh,
                    c_a[0],
                    c_a[1],
                    c_a[2],
                    c_b[0],
                    c_b[1],
                    c_b[2],
                    c_o[0],
                    c_o[1],
                    c_o[2],
                    O_CONTIG=(c_o[2] == 1 and c_o[1] == d2 and c_o[0] == d1 * d2),
                    BLOCK=blk,
                    IS_BOOL=is_bool,
                    CAST_FP32=cast_fp32,
                    A_IS_BOOL=a_is_bool,
                    B_IS_BOOL=b_is_bool,
                    num_warps=4,
                    num_stages=1,
                )
                return output

            # C3: General 3D inner-tiled kernel (coalesced inner dim >= 32)
            bm, bn, warps = _choose_3d_tile(d0 * d1, d2)
            grid = (triton.cdiv(d2, bn), triton.cdiv(d0 * d1, bm))
            _mul_3d_inner_kernel[grid](
                a,
                b,
                output,
                d0,
                d1,
                d2,
                c_a[0],
                c_a[1],
                c_a[2],
                c_b[0],
                c_b[1],
                c_b[2],
                c_o[0],
                c_o[1],
                c_o[2],
                A_COL_BCAST=c_a[2] == 0,
                A_INNER_UNIT=c_a[2] == 1,
                B_COL_BCAST=c_b[2] == 0,
                B_INNER_UNIT=c_b[2] == 1,
                O_INNER_UNIT=c_o[2] == 1,
                BM=bm,
                BN=bn,
                IS_BOOL=is_bool,
                CAST_FP32=cast_fp32,
                A_IS_BOOL=a_is_bool,
                B_IS_BOOL=b_is_bool,
                USE_INT64=use_i64,
                num_warps=warps,
                num_stages=1,
            )
            return output

        # --- Path D: Collapsed 4D ---
        if ndim == 4:
            d0, d1, d2, d3 = c_sh
            if not use_i64 and d3 < 32:
                d1_mul, d1_sh = _magic_u32(d1)
                d2_mul, d2_sh = _magic_u32(d2)
                d3_mul, d3_sh = _magic_u32(d3)
                blk = 512
                _mul_4d_magic_kernel[(triton.cdiv(n_elements, blk),)](
                    a,
                    b,
                    output,
                    n_elements,
                    d1,
                    d2,
                    d3,
                    d1_mul,
                    d1_sh,
                    d2_mul,
                    d2_sh,
                    d3_mul,
                    d3_sh,
                    c_a[0],
                    c_a[1],
                    c_a[2],
                    c_a[3],
                    c_b[0],
                    c_b[1],
                    c_b[2],
                    c_b[3],
                    c_o[0],
                    c_o[1],
                    c_o[2],
                    c_o[3],
                    O_CONTIG=(
                        c_o[3] == 1
                        and c_o[2] == d3
                        and c_o[1] == d2 * d3
                        and c_o[0] == d1 * d2 * d3
                    ),
                    BLOCK=blk,
                    IS_BOOL=is_bool,
                    CAST_FP32=cast_fp32,
                    A_IS_BOOL=a_is_bool,
                    B_IS_BOOL=b_is_bool,
                    num_warps=4,
                    num_stages=1,
                )
                return output
            bm, bn, warps = _choose_3d_tile(d0 * d1 * d2, d3)
            grid = (triton.cdiv(d3, bn), triton.cdiv(d0 * d1 * d2, bm))
            _mul_4d_inner_kernel[grid](
                a,
                b,
                output,
                d0,
                d1,
                d2,
                d3,
                c_a[0],
                c_a[1],
                c_a[2],
                c_a[3],
                c_b[0],
                c_b[1],
                c_b[2],
                c_b[3],
                c_o[0],
                c_o[1],
                c_o[2],
                c_o[3],
                A_COL_BCAST=c_a[3] == 0,
                A_INNER_UNIT=c_a[3] == 1,
                B_COL_BCAST=c_b[3] == 0,
                B_INNER_UNIT=c_b[3] == 1,
                O_INNER_UNIT=c_o[3] == 1,
                BM=bm,
                BN=bn,
                IS_BOOL=is_bool,
                CAST_FP32=cast_fp32,
                A_IS_BOOL=a_is_bool,
                B_IS_BOOL=b_is_bool,
                USE_INT64=use_i64,
                num_warps=warps,
                num_stages=1,
            )
            return output

        # --- Path E: General ND >= 5 (32-bit index fast path + fused cast, zero libtuner) ---
        meta = torch.tensor(
            c_sh + c_a + c_b + c_o, device=output.device, dtype=torch.int64
        )
        blk = 512 if n_elements <= 131072 else 1024
        _mul_nd_meta_kernel[(triton.cdiv(n_elements, blk),)](
            a,
            b,
            output,
            meta,
            n_elements,
            NDIM=ndim,
            BLOCK=blk,
            IS_BOOL=is_bool,
            CAST_FP32=cast_fp32,
            A_IS_BOOL=a_is_bool,
            B_IS_BOOL=b_is_bool,
            USE_INT64=use_i64,
            num_warps=4,
            num_stages=1,
        )
        return output


def try_hygon_general_complex_mul(a_c, b_c, output, *, alias_unsafe=False):
    """Fast pure-Triton complex mul path for contiguous and inner-contiguous layouts."""
    n_complex = output.numel()
    if n_complex == 0:
        return output
    if not (isinstance(a_c, torch.Tensor) and isinstance(b_c, torch.Tensor)):
        return None
    if a_c.device != output.device or b_c.device != output.device:
        return None
    if a_c.dtype != output.dtype or b_c.dtype != output.dtype:
        return None

    out_shape = tuple(output.shape)
    a_stride = _broadcasted_stride(tuple(a_c.shape), tuple(a_c.stride()), out_shape)
    b_stride = _broadcasted_stride(tuple(b_c.shape), tuple(b_c.stride()), out_shape)
    o_stride = tuple(output.stride()) if out_shape else ()
    if any(s < 0 for s in a_stride + b_stride + o_stride):
        return None

    c_sh, c_a, c_b, c_o = _simplify_layout(
        out_shape, a_stride, b_stride, o_stride, allow_reorder=not alias_unsafe
    )
    ndim = len(c_sh)
    cast_fp32 = output.dtype == torch.complex32

    # View complex storage as interleaved real float storage (last stride == 1).
    af = torch.view_as_real(a_c)
    bf = torch.view_as_real(b_c)
    of = torch.view_as_real(output)

    with _device_guard(output.device):
        # 1. Collapsed 1D contiguous complex (single coalesced 2*BLOCK float load/store!)
        if ndim == 1 and (
            n_complex == 1 or (c_a[0] == 1 and c_b[0] == 1 and c_o[0] == 1)
        ):
            use_i64 = n_complex >= 2**29
            if n_complex <= 1024:
                blk, warps, cld, cst = 128, 1, "", ""
            elif n_complex <= 524288:
                blk, warps, cld, cst = 512, 4, "", ""
            else:
                blk, warps, cld, cst = 512, 4, ".cg", ".cs"
            _mul_complex_1d_contig_kernel[(triton.cdiv(n_complex, blk),)](
                af,
                bf,
                of,
                n_complex,
                BLOCK=blk,
                CAST_FP32=cast_fp32,
                CACHE_LD=cld,
                CACHE_ST=cst,
                USE_INT64=use_i64,
                num_warps=warps,
                num_stages=1,
            )
            return output

        # 2. Collapsed 2D inner-contiguous complex
        if ndim == 2 and c_a[1] == 1 and c_b[1] == 1 and c_o[1] == 1:
            d1, d2 = c_sh
            max_idx = max(
                _max_linear_index(c_sh, c_a),
                _max_linear_index(c_sh, c_b),
                _max_linear_index(c_sh, c_o),
            )
            if (
                max_idx < 2**29
                and n_complex >= 131072
                and 2 <= d2 < 512
                and d2 % 32 != 0
                and c_a[0] >= d2
                and c_b[0] >= d2
            ):
                d2_mul, d2_sh = _umulhi_magic_u32(d2)
                stream = n_complex >= 524288
                blk = 512
                _mul_complex_2d_magic_kernel[(triton.cdiv(n_complex, blk),)](
                    af,
                    bf,
                    of,
                    n_complex,
                    d2,
                    d2_mul,
                    d2_sh,
                    c_a[0],
                    c_b[0],
                    c_o[0],
                    B_CONTIG=(c_b[0] == d2),
                    O_CONTIG=(c_o[0] == d2),
                    BLOCK=blk,
                    CAST_FP32=cast_fp32,
                    CACHE_LD=".cg" if stream else "",
                    CACHE_ST=".cs" if stream else "",
                    num_warps=4,
                    num_stages=1,
                )
                return output
            c_sh = (1, c_sh[0], c_sh[1])
            c_a = (0, c_a[0], 1)
            c_b = (0, c_b[0], 1)
            c_o = (0, c_o[0], 1)
            ndim = 3

        # 3. Collapsed 3D inner-contiguous complex (e.g. [4096, 1, 512] * [4096, 16, 512])
        if ndim == 3 and c_a[2] == 1 and c_b[2] == 1 and c_o[2] == 1:
            d0, d1, d2 = c_sh
            if d0 <= 65535 and d1 <= 65535:
                # If A or B broadcasts across D1 with modest D1 & smaller D2, reuse it in registers
                if (c_a[1] == 0 or c_b[1] == 0) and d1 <= 16 and d2 < 512:
                    if c_b[1] == 0 and c_a[1] != 0:
                        af, bf = bf, af
                        c_a, c_b = c_b, c_a
                    bn = 256 if d2 <= 256 else 512
                    _mul_complex_3d_reuse_a_kernel[(triton.cdiv(d2, bn), d0)](
                        af,
                        bf,
                        of,
                        d1,
                        d2,
                        c_a[0],
                        c_b[0],
                        c_b[1],
                        c_o[0],
                        c_o[1],
                        BN=bn,
                        CAST_FP32=cast_fp32,
                        CACHE_ST=".cs" if n_complex >= 524288 else "",
                        num_warps=4,
                        num_stages=1,
                    )
                    return output
                bn = 256 if d2 <= 256 else 512
                _mul_complex_3d_inner_kernel[(triton.cdiv(d2, bn), d1, d0)](
                    af,
                    bf,
                    of,
                    d2,
                    c_a[0],
                    c_a[1],
                    c_b[0],
                    c_b[1],
                    c_o[0],
                    c_o[1],
                    BN=bn,
                    CAST_FP32=cast_fp32,
                    CACHE_ST=".cs" if n_complex >= 1048576 else "",
                    num_warps=4,
                    num_stages=1,
                )
                return output

    return None
