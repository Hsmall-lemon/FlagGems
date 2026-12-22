# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Small batched reductions and short-K MMAC tiles without padding every batch."""

import torch
import triton
import triton.language as tl

from flag_gems.ops.clone import clone
from flag_gems.runtime import torch_device_fn

from ..arch import get_hygon_arch
from . import sfno, sfno_fp32, sfno_tiled
from .bmm import bmm as _upstream_bmm
from .bmm import bmm_out as _upstream_bmm_out
from .bmm.bmm import _validate_inputs
from .bmm.strided_fp32 import try_strided_fp32_bmm
from .mm import mm


@triton.jit
def _single_row_bmm_n2(
    A,
    B,
    C,
    BATCH,
    K,
    AS,
    BS,
    B_TILE: tl.constexpr,
    KW: tl.constexpr,
):
    """Batch-packed M=1, N=2 FP32 BMM with contiguous 2*K loads for B."""
    b = tl.program_id(0) * B_TILE + tl.arange(0, B_TILE)
    bm = b < BATCH
    b64 = b.to(tl.int64)
    k = tl.arange(0, KW)
    tl.multiple_of(k, 4)
    a = tl.load(
        A + b64[:, None] * AS + k[None, :],
        bm[:, None] & (k[None, :] < K),
        other=0.0,
    )
    k2 = tl.arange(0, 2 * KW)
    tl.multiple_of(k2, 4)
    b_raw = tl.load(
        B + b64[:, None] * BS + k2[None, :],
        bm[:, None] & (k2[None, :] < 2 * K),
        other=0.0,
    )
    b0, b1 = tl.split(tl.reshape(b_raw, (B_TILE, KW, 2)))
    s0 = tl.sum(a * b0, axis=1)
    s1 = tl.sum(a * b1, axis=1)
    out = tl.reshape(tl.join(s0, s1), (2 * B_TILE,))
    o_idx = tl.program_id(0) * (2 * B_TILE) + tl.arange(0, 2 * B_TILE)
    tl.store(C + o_idx, out, o_idx < 2 * BATCH)


@triton.jit
def _single_row_bmm_stream(
    A,
    B,
    C,
    BATCH,
    N,
    K,
    AS,
    BS,
    BK,
    B_TILE: tl.constexpr,
    NC: tl.constexpr,
    KW: tl.constexpr,
    BK_STEP: tl.constexpr,
):
    """Chunked-K streaming M=1 FP32 BMM (AK=1, BN=1, C contiguous).

    Keeps accumulator register footprint to 1 float/lane instead of materializing
    the full [KW, NC] tile in VGPRs, avoiding spills while coalescing B along N.
    """
    b = tl.program_id(0) * B_TILE + tl.arange(0, B_TILE)
    bm = b < BATCH
    b64 = b.to(tl.int64)
    n = tl.arange(0, NC)
    nm = n < N
    a_base = A + b64[:, None] * AS
    b_base = B + b64[:, None, None] * BS + n[None, None, :]
    acc = tl.zeros((B_TILE, NC), dtype=tl.float32)
    for k0 in tl.static_range(0, KW, BK_STEP):
        kk = k0 + tl.arange(0, BK_STEP)
        km = kk < K
        a = tl.load(
            a_base + kk[None, :],
            bm[:, None] & km[None, :],
            other=0.0,
        )
        bv = tl.load(
            b_base + kk[None, :, None].to(tl.int64) * BK,
            bm[:, None, None] & km[None, :, None] & nm[None, None, :],
            other=0.0,
        )
        acc += tl.sum(a[:, :, None] * bv, axis=1)
    tl.store(
        C + b64[:, None] * N + n[None, :],
        acc,
        bm[:, None] & nm[None, :],
    )


@triton.jit
def _single_row_bmm_par(
    A,
    B,
    C,
    N,
    K,
    AS,
    BS,
    BK,
    NC: tl.constexpr,
    KW: tl.constexpr,
    VEC4: tl.constexpr,
):
    """Parallel-K M=1 FP32 BMM for small-B or short-K (AK=1, BN=1, C contiguous).

    Issues all K row loads concurrently per batch to hide HBM latency when
    batch count is too small to saturate CUs with serial-K waves.
    """
    b64 = tl.program_id(0).to(tl.int64)
    n = tl.arange(0, NC)
    k = tl.arange(0, KW)
    tl.multiple_of(n, 4)
    a = tl.load(A + b64 * AS + k, k < K, other=0.0)
    if VEC4:
        b_off = (b64 * (BS // 4) + k[:, None].to(tl.int64) * (BK // 4)) * 4
    else:
        b_off = b64 * BS + k[:, None].to(tl.int64) * BK
    bv = tl.load(
        B + b_off + n[None, :],
        (k[:, None] < K) & (n[None, :] < N),
        other=0.0,
    )
    val = tl.sum(a[:, None] * bv, axis=0)
    tl.store(C + b64 * N + n, val, n < N)


@triton.jit(do_not_specialize=["AS", "BS", "BK"])
def _single_row_bmm_1b(
    A,
    B,
    C,
    N,
    K,
    AS,
    BS,
    BK,
    NC: tl.constexpr,
    K_UNROLL: tl.constexpr,
):
    """Single-wave64 zero-LDS M=1 FP32 BMM (AK=1, BN=1, C contiguous).

    Each lane owns one output column n < NC (single wavefront -> zero s_barrier
    and zero LDS traffic), broadcasting scalar a[k] across 64 lanes into FMAs.
    """
    b64 = tl.program_id(0).to(tl.int64)
    n = tl.arange(0, NC)
    nm = n < N
    a_base = A + b64 * AS
    b_base = B + b64 * BS + n
    acc = tl.zeros((NC,), dtype=tl.float32)
    for k0 in range(0, K, K_UNROLL):
        for ki in tl.static_range(K_UNROLL):
            kk = k0 + ki
            km = kk < K
            a_val = tl.load(a_base + kk, mask=km, other=0.0)
            b_val = tl.load(
                b_base + kk * BK,
                mask=nm & km,
                other=0.0,
            )
            acc = tl.fma(a_val, b_val, acc)
    tl.store(C + b64 * N + n, acc, nm)


@triton.jit
def _short_k_rows(
    A,
    B,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    AS: tl.constexpr,
    AM: tl.constexpr,
    AK: tl.constexpr,
    BS: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(1).to(tl.int64)
    n = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    b0 = tl.load(B + batch * BS + n * BN, n < N, other=0)
    b1 = tl.load(B + batch * BS + BK + n * BN, n < N, other=0)
    b2 = tl.load(B + batch * BS + 2 * BK + n * BN, n < N, other=0)
    for m in tl.static_range(M):
        a0 = tl.load(A + batch * AS + m * AM)
        a1 = tl.load(A + batch * AS + m * AM + AK)
        a2 = tl.load(A + batch * AS + m * AM + 2 * AK)
        value = tl.fma(a2, b2, tl.fma(a1, b1, a0 * b0))
        tl.store(C + batch * M * N + m * N + n, value, n < N)


@triton.jit
def _short_k_matrix_mmac(
    A,
    B,
    C,
    M,
    N,
    K,
    AS,
    AM,
    AK,
    BS,
    BK,
    BN,
    BM: tl.constexpr,
    BN_TILE: tl.constexpr,
    BK_TILE: tl.constexpr,
    SINGLE_K: tl.constexpr,
):
    """MMAC-enabled FP32 tiled BMM for short-K or small-batch matrices."""
    batch = tl.program_id(2).to(tl.int64)
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN_TILE + tl.arange(0, BN_TILE)
    k = tl.arange(0, BK_TILE)
    mm = m < M
    nm = n < N
    a_base = A + batch * AS + m[:, None].to(tl.int64) * AM
    b_base = B + batch * BS + n[None, :].to(tl.int64) * BN
    if SINGLE_K:
        km = k < K
        a = tl.load(
            a_base + k[None, :].to(tl.int64) * AK,
            mm[:, None] & km[None, :],
            other=0.0,
        )
        b = tl.load(
            b_base + k[:, None].to(tl.int64) * BK,
            km[:, None] & nm[None, :],
            other=0.0,
        )
        acc = tl.dot(a, b, allow_tf32=False)
    else:
        acc = tl.zeros((BM, BN_TILE), dtype=tl.float32)
        for k0 in range(0, K, BK_TILE):
            kk = k0 + k
            km = kk < K
            a = tl.load(
                a_base + kk[None, :].to(tl.int64) * AK,
                mm[:, None] & km[None, :],
                other=0.0,
            )
            b = tl.load(
                b_base + kk[:, None].to(tl.int64) * BK,
                km[:, None] & nm[None, :],
                other=0.0,
            )
            acc = tl.dot(a, b, acc, allow_tf32=False)
    tl.store(
        C + batch * M * N + m[:, None].to(tl.int64) * N + n[None, :],
        acc,
        mm[:, None] & nm[None, :],
    )


@triton.jit
def _bmm_splitk_mmac(
    A,
    B,
    P,
    M,
    N,
    K,
    AS,
    AM,
    AK,
    BS,
    BK,
    BN,
    BM: tl.constexpr,
    BN_TILE: tl.constexpr,
    BK_TILE: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """Split-K MMAC FP32 BMM for small-batch high-K matrices."""
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    bz = tl.program_id(2)
    batch = (bz // SPLIT_K).to(tl.int64)
    sk = bz % SPLIT_K
    m = pm * BM + tl.arange(0, BM)
    n = pn * BN_TILE + tl.arange(0, BN_TILE)
    k = tl.arange(0, BK_TILE)
    mm = m < M
    nm = n < N
    a_base = A + batch * AS + m[:, None].to(tl.int64) * AM
    b_base = B + batch * BS + n[None, :].to(tl.int64) * BN
    acc = tl.zeros((BM, BN_TILE), dtype=tl.float32)
    k_tiles = tl.cdiv(K, BK_TILE)
    tiles_per_split = tl.cdiv(k_tiles, SPLIT_K)
    k_start = sk * tiles_per_split * BK_TILE
    k_end = tl.minimum(K, (sk + 1) * tiles_per_split * BK_TILE)
    for k0 in range(k_start, k_end, BK_TILE):
        kk = k0 + k
        km = kk < K
        a = tl.load(
            a_base + kk[None, :].to(tl.int64) * AK,
            mm[:, None] & km[None, :],
            other=0.0,
        )
        b = tl.load(
            b_base + kk[:, None].to(tl.int64) * BK,
            km[:, None] & nm[None, :],
            other=0.0,
        )
        acc = tl.dot(a, b, acc, allow_tf32=False)
    p_off = (
        (sk.to(tl.int64) * tl.num_programs(2) // SPLIT_K + batch) * M * N
        + m[:, None].to(tl.int64) * N
        + n[None, :]
    )
    tl.store(P + p_off, acc, mm[:, None] & nm[None, :])


@triton.jit
def _bmm_splitk_reduce(
    P,
    C,
    STRIDE_S,
    TOTAL,
    SPLIT_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < TOTAL
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in tl.static_range(SPLIT_K):
        acc += tl.load(P + s * STRIDE_S + offs, mask=mask, other=0.0)
    tl.store(C + offs, acc, mask=mask)


@triton.jit
def _small_bmm(
    A,
    B,
    C,
    TOTAL,
    M,
    N,
    K,
    AS,
    AM,
    AK,
    BS,
    BK,
    BN,
    CS,
    CM,
    CN,
    BLOCK: tl.constexpr,
    REDUCE: tl.constexpr,
    KW: tl.constexpr,
    BK_CONTIG: tl.constexpr,
    K_STATIC: tl.constexpr,
):
    out = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    batch = (out // (M * N)).to(tl.int64)
    row = out // N % M
    col = out % N
    valid = out < TOTAL
    ap = batch * AS + row.to(tl.int64) * AM
    bp = batch * BS + col.to(tl.int64) * BN
    if REDUCE:
        k = tl.arange(0, KW)
        if BK_CONTIG:
            a = tl.load(
                A + ap[:, None] + k[None, :] * AK,
                valid[:, None] & (k[None, :] < K),
                other=0,
            )
            b = tl.load(
                B + bp[:, None] + k[None, :] * BK,
                valid[:, None] & (k[None, :] < K),
                other=0,
            )
            if A.dtype.element_ty != tl.float64:
                a, b = a.to(tl.float32), b.to(tl.float32)
            value = tl.sum(a * b, 1)
        else:
            a = tl.load(
                A + ap[None, :] + k[:, None] * AK,
                valid[None, :] & (k[:, None] < K),
                other=0,
            )
            b = tl.load(
                B + bp[None, :] + k[:, None] * BK,
                valid[None, :] & (k[:, None] < K),
                other=0,
            )
            if A.dtype.element_ty != tl.float64:
                a, b = a.to(tl.float32), b.to(tl.float32)
            value = tl.sum(a * b, 0)
    else:
        dtype: tl.constexpr = (
            tl.float64 if A.dtype.element_ty == tl.float64 else tl.float32
        )
        value = tl.full((BLOCK,), 0, dtype)
        for k in tl.static_range(K_STATIC):
            a = tl.load(A + ap + k * AK, valid, other=0).to(dtype)
            b = tl.load(B + bp + k * BK, valid, other=0).to(dtype)
            value = tl.fma(a, b, value)
    tl.store(
        C + batch * CS + row.to(tl.int64) * CM + col.to(tl.int64) * CN,
        value,
        valid,
    )


def _use_reduction(a, b):
    m, k = a.shape[1:]
    n = b.shape[2]
    return (
        a.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        and k <= 128
        and (
            m <= 9
            or n == 1
            or (k <= 16 and (a.dtype == torch.float64 or m * n <= 4096))
        )
    )


def _use_short_matrix(a, b):
    batch, m, k = a.shape
    n = b.shape[2]
    if a.dtype != torch.float32:
        return False
    return (
        (
            16 <= m <= 256
            and ((k <= 16 and 16 <= n <= 256) or (16 < k <= 128 and 16 <= n <= 32))
        )
        or (16 <= m <= 64 and 16 < k <= 32 and 32 < n <= 128)
        or (1 <= k <= 8 and 64 <= m <= 512 and 64 <= n <= 512)
        or (batch <= 4 and 64 <= m <= 512 and 16 <= n <= 64 and 128 < k <= 512)
    )


def _launch(a, b, out):
    batch, m, k = a.shape
    n = b.shape[2]
    total = batch * m * n
    if total:
        # Fast path 1: M=1 FP32 with unit-stride K (A) and unit-stride N (B)
        if (
            a.dtype == torch.float32
            and m == 1
            and 1 <= k <= 64
            and 1 <= n <= 64
            and a.stride(2) == 1
            and b.stride(2) == 1
            and out.is_contiguous()
        ):
            kw = max(16, triton.next_power_of_2(k))
            if n == 2 and b.stride(1) == 2 and k >= 8:
                if batch <= 64:
                    b_tile, warps = 1, 1
                elif batch <= 256:
                    b_tile, warps = 4, 1
                elif batch <= 4096:
                    b_tile, warps = 8, 2
                else:
                    b_tile, warps = 16, 4
                with torch_device_fn.device(a.device):
                    _single_row_bmm_n2[(triton.cdiv(batch, b_tile),)](
                        a,
                        b,
                        out,
                        batch,
                        k,
                        a.stride(0),
                        b.stride(0),
                        B_TILE=b_tile,
                        KW=kw,
                        num_warps=warps,
                        num_stages=1,
                    )
                return out
            if n >= 8:
                nc = max(16, triton.next_power_of_2(n))
                if nc >= 32:
                    if batch <= 1024 or k <= 16:
                        vec4 = (b.stride(0) % 4 == 0) and (b.stride(1) % 4 == 0)
                        with torch_device_fn.device(a.device):
                            _single_row_bmm_par[(batch,)](
                                a,
                                b,
                                out,
                                n,
                                k,
                                a.stride(0),
                                b.stride(0),
                                b.stride(1),
                                NC=nc,
                                KW=kw,
                                VEC4=vec4,
                                num_warps=1 if kw <= 16 else 2,
                                num_stages=1,
                            )
                        return out
                    k_unroll = 4 if k >= 8 else 1
                    with torch_device_fn.device(a.device):
                        _single_row_bmm_1b[(batch,)](
                            a,
                            b,
                            out,
                            n,
                            k,
                            a.stride(0),
                            b.stride(0),
                            b.stride(1),
                            NC=nc,
                            K_UNROLL=k_unroll,
                            num_warps=1,
                            num_stages=1,
                        )
                    return out
                bk_step = 8 if k > 16 else kw
                b_tile = 1 if batch <= 128 else (4 if batch <= 2048 else 8)
                warps = 1 if b_tile <= 4 else 2
                with torch_device_fn.device(a.device):
                    _single_row_bmm_stream[(triton.cdiv(batch, b_tile),)](
                        a,
                        b,
                        out,
                        batch,
                        n,
                        k,
                        a.stride(0),
                        b.stride(0),
                        b.stride(1),
                        B_TILE=b_tile,
                        NC=nc,
                        KW=kw,
                        BK_STEP=bk_step,
                        num_warps=warps,
                        num_stages=1,
                    )
                return out

        # Fast path 2: FP64 K=3 wide-N rows
        if (
            a.dtype == torch.float64
            and k == 3
            and m <= 32
            and n >= 128
            and out.is_contiguous()
        ):
            with torch_device_fn.device(a.device):
                _short_k_rows[(triton.cdiv(n, 128), batch)](
                    a,
                    b,
                    out,
                    m,
                    n,
                    k,
                    *a.stride(),
                    *b.stride(),
                    128,
                    num_warps=1,
                    num_stages=1,
                )
            return out

        # Fast path 3: Short-K or small-batch FP32 MMAC tiled BMM
        if _use_short_matrix(a, b) and out.is_contiguous():
            if batch <= 4 and k > 128:
                bm, bn_tile, bk_tile, split_k = 32, 32, 32, 4
                partial = torch.empty(
                    (split_k, batch, m, n), dtype=torch.float32, device=a.device
                )
                with torch_device_fn.device(a.device):
                    _bmm_splitk_mmac[
                        (triton.cdiv(m, bm), triton.cdiv(n, bn_tile), batch * split_k)
                    ](
                        a,
                        b,
                        partial,
                        m,
                        n,
                        k,
                        *a.stride(),
                        *b.stride(),
                        BM=bm,
                        BN_TILE=bn_tile,
                        BK_TILE=bk_tile,
                        SPLIT_K=split_k,
                        num_warps=4,
                        num_stages=2,
                        matrix_instr_nonkdim=16,
                        kpack=1,
                    )
                    _bmm_splitk_reduce[(triton.cdiv(total, 256),)](
                        partial,
                        out,
                        total,
                        total,
                        SPLIT_K=split_k,
                        BLOCK=256,
                        num_warps=4,
                    )
                return out
            if k <= 16:
                bm, bn_tile, bk_tile = 32, 32, 16
                single_k = True
                warps, stages = 2, 1
            elif k <= 32 and m <= 64 and 32 < n <= 128:
                bm, bn_tile, bk_tile = 16, 32, 32
                single_k = True
                warps, stages = 1, 1
            elif n <= 16:
                if batch <= 8:
                    bm, bn_tile, bk_tile = 16, 16, 64
                    warps, stages = 2, 1
                else:
                    bm, bn_tile, bk_tile = 32, 16, 32
                    warps, stages = 2, 2
                single_k = False
            else:
                bm, bn_tile, bk_tile = 32, 32, 32
                single_k = False
                warps, stages = 4, 2
            with torch_device_fn.device(a.device):
                _short_k_matrix_mmac[
                    (triton.cdiv(m, bm), triton.cdiv(n, bn_tile), batch)
                ](
                    a,
                    b,
                    out,
                    m,
                    n,
                    k,
                    *a.stride(),
                    *b.stride(),
                    BM=bm,
                    BN_TILE=bn_tile,
                    BK_TILE=bk_tile,
                    SINGLE_K=single_k,
                    num_warps=warps,
                    num_stages=stages,
                    matrix_instr_nonkdim=16,
                    kpack=1,
                )
            return out

        # Fast path 4: General small reduction
        reduce = k >= 16
        if reduce:
            block = 64
            warps = 2 if total <= 4096 else 4
        else:
            if total <= 2048:
                block, warps = 64, 1
            elif total <= 16384:
                block, warps = 128, 2
            elif a.dtype == torch.float64 and k <= 3 and total >= 262144:
                block, warps = 512, 4
            else:
                block, warps = 256, 4
        with torch_device_fn.device(a.device):
            _small_bmm[(triton.cdiv(total, block),)](
                a,
                b,
                out,
                total,
                m,
                n,
                k,
                *a.stride(),
                *b.stride(),
                *out.stride(),
                BLOCK=block,
                REDUCE=reduce,
                KW=triton.next_power_of_2(k) if reduce else 1,
                BK_CONTIG=b.stride(1) == 1,
                K_STATIC=0 if reduce else k,
                num_warps=warps,
                num_stages=1,
            )
    return out


def _shared_rhs_mm(a, b):
    batch, m, k = a.shape
    n = b.shape[2]
    if (
        a.dtype != torch.float32
        or not 2 <= m <= 9
        or batch < 256
        or min(k, n) < 16
        or b.stride() != (0, 1, k)
        or a.is_neg()
        or b.is_neg()
        or a._is_zerotensor()
        or b._is_zerotensor()
    ):
        return None
    batch_stride, row_stride, k_stride = a.stride()
    rows_collapsible = (
        k_stride == 1 and batch_stride >= k and row_stride == batch * batch_stride
    )
    batch_contiguous = (
        batch_stride == 1 and k_stride == batch and row_stride == k * batch
    )
    if batch_stride != 0 and not (rows_collapsible or batch_contiguous):
        return None
    with torch_device_fn.device(a.device):
        if get_hygon_arch(a.device) != "gfx938":
            return None
        rhs = b.select(0, 0)
        if batch_stride == 0:
            result = mm(a.select(0, 0), rhs).expand(batch, m, n)
        else:
            # ATen linear broadcasts W.T across the batch for these inputs.
            # Put adjacent rows in a single GEMM tile, then restore BMM order.
            lhs = a.transpose(0, 1)
            if batch_contiguous:
                lhs = clone(lhs, memory_format=torch.contiguous_format)
            result = mm(lhs.view(m * batch, k), rhs).view(m, batch, n).transpose(0, 1)
        return clone(result, memory_format=torch.contiguous_format)


def _single_batch_mm(a, b):
    """Forward batch==1 FP32/BF16 BMM to 2D mm on gfx938 (avoids slow 3D bmm fallback for 3D linear)."""
    if (
        a.shape[0] != 1
        or a.dtype not in (torch.float32, torch.bfloat16)
        or a.dtype != b.dtype
        or a.device != b.device
        or a.shape[1] < 2
        or a.shape[2] < 16
        or b.shape[2] < 16
        or a.is_neg()
        or b.is_neg()
        or a._is_zerotensor()
        or b._is_zerotensor()
    ):
        return None
    with torch_device_fn.device(a.device):
        if get_hygon_arch(a.device) != "gfx938":
            return None
        return mm(a.squeeze(0), b.squeeze(0)).unsqueeze(0)


def _bmm_specialized_forward(a, b):
    result = _shared_rhs_mm(a, b)
    if result is not None:
        return result
    result = _single_batch_mm(a, b)
    if result is not None:
        return result
    if a.dtype == torch.float32:
        if sfno_fp32.matches_real(a, b):
            return sfno_fp32.real_bmm(a, b)
        if sfno_tiled.matches_real(a, b):
            return sfno_tiled.real_bmm(a, b)
        if sfno.matches_real(a, b):
            return sfno.real_bmm(a, b)
    if a.dtype == torch.complex64:
        if sfno.matches_complex(a, b):
            arch = sfno_tiled.target_arch(a)
            if arch == "gfx938" and a.storage_offset() == b.storage_offset() == 0:
                return sfno_tiled.complex_bmm(a, b, bk=16)
            if arch == "gfx936":
                return sfno_tiled.complex_bmm(a, b)
            return sfno.complex_bmm(a, b)
        if sfno.matches_complex_pack_b(a, b):
            return sfno_tiled.complex_bmm_pack_b(a, b, bk=16)
    if a.dtype in (torch.float32, torch.complex64):
        out = sfno.extension_bmm(a, b)
        if out is not None:
            return out
    if _use_reduction(a, b) or _use_short_matrix(a, b):
        assert (
            a.shape[0] == b.shape[0] and a.shape[2] == b.shape[1]
        ), "Incompatible dimensions"
        out = torch.empty(
            (a.shape[0], a.shape[1], b.shape[2]), device=a.device, dtype=a.dtype
        )
        return _launch(a, b, out)
    result = try_strided_fp32_bmm(a, b)
    if result is not None:
        return result
    return _upstream_bmm(a, b)


class _SpecializedBmmFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        ctx.save_for_backward(a, b)
        return _bmm_specialized_forward(a, b)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        a, b = ctx.saved_tensors
        grad_a = (
            _bmm_specialized_forward(grad, b.transpose(-1, -2))
            if ctx.needs_input_grad[0]
            else None
        )
        grad_b = (
            _bmm_specialized_forward(a.transpose(-1, -2), grad)
            if ctx.needs_input_grad[1]
            else None
        )
        return grad_a, grad_b


def bmm(a, b):
    _validate_inputs(a, b)
    if (
        torch.is_grad_enabled()
        and (a.requires_grad or b.requires_grad)
        and not a.is_complex()
    ):
        return _SpecializedBmmFunction.apply(a, b)
    return _bmm_specialized_forward(a, b)


def bmm_out(a, b, out):
    _validate_inputs(a, b)
    if (
        out.dtype != a.dtype
        or out.device != a.device
        or tuple(out.shape) != (a.shape[0], a.shape[1], b.shape[2])
        or any(torch._C._overlaps(out, value) for value in (a, b))
        or (torch.is_grad_enabled() and any(t.requires_grad for t in (a, b, out)))
    ):
        return _upstream_bmm_out(a, b, out)
    if not (_use_reduction(a, b) or (_use_short_matrix(a, b) and out.is_contiguous())):
        return _upstream_bmm_out(a, b, out)
    assert out.shape == (
        a.shape[0],
        a.shape[1],
        b.shape[2],
    ), "Incompatible output shape"
    assert (
        a.shape[0] == b.shape[0] and a.shape[2] == b.shape[1]
    ), "Incompatible dimensions"
    return _launch(a, b, out)
