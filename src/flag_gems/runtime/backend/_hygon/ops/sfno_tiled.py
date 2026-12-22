# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tiled full-precision BMM for the measured SFNO contraction layouts."""

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry


def target_arch(a):
    with torch_device_fn.device(a.device):
        arch = triton.runtime.driver.active.get_current_target().arch
    return str(arch).strip().split(":", 1)[0] if arch else ""


def use_tiled(a):
    return target_arch(a) == "gfx936"


def matches_real(a, b):
    if a.ndim != 3 or b.ndim != 3 or a.dtype != torch.float32 or b.dtype != a.dtype:
        return False
    batch, m, k = a.shape
    n = b.shape[2]
    # K=721 was slower than generic BMM in the layout/tiling sweep.
    return (
        (batch, m, k) == (240, 384, 240)
        and n in (240, 721)
        and b.shape[:2] == (batch, k)
        and a.stride() == (k, batch * k, 1)
        and b.stride() == (n * k, 1, k)
        and a.device == b.device
        and not (a.is_conj() or b.is_conj() or a.is_neg() or b.is_neg())
        and not (torch.is_grad_enabled() and (a.requires_grad or b.requires_grad))
        and use_tiled(a)
    )


@libentry()
@triton.jit
def _sfno_tiled_real_bmm_kernel(
    A,
    B,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BATCH: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    x = tl.program_id(1)
    tile = tl.program_id(0)
    tiles_n: tl.constexpr = tl.cdiv(N, BN)
    m = tile // tiles_n * BM + tl.arange(0, BM)
    n = tile % tiles_n * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    an = A + x * K + m[:, None] * (BATCH * K)
    bn = B + (x * N + n[None, :]) * K
    nm = n[None, :] < N if N % BN else None
    acc = tl.zeros((BM, BN), tl.float32)
    # M has no tail. Peel K=240's last 16 values so the main loop never
    # predicates the A load or the reduction axis of the B load.
    for step in tl.range(K // BK, loop_unroll_factor=1):
        kk = step * BK + k
        av = tl.load(an + kk[None, :])
        bv = tl.load(bn + kk[:, None], nm, other=0)
        acc = tl.dot(av, bv, acc, input_precision="ieee")
    if K % BK:
        kk = K // BK * BK + k
        av = tl.load(an + kk[None, :], kk[None, :] < K, other=0)
        bv = tl.load(bn + kk[:, None], (kk[:, None] < K) & (n[None, :] < N), other=0)
        acc = tl.dot(av, bv, acc, input_precision="ieee")
    tl.store(C + (x * M + m[:, None]) * N + n[None, :], acc, nm)


@triton.jit
def _complex_parts(v):
    # Reinterpret the two FP32 lanes, without converting or rounding them.
    return v.to(tl.uint32).to(tl.float32, bitcast=True), (v >> 32).to(tl.uint32).to(
        tl.float32, bitcast=True
    )


@libentry()
@triton.jit
def _sfno_pack_complex_a(
    A,
    AP,
    X: tl.constexpr,
    M: tl.constexpr,
    K: tl.constexpr,
    TP: tl.constexpr,
    TX: tl.constexpr,
    EVEN_PM: tl.constexpr = True,
    USE_INT64: tl.constexpr = False,
):
    # Original (K*M, X) of interleaved complex values. Transpose into two
    # planes of (X, K*M), with a contiguous M for the consuming dot tile.
    p = (tl.program_id(0) * TP + tl.arange(0, TP))[:, None]
    x = (tl.program_id(1) * TX + tl.arange(0, TX))[None, :]
    km: tl.constexpr = K * M
    mask = (x < X) if EVEN_PM else ((p < km) & (x < X))
    if USE_INT64:
        p64 = p.to(tl.int64)
        x64 = x.to(tl.int64)
        km64 = tl.full((), km, tl.int64)
        x_km64 = tl.full((), X * km, tl.int64)
        bits = tl.load(
            A.to(tl.pointer_type(tl.uint64)) + p64 * X + x64, mask, other=0
        )
        ar, ai = _complex_parts(bits)
        off = x64 * km64 + p64
        tl.store(AP + off, ar, mask)
        tl.store(AP + off + x_km64, ai, mask)
    else:
        bits = tl.load(A.to(tl.pointer_type(tl.uint64)) + p * X + x, mask, other=0)
        ar, ai = _complex_parts(bits)
        off = x * km + p
        tl.store(AP + off, ar, mask)
        tl.store(AP + off + X * km, ai, mask)


@libentry()
@triton.jit
def _sfno_tiled_complex_bmm_kernel(
    AP,
    B,
    C,
    X: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    B_BATCH_STRIDE,
    B_K_STRIDE,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    EVEN_M: tl.constexpr = True,
    EVEN_N: tl.constexpr = False,
    EVEN_K: tl.constexpr = True,
    USE_INT64: tl.constexpr = False,
):
    x = tl.program_id(1)
    tile = tl.program_id(0)
    tiles_n: tl.constexpr = tl.cdiv(N, BN)
    m = tile // tiles_n * BM + tl.arange(0, BM)
    n = tile % tiles_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    mask_m = None if EVEN_M else (m[:, None] < M)
    mask_n = None if EVEN_N else (n[None, :] < N)
    re = tl.zeros((BM, BN), tl.float32)
    im = tl.zeros((BM, BN), tl.float32)
    if USE_INT64:
        x64 = x.to(tl.int64)
        m64 = m.to(tl.int64)
        n64 = n.to(tl.int64)
        plane_stride = tl.full((), X * M * K, tl.int64)
        b_base = B.to(tl.pointer_type(tl.uint64)) + x64 * B_BATCH_STRIDE + n64[None, :]
    else:
        plane_stride = X * M * K
        b_base = B.to(tl.pointer_type(tl.uint64)) + x * B_BATCH_STRIDE + n[None, :]

    full_k: tl.constexpr = K // BK
    for step in range(full_k):
        k = step * BK + rk
        if USE_INT64:
            k64 = k.to(tl.int64)
            ap = AP + (x64 * K + k64[None, :]) * M + m64[:, None]
            bp = b_base + k64[:, None] * B_K_STRIDE
        else:
            ap = AP + (x * K + k[None, :]) * M + m[:, None]
            bp = b_base + k[:, None] * B_K_STRIDE
        ar = tl.load(ap) if EVEN_M else tl.load(ap, mask_m, other=0.0)
        ai = (
            tl.load(ap + plane_stride)
            if EVEN_M
            else tl.load(ap + plane_stride, mask_m, other=0.0)
        )
        br, bi = _complex_parts(
            tl.load(bp) if EVEN_N else tl.load(bp, mask_n, other=0)
        )
        re = tl.dot(ar, br, re, input_precision="ieee")
        re = tl.dot(-ai, bi, re, input_precision="ieee")
        im = tl.dot(ar, bi, im, input_precision="ieee")
        im = tl.dot(ai, br, im, input_precision="ieee")

    if not EVEN_K:
        k = full_k * BK + rk
        if USE_INT64:
            k64 = k.to(tl.int64)
            ap = AP + (x64 * K + k64[None, :]) * M + m64[:, None]
            bp = b_base + k64[:, None] * B_K_STRIDE
        else:
            ap = AP + (x * K + k[None, :]) * M + m[:, None]
            bp = b_base + k[:, None] * B_K_STRIDE
        ma = (k[None, :] < K) if EVEN_M else ((m[:, None] < M) & (k[None, :] < K))
        mb = (k[:, None] < K) if EVEN_N else ((k[:, None] < K) & (n[None, :] < N))
        ar = tl.load(ap, ma, other=0.0)
        ai = tl.load(ap + plane_stride, ma, other=0.0)
        br, bi = _complex_parts(tl.load(bp, mb, other=0))
        re = tl.dot(ar, br, re, input_precision="ieee")
        re = tl.dot(-ai, bi, re, input_precision="ieee")
        im = tl.dot(ar, bi, im, input_precision="ieee")
        im = tl.dot(ai, br, im, input_precision="ieee")

    if USE_INT64:
        cp = (
            C.to(tl.pointer_type(tl.uint64))
            + (x64 * M + m64[:, None]) * N
            + n64[None, :]
        )
    else:
        cp = C.to(tl.pointer_type(tl.uint64)) + (x * M + m[:, None]) * N + n[None, :]
    bits = re.to(tl.uint32, bitcast=True).to(tl.uint64) | (
        im.to(tl.uint32, bitcast=True).to(tl.uint64) << 32
    )
    if EVEN_M and EVEN_N:
        tl.store(cp, bits)
    elif EVEN_M:
        tl.store(cp, bits, n[None, :] < N)
    elif EVEN_N:
        tl.store(cp, bits, m[:, None] < M)
    else:
        tl.store(cp, bits, (m[:, None] < M) & (n[None, :] < N))


def real_bmm(a, b):
    x, m, k = a.shape
    n = b.shape[2]
    bm, bn, bk = 64, 64, 32
    out = torch.empty((x, m, n), device=a.device, dtype=a.dtype)
    with torch_device_fn.device(a.device):
        _sfno_tiled_real_bmm_kernel[(triton.cdiv(m, bm) * triton.cdiv(n, bn), x)](
            a,
            b,
            out,
            m,
            n,
            k,
            x,
            bm,
            bn,
            bk,
            num_warps=4,
            num_stages=1,
            matrix_instr_nonkdim=0,
            async_copy_use_single_buffer=False,
            enable_fp_fusion=True,
        )
    return out


def _select_complex_tile(x, m, n, bk):
    # Empirically tuned on gfx938 (BW1101) across 33 SFNO complex64 shapes:
    # - BN=128 wins when N>=96 with low tile waste and >=120 CTAs
    # - BN=64 wins for mid-size N (48..95) or high-waste N (e.g. N=180)
    # - 32x32 wins for low-batch or narrow-N contractions to saturate CUs
    if bk == 16:
        if (
            n >= 96
            and m >= 128
            and (n <= 128 or n >= 224 or n % 128 == 0 or n % 128 >= 96)
            and x * triton.cdiv(m, 64) * triton.cdiv(n, 128) >= 120
        ):
            return 64, 128
        if m >= 192 and n >= 48 and x * triton.cdiv(m, 64) * triton.cdiv(n, 64) >= 120:
            return 64, 64
        return 32, 32
    return 64, 128


def complex_bmm(a, b, *, bk=32):
    x, m, k = a.shape
    n = b.shape[2]
    bm, bn = _select_complex_tile(x, m, n, bk)
    sb0, sb1, _ = b.stride()
    ar = torch.view_as_real(a)  # allow-torch-compute
    br = torch.view_as_real(b)  # allow-torch-compute
    ap = torch.empty((2, x, k, m), device=a.device, dtype=torch.float32)
    out = torch.empty((x, m, n, 2), device=a.device, dtype=torch.float32)
    max_b_off = (x - 1) * sb0 + (k + bk) * sb1 + (n + bn)
    use_int64 = max(2 * x * m * k, max_b_off, x * m * n) >= (1 << 30)
    with torch_device_fn.device(a.device):
        _sfno_pack_complex_a[(triton.cdiv(k * m, 32), triton.cdiv(x, 32))](
            ar,
            ap,
            x,
            m,
            k,
            32,
            32,
            EVEN_PM=((k * m) % 32 == 0),
            USE_INT64=use_int64,
            num_warps=4,
        )
        _sfno_tiled_complex_bmm_kernel[(triton.cdiv(m, bm) * triton.cdiv(n, bn), x)](
            ap,
            br,
            out,
            x,
            m,
            n,
            k,
            sb0,
            sb1,
            bm,
            bn,
            bk,
            EVEN_M=(m % bm == 0),
            EVEN_N=(n % bn == 0),
            EVEN_K=(k % bk == 0),
            USE_INT64=use_int64,
            num_warps=4,
            num_stages=1,
            matrix_instr_nonkdim=0,
            async_copy_use_single_buffer=False,
            enable_fp_fusion=True,
        )
    return torch.view_as_complex(out)  # allow-torch-compute


@libentry()
@triton.jit
def _sfno_tiled_complex_bmm_pack_b_kernel(
    A,
    BP,
    C,
    X: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    A_BATCH_STRIDE,
    A_M_STRIDE,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    EVEN_M: tl.constexpr = True,
    EVEN_N: tl.constexpr = False,
    EVEN_K: tl.constexpr = True,
    USE_INT64: tl.constexpr = False,
):
    """Complex64 tiled BMM for unit-K-stride A and packed BP=(2, X, K, N).

    Handles multi-batch (B>=2) SFNO SpectralConv where ATen einsum swaps
    operands to A=(X, B*W, C_in) row-major and B=(X, C_in, C_out) stride=(1, C_out*X, X).
    """
    x = tl.program_id(1)
    tile = tl.program_id(0)
    tiles_n: tl.constexpr = tl.cdiv(N, BN)
    m = tile // tiles_n * BM + tl.arange(0, BM)
    n = tile % tiles_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    mask_m = None if EVEN_M else (m[:, None] < M)
    mask_n = None if EVEN_N else (n[None, :] < N)
    re = tl.zeros((BM, BN), tl.float32)
    im = tl.zeros((BM, BN), tl.float32)
    if USE_INT64:
        x64 = x.to(tl.int64)
        m64 = m.to(tl.int64)
        n64 = n.to(tl.int64)
        plane_stride = tl.full((), X * K * N, tl.int64)
        a_base = A.to(tl.pointer_type(tl.uint64)) + x64 * A_BATCH_STRIDE + m64[:, None] * A_M_STRIDE
    else:
        plane_stride = X * K * N
        a_base = A.to(tl.pointer_type(tl.uint64)) + x * A_BATCH_STRIDE + m[:, None] * A_M_STRIDE

    full_k: tl.constexpr = K // BK
    for step in range(full_k):
        k = step * BK + rk
        if USE_INT64:
            k64 = k.to(tl.int64)
            ap = a_base + k64[None, :]
            bp = BP + (x64 * K + k64[:, None]) * N + n64[None, :]
        else:
            ap = a_base + k[None, :]
            bp = BP + (x * K + k[:, None]) * N + n[None, :]
        ar, ai = _complex_parts(
            tl.load(ap) if EVEN_M else tl.load(ap, mask_m, other=0)
        )
        br = tl.load(bp) if EVEN_N else tl.load(bp, mask_n, other=0.0)
        bi = (
            tl.load(bp + plane_stride)
            if EVEN_N
            else tl.load(bp + plane_stride, mask_n, other=0.0)
        )
        re = tl.dot(ar, br, re, input_precision="ieee")
        re = tl.dot(-ai, bi, re, input_precision="ieee")
        im = tl.dot(ar, bi, im, input_precision="ieee")
        im = tl.dot(ai, br, im, input_precision="ieee")

    if not EVEN_K:
        k = full_k * BK + rk
        if USE_INT64:
            k64 = k.to(tl.int64)
            ap = a_base + k64[None, :]
            bp = BP + (x64 * K + k64[:, None]) * N + n64[None, :]
        else:
            ap = a_base + k[None, :]
            bp = BP + (x * K + k[:, None]) * N + n[None, :]
        ma = (k[None, :] < K) if EVEN_M else ((m[:, None] < M) & (k[None, :] < K))
        mb = (k[:, None] < K) if EVEN_N else ((k[:, None] < K) & (n[None, :] < N))
        ar, ai = _complex_parts(tl.load(ap, ma, other=0))
        br = tl.load(bp, mb, other=0.0)
        bi = tl.load(bp + plane_stride, mb, other=0.0)
        re = tl.dot(ar, br, re, input_precision="ieee")
        re = tl.dot(-ai, bi, re, input_precision="ieee")
        im = tl.dot(ar, bi, im, input_precision="ieee")
        im = tl.dot(ai, br, im, input_precision="ieee")

    if USE_INT64:
        cp = (
            C.to(tl.pointer_type(tl.uint64))
            + (x64 * M + m64[:, None]) * N
            + n64[None, :]
        )
    else:
        cp = C.to(tl.pointer_type(tl.uint64)) + (x * M + m[:, None]) * N + n[None, :]
    bits = re.to(tl.uint32, bitcast=True).to(tl.uint64) | (
        im.to(tl.uint32, bitcast=True).to(tl.uint64) << 32
    )
    if EVEN_M and EVEN_N:
        tl.store(cp, bits)
    elif EVEN_M:
        tl.store(cp, bits, n[None, :] < N)
    elif EVEN_N:
        tl.store(cp, bits, m[:, None] < M)
    else:
        tl.store(cp, bits, (m[:, None] < M) & (n[None, :] < N))


def complex_bmm_pack_b(a, b, *, bk=16):
    """Fused complex64 BMM when A has unit-stride K and B has stride (1, N*X, X)."""
    x, m, k = a.shape
    n = b.shape[2]
    bm, bn = _select_complex_tile(x, m, n, bk)
    sa0, sa1, _ = a.stride()
    ar = torch.view_as_real(a)  # allow-torch-compute
    # b.transpose(1, 2) has shape (x, n, k) and stride (1, x, n*x), matching
    # _sfno_pack_complex_a's physical (k*n, x) -> (2, x, k, n) layout directly.
    btr = torch.view_as_real(b.transpose(1, 2))  # allow-torch-compute
    bp = torch.empty((2, x, k, n), device=a.device, dtype=torch.float32)
    out = torch.empty((x, m, n, 2), device=a.device, dtype=torch.float32)
    max_a_off = (x - 1) * sa0 + (m + bm) * sa1 + (k + bk)
    use_int64 = max(2 * x * k * n, max_a_off, x * m * n) >= (1 << 30)
    with torch_device_fn.device(a.device):
        _sfno_pack_complex_a[(triton.cdiv(k * n, 32), triton.cdiv(x, 32))](
            btr,
            bp,
            x,
            n,
            k,
            32,
            32,
            EVEN_PM=((k * n) % 32 == 0),
            USE_INT64=use_int64,
            num_warps=4,
        )
        _sfno_tiled_complex_bmm_pack_b_kernel[
            (triton.cdiv(m, bm) * triton.cdiv(n, bn), x)
        ](
            ar,
            bp,
            out,
            x,
            m,
            n,
            k,
            sa0,
            sa1,
            bm,
            bn,
            bk,
            EVEN_M=(m % bm == 0),
            EVEN_N=(n % bn == 0),
            EVEN_K=(k % bk == 0),
            USE_INT64=use_int64,
            num_warps=4,
            num_stages=1,
            matrix_instr_nonkdim=0,
            async_copy_use_single_buffer=False,
            enable_fp_fusion=True,
        )
    return torch.view_as_complex(out)  # allow-torch-compute
