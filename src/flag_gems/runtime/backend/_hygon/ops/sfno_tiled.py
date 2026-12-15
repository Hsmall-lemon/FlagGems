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
        return triton.runtime.driver.active.get_current_target().arch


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
):
    # Original (K*M, X) of interleaved complex values. Transpose into two
    # planes of (X, K*M), with a contiguous M for the consuming dot tile.
    p = (tl.program_id(0) * TP + tl.arange(0, TP))[:, None]
    x = (tl.program_id(1) * TX + tl.arange(0, TX))[None, :]
    bits = tl.load(A.to(tl.pointer_type(tl.uint64)) + p * X + x, x < X, other=0)
    ar, ai = _complex_parts(bits)
    off = x * (K * M) + p
    tl.store(AP + off, ar, x < X)
    tl.store(AP + off + X * K * M, ai, x < X)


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
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    x = tl.program_id(1)
    tile = tl.program_id(0)
    tiles_n: tl.constexpr = tl.cdiv(N, BN)
    m = tile // tiles_n * BM + tl.arange(0, BM)
    n = tile % tiles_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    # Both M and K are exact multiples of the selected tiles. B already has
    # contiguous N, so leave it interleaved and avoid a second pack.
    mask_n = n[None, :] < N if N % BN else None
    re = tl.zeros((BM, BN), tl.float32)
    im = tl.zeros((BM, BN), tl.float32)
    for step in range(K // BK):
        k = step * BK + rk
        ap = AP + (x * K + k[None, :]) * M + m[:, None]
        ar = tl.load(ap)
        ai = tl.load(ap + X * M * K)
        bp = B.to(tl.pointer_type(tl.uint64)) + (k[:, None] * X + x) * N + n[None, :]
        br, bi = _complex_parts(tl.load(bp, mask_n, other=0))
        re = tl.dot(ar, br, re, input_precision="ieee")
        re = tl.dot(-ai, bi, re, input_precision="ieee")
        im = tl.dot(ar, bi, im, input_precision="ieee")
        im = tl.dot(ai, br, im, input_precision="ieee")
    cp = C.to(tl.pointer_type(tl.uint64)) + (x * M + m[:, None]) * N + n[None, :]
    bits = re.to(tl.uint32, bitcast=True).to(tl.uint64) | (
        im.to(tl.uint32, bitcast=True).to(tl.uint64) << 32
    )
    tl.store(cp, bits, mask_n)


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


def complex_bmm(a, b, *, bk=32):
    x, m, k = a.shape
    n = b.shape[2]
    bm, bn = 64, 128
    ar = torch.view_as_real(a)  # allow-torch-compute
    br = torch.view_as_real(b)  # allow-torch-compute
    ap = torch.empty((2, x, k, m), device=a.device, dtype=torch.float32)
    out = torch.empty((x, m, n, 2), device=a.device, dtype=torch.float32)
    with torch_device_fn.device(a.device):
        _sfno_pack_complex_a[(triton.cdiv(k * m, 32), triton.cdiv(x, 32))](
            ar,
            ap,
            x,
            m,
            k,
            32,
            32,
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
            bm,
            bn,
            bk,
            num_warps=4,
            num_stages=1,
            matrix_instr_nonkdim=0,
            async_copy_use_single_buffer=False,
            enable_fp_fusion=True,
        )
    return torch.view_as_complex(out)  # allow-torch-compute
