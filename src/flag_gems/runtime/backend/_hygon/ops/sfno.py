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

"""Hygon BMM kernels for the measured real and complex SFNO layouts."""

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from .sfno_tiled import target_arch

def is_small_real(batch, m, n, k):
    """Tiny real SFNO shapes where single-kernel small_bmm matches tiled launch floor."""
    return (
        batch >= 1
        and 1 <= m <= 16
        and 1 <= n <= 16
        and 1 <= k <= 16
        and batch * m * n * k <= 65536
    )


def is_small_complex(batch, m, n, k):
    """Small complex64 SFNO shapes where 1-kernel small_bmm beats 2-kernel pack+tiled.

    Empirically verified on gfx938 (BW1101): small_bmm wins up to (16, 64, 16, 64)
    (1.05M ops, 72.9 us vs 87.1 us), crossing over below (30, 64, 30, 64) (3.69M ops).
    """
    return (
        batch >= 1
        and 1 <= m <= 64
        and 1 <= n <= 64
        and 1 <= k <= 64
        and m * n <= 4096
        and batch * m * n * k <= 2_000_000
    )


def extension_bmm(a, b):
    """Try a measured gfx938 small SFNO contraction after BMM input validation."""
    batch, m, k = a.shape
    n = b.shape[2]
    if a.dtype == torch.float32:
        if not is_small_real(batch, m, n, k):
            return None
        a_stride, b_stride = (k, batch * k, 1), (n * k, 1, k)
    elif a.dtype == torch.complex64:
        if not is_small_complex(batch, m, n, k):
            return None
        a_stride, b_stride = (1, batch, m * batch), (n, batch * n, 1)
    else:
        return None

    if (
        b.shape[:2] != (batch, k)
        or a.stride() != a_stride
        or b.stride() != b_stride
        or a.storage_offset() != 0
        or b.storage_offset() != 0
        or a.is_conj()
        or b.is_conj()
        or a.is_neg()
        or b.is_neg()
        or (torch.is_grad_enabled() and (a.requires_grad or b.requires_grad))
        or target_arch(a) != "gfx938"
    ):
        return None
    return _launch_small_bmm(a, b)


@triton.jit
def _sfno_small_bmm_kernel(
    A,
    B,
    C,
    BATCH: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    RK: tl.constexpr,
    COMPLEX: tl.constexpr,
):
    batch = tl.program_id(1)
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = index // N
    col = index % N
    k = tl.arange(0, RK)
    valid = (index[:, None] < M * N) & (k[None, :] < K)
    if COMPLEX:
        ap = A + 2 * (batch + row[:, None] * BATCH + k[None, :] * M * BATCH)
        bp = B + 2 * (batch * N + k[None, :] * BATCH * N + col[:, None])
        ar = tl.load(ap, valid, other=0.0)
        ai = tl.load(ap + 1, valid, other=0.0)
        br = tl.load(bp, valid, other=0.0)
        bi = tl.load(bp + 1, valid, other=0.0)
        real = tl.sum(ar * br, 1) - tl.sum(ai * bi, 1)
        imag = tl.sum(ar * bi, 1) + tl.sum(ai * br, 1)
        cp = C + 2 * (batch * M * N + index)
        tl.store(cp, real, index < M * N)
        tl.store(cp + 1, imag, index < M * N)
    else:
        ap = A + (row[:, None] * BATCH + batch) * K + k[None, :]
        bp = B + (batch * N + col[:, None]) * K + k[None, :]
        a = tl.load(ap, valid, other=0.0)
        b = tl.load(bp, valid, other=0.0)
        tl.store(C + batch * M * N + index, tl.sum(a * b, 1), index < M * N)


def _launch_small_bmm(a, b):
    batch, m, k = a.shape
    n = b.shape[2]
    block = 4
    out = torch.empty((batch, m, n), dtype=a.dtype, device=a.device)
    complex_input = a.dtype == torch.complex64
    if complex_input:
        inputs = (
            torch.view_as_real(a),  # allow-torch-compute
            torch.view_as_real(b),  # allow-torch-compute
            torch.view_as_real(out),  # allow-torch-compute
        )
    else:
        inputs = (a, b, out)
    with torch_device_fn.device(a.device):
        _sfno_small_bmm_kernel[(triton.cdiv(m * n, block), batch)](
            *inputs,
            batch,
            m,
            n,
            k,
            block,
            triton.next_power_of_2(k),
            complex_input,
            num_warps=1,
            num_stages=1,
        )
    return out


def matches_real(a, b, out=None):
    """Return whether ``a @ b`` is one of the SFNO real spectral layouts."""
    if (
        a.ndim != 3
        or b.ndim != 3
        or a.dtype != torch.float32
        or b.dtype != a.dtype
        or a.device != b.device
        or (torch.is_grad_enabled() and (a.requires_grad or b.requires_grad))
    ):
        return False
    batch, m, k = a.shape
    n = b.shape[2]
    return (
        batch == 240
        and m == 384
        and (n, k) == (240, 240)
        and b.shape[:2] == (batch, k)
        and a.stride() == (k, batch * k, 1)
        and b.stride() == (n * k, 1, k)
        and (out is None or out.is_contiguous())
        and not (a.is_conj() or b.is_conj() or a.is_neg() or b.is_neg())
    )


def matches_complex(a, b):
    """Return whether the SFNO complex contraction can use the fused path."""
    if (
        a.ndim != 3
        or b.ndim != 3
        or a.dtype != torch.complex64
        or b.dtype != a.dtype
        or a.device != b.device
        or a.is_conj()
        or b.is_conj()
        or a.is_neg()
        or b.is_neg()
        or (torch.is_grad_enabled() and (a.requires_grad or b.requires_grad))
    ):
        return False
    batch, m, k = a.shape
    n = b.shape[2]
    if (
        batch < 1
        or m < 1
        or n < 1
        or k < 1
        or b.shape[:2] != (batch, k)
        or a.stride() != (1, batch, m * batch)
        or b.stride(2) != 1
        or b.stride(0) < 0
        or b.stride(1) < 0
    ):
        return False
    arch = target_arch(a)
    if arch == "gfx938":
        # Covers both B=1 SFNO b.stride==(n, batch*n, 1) and B>=2 contiguous
        # b.stride==(k*n, n, 1) emitted by ATen einsum when flattening (B, W)->N.
        return (
            a.storage_offset() == 0
            and b.storage_offset() == 0
            and not is_small_complex(batch, m, n, k)
        )
    return (
        (batch, m, n, k) == (240, 384, 240, 384)
        and b.stride() == (n, batch * n, 1)
    )


def matches_complex_pack_b(a, b):
    """Return whether complex64 A @ B matches multi-batch SFNO swapped layout.

    When B >= 2 in FourCastNet-SFNO SpectralConv, ATen einsum swaps operand
    order to A=(X, B*W, C_in) with stride (..., K, 1) and B=(X, C_in, C_out)
    with stride (1, C_out*X, X).
    """
    if (
        a.ndim != 3
        or b.ndim != 3
        or a.dtype != torch.complex64
        or b.dtype != a.dtype
        or a.device != b.device
        or a.is_conj()
        or b.is_conj()
        or a.is_neg()
        or b.is_neg()
        or (torch.is_grad_enabled() and (a.requires_grad or b.requires_grad))
    ):
        return False
    batch, m, k = a.shape
    n = b.shape[2]
    if (
        batch < 1
        or m < 1
        or n < 1
        or k < 1
        or b.shape[:2] != (batch, k)
        or a.stride(2) != 1
        or a.stride(0) < 0
        or a.stride(1) < 0
        or b.stride() != (1, n * batch, batch)
        or a.storage_offset() != 0
        or b.storage_offset() != 0
        or is_small_complex(batch, m, n, k)
    ):
        return False
    return target_arch(a) == "gfx938"


@libentry()
@triton.jit
def _sfno_real_bmm_kernel(
    A,
    B,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_ab: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_bb: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_cb: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
    TM: tl.constexpr,
    TN: tl.constexpr,
    TK: tl.constexpr,
    VEC_K4: tl.constexpr = False,
    STORE_CS: tl.constexpr = False,
):
    batch = tl.program_id(1)
    tile = tl.program_id(0)
    grid_n: tl.constexpr = tl.cdiv(N, TN)
    rm = tile // grid_n * TM + tl.arange(0, TM)
    rn = tile % grid_n * TN + tl.arange(0, TN)
    rk = tl.arange(0, TK)
    if VEC_K4:
        rk = tl.max_contiguous(tl.multiple_of(rk, 4), TK)
    acc = tl.zeros((TM, TN), dtype=tl.float32)
    mask_m = rm[:, None] < M
    mask_n = rn[:, None] < N
    full_k: tl.constexpr = K // TK
    for step in range(0, full_k):
        kk = step * TK + rk
        pa = A + batch * stride_ab + rm[:, None] * stride_am + kk[None, :] * stride_ak
        # B is physically [N, K], so load [N, K] and transpose for dot.
        pb = B + batch * stride_bb + rn[:, None] * stride_bn + kk[None, :] * stride_bk
        a = tl.load(pa, mask_m, other=0.0)
        b = tl.load(pb, mask_n, other=0.0)
        acc = tl.dot(a, tl.trans(b), acc, input_precision="ieee")
    if K % TK:
        kk = full_k * TK + rk
        pa = A + batch * stride_ab + rm[:, None] * stride_am + kk[None, :] * stride_ak
        pb = B + batch * stride_bb + rn[:, None] * stride_bn + kk[None, :] * stride_bk
        ma = mask_m & (kk[None, :] < K)
        mb = mask_n & (kk[None, :] < K)
        a = tl.load(pa, ma, other=0.0)
        b = tl.load(pb, mb, other=0.0)
        acc = tl.dot(a, tl.trans(b), acc, input_precision="ieee")

    pc = C + batch * stride_cb + rm[:, None] * stride_cm + rn[None, :] * stride_cn
    if STORE_CS:
        tl.store(pc, acc, (rm[:, None] < M) & (rn[None, :] < N), cache_modifier=".cs")
    else:
        tl.store(pc, acc, (rm[:, None] < M) & (rn[None, :] < N))


def real_bmm(
    a,
    b,
    *,
    config=(64, 64, 64, 4, 1),
    allow_flush_denorm=True,
    stream_out=False,
):
    batch, m, k = a.shape
    n = b.shape[2]
    out = torch.empty((batch, m, n), dtype=a.dtype, device=a.device)
    tm, tn, tk, warps, stages = config
    extra_kw = {}
    if stream_out:
        extra_kw["matrix_instr_nonkdim"] = 16
        extra_kw["kpack"] = 1
    with torch_device_fn.device(a.device):
        _sfno_real_bmm_kernel[(triton.cdiv(m, tm) * triton.cdiv(n, tn), batch)](
            a,
            b,
            out,
            m,
            n,
            k,
            a.stride(0),
            a.stride(1),
            a.stride(2),
            b.stride(0),
            b.stride(1),
            b.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            tm,
            tn,
            tk,
            VEC_K4=stream_out and (k % 4 == 0),
            STORE_CS=stream_out,
            num_warps=warps,
            num_stages=stages,
            allow_flush_denorm=allow_flush_denorm,
            enable_fp_fusion=True,
            **extra_kw,
        )
    return out


@libentry()
@triton.jit
def _sfno_complex_bmm_kernel(
    A,
    B,
    C,
    BATCH: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    TM: tl.constexpr,
    TN: tl.constexpr,
    TK: tl.constexpr,
):
    batch = tl.program_id(1)
    tile = tl.program_id(0)
    grid_n: tl.constexpr = tl.cdiv(N, TN)
    rm = tile // grid_n * TM + tl.arange(0, TM)
    rn = tile % grid_n * TN + tl.arange(0, TN)
    rk = tl.arange(0, TK)
    real = tl.zeros((TM, TN), dtype=tl.float32)
    imag = tl.zeros((TM, TN), dtype=tl.float32)

    for k0 in range(0, tl.cdiv(K, TK) * TK, TK):
        kk = k0 + rk
        pa = A + 2 * (batch + rm[:, None] * BATCH + kk[None, :] * M * BATCH)
        pb = B + 2 * (batch * N + kk[:, None] * (BATCH * N) + rn[None, :])
        ma = (rm[:, None] < M) & (kk[None, :] < K)
        mb = (kk[:, None] < K) & (rn[None, :] < N)
        ar = tl.load(pa, ma, other=0.0)
        ai = tl.load(pa + 1, ma, other=0.0)
        br = tl.load(pb, mb, other=0.0)
        bi = tl.load(pb + 1, mb, other=0.0)
        real = tl.dot(ar, br, real, input_precision="ieee")
        real = tl.dot(-ai, bi, real, input_precision="ieee")
        imag = tl.dot(ar, bi, imag, input_precision="ieee")
        imag = tl.dot(ai, br, imag, input_precision="ieee")

    pc = C + 2 * ((batch * M + rm[:, None]) * N + rn[None, :])
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    tl.store(pc, real, mask)
    tl.store(pc + 1, imag, mask)


def complex_bmm(a, b):
    batch, m, k = a.shape
    n = b.shape[2]
    out = torch.empty((batch, m, n, 2), dtype=torch.float32, device=a.device)
    tm, tn, tk = 32, 64, 16
    with torch_device_fn.device(a.device):
        _sfno_complex_bmm_kernel[(triton.cdiv(m, tm) * triton.cdiv(n, tn), batch)](
            torch.view_as_real(a),  # allow-torch-compute
            torch.view_as_real(b),  # allow-torch-compute
            out,
            batch,
            m,
            n,
            k,
            tm,
            tn,
            tk,
            num_warps=4,
            num_stages=1,
            enable_fp_fusion=True,
        )
    return torch.view_as_complex(out)  # allow-torch-compute
