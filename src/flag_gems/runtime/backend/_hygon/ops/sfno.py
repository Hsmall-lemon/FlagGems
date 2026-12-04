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

"""Narrow Hygon BMM paths for the SFNO einsum layouts.

The SFNO einsums lower to BMM with a fixed spectral layout: the reduction
dimension is contiguous in both operands, while the right operand is stored
as ``[N, K]`` (column-major from the logical BMM view).  The generic BMM
kernel supports this layout, but its one-program-per-output-element fallback
does not reuse a full tile.  These kernels are deliberately guarded by exact
shape/stride checks and leave all other BMMs on the existing implementation.
"""

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry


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
    return (
        (batch, m, n, k) == (240, 384, 240, 384)
        and b.shape[:2] == (batch, k)
        and a.stride() == (1, batch, m * batch)
        and b.stride() == (n, batch * n, 1)
    )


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
):
    batch = tl.program_id(1)
    tile = tl.program_id(0)
    grid_n: tl.constexpr = tl.cdiv(N, TN)
    rm = tile // grid_n * TM + tl.arange(0, TM)
    rn = tile % grid_n * TN + tl.arange(0, TN)
    rk = tl.arange(0, TK)
    acc = tl.zeros((TM, TN), dtype=tl.float32)

    for k0 in range(0, tl.cdiv(K, TK) * TK, TK):
        kk = k0 + rk
        pa = A + batch * stride_ab + rm[:, None] * stride_am + kk[None, :] * stride_ak
        # B is physically [N, K], so load [N, K] and transpose for dot.
        pb = B + batch * stride_bb + rn[:, None] * stride_bn + kk[None, :] * stride_bk
        ma = (rm[:, None] < M) & (kk[None, :] < K)
        mb = (rn[:, None] < N) & (kk[None, :] < K)
        a = tl.load(pa, ma, other=0.0)
        b = tl.load(pb, mb, other=0.0)
        acc = tl.dot(a, tl.trans(b), acc, input_precision="ieee")

    pc = C + batch * stride_cb + rm[:, None] * stride_cm + rn[None, :] * stride_cn
    tl.store(pc, acc, (rm[:, None] < M) & (rn[None, :] < N))


def real_bmm(a, b):
    batch, m, k = a.shape
    n = b.shape[2]
    out = torch.empty((batch, m, n), dtype=a.dtype, device=a.device)
    tm, tn, tk = 64, 64, 64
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
            num_warps=4,
            num_stages=1,
            allow_flush_denorm=True,
            enable_fp_fusion=True,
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
