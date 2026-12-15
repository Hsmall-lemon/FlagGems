# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

from ...arch import get_hygon_arch


@triton.jit
def _strided_fp32_bmm_kernel(
    A,
    B,
    Out,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    A_BATCH: tl.constexpr,
    A_ROW: tl.constexpr,
    B_BATCH: tl.constexpr,
    B_ROW: tl.constexpr,
    B_COL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    CACHE_A: tl.constexpr,
):
    batch = tl.program_id(1)
    pid = tl.program_id(0)
    tiles_n: tl.constexpr = N // BLOCK_N
    rows = pid // tiles_n * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid % tiles_n * BLOCK_N + tl.arange(0, BLOCK_N)
    reduction = tl.arange(0, BLOCK_K)

    a = A + batch * A_BATCH + rows[:, None] * A_ROW + reduction[None, :]
    if B_COL == 1:
        b = B + batch * B_BATCH + reduction[:, None] * B_ROW + cols[None, :]
    else:
        # Read the physically contiguous reduction axis before transposing.
        b = B + batch * B_BATCH + cols[:, None] * B_COL + reduction[None, :]
    acc = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)
    for step in tl.range(K // BLOCK_K, num_stages=1):
        lhs = tl.load(a + step * BLOCK_K, cache_modifier=CACHE_A)
        if B_COL == 1:
            rhs = tl.load(b + step * BLOCK_K * B_ROW)
        else:
            rhs = tl.trans(tl.load(b + step * BLOCK_K))
        acc = tl.dot(lhs, rhs, acc, input_precision="ieee")

    tl.store(Out + batch * M * N + rows[:, None] * N + cols[None, :], acc)


def _supports_layout(a, b, m, n, k):
    if a.stride(2) != 1 or a.stride(1) < k:
        return False
    row_major = b.stride(2) == 1 and b.stride(1) >= n
    col_major = b.stride(1) == 1 and b.stride(2) >= k
    if not (row_major or col_major):
        return False
    # Offsets in the kernel use signed 32-bit arithmetic relative to data_ptr().
    for tensor in (a, b):
        if (
            sum(
                (dim - 1) * stride for dim, stride in zip(tensor.shape, tensor.stride())
            )
            >= 2**31
        ):
            return False
    return True


def try_strided_fp32_bmm(a, b):
    if a.dtype != torch.float32 or b.dtype != torch.float32:
        return None
    batch, m, k = a.shape
    n = b.shape[2]
    if m != 512 or (k, n) not in ((512, 64), (64, 512)) or not 16 <= batch <= 256:
        return None
    if torch.is_grad_enabled() and (a.requires_grad or b.requires_grad):
        return None
    if a.is_neg() or b.is_neg() or not _supports_layout(a, b, m, n, k):
        return None
    with torch_device_fn.device(a.device):
        if get_hygon_arch(a.device) != "gfx938":
            return None
        cache_a = ""
        if k == 512:
            bm, bn, bk = 64, 64, 64 if batch <= 32 else 32
            if batch <= 32:
                cache_a = ".cg"
        else:
            bm, bn, bk = (128, 64, 16) if batch <= 32 else (64, 128, 16)
        out = torch.empty((batch, m, n), dtype=a.dtype, device=a.device)
        _strided_fp32_bmm_kernel[(m // bm * (n // bn), batch)](
            a,
            b,
            out,
            m,
            n,
            k,
            a.stride(0),
            a.stride(1),
            *b.stride(),
            bm,
            bn,
            bk,
            cache_a,
            num_warps=4,
            num_stages=1,
        )
    return out
