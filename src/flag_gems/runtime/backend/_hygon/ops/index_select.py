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
"""Hygon 1-pass coalesced index_select without dim_compress/permute copies."""

import math

import torch
import triton
import triton.language as tl

from flag_gems.ops.index_select import index_select as _generic_index_select
from flag_gems.runtime import torch_device_fn


@triton.jit
def _index_select_row_pow2_exact_kernel(
    INP,
    IDX,
    OUT,
    N,
    BLOCK_K: tl.constexpr,
    S: tl.constexpr,
):
    """Minimal 4-arg kernel for contiguous dim=0, K % BLOCK_K == 0, power-of-2 S."""
    pid_k = tl.program_id(0)
    k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    s_offs = tl.arange(0, S)
    tl.multiple_of(s_offs, 4)
    row = tl.load(IDX + k_offs).to(tl.int32)
    valid = (row >= 0) & (row < N)
    val = tl.load(INP + row[:, None] * S + s_offs[None, :], mask=valid[:, None], other=0)
    tl.store(OUT + k_offs[:, None] * S + s_offs[None, :], val)


@triton.jit
def _index_select_row_s3_tiny_kernel(
    INP,
    IDX,
    OUT,
    N,
    K,
    BLOCK_K: tl.constexpr,
):
    """Minimal 5-arg kernel for contiguous dim=0, S == 3, small K."""
    pid_k = tl.program_id(0)
    k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    kmask = k_offs < K
    row = tl.load(IDX + k_offs, mask=kmask, other=0).to(tl.int32)
    valid = kmask & (row >= 0) & (row < N)
    sb = row * 3
    db = k_offs * 3
    v0 = tl.load(INP + sb, mask=valid, other=0)
    v1 = tl.load(INP + sb + 1, mask=valid, other=0)
    v2 = tl.load(INP + sb + 2, mask=valid, other=0)
    tl.store(OUT + db, v0, mask=kmask)
    tl.store(OUT + db + 1, v1, mask=kmask)
    tl.store(OUT + db + 2, v2, mask=kmask)


@triton.jit
def _index_select_row_pow2_kernel(
    INP,
    IDX,
    OUT,
    N,
    K,
    n_full_k,
    in_p_stride,
    in_row_stride,
    out_p_stride,
    idx_stride,
    BLOCK_K: tl.constexpr,
    S: tl.constexpr,
    HAS_PREFIX: tl.constexpr,
    IDX_CONTIG: tl.constexpr,
    ROW_CONTIG: tl.constexpr,
    INT_DTYPE: tl.constexpr,
):
    """Peeled 1-pass coalesced row gather for power-of-2 suffix width S (no column mask)."""
    pid_k = tl.program_id(0).to(INT_DTYPE)
    k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(INT_DTYPE)
    s_offs = tl.arange(0, S).to(INT_DTYPE)
    tl.multiple_of(s_offs, 4)

    if HAS_PREFIX:
        pid_p = tl.program_id(1).to(INT_DTYPE)
        in_base = pid_p * in_p_stride
        out_base = pid_p * out_p_stride
    else:
        in_base = 0
        out_base = 0

    if pid_k < n_full_k:
        if IDX_CONTIG:
            row = tl.load(IDX + k_offs).to(INT_DTYPE)
        else:
            row = tl.load(IDX + k_offs * idx_stride).to(INT_DTYPE)
        valid = (row >= 0) & (row < N)
        row_off = row * S if ROW_CONTIG else row * in_row_stride
        val = tl.load(
            INP + in_base + row_off[:, None] + s_offs[None, :],
            mask=valid[:, None],
            other=0,
        )
        tl.store(OUT + out_base + k_offs[:, None] * S + s_offs[None, :], val)
    else:
        kmask = k_offs < K
        if IDX_CONTIG:
            row = tl.load(IDX + k_offs, mask=kmask, other=0).to(INT_DTYPE)
        else:
            row = tl.load(IDX + k_offs * idx_stride, mask=kmask, other=0).to(INT_DTYPE)
        valid = kmask & (row >= 0) & (row < N)
        row_off = row * S if ROW_CONTIG else row * in_row_stride
        val = tl.load(
            INP + in_base + row_off[:, None] + s_offs[None, :],
            mask=valid[:, None],
            other=0,
        )
        tl.store(
            OUT + out_base + k_offs[:, None] * S + s_offs[None, :],
            val,
            mask=kmask[:, None],
        )


@triton.jit
def _index_select_row_s3_kernel(
    INP,
    IDX,
    OUT,
    N,
    K,
    n_full_k,
    in_p_stride,
    in_row_stride,
    out_p_stride,
    idx_stride,
    BLOCK_K: tl.constexpr,
    HAS_PREFIX: tl.constexpr,
    IDX_CONTIG: tl.constexpr,
    ROW_CONTIG: tl.constexpr,
    PEEL: tl.constexpr,
    INT_DTYPE: tl.constexpr,
):
    """Unrolled 1-pass row gather for narrow suffix width S == 3 (1 idx load -> 3 scalar copies)."""
    pid_k = tl.program_id(0).to(INT_DTYPE)
    k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(INT_DTYPE)

    if HAS_PREFIX:
        pid_p = tl.program_id(1).to(INT_DTYPE)
        in_base = pid_p * in_p_stride
        out_base = pid_p * out_p_stride
    else:
        in_base = 0
        out_base = 0

    if PEEL and pid_k < n_full_k:
        if IDX_CONTIG:
            row = tl.load(IDX + k_offs).to(INT_DTYPE)
        else:
            row = tl.load(IDX + k_offs * idx_stride).to(INT_DTYPE)
        valid = (row >= 0) & (row < N)
        sb = in_base + (row * 3 if ROW_CONTIG else row * in_row_stride)
        db = out_base + k_offs * 3
        v0 = tl.load(INP + sb, mask=valid, other=0)
        v1 = tl.load(INP + sb + 1, mask=valid, other=0)
        v2 = tl.load(INP + sb + 2, mask=valid, other=0)
        tl.store(OUT + db, v0)
        tl.store(OUT + db + 1, v1)
        tl.store(OUT + db + 2, v2)
    else:
        kmask = k_offs < K
        if IDX_CONTIG:
            row = tl.load(IDX + k_offs, mask=kmask, other=0).to(INT_DTYPE)
        else:
            row = tl.load(IDX + k_offs * idx_stride, mask=kmask, other=0).to(INT_DTYPE)
        valid = kmask & (row >= 0) & (row < N)
        sb = in_base + (row * 3 if ROW_CONTIG else row * in_row_stride)
        db = out_base + k_offs * 3
        v0 = tl.load(INP + sb, mask=valid, other=0)
        v1 = tl.load(INP + sb + 1, mask=valid, other=0)
        v2 = tl.load(INP + sb + 2, mask=valid, other=0)
        tl.store(OUT + db, v0, mask=kmask)
        tl.store(OUT + db + 1, v1, mask=kmask)
        tl.store(OUT + db + 2, v2, mask=kmask)


@triton.jit
def _index_select_row_general_kernel(
    INP,
    IDX,
    OUT,
    N,
    K,
    S,
    in_p_stride,
    in_row_stride,
    out_p_stride,
    idx_stride,
    BLOCK_K: tl.constexpr,
    BLOCK_S: tl.constexpr,
    HAS_PREFIX: tl.constexpr,
    IDX_CONTIG: tl.constexpr,
    INT_DTYPE: tl.constexpr,
):
    """General 1-pass tiled row gather for arbitrary suffix width S > 1."""
    pid_k = tl.program_id(0).to(INT_DTYPE)
    pid_s = tl.program_id(1).to(INT_DTYPE)
    k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(INT_DTYPE)
    s_offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(INT_DTYPE)
    kmask = k_offs < K
    smask = s_offs < S

    if HAS_PREFIX:
        pid_p = tl.program_id(2).to(INT_DTYPE)
        in_base = pid_p * in_p_stride
        out_base = pid_p * out_p_stride
    else:
        in_base = 0
        out_base = 0

    if IDX_CONTIG:
        row = tl.load(IDX + k_offs, mask=kmask, other=0).to(INT_DTYPE)
    else:
        row = tl.load(IDX + k_offs * idx_stride, mask=kmask, other=0).to(INT_DTYPE)
    valid = (kmask & (row >= 0) & (row < N))[:, None] & smask[None, :]
    val = tl.load(
        INP + in_base + row[:, None] * in_row_stride + s_offs[None, :],
        mask=valid,
        other=0,
    )
    tl.store(
        OUT + out_base + k_offs[:, None] * S + s_offs[None, :],
        val,
        mask=kmask[:, None] & smask[None, :],
    )


@triton.jit
def _index_select_last_dim_kernel(
    INP,
    IDX,
    OUT,
    P,
    N,
    K,
    in_p_stride,
    in_c_stride,
    idx_stride,
    BLOCK_K: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    IDX_CONTIG: tl.constexpr,
    C_CONTIG: tl.constexpr,
    INT_DTYPE: tl.constexpr,
):
    """Peeled 1-pass last-dim gather (S == 1): loads idx once per CTA across ROWS_PER_CTA rows."""
    pid_k = tl.program_id(0).to(INT_DTYPE)
    pid_p = tl.program_id(1).to(INT_DTYPE)
    k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(INT_DTYPE)
    tl.multiple_of(k_offs, 8)
    full_k = (pid_k + 1) * BLOCK_K <= K
    p_base = pid_p * ROWS_PER_CTA

    if full_k:
        if IDX_CONTIG:
            col = tl.load(IDX + k_offs).to(INT_DTYPE)
        else:
            col = tl.load(IDX + k_offs * idx_stride).to(INT_DTYPE)
        cvalid = (col >= 0) & (col < N)
        col_off = col if C_CONTIG else col * in_c_stride
        if p_base + ROWS_PER_CTA <= P:
            for dp in tl.static_range(ROWS_PER_CTA):
                p = p_base + dp
                val = tl.load(INP + p * in_p_stride + col_off, mask=cvalid, other=0)
                tl.store(OUT + p * K + k_offs, val)
        else:
            for dp in tl.static_range(ROWS_PER_CTA):
                p = p_base + dp
                if p < P:
                    val = tl.load(INP + p * in_p_stride + col_off, mask=cvalid, other=0)
                    tl.store(OUT + p * K + k_offs, val)
    else:
        kmask = k_offs < K
        if IDX_CONTIG:
            col = tl.load(IDX + k_offs, mask=kmask, other=0).to(INT_DTYPE)
        else:
            col = tl.load(IDX + k_offs * idx_stride, mask=kmask, other=0).to(INT_DTYPE)
        cvalid = kmask & (col >= 0) & (col < N)
        col_off = col if C_CONTIG else col * in_c_stride
        for dp in tl.static_range(ROWS_PER_CTA):
            p = p_base + dp
            if p < P:
                val = tl.load(INP + p * in_p_stride + col_off, mask=cvalid, other=0)
                tl.store(OUT + p * K + k_offs, val, mask=kmask)


def _is_contiguous_slice(shape, strides):
    """Check whether a trailing/leading sub-dimension tuple is tightly packed."""
    expected = 1
    for sz, st in zip(reversed(shape), reversed(strides)):
        if sz > 1:
            if st != expected:
                return False
            expected *= sz
    return True


def _flat_prefix_stride(inp, dim):
    """Return (P, p_stride) if inp.shape[:dim] is flat-strided, else None."""
    if dim == 0:
        return 1, 0
    p_shape = inp.shape[:dim]
    p_strides = inp.stride()[:dim]
    P = math.prod(p_shape)
    if P <= 1:
        return 1, 0
    # Find stride of the innermost non-unit prefix dimension and verify contiguous progression.
    base_stride = None
    expected = None
    for sz, st in zip(reversed(p_shape), reversed(p_strides)):
        if sz > 1:
            if base_stride is None:
                base_stride = st
                expected = st * sz
            else:
                if st != expected:
                    return None
                expected *= sz
    return P, (base_stride if base_stride is not None else 0)


def index_select(inp, dim, index):
    if inp.is_complex():
        return _generic_index_select(inp, dim, index)

    if inp.ndim == 0:
        if dim not in (0, -1):
            raise IndexError(
                f"Dimension out of range (expected to be in range of [-1, 0], but got {dim})"
            )
        if index.numel() != 1:
            raise RuntimeError(
                f"index_select(): Index to scalar can have only 1 value, got {index.numel()} value(s)"
            )
        return inp.clone()

    assert -inp.ndim <= dim < inp.ndim, "Invalid dim"
    assert index.ndim <= 1, "Index should have dimension 1 or 0"

    if index.ndim == 0:
        index = index.unsqueeze(0)
    dim = dim % inp.ndim

    inp_shape = list(inp.shape)
    N = inp_shape[dim]
    K = index.numel()
    out_shape = list(inp_shape)
    out_shape[dim] = K
    out = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)
    if out.numel() == 0 or N == 0:
        return out

    # Ensure trailing suffix [dim+1:] is contiguous and prefix [:dim] has a single linear stride.
    suffix_shape = inp.shape[dim + 1 :]
    suffix_strides = inp.stride()[dim + 1 :]
    prefix_info = _flat_prefix_stride(inp, dim)
    if not _is_contiguous_slice(suffix_shape, suffix_strides) or prefix_info is None:
        inp = inp.contiguous()
        prefix_info = (math.prod(inp.shape[:dim]), math.prod(inp.shape[dim:]))

    P, in_p_stride = prefix_info
    S = math.prod(inp.shape[dim + 1 :])
    in_row_stride = inp.stride(dim)
    out_p_stride = K * S
    idx_stride = index.stride(0)
    idx_contig = index.is_contiguous()
    has_prefix = P > 1

    max_in_off = (
        (P - 1) * abs(in_p_stride)
        + (N - 1) * abs(in_row_stride)
        + max(S - 1, 0)
    )
    max_out_off = P * K * S
    max_idx_off = K * max(abs(idx_stride), 1)
    use_i32 = max(max_in_off, max_out_off, max_idx_off) < (2**31 - 4096)
    int_dtype = tl.int32 if use_i32 else tl.int64

    with torch_device_fn.device(inp.device):
        # Fast path 1: last-dimension gather (S == 1)
        if S == 1:
            if P == 1:
                block_k, warps = (64, 1) if K <= 256 else (256, 4)
                rows_per_cta = 1
            else:
                if K <= 256:
                    block_k, warps = 64, 1
                    rows_per_cta = 1 if P <= 4 else 8
                else:
                    block_k, warps = 512, 8
                    rows_per_cta = 1 if P <= 4 else 4
            grid = (triton.cdiv(K, block_k), triton.cdiv(P, rows_per_cta))
            _index_select_last_dim_kernel[grid](
                inp,
                index,
                out,
                P,
                N,
                K,
                in_p_stride,
                in_row_stride,
                idx_stride,
                BLOCK_K=block_k,
                ROWS_PER_CTA=rows_per_cta,
                IDX_CONTIG=idx_contig,
                C_CONTIG=(in_row_stride == 1),
                INT_DTYPE=int_dtype,
                num_warps=warps,
                num_stages=1,
            )
            return out

        # Fast path 2: narrow suffix S == 3 (unrolled 3-element row gather)
        if S == 3:
            if K < 4096 and not has_prefix and idx_contig and in_row_stride == 3 and use_i32:
                block_k, warps = (32, 1) if K <= 32 else (64, 1)
                _index_select_row_s3_tiny_kernel[(triton.cdiv(K, block_k),)](
                    inp,
                    index,
                    out,
                    N,
                    K,
                    BLOCK_K=block_k,
                    num_warps=warps,
                    num_stages=1,
                )
                return out
            if K < 4096:
                block_k, warps, peel = 64, 1, False
            elif K < 262144:
                block_k, warps, peel = 512, 8, True
            else:
                block_k, warps, peel = 1024, 8, True
            grid = (triton.cdiv(K, block_k), P) if has_prefix else (triton.cdiv(K, block_k),)
            _index_select_row_s3_kernel[grid](
                inp,
                index,
                out,
                N,
                K,
                K // block_k,
                in_p_stride,
                in_row_stride,
                out_p_stride,
                idx_stride,
                BLOCK_K=block_k,
                HAS_PREFIX=has_prefix,
                IDX_CONTIG=idx_contig,
                ROW_CONTIG=(in_row_stride == 3),
                PEEL=peel,
                INT_DTYPE=int_dtype,
                num_warps=warps,
                num_stages=1,
            )
            return out

        # Fast path 3: exact power-of-2 suffix width S in {8, 16, 32, 64, 128}
        if S in (8, 16, 32, 64, 128):
            total_out = P * K * S
            if total_out <= 8192:
                if S == 128:
                    block_k, warps = 4, 1
                elif S == 64:
                    block_k, warps = 8, 2
                else:
                    block_k, warps = 8, 2
            elif total_out <= 524288:
                block_k = max(4, 1024 // S)
                warps = 4
            else:
                # Universal wave64 sweet spot: BLOCK_K * S == 2048, num_warps == 4 (2x dwordx4/thread).
                block_k = 2048 // S
                warps = 4
            if (
                not has_prefix
                and idx_contig
                and in_row_stride == S
                and use_i32
                and (K % block_k == 0)
            ):
                _index_select_row_pow2_exact_kernel[(K // block_k,)](
                    inp,
                    index,
                    out,
                    N,
                    BLOCK_K=block_k,
                    S=S,
                    num_warps=warps,
                    num_stages=1,
                )
                return out
            grid = (triton.cdiv(K, block_k), P) if has_prefix else (triton.cdiv(K, block_k),)
            _index_select_row_pow2_kernel[grid](
                inp,
                index,
                out,
                N,
                K,
                K // block_k,
                in_p_stride,
                in_row_stride,
                out_p_stride,
                idx_stride,
                BLOCK_K=block_k,
                S=S,
                HAS_PREFIX=has_prefix,
                IDX_CONTIG=idx_contig,
                ROW_CONTIG=(in_row_stride == S),
                INT_DTYPE=int_dtype,
                num_warps=warps,
                num_stages=1,
            )
            return out

        # General path 4: arbitrary S > 1 (still 1-pass coalesced, zero dim_compress/permute copies)
        block_s = min(256, triton.next_power_of_2(S))
        block_k = max(1, min(64, 2048 // block_s))
        warps = 4 if block_k * block_s >= 512 else 2
        grid = (
            (triton.cdiv(K, block_k), triton.cdiv(S, block_s), P)
            if has_prefix
            else (triton.cdiv(K, block_k), triton.cdiv(S, block_s))
        )
        _index_select_row_general_kernel[grid](
            inp,
            index,
            out,
            N,
            K,
            S,
            in_p_stride,
            in_row_stride,
            out_p_stride,
            idx_stride,
            BLOCK_K=block_k,
            BLOCK_S=block_s,
            HAS_PREFIX=has_prefix,
            IDX_CONTIG=idx_contig,
            INT_DTYPE=int_dtype,
            num_warps=warps,
            num_stages=1,
        )
        return out
