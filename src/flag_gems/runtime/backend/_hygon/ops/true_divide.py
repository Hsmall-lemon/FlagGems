# Copyright 2026 FlagOS Contributors
# Copyright (c) 2024 FlagGems. All rights reserved.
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

"""Triton elementwise true division (aten::true_divide, all common call forms).

Supported call shapes:
    run(a, b)                 -> new tensor (broadcasting allowed)
    run(a, b, out=o)          -> writes into o, returns o
    run(a, scalar) / run(scalar, a)
    run(scalar, scalar)

Semantics: ATen ``true_divide`` promotes integer/bool operands to the default
floating dtype and always computes with floating opmath (fp32, or fp64 for
float64 operands), then stores into the promoted output dtype.  Division is a
real IEEE division so +-inf / NaN / signed-zero behaviour matches torch.
"""

import logging
import struct

import torch
import triton
import triton.language as tl
from torch._prims_common import is_non_overlapping_and_dense
from triton.language.extra.hip import libdevice

"""Bounded compiled-code cache using public Triton launchers.

Only argument type, alignment and scalar metadata specialize code; tensor data
and returned values are never retained. Current stream and runtime hooks are
resolved by each public CompiledKernel grid launch.
"""
_hygon_launch_cached__CACHE = {}


def _hygon_launch_cached__launch(kernel, grid, *args, **kwargs):
    names = kernel.arg_names
    full_args = args + tuple((kwargs[name] for name in names[len(args) :]))
    options = {name: value for (name, value) in kwargs.items() if name not in names}
    signature = tuple(
        (
            (
                (value.dtype, value.data_ptr() % 16 == 0)
                if isinstance(value, torch.Tensor)
                else value
            )
            for value in full_args
        )
    )
    key = (
        kernel,
        torch.cuda.current_device(),
        signature,
        tuple(sorted(options.items())),
    )
    compiled = _hygon_launch_cached__CACHE.get(key)
    if compiled is None:
        compiled = kernel[grid](*full_args, **options)
        if compiled is not None:
            if len(_hygon_launch_cached__CACHE) >= 256:
                _hygon_launch_cached__CACHE.pop(next(iter(_hygon_launch_cached__CACHE)))
            _hygon_launch_cached__CACHE[key] = compiled
    else:
        dims = tuple(grid) + (1,) * (3 - len(grid))
        compiled[dims](*full_args, stream=torch.cuda.current_stream().cuda_stream)


launch = _hygon_launch_cached__launch
logger = logging.getLogger(__name__)
_BLOCK = 2048
_WARPS = 4
_MAX_DIMS = 8
_MAX_I32_ELEMENTS = (1 << 31) - _BLOCK
_DIV_MEDIUM_MAX_ELEMENTS = 262144
_DIV_STREAMING_MIN_ELEMENTS = 1 << 20


@triton.jit
def _div_flat_kernel(
    a_ptr, b_ptr, o_ptr, n, sa, sb, so, BLOCK: tl.constexpr, F64: tl.constexpr
):
    pid = tl.program_id(0).to(tl.int64)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    m = off < n
    a = tl.load(a_ptr + off * sa, mask=m, other=0.0)
    b = tl.load(b_ptr + off * sb, mask=m, other=0.0)
    if F64:
        r = a.to(tl.float64) / b.to(tl.float64)
    else:
        r = a.to(tl.float32) / b.to(tl.float32)
    tl.store(o_ptr + off * so, r.to(o_ptr.dtype.element_ty), mask=m)


@triton.jit
def _div_scalar_flat_kernel(
    a_ptr,
    o_ptr,
    sv,
    n,
    sa,
    so,
    BLOCK: tl.constexpr,
    S_FIRST: tl.constexpr,
    F64: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    m = off < n
    a = tl.load(a_ptr + off * sa, mask=m, other=0.0)
    if F64:
        av = a.to(tl.float64)
        sv = sv.to(tl.int64).to(tl.float64, bitcast=True)
    else:
        av = a.to(tl.float32)
    if S_FIRST:
        r = sv / av
    else:
        r = av / sv
    tl.store(o_ptr + off * so, r.to(o_ptr.dtype.element_ty), mask=m)


@triton.jit
def _div_bcast_kernel(
    a_ptr,
    b_ptr,
    o_ptr,
    sv,
    n,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    a0,
    a1,
    a2,
    a3,
    a4,
    a5,
    a6,
    a7,
    b0,
    b1,
    b2,
    b3,
    b4,
    b5,
    b6,
    b7,
    c0,
    c1,
    c2,
    c3,
    c4,
    c5,
    c6,
    c7,
    BLOCK: tl.constexpr,
    B_SCALAR: tl.constexpr,
    S_FIRST: tl.constexpr,
    F64: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    m = idx < n
    rem = idx
    i = rem % s7
    rem = rem // s7
    ao = i * a7
    bo = i * b7
    co = i * c7
    i = rem % s6
    rem = rem // s6
    ao += i * a6
    bo += i * b6
    co += i * c6
    i = rem % s5
    rem = rem // s5
    ao += i * a5
    bo += i * b5
    co += i * c5
    i = rem % s4
    rem = rem // s4
    ao += i * a4
    bo += i * b4
    co += i * c4
    i = rem % s3
    rem = rem // s3
    ao += i * a3
    bo += i * b3
    co += i * c3
    i = rem % s2
    rem = rem // s2
    ao += i * a2
    bo += i * b2
    co += i * c2
    i = rem % s1
    rem = rem // s1
    ao += i * a1
    bo += i * b1
    co += i * c1
    i = rem % s0
    ao += i * a0
    bo += i * b0
    co += i * c0
    a = tl.load(a_ptr + ao, mask=m, other=0.0)
    if B_SCALAR:
        if F64:
            av = a.to(tl.float64)
            sv = sv.to(tl.int64).to(tl.float64, bitcast=True)
        else:
            av = a.to(tl.float32)
        if S_FIRST:
            r = sv / av
        else:
            r = av / sv
    else:
        b = tl.load(b_ptr + bo, mask=m, other=0.0)
        if F64:
            r = a.to(tl.float64) / b.to(tl.float64)
        else:
            r = a.to(tl.float32) / b.to(tl.float32)
    tl.store(o_ptr + co, r.to(o_ptr.dtype.element_ty), mask=m)


@triton.jit
def _div_ss_kernel(o_ptr, a, b, n, BLOCK: tl.constexpr, F64: tl.constexpr):
    off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = off < n
    if F64:
        r = a.to(tl.float64) / b.to(tl.float64)
    else:
        r = a.to(tl.float32) / b.to(tl.float32)
    tl.store(o_ptr + off, r.to(o_ptr.dtype.element_ty), mask=m)


@triton.jit
def div_tensor_contiguous_kernel(
    a_ptr,
    b_ptr,
    o_ptr,
    count,
    BLOCK: tl.constexpr,
    HAS_TAIL: tl.constexpr,
    STREAMING: tl.constexpr = False,
):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offset < count if HAS_TAIL else None
    numerator = tl.load(a_ptr + offset, mask=mask)
    divisor = tl.load(b_ptr + offset, mask=mask)
    tl.store(
        o_ptr + offset,
        numerator / divisor,
        mask=mask,
        cache_modifier=".cs" if STREAMING else "",
    )


@triton.jit
def div_tensor_scale_kernel(
    a_ptr,
    o_ptr,
    count,
    inverse,
    BLOCK: tl.constexpr,
    HAS_TAIL: tl.constexpr,
    STREAMING: tl.constexpr = False,
):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offset < count if HAS_TAIL else None
    value = tl.load(
        a_ptr + offset, mask=mask, cache_modifier=".cv" if STREAMING else ""
    )
    tl.store(
        o_ptr + offset,
        value * inverse,
        mask=mask,
        cache_modifier=".cs" if STREAMING else "",
    )


@triton.jit
def div_tensor_broadcast_kernel(
    a_ptr,
    b_ptr,
    o_ptr,
    count,
    SPAN: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_TAIL: tl.constexpr,
):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offset < count if HAS_TAIL else None
    a = tl.load(a_ptr + offset, mask=mask)
    b = tl.load(b_ptr + offset // SPAN, mask=mask)
    if o_ptr.dtype.element_ty == tl.float64:
        quotient = a.to(tl.float64) / b.to(tl.float64)
    else:
        quotient = a.to(tl.float32) / b.to(tl.float32)
    tl.store(o_ptr + offset, quotient, mask=mask)


@triton.jit
def _div_reciprocal_fp64(divisor):
    # Scale extreme FP32 denominators before taking an approximate reciprocal.
    # Refining and multiplying in FP64 avoids FP32 reciprocal rounding before
    # the quotient is stored, including at the overflow and underflow limits.
    magnitude = tl.abs(divisor)
    scale = tl.where(
        magnitude < 2.0**-63,
        2.0**48,
        tl.where(magnitude > 2.0**63, 2.0**-48, 1.0),
    )
    scaled = divisor * scale
    denominator = scaled.to(tl.float64)
    estimate = libdevice.fast_dividef(1.0, scaled).to(tl.float64)
    refined = tl.fma(tl.fma(-denominator, estimate, 1.0), estimate, estimate)
    refined = tl.fma(tl.fma(-denominator, refined, 1.0), refined, refined)
    finite_nonzero = (magnitude != 0.0) & (magnitude < float("inf"))
    return tl.where(finite_nonzero, refined, estimate) * scale.to(tl.float64)


@triton.jit
def div_tensor_broadcast_rows3_kernel(
    a_ptr,
    b_ptr,
    o_ptr,
    row_count,
    ROWS: tl.constexpr,
    HAS_TAIL: tl.constexpr,
    REUSE_RECIPROCAL: tl.constexpr = False,
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    column = tl.arange(0, 4)
    offset = row[:, None] * 3 + column[None, :]
    row_valid = row < row_count if HAS_TAIL else tl.full((ROWS,), True, tl.int1)
    valid = row_valid[:, None] & (column[None, :] < 3)
    divisor = tl.load(b_ptr + row, mask=row_valid, other=1.0)
    numerator = tl.load(a_ptr + offset, mask=valid, other=0.0)
    if REUSE_RECIPROCAL:
        reciprocal = _div_reciprocal_fp64(divisor)
        quotient = numerator.to(tl.float64) * reciprocal[:, None]
    else:
        quotient = numerator / divisor[:, None]
    tl.store(o_ptr + offset, quotient, mask=valid)


def _trailing_broadcast_span(a, b):
    """Find the number of consecutive elements per RHS entry in a dense LHS."""
    padding = a.ndim - b.ndim
    b_shape = (1,) * padding + tuple(b.shape)
    b_strides = (0,) * padding + b.stride()
    span = rhs_stride = 1
    for extent, rhs_extent, stride in zip(
        reversed(a.shape), reversed(b_shape), reversed(b_strides)
    ):
        if extent == 1:
            continue
        if rhs_extent == 1 or stride == 0:
            # A divisor can only repeat across dimensions inside the dense RHS.
            if rhs_stride != 1:
                return None
            span *= extent
        elif stride == rhs_stride:
            rhs_stride *= extent
        else:
            return None
    return span if span > 1 else None


def _div_tile(count):
    if count <= 512:
        return 128, 2
    if count <= _DIV_MEDIUM_MAX_ELEMENTS:
        return 1024, _WARPS
    return _BLOCK, _WARPS


def _compute_dtype(a, b):
    dt = torch.result_type(a, b)
    if not (dt.is_floating_point or dt.is_complex) or dt in (
        torch.float8_e4m3fn,
        torch.float8_e5m2,
        torch.float8_e4m3fnuz,
        torch.float8_e5m2fnuz,
    ):
        # ATen true_divide promotes integer, bool and float8 operands to the
        # default floating dtype; float8 has no division opmath of its own.
        dt = torch.get_default_dtype()
    return dt


def _flat_stride(t, n):
    """Return a single linear stride when the tensor can be walked flat."""
    if t.numel() == 1:
        return 0
    if t.is_contiguous():
        return 1
    if t.dim() == 1:
        return t.stride(0)
    return None


def _bcast_strides(shape, t, pad):
    nd = len(shape)
    off = nd - t.dim()
    st = [0] * _MAX_DIMS
    for k in range(t.dim()):
        d = off + k
        # Singleton input axes keep stride zero even when the output expands.
        if t.shape[k] != 1:
            st[pad + d] = t.stride(k)
    return st


def _launch_bcast(a, b, o, sv, shape, n, b_scalar, s_first, f64):
    nd = len(shape)
    if nd > _MAX_DIMS:
        raise NotImplementedError("true_divide: too many dimensions")
    pad = _MAX_DIMS - nd
    sizes = [1] * pad + list(shape)
    ast = _bcast_strides(shape, a, pad)
    if b_scalar:
        bst = [0] * _MAX_DIMS
    else:
        bst = _bcast_strides(shape, b, pad)
    ost = _bcast_strides(shape, o, pad)
    grid = ((n + _BLOCK - 1) // _BLOCK,)
    launch(
        _div_bcast_kernel,
        grid,
        a,
        b,
        o,
        sv,
        n,
        *sizes,
        *ast,
        *bst,
        *ost,
        BLOCK=_BLOCK,
        B_SCALAR=b_scalar,
        S_FIRST=s_first,
        F64=f64,
        num_warps=_WARPS,
    )


def _tensor_tensor(a, b, out):
    dt = _compute_dtype(a, b)
    f64 = dt is torch.float64
    same = a.shape == b.shape
    shape = a.shape if same else torch.broadcast_shapes(a.shape, b.shape)
    o = torch.empty(shape, dtype=dt, device=a.device) if out is None else out
    n = o.numel()
    if n == 0:
        return o
    if (
        out is None
        and n <= _MAX_I32_ELEMENTS
        and a.shape == shape
        and a.device == b.device
        and b.layout == torch.strided
        and not dt.is_complex
        and not a.is_neg()
        and not b.is_neg()
        and a.is_contiguous()
        and (not same or not b.is_contiguous())
    ):
        if (
            n > 512
            and a.ndim == 2
            and a.size(1) == 3
            and a.dtype == b.dtype == torch.float32
            and (
                (b.shape == (a.size(0), 1) and b.is_contiguous())
                or (same and b.stride() == (1, 0))
            )
        ):
            block, warps = _div_tile(n)
            row_count = a.size(0)
            reuse_reciprocal = n > _DIV_MEDIUM_MAX_ELEMENTS
            if reuse_reciprocal:
                rows, warps = (512, 4) if n >= _DIV_STREAMING_MIN_ELEMENTS else (256, 4)
            else:
                rows = block // 4
            div_tensor_broadcast_rows3_kernel[(triton.cdiv(row_count, rows),)](
                a,
                b,
                o,
                row_count,
                rows,
                row_count % rows != 0,
                reuse_reciprocal,
                num_warps=warps,
            )
            return o
        span = _trailing_broadcast_span(a, b)
        if span is not None:
            block, warps = _div_tile(n)
            div_tensor_broadcast_kernel[(triton.cdiv(n, block),)](
                a, b, o, n, span, block, n % block != 0, num_warps=warps
            )
            return o
    if same:
        streaming = _DIV_STREAMING_MIN_ELEMENTS <= n <= _MAX_I32_ELEMENTS
        if (
            (n <= _DIV_MEDIUM_MAX_ELEMENTS or streaming)
            and out is None
            and a.dtype == b.dtype == torch.float32
            and a.device == b.device
            and a.is_contiguous()
            and b.is_contiguous()
            and not a.is_neg()
            and not b.is_neg()
        ):
            if streaming:
                block, warps = 1024, 2
            elif (
                2 * n >= _DIV_MEDIUM_MAX_ELEMENTS
                and n % _BLOCK == 0
                and a.data_ptr() % 16 == 0
                and b.data_ptr() % 16 == 0
            ):
                # Two FP32 inputs reach the scalar path's read volume at half
                # the element count. Stream only the output of full tiles.
                block, warps, streaming = _BLOCK, 8, True
            elif 1024 <= n <= 8192:
                block, warps = 256, 2
            else:
                block, warps = _div_tile(n)
            launch(
                div_tensor_contiguous_kernel,
                (triton.cdiv(n, block),),
                a,
                b,
                o,
                n,
                BLOCK=block,
                HAS_TAIL=n % block != 0,
                STREAMING=streaming,
                num_warps=warps,
            )
            return o
        sa = _flat_stride(a, n)
        if sa is not None:
            sb = _flat_stride(b, n)
            if sb is not None:
                so = _flat_stride(o, n)
                if so is not None:
                    grid = ((n + _BLOCK - 1) // _BLOCK,)
                    launch(
                        _div_flat_kernel,
                        grid,
                        a,
                        b,
                        o,
                        n,
                        sa,
                        sb,
                        so,
                        BLOCK=_BLOCK,
                        F64=f64,
                        num_warps=_WARPS,
                    )
                    return o
    _launch_bcast(a, b, o, 0.0, shape, n, False, False, f64)
    return o


def _tensor_scalar(t, s, s_first, out):
    n = t.numel()
    if (
        out is None
        and not s_first
        and 0 < n <= _MAX_I32_ELEMENTS
        and t.dtype == torch.float32
        and type(s) in (int, float)
        and 2**-126 <= abs(s) <= 2**126
        and t.layout == torch.strided
        and not t.is_neg()
        and is_non_overlapping_and_dense(t)
    ):
        # Use FP32 opmath input before rounding the reciprocal for multiplication.
        denominator = struct.unpack("f", struct.pack("f", s))[0]
        o = torch.empty_like(t, memory_format=torch.preserve_format)
        # Eight waves per full tile keep the medium streaming path vectorized.
        # Keep regular loads for partial tiles and misaligned views.
        if n >= _DIV_STREAMING_MIN_ELEMENTS:
            block, warps, streaming = 1024, 2, True
        elif (
            n >= _DIV_MEDIUM_MAX_ELEMENTS and n % _BLOCK == 0 and t.data_ptr() % 16 == 0
        ):
            block, warps, streaming = _BLOCK, 8, True
        else:
            block, warps = _div_tile(n)
            streaming = False
        div_tensor_scale_kernel[(triton.cdiv(n, block),)](
            t,
            o,
            n,
            1.0 / denominator,
            block,
            n % block != 0,
            streaming,
            num_warps=warps,
        )
        return o
    if isinstance(s, bool):
        s = int(s)
    dt = _compute_dtype(t, s)
    f64 = dt is torch.float64
    o = torch.empty(t.shape, dtype=dt, device=t.device) if out is None else out
    n = o.numel()
    if n == 0:
        return o
    if f64:
        # Triton infers Python float arguments as FP32. Pass the FP64 bits.
        s = struct.unpack("=q", struct.pack("=d", s))[0]
    sa = _flat_stride(t, n)
    so = _flat_stride(o, n)
    if sa is not None and so is not None:
        grid = ((n + _BLOCK - 1) // _BLOCK,)
        launch(
            _div_scalar_flat_kernel,
            grid,
            t,
            o,
            s,
            n,
            sa,
            so,
            BLOCK=_BLOCK,
            S_FIRST=s_first,
            F64=f64,
            num_warps=_WARPS,
        )
        return o
    _launch_bcast(t, t, o, s, t.shape, n, True, s_first, f64)
    return o


def _scalar_scalar(a, b, out):
    if isinstance(a, bool):
        a = int(a)
    if isinstance(b, bool):
        b = int(b)
    dt = _compute_dtype(a, b)
    f64 = dt is torch.float64
    if out is None:
        out = torch.empty(
            (), dtype=dt, device=torch.device("cuda", torch.cuda.current_device())
        )
    n = out.numel()
    if n == 0:
        return out
    grid = ((n + _BLOCK - 1) // _BLOCK,)
    launch(_div_ss_kernel, grid, out, a, b, n, BLOCK=_BLOCK, F64=f64, num_warps=1)
    return out


def _has_complex(a, b):
    return (isinstance(a, torch.Tensor) and a.is_complex()) or (
        isinstance(b, torch.Tensor) and b.is_complex()
    )


def true_divide(self, other, out=None):
    logger.debug("GEMS_HYGON TRUE_DIVIDE")
    if _has_complex(self, other):
        # Complex division needs the CROSS-kernel path (real/imag parts) and
        # ATen zero-denominator semantics; the flat real specialisation below
        # cannot represent complex pointers in Triton's signature.
        from flag_gems.ops.div import true_divide as _generic_true_divide

        if out is None:
            return _generic_true_divide(self, other)
        from flag_gems.ops.div import true_divide_out as _generic_true_divide_out

        return _generic_true_divide_out(self, other, out)
    a = self
    if type(a) is torch.Tensor:
        if type(other) is torch.Tensor:
            return _tensor_tensor(a, other, out)
        return _tensor_scalar(a, other, False, out)
    if isinstance(a, torch.Tensor):
        if isinstance(other, torch.Tensor):
            return _tensor_tensor(a, other, out)
        return _tensor_scalar(a, other, False, out)
    if isinstance(other, torch.Tensor):
        return _tensor_scalar(other, a, True, out)
    return _scalar_scalar(a, other, out)


def true_divide_tensor(self, other):
    return true_divide(self, other)


def true_divide_(self, other):
    logger.debug("GEMS_HYGON TRUE_DIVIDE_")
    dtype = _compute_dtype(self, other)
    if not torch.can_cast(dtype, self.dtype):
        raise RuntimeError("result type cannot be cast to the in-place output dtype")
    if (
        isinstance(other, torch.Tensor)
        and torch.broadcast_shapes(self.shape, other.shape) != self.shape
    ):
        raise RuntimeError("output shape does not match the broadcast shape")
    return true_divide(self, other, out=self)


def true_divide_tensor_(self, other):
    return true_divide_(self, other)
