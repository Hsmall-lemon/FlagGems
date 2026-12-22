# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dense casts that preserve physical element order."""

import torch
import triton
import triton.language as tl

from flag_gems.ops.to import to_copy as default_to_copy
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from ..arch import get_hygon_arch
from .to_kernels import cast_fp32_bf16_packed, cast_fp32_bf16_quad

_PACKED_MIN_ELEMENTS = 8 * 1024 * 1024
_GFX936_VECTOR_CASTS = {
    (torch.float32, torch.bfloat16, 168200): (512, 2),
    (torch.int64, torch.float32, 4194304): (512, 2),
}
_GFX936_DENSE_CASTS = {
    (torch.bfloat16, torch.float32, 256): 64,
    (torch.float32, torch.bfloat16, 21025): 256,
}


@triton.jit
def convert_dense(value, Y):
    if Y.dtype.element_ty == tl.int1:
        value = value != 0
    return value.to(Y.dtype.element_ty)


@libentry()
@triton.jit
def cast_dense(X, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if N % BLOCK == 0:
        tl.store(Y + offsets, convert_dense(tl.load(X + offsets), Y))
    else:
        # Keep full blocks vectorized when the last block is partial.
        if tl.program_id(0) < N // BLOCK:
            tl.store(Y + offsets, convert_dense(tl.load(X + offsets), Y))
        else:
            value = tl.load(X + offsets, offsets < N, other=0)
            tl.store(Y + offsets, convert_dense(value, Y), offsets < N)


def to_copy(
    x,
    *,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
    non_blocking=False,
    memory_format=None,
):
    target_device = x.device if device is None else torch.device(device)
    dense_pair = (x.dtype, dtype) in (
        (torch.float32, torch.bfloat16),
        (torch.float32, torch.bool),
        (torch.bfloat16, torch.float32),
        (torch.int64, torch.float32),
        (torch.bool, torch.int32),
    )
    dense_format = memory_format in (None, torch.preserve_format) or (
        memory_format == torch.contiguous_format and x.is_contiguous()
    )
    n = x.numel()
    key = (x.dtype, dtype, n)
    contiguous = x.is_contiguous()
    vector_config = _GFX936_VECTOR_CASTS.get(key) if contiguous else None
    dense_block = _GFX936_DENSE_CASTS.get(key) if contiguous else None
    is_gfx938 = x.device.type in ("cuda", "flagos") and get_hygon_arch(x.device) == "gfx938"
    gfx938_fp32_bf16 = (
        is_gfx938
        and x.dtype == torch.float32
        and dtype == torch.bfloat16
        and n >= 2048
        and x.storage_offset() % 2 == 0
        and x.data_ptr() % 8 == 0
    )
    gfx938_bf16_fp32 = (
        is_gfx938
        and x.dtype == torch.bfloat16
        and dtype == torch.float32
        and 262144 < n < 524288
    )
    # Keep the R9 generic fallbacks unless an exact gfx936 or general gfx938 path applies.
    prefer_generic = (
        (contiguous and dtype != torch.bool and n <= 65536)
        or (
            x.dtype == torch.bfloat16
            and dtype == torch.float32
            and (262144 < n < 524288 or (contiguous and n >= _PACKED_MIN_ELEMENTS))
        )
        or (
            contiguous
            and x.dtype == torch.float32
            and dtype == torch.bfloat16
            and 131072 < n <= 262144
        )
    )
    if (
        dense_pair
        and (
            not prefer_generic
            or gfx938_fp32_bf16
            or gfx938_bf16_fp32
            or vector_config is not None
            or dense_block is not None
        )
        and x.layout == torch.strided
        and layout in (None, torch.strided)
        and x.device.type in ("cuda", "flagos")
        and target_device == x.device
        and pin_memory is None
        and dense_format
        and not x.is_neg()
        and not x.is_conj()
        and 0 < x.numel() <= 2147483647
        and (x.is_contiguous() or torch.ops.aten.is_non_overlapping_and_dense(x))
    ):
        # Dense permutations have no storage holes. Casting their physical order
        # into an output with identical strides preserves logical coordinates.
        with torch_device_fn.device(x.device):
            out = torch.empty_strided(x.shape, x.stride(), dtype=dtype, device=x.device)
            kernel = cast_dense
            launch_options = {}
            block, warps = (256, 1) if n <= 4096 else (1024, 1)
            if gfx938_fp32_bf16 and out.data_ptr() % 8 == 0:
                if n >= 2 * 1024 * 1024:
                    kernel, block, warps = cast_fp32_bf16_quad, 4096, 4
                elif n >= 65536:
                    kernel, block, warps = cast_fp32_bf16_packed, 1024, 2
                else:
                    kernel, block, warps = cast_fp32_bf16_packed, 512, 1
            elif x.dtype == torch.bfloat16 and dtype == torch.float32:
                if n >= 8 * 1024 * 1024:
                    block, warps = 4096, 4
                elif n > 262144:
                    block, warps = (1024, 2) if gfx938_bf16_fp32 else ((512, 1) if n < 524288 else (2048, 2))
                elif is_gfx938 and n > 65536:
                    block, warps = 1024, 2
            elif (
                x.dtype == torch.float32
                and dtype == torch.bfloat16
                and (n >= _PACKED_MIN_ELEMENTS or 32768 <= n <= 262144)
                and n % 2 == 0
                and x.storage_offset() % 2 == 0
            ):
                # Each naturally aligned 64-bit load contains two FP32 values;
                # the rounded BF16 pair is written with one 32-bit store.
                kernel = cast_fp32_bf16_packed
                block, warps = (1024, 1) if n < _PACKED_MIN_ELEMENTS else (2048, 2)
                if (
                    n >= _PACKED_MIN_ELEMENTS
                    and n % 4 == 0
                    and x.storage_offset() % 4 == 0
                ):
                    # Match input/output vector widths with four BF16 values
                    # per 64-bit store, retaining the same integer RNE rule.
                    kernel = cast_fp32_bf16_quad
                    block, warps = 4096, 4
            tuned = False
            if (
                vector_config is not None or dense_block is not None
            ) and triton.runtime.driver.active.get_current_target().arch == "gfx936":
                if vector_config is not None and x.data_ptr() % 16 == 0:
                    from .to_vector_kernels import cast_vector

                    kernel = cast_vector
                    block, warps = vector_config
                    launch_options["WARPS"] = warps
                    tuned = True
                elif dense_block is not None:
                    kernel = cast_dense
                    block, warps = dense_block, 1
                    tuned = True
            if tuned or gfx938_fp32_bf16 or gfx938_bf16_fp32 or not prefer_generic:
                kernel[(triton.cdiv(n, block),)](
                    x,
                    out,
                    n,
                    BLOCK=block,
                    num_warps=warps,
                    num_stages=1,
                    allow_flush_denorm=False,
                    **launch_options,
                )
                return out
    return default_to_copy(
        x,
        dtype=dtype,
        layout=layout,
        device=device,
        pin_memory=pin_memory,
        non_blocking=non_blocking,
        memory_format=memory_format,
    )
