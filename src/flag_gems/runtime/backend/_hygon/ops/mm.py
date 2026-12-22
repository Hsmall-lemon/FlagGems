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

import logging
import os
import subprocess
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flag_gems.ops.zeros import zero_
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

from ..arch import is_hygon_mmac_arch

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _latency_hints_supported():
    """Probe the selected HCU Clang once before using optional LLVM hints."""
    try:
        from triton.backends.hcu.compiler_hcu import HIPBackend

        clang = HIPBackend.path_to_rocm_clang()
        result = subprocess.run(
            [
                str(clang),
                "-x",
                "c",
                "-c",
                "-",
                "-o",
                os.devnull,
                "-mllvm",
                "--help-hidden",
            ],
            input="",
            text=True,
            capture_output=True,
            timeout=5,
            check=False,
        )
    except (ImportError, AttributeError, OSError, subprocess.SubprocessError):
        return False
    help_text = result.stdout + result.stderr
    return result.returncode == 0 and all(
        name in help_text
        for name in ("enable-latency-hack", "mmac-latency", "ds-load-store-latency")
    )


def _get_launch_options(cfg):
    options = dict(cfg.get("launch_options", {}))
    if (
        options.get("sched_latency", "none") != "none"
        and not _latency_hints_supported()
    ):
        # Scheduling preferences are optional; unsupported flags must not make
        # an otherwise valid matrix multiplication fail to compile.
        options.pop("sched_latency")
    return options


@triton.jit
def prev_multiple_of(a, b):
    # the largest x<a that x%b ==0
    return tl.cdiv(a, b) * b - b


@libentry()
@triton.jit(do_not_specialize=["M", "N", "K"])
def mm_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    IS_FP64: tl.constexpr = False,
    A_COL_MAJOR: tl.constexpr = False,
):
    pid = ext.program_id(0)

    # --------------------------
    # match naming: num_pid_m, num_pid_n
    # --------------------------
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)

    # reorder for L2
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    group_size_m = min(num_pid_m - group_id * GROUP_M, GROUP_M)

    pid_m = group_id * GROUP_M + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # --------------------------
    # match naming: offs_am, offs_bn, offs_k
    # --------------------------
    offs_am = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_bn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # contiguous aligned offsets (ram/rbn → offs_am/offs_bn)
    offs_am_cont = tl.max_contiguous(tl.multiple_of(offs_am % M, BLOCK_M), BLOCK_M)
    offs_bn_cont = tl.max_contiguous(tl.multiple_of(offs_bn % N, BLOCK_N), BLOCK_N)
    offs_am_64 = offs_am_cont.to(tl.int64)
    offs_bn_64 = offs_bn_cont.to(tl.int64)

    # previous K multiple
    # prev_k_mult = prev_multiple_of(K, BLOCK_K)
    prev_k_mult = tl.cdiv(K, BLOCK_K) * BLOCK_K - BLOCK_K

    # accumulator
    if IS_FP64:
        accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float64)
    else:
        accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # --------------------------
    # main K loop
    # --------------------------
    for start_k in range(0, prev_k_mult, BLOCK_K):
        rk = (start_k + offs_k).to(tl.int64)

        if A_COL_MAJOR:
            a = tl.load(
                a_ptr + (rk[:, None] * stride_ak + offs_am_64[None, :] * stride_am)
            )
            a = tl.trans(a)
        else:
            a = tl.load(
                a_ptr + (offs_am_64[:, None] * stride_am + rk[None, :] * stride_ak)
            )
        b = tl.load(
            b_ptr + (rk[:, None] * stride_bk + offs_bn_64[None, :] * stride_bn)
        )

        if a.dtype != b.dtype:
            a = a.to(c_ptr.dtype.element_ty)
            b = b.to(c_ptr.dtype.element_ty)

        if IS_FP64:
            accumulator += tl.dot(a, b, out_dtype=tl.float64, allow_tf32=False)
        else:
            accumulator += tl.dot(a, b, out_dtype=tl.float32, allow_tf32=False)

    # --------------------------
    # loop peel
    # --------------------------
    rk = prev_k_mult + offs_k
    mask_k = rk < K
    rk_64 = rk.to(tl.int64)

    if A_COL_MAJOR:
        a = tl.load(
            a_ptr + (rk_64[:, None] * stride_ak + offs_am_64[None, :] * stride_am),
            mask=mask_k[:, None],
            other=0.0,
        )
        a = tl.trans(a)
    else:
        a = tl.load(
            a_ptr + (offs_am_64[:, None] * stride_am + rk_64[None, :] * stride_ak),
            mask=mask_k[None, :],
            other=0.0,
        )
    b = tl.load(
        b_ptr + (rk_64[:, None] * stride_bk + offs_bn_64[None, :] * stride_bn),
        mask=mask_k[:, None],
        other=0.0,
    )

    if a.dtype != b.dtype:
        a = a.to(c_ptr.dtype.element_ty)
        b = b.to(c_ptr.dtype.element_ty)

    if IS_FP64:
        accumulator += tl.dot(a, b, out_dtype=tl.float64, allow_tf32=False)
    else:
        accumulator += tl.dot(a, b, out_dtype=tl.float32, allow_tf32=False)

    # cast to output dtype
    accumulator = accumulator.to(c_ptr.dtype.element_ty)

    # --------------------------
    # rematerialize offsets for store
    # (match naming: offs_cm, offs_cn)
    # --------------------------
    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    c_ptr = c_ptr + (
        offs_cm.to(tl.int64)[:, None] * stride_cm
        + offs_cn.to(tl.int64)[None, :] * stride_cn
    )
    mask_store = (offs_cm < M)[:, None] & (offs_cn < N)[None, :]

    tl.store(c_ptr, accumulator, mask=mask_store)


_ordered_datatypes = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


def get_higher_dtype(a, b):
    if a is b:
        return a

    assert a in _ordered_datatypes
    assert b in _ordered_datatypes

    for d in _ordered_datatypes:
        if a is d:
            return b
        if b is d:
            return a


def _mm_default(a, b):
    logger.debug("GEMS_HYGON MM")
    assert a.shape[1] == b.shape[0], "incompatible dimensions"
    M, K = a.shape
    _, N = b.shape
    c_dtype = get_higher_dtype(a.dtype, b.dtype)
    c = torch.empty((M, N), device=a.device, dtype=c_dtype)
    if M == 0 or N == 0:
        return c
    if K == 0:
        # The peeled K tile would start at -BLOCK_K for empty inputs.
        return zero_(c)

    # handle non-contiguous inputs if necessary
    s_a0, s_a1 = a.stride(0), a.stride(1)
    if s_a0 > 1 and s_a1 > 1:
        a = a.contiguous()
        s_a0, s_a1 = a.stride(0), a.stride(1)
    s_b0, s_b1 = b.stride(0), b.stride(1)
    if s_b0 > 1 and s_b1 > 1:
        b = b.contiguous()
        s_b0, s_b1 = b.stride(0), b.stride(1)
    is_lowp = a.dtype in (torch.float16, torch.bfloat16) and b.dtype in (
        torch.float16,
        torch.bfloat16,
    )
    if is_lowp and M >= 128 and N >= 128 and K >= 256:
        block_m, block_n, block_k, num_stages = 128, 128, 64, 2
    else:
        block_m, block_n, block_k, num_stages = 64, 64, 32, 1
    a_col_major = s_a0 == 1 and s_a1 > 1
    grid = (((M + block_m - 1) // block_m) * ((N + block_n - 1) // block_n),)
    with torch_device_fn.device(a.device):
        mm_kernel[grid](
            a,
            b,
            c,
            M,
            N,
            K,
            s_a0,
            s_a1,
            s_b0,
            s_b1,
            N,
            1,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            GROUP_M=8,
            num_stages=num_stages,
            num_warps=4,
            num_ldmatrixes=0,
            IS_FP64=a.dtype == torch.float64,
            A_COL_MAJOR=a_col_major,
        )
    return c


_MM_DISPATCH_LOADED = False
_MM_ARCH = None
_FP32_WORKLOADS = None
_TRY_MM = None
_SELECT_CONFIG = None
_MM_KERNELS = None


def _ensure_mm_dispatch():
    global _MM_DISPATCH_LOADED, _MM_ARCH, _FP32_WORKLOADS, _TRY_MM, _SELECT_CONFIG, _MM_KERNELS
    if _MM_DISPATCH_LOADED:
        return
    try:
        _MM_ARCH = triton.runtime.driver.active.get_current_target().arch
    except Exception:
        _MM_ARCH = ""
    if _MM_ARCH == "gfx936":
        from .mm_specialized import try_mm as _try_mm
        from .mm_specialized.fp32_workloads import FP32_WORKLOADS as _fp32_wl

        _FP32_WORKLOADS = _fp32_wl
        _TRY_MM = _try_mm
    from .mm_config import select_config as _sel_cfg
    from .mm_kernels import tiled_fast, tiled_unrolled

    if _MM_ARCH == "gfx938":
        from .mm_gfx938_kernels import (
            reduction,
            simt,
            small_k,
            split_reduce,
            tiled,
            transpose,
        )
    else:
        from .mm_kernels import reduction, simt, small_k, split_reduce, tiled, transpose

    _SELECT_CONFIG = _sel_cfg
    _MM_KERNELS = (
        reduction,
        simt,
        small_k,
        split_reduce,
        tiled,
        tiled_fast,
        tiled_unrolled,
        transpose,
    )
    _MM_DISPATCH_LOADED = True


# (M, K, N, A row stride, B storage offset) -> (N tiles, M waves, prefetch, group).
_GFX938_FP64_RAWPIPE = {
    (1344, 128, 128, 128, 49152): (2, 2, 4, 4),
    (1344, 256, 128, 256, 131072): (2, 2, 4, 16),
    (192, 256, 128, 5120, 0): (1, 1, 8, 4),
    (2208, 64, 1280, 64, 0): (2, 2, 2, 4),
    (2208, 64, 512, 64, 0): (2, 2, 2, 4),
    (576, 128, 128, 128, 16384): (1, 1, 8, 4),
    (576, 384, 128, 384, 32768): (1, 1, 4, 1),
    (960, 128, 128, 128, 32768): (2, 1, 4, 4),
    (960, 384, 128, 384, 81920): (2, 1, 4, 4),
}


# gfx938 configurations tuned for the original model input strides.
_GFX938_FP32_FAST3 = {
    (28852, 32, 32, 32, 1, 32, 1): (64, 32, 32, 4),
    (490, 16, 512, 16, 1, 1, 16): (64, 16, 16, 2),
}


_GFX938_FP64_SHORT_ROWS = {
    (24576, 4, 256, 4, 1, 1, 4): (4, 256, 4, 0),
    (24576, 6, 768, 6, 1, 1, 6): (16, 128, 1, 16),
}


def mm(a, b):
    """Hygon GEMM with native-stride kernels and selected BF16 launches."""
    assert a.ndim == 2 and b.ndim == 2, "mm expects matrices"
    assert a.shape[1] == b.shape[0], "incompatible dimensions"
    a_dtype = a.dtype
    if a_dtype != b.dtype or a_dtype not in (
        torch.float32,
        torch.float64,
        torch.bfloat16,
    ):
        return _mm_default(a, b)
    m, k = a.shape
    n = b.shape[1]
    if m == 0 or n == 0 or k == 0:
        return _mm_default(a, b)
    _INT32_MAX = 2147483647
    s_a0, s_a1 = a.stride(0), a.stride(1)
    s_b0, s_b1 = b.stride(0), b.stride(1)
    if (
        m * n > _INT32_MAX
        or (m - 1) * s_a0 + (k - 1) * s_a1 > _INT32_MAX
        or (k - 1) * s_b0 + (n - 1) * s_b1 > _INT32_MAX
    ):
        return _mm_default(a, b)
    if not _MM_DISPATCH_LOADED:
        _ensure_mm_dispatch()
    if _MM_ARCH == "gfx938" and a_dtype == torch.bfloat16:
        from .mm_bf16_general import try_bf16_general_mm

        bf16_out = try_bf16_general_mm(a, b)
        if bf16_out is not None:
            return bf16_out
    if _MM_ARCH == "gfx938" and a_dtype == torch.float32:
        from .mm_fp32_general import try_fp32_fast_override

        fp32_fast = try_fp32_fast_override(a, b)
        if fp32_fast is not None:
            return fp32_fast
    if _FP32_WORKLOADS is not None and a_dtype == torch.float32 and a.device == b.device:
        key = (m, k, n, s_a0, s_a1, s_b0, s_b1, a.storage_offset(), b.storage_offset())
        if key in _FP32_WORKLOADS:
            with torch_device_fn.device(a.device):
                selected = _TRY_MM(a, b)
                return selected if selected is not None else _mm_default(a, b)

    if (
        _MM_ARCH == "gfx938"
        and a_dtype == torch.float64
        and a.device == b.device
        and a.storage_offset() == b.storage_offset() == 0
        and (m, k, n, s_a0, s_a1, s_b0, s_b1) == (24576, 1, 48, 1, 128, 48, 1)
    ):
        from .mm_fp64_short import outer_48

        with torch_device_fn.device(a.device):
            return outer_48(a, b)

    if (
        _MM_ARCH == "gfx938"
        and a_dtype == torch.float64
        and a.device == b.device
        and a.storage_offset() == b.storage_offset() == 0
        and (m, k, n, s_a0, s_a1, s_b0, s_b1) in _GFX938_FP64_SHORT_ROWS
    ):
        from .mm_fp64_short_rows import short_rows

        with torch_device_fn.device(a.device):
            return short_rows(a, b, _GFX938_FP64_SHORT_ROWS[(m, k, n, s_a0, s_a1, s_b0, s_b1)])

    if (
        _MM_ARCH == "gfx938"
        and a_dtype == torch.float64
        and a.device == b.device
        and (m, k, n, s_a0, s_a1, s_b0, s_b1) == (576, 128, 128, 128, 1, 128, 1)
        and a.storage_offset() == 0
        and b.storage_offset() == 16384
    ):
        from .mm_fp64_k128_row_reuse import wave_reuse_b

        with torch_device_fn.device(a.device):
            result = torch.empty((m, n), device=a.device, dtype=a.dtype)
            wave_reuse_b[(288,)](
                a, b, result, m, k, 1, 16, 1, 1, True, num_warps=1, num_stages=1,
            )
            return result

    if (
        _MM_ARCH == "gfx938"
        and a_dtype == torch.float64
        and a.device == b.device
        and (m, k, n, s_a0, s_a1, s_b0, s_b1) == (192, 256, 128, 5120, 1, 128, 1)
        and a.storage_offset() == 0
        and b.storage_offset() == 0
    ):
        from .mm_fp64_k256_paired import fp64_paired_mm

        with torch_device_fn.device(a.device):
            return fp64_paired_mm(a, b)

    if (
        _MM_ARCH == "gfx938"
        and a_dtype == torch.float64
        and a.device == b.device
        and (m, k, n, s_a0, s_a1, s_b0, s_b1) == (2208, 64, 512, 64, 1, 512, 1)
        and a.storage_offset() == 0
        and b.storage_offset() == 0
    ):
        from .mm_fp64_k64_paired import fp64_paired_mm

        with torch_device_fn.device(a.device):
            return fp64_paired_mm(a, b)

    if (
        _MM_ARCH == "gfx938"
        and a_dtype == torch.float64
        and a.device == b.device
        and (m, k, n, s_a0, s_a1, s_b0, s_b1) == (960, 128, 128, 128, 1, 128, 1)
        and a.storage_offset() == 0
        and b.storage_offset() == 32768
    ):
        from .mm_fp64_k128_row_reuse import mm_k128_row_reuse

        with torch_device_fn.device(a.device):
            return mm_k128_row_reuse(a, b)

    if (
        _MM_ARCH == "gfx938"
        and a_dtype == b.dtype == torch.float64
        and a.device == b.device
        and (m, k, n) == (1344, 256, 128)
        and a.is_contiguous() and b.is_contiguous()
    ):
        from .mm_paired_columns import paired_columns_safe

        with torch_device_fn.device(a.device):
            result = torch.empty((m, n), device=a.device, dtype=a.dtype)
            paired_columns_safe[(336,)](
                a, b, result, k, n, 8, 1, 1, num_warps=1, num_stages=1,
            )
            return result

    if (
        _MM_ARCH == "gfx938"
        and a_dtype == b.dtype == torch.float64
        and a.device == b.device
        and (m, k, n) == (960, 384, 128)
        and a.is_contiguous() and b.is_contiguous()
        and a.storage_offset() == 0 and b.storage_offset() == 81920
    ):
        from .mm_paired_columns import paired_columns

        with torch_device_fn.device(a.device):
            result = torch.empty((m, n), device=a.device, dtype=a.dtype)
            paired_columns[(240,)](
                a, b, result, k, n, 12, 1, 1, True, num_warps=1, num_stages=1,
            )
            return result

    if (
        _MM_ARCH == "gfx938"
        and a_dtype == b.dtype == torch.float64
        and a.device == b.device
        and (m, k, n) == (192, 11392, 128)
        and a.is_contiguous() and b.is_contiguous()
        and a.storage_offset() == b.storage_offset() == 0
    ):
        from .mm_split_long import launch

        with torch_device_fn.device(a.device):
            result = torch.empty((m, n), device=a.device, dtype=a.dtype)
            partial = torch.empty((32, m, n), device=a.device, dtype=a.dtype)
            return launch(a, b, partial, result, 32, 2, 2, 2, 4, 4)

    if (
        _MM_ARCH == "gfx938"
        and a_dtype == b.dtype == torch.float64
        and a.device == b.device
        and (m, k, n, s_a0, s_a1, s_b0, s_b1) == (2208, 64, 1280, 64, 1, 1280, 1)
        and a.storage_offset() == b.storage_offset() == 0
    ):
        from .mm_fp64_488_paired import fp64_paired_mm

        with torch_device_fn.device(a.device):
            return fp64_paired_mm(a, b)

    if (
        _MM_ARCH == "gfx938"
        and a_dtype == b.dtype == torch.float64
        and a.device == b.device
        and (m, k, n) == (2208, 64, 64)
        and a.is_contiguous() and b.is_contiguous()
        and a.storage_offset() == b.storage_offset() == 0
    ):
        from .mm_fp64_488_paired import fp64_paired

        with torch_device_fn.device(a.device):
            result = torch.empty((m, n), device=a.device, dtype=a.dtype)
            fp64_paired[(276,)](
                a, b, result, m, n, k, 1, 8, 1, 1, ".cs", True,
                num_warps=1, num_stages=1,
            )
            return result

    if (
        _MM_ARCH == "gfx938"
        and a_dtype == b.dtype == torch.float64
        and a.device == b.device
        and (m, k, n) == (576, 384, 128)
        and a.is_contiguous() and b.is_contiguous()
        and a.storage_offset() == 0 and b.storage_offset() == 32768
    ):
        from .mm_paired_columns import paired_columns

        with torch_device_fn.device(a.device):
            result = torch.empty((m, n), device=a.device, dtype=a.dtype)
            paired_columns[(144,)](
                a, b, result, k, n, 12, 1, 1, True, num_warps=1, num_stages=1,
            )
            return result

    if (
        _MM_ARCH == "gfx938"
        and a_dtype == b.dtype
        and a.device == b.device
        and n == 1 and s_a1 == s_b0 == 1
        and (
            (a_dtype == torch.float32 and (m, k, s_a0) == (202, 10362, 10362))
            or (a_dtype == torch.float64 and (m, k, s_a0) == (1774, 1182, 4728))
        )
    ):
        from .mm_vector_reduce import vector_reduce

        with torch_device_fn.device(a.device):
            result = torch.empty((m, n), device=a.device, dtype=a.dtype)
            block, warps, cache = (1024, 4, "") if k == 10362 else (128, 1, ".cg")
            vector_reduce[(m,)](
                a, b, result, k, s_a0, block, cache, num_warps=warps, num_stages=1,
            )
            return result

    if (
        _MM_ARCH == "gfx938" and a_dtype == b.dtype == torch.float64
        and (m, k, n) == (66, 3944, 44) and a.device == b.device
        and a.is_contiguous() and b.is_contiguous()
    ):
        from .mm_split_long_k import split_part
        from .mm_gfx938_kernels import split_reduce

        with torch_device_fn.device(a.device):
            parts = triton.cdiv(k, 128)
            partial = torch.empty((parts, m, n), device=a.device, dtype=a.dtype)
            result = torch.empty((m, n), device=a.device, dtype=a.dtype)
            split_part[(triton.cdiv(m, 16), triton.cdiv(n, 16), parts)](
                a, b, partial, m, n, k, *a.stride(), *b.stride(),
                128, 1, 1, 1, 1, 4, num_warps=1, num_stages=1,
            )
            split_reduce[(triton.cdiv(m*n, 256),)](
                partial, result, m*n, parts, 256, num_warps=4,
            )
            return result

    if (
        _MM_ARCH == "gfx938" and a_dtype == b.dtype == torch.float32
        and a.device == b.device
        and (
            ((m, k, n) == (2615, 401, 654) and a.stride() == (401, 1) and b.stride() == (1, 401))
            or ((m, k, n) == (2560, 819, 1638) and a.stride() == (3276, 1) and b.is_contiguous())
            or ((m, k, n) == (10114, 104, 207) and a.stride() == (208, 1) and b.is_contiguous())
        )
    ):
        from .mm_kernels import tiled_unrolled as tiled_fp32

        with torch_device_fn.device(a.device):
            result = torch.empty((m, n), device=a.device, dtype=a.dtype)
            block_m, block_n, unroll = {
                401: (128, 128, 1),
                819: (64, 128, 4),
                104: (128, 32, 2),
            }[k]
            tiled_fp32[(triton.cdiv(m, block_m), triton.cdiv(n, block_n))](
                a, b, result, m, n, k, *a.stride(), *b.stride(),
                block_m, block_n, 32, unroll, True, num_warps=4, num_stages=1,
            )
            return result

    if (
        _MM_ARCH == "gfx938" and a_dtype == b.dtype == torch.float32
        and (m, k, n) == (1788, 37, 73) and a.device == b.device
        and a.is_contiguous() and b.is_contiguous()
    ):
        from .mm_edge import edge_mm

        with torch_device_fn.device(a.device):
            result = torch.empty((m, n), device=a.device, dtype=a.dtype)
            edge_mm[(triton.cdiv(m, 32), triton.cdiv(n, 32))](
                a, b, result, m, n, k, a.stride(0), *b.stride(), 32, 32, num_warps=4,
            )
            return result

    if (
        _MM_ARCH == "gfx938" and a_dtype == b.dtype == torch.float64
        and (m, k, n) == (3547, 296, 1) and a.device == b.device
        and a.is_contiguous() and b.is_contiguous()
    ):
        from .mm_rows_mv import rows_mv

        with torch_device_fn.device(a.device):
            result = torch.empty((m, n), device=a.device, dtype=a.dtype)
            rows_mv[(triton.cdiv(m, 8),)](
                a, b, result, m, k, a.stride(0), b.stride(0), 8, 64, num_warps=2,
            )
            return result

    if (
        _MM_ARCH == "gfx938" and a_dtype == b.dtype == torch.float32
        and (m, k, n) == (91, 2896, 1267) and a.device == b.device
        and a.stride() == (1, 91) and b.stride() == (1, 2896)
    ):
        from .mm_fast_split_kernels import tiled_fast_split
        from .mm_gfx938_kernels import split_reduce

        with torch_device_fn.device(a.device):
            parts = 8
            partial = torch.empty((parts, m, n), device=a.device, dtype=a.dtype)
            result = torch.empty((m, n), device=a.device, dtype=a.dtype)
            tiled_fast_split[(triton.cdiv(m, 32) * triton.cdiv(n, 64), parts)](
                a, b, partial, m, n, k, *a.stride(), *b.stride(),
                32, 64, 32, 4, parts, False, num_warps=4,
            )
            split_reduce[(triton.cdiv(m * n, 256),)](
                partial, result, m * n, parts, 256, num_warps=4,
            )
            return result

    if (
        _MM_ARCH == "gfx938" and a_dtype == b.dtype == torch.float32
        and a.device == b.device and a.is_contiguous()
        and (
            ((m, k, n) == (7152, 147, 147) and b.is_contiguous())
            or ((m, k, n) == (31360, 67, 67) and b.stride() == (1, 67))
        )
    ):
        from .mm_kernels import tiled_unrolled

        with torch_device_fn.device(a.device):
            result = torch.empty((m, n), device=a.device, dtype=a.dtype)
            tiled_unrolled[(triton.cdiv(n, 32), triton.cdiv(m, 64))](
                b, a, result, n, m, k, b.stride(1), b.stride(0),
                a.stride(1), a.stride(0), 32, 64, 32, 4, k == 67,
                True, num_warps=4, num_stages=1,
            )
            return result

    if (
        _MM_ARCH == "gfx938" and a_dtype == b.dtype == torch.float32
        and a.device == b.device and (m, k, n) == (2560, 819, 819)
        and a.stride() == (3276, 1) and b.is_contiguous()
    ):
        from .mm_native_fp32_kernels import mmac_tiled

        with torch_device_fn.device(a.device):
            result = torch.empty((m, n), device=a.device, dtype=a.dtype)
            mmac_tiled[(triton.cdiv(n, 128), triton.cdiv(m, 64))](
                b, a, result, n, m, k, 1, n, 1, a.stride(0),
                4, 4, 2, 4, 2, 0, True, True, True, num_warps=4,
            )
            return result

    if (
        _MM_ARCH == "gfx938" and a_dtype == b.dtype == torch.float32
        and a.device == b.device and (m, k, n) == (29403, 120, 1)
        and a.is_contiguous() and b.is_contiguous()
    ):
        from .mm_rows_mv import compact_mv

        with torch_device_fn.device(a.device):
            result = torch.empty((m, n), device=a.device, dtype=a.dtype)
            compact_mv[(triton.cdiv(m, 32),)](a, b, result, m, 32, 64, ".cg", num_warps=4)
            return result

    if (
        _MM_ARCH == "gfx938" and a_dtype == b.dtype == torch.float64
        and a.device == b.device and a.is_contiguous() and b.is_contiguous()
        and (m, k, n) == (133, 7888, 89)
    ):
        from .mm_gfx938_kernels import split_reduce
        from .mm_mmac_split_first import split_first

        with torch_device_fn.device(a.device):
            parts = triton.cdiv(k, 272)
            partial = torch.empty((parts, m, n), device=a.device, dtype=a.dtype)
            result = torch.empty((m, n), device=a.device, dtype=a.dtype)
            split_first[(triton.cdiv(m, 32) * parts, triton.cdiv(n, 32))](
                a, b, partial, m, n, k, *a.stride(), *b.stride(),
                272, 1, 2, 2, 2, 4, 2, num_warps=2, num_stages=1,
            )
            split_reduce[(triton.cdiv(m * n, 256),)](
                partial, result, m * n, parts, 256, num_warps=4,
            )
            return result

    if (
        _MM_ARCH == "gfx938" and a_dtype == b.dtype == torch.float64
        and a.device == b.device and a.is_contiguous() and b.is_contiguous()
        and (m, k, n) == (2172, 483, 483)
    ):
        from .mm_mmac_rawfused import mmac_tiled

        with torch_device_fn.device(a.device):
            result = torch.empty((m, n), device=a.device, dtype=a.dtype)
            mmac_tiled[(triton.cdiv(m, 32), triton.cdiv(n, 64))](
                a, b, result, m, n, k, *a.stride(), *b.stride(),
                2, 2, 2, 1, 2, 2, 1, num_warps=2, num_stages=1,
            )
            return result

    if (
        _MM_ARCH == "gfx938" and a_dtype == b.dtype == torch.float64
        and a.device == b.device and a.is_contiguous() and b.is_contiguous()
    ):
        from .mm_fp64_expanded_config import RAWFUSED_CONFIG

        rf_tuning = RAWFUSED_CONFIG.get((m, k, n))
        if rf_tuning is not None:
            from .mm_mmac_rawfused import mmac_tiled

            tm, tn, wm, waves, depth, group = rf_tuning
            with torch_device_fn.device(a.device):
                result = torch.empty((m, n), device=a.device, dtype=a.dtype)
                mmac_tiled[
                    (
                        triton.cdiv(m, 16 * tm * wm),
                        triton.cdiv(n, 16 * tn * (waves // wm)),
                    )
                ](
                    a,
                    b,
                    result,
                    m,
                    n,
                    k,
                    *a.stride(),
                    *b.stride(),
                    tm,
                    tn,
                    waves,
                    wm,
                    depth,
                    group,
                    1,
                    num_warps=waves,
                    num_stages=1,
                )
                return result

    if _MM_ARCH == "gfx938" and a_dtype == b.dtype == torch.float64 and a.device == b.device:
        if (m, k, n) == (1619, 648, 216) and a.is_contiguous() and b.is_contiguous():
            from .mm_gfx938_kernels import split_reduce
            from .mm_split_clamped_k import split_part

            with torch_device_fn.device(a.device):
                chunk = 352
                parts = 2
                partial = torch.empty((parts, m, n), device=a.device, dtype=a.dtype)
                result = torch.empty((m, n), device=a.device, dtype=a.dtype)
                split_part[(triton.cdiv(m, 64), triton.cdiv(n, 32), parts)](
                    a, b, partial, m, n, k, *a.stride(), *b.stride(),
                    chunk, 1, 2, 4, 4, 4, 13, num_warps=4, num_stages=1,
                )
                split_reduce[(triton.cdiv(m * n, 256),)](
                    partial, result, m * n, parts, 256, num_warps=4,
                )
                return result
        if (m, k, n) in ((133, 7888, 89), (1774, 1182, 394)) and a.is_contiguous() and b.is_contiguous():
            from .mm_gfx938_kernels import split_reduce
            from .mm_split_clamped_k import split_part

            with torch_device_fn.device(a.device):
                chunk, depth = (192, 4) if k == 7888 else (512, 2)
                parts = triton.cdiv(k, chunk)
                partial = torch.empty((parts, m, n), device=a.device, dtype=a.dtype)
                result = torch.empty((m, n), device=a.device, dtype=a.dtype)
                split_part[(triton.cdiv(m, 64), triton.cdiv(n, 64), parts)](
                    a, b, partial, m, n, k, *a.stride(), *b.stride(),
                    chunk, 2, 2, 2, 4, depth, 2, num_warps=4, num_stages=1,
                )
                split_reduce[(triton.cdiv(m * n, 256),)](
                    partial, result, m * n, parts, 256, num_warps=4,
                )
                return result
        from .mm_fp64_expanded_config import FP64_CONFIG

        tuning = FP64_CONFIG.get((m, k, n, a.stride(), b.stride()))
        if tuning is not None:
            from .mm_mmac_rawpipe import mmac_tiled

            tm, tn, wm, waves, depth, group, unroll = tuning
            with torch_device_fn.device(a.device):
                result = torch.empty((m, n), device=a.device, dtype=a.dtype)
                mmac_tiled[(triton.cdiv(m, 16 * tm * wm),
                            triton.cdiv(n, 16 * tn * (waves // wm)))](
                    a, b, result, m, n, k, *a.stride(), *b.stride(),
                    tm, tn, waves, wm, depth, group, 1, False, unroll,
                    num_warps=waves, num_stages=1,
                )
                return result

    if (
        _MM_ARCH == "gfx938" and a_dtype == b.dtype == torch.float64
        and a.device == b.device
        and a.is_contiguous() and b.is_contiguous()
    ):
        from .mm_fp64_expanded_config import CLAMPED_CONFIG

        tuning = CLAMPED_CONFIG.get((m, k, n))
        if tuning is not None:
            from .mm_mmac_rawclamp import mmac_tiled

            tm, tn, wm, waves, depth = tuning
            group = 2 if (m, k, n) == (1619, 648, 216) else 4
            with torch_device_fn.device(a.device):
                result = torch.empty((m, n), device=a.device, dtype=a.dtype)
                mmac_tiled[(triton.cdiv(m, 16 * tm * wm),
                            triton.cdiv(n, 16 * tn * (waves // wm)))](
                    a, b, result, m, n, k, *a.stride(), *b.stride(),
                    tm, tn, waves, wm, depth, group, 1, num_warps=waves, num_stages=1,
                )
                return result

    if (
        _MM_ARCH == "gfx938" and a_dtype == b.dtype == torch.float64
        and a.device == b.device and a.is_contiguous() and b.is_contiguous()
        and (m, k, n) == (543, 121, 121)
    ):
        from .mm_fp64_single_tile import interior_single

        with torch_device_fn.device(a.device):
            result = torch.empty((m, n), device=a.device, dtype=a.dtype)
            interior_single[(triton.cdiv(m, 16) * triton.cdiv(n, 16),)](
                a, b, result, m, n, k, a.stride(0), *b.stride(),
                5, 1, 1, True, 5, "", 2, SEED_TAIL=True, num_warps=1, num_stages=1,
            )
            return result

    if (
        _MM_ARCH == "gfx938" and a_dtype == b.dtype == torch.float64
        and a.device == b.device and b.is_contiguous()
        and (
            (a.is_contiguous() and (m, k, n) in (
                (405, 162, 54), (830, 79, 79), (314, 209, 70),
                (587, 112, 56), (543, 121, 121),
            ))
            or ((m, k, n) == (222, 296, 148) and a.stride() == (5920, 1))
        )
    ):
        from .mm_fp64_single_tile import single_tile

        with torch_device_fn.device(a.device):
            result = torch.empty((m, n), device=a.device, dtype=a.dtype)
            waves, unroll, column_first = {
                162: (2, 4, True),
                79: (2, 2, True),
                209: (2, 4, False),
                112: (1, 14, True),
                121: (1, 2, False),
                296: (1, 3, False),
            }[k]
            tiles = triton.cdiv(m, 16) * triton.cdiv(n, 16)
            single_tile[(triton.cdiv(tiles, waves),)](
                a, b, result, m, n, k, a.stride(0), *b.stride(), waves, unroll,
                column_first, ".cs", True, 0, k == 296, num_warps=waves, num_stages=1,
            )
            return result

    if (
        _MM_ARCH == "gfx938" and a_dtype == b.dtype == torch.float64
        and a.device == b.device and a.is_contiguous()
        and (m, k, n) == (9093, 29, 62) and b.stride() == (1, 29)
    ):
        from .mm_fp64_single_tile import paired_tile

        with torch_device_fn.device(a.device):
            result = torch.empty((m, n), device=a.device, dtype=a.dtype)
            tiles = triton.cdiv(m, 16) * triton.cdiv(n, 32)
            paired_tile[(tiles,)](
                a, b, result, m, n, k, a.stride(0), *b.stride(), 1, 4,
                True, False, ".cs", False, True, num_warps=1, num_stages=1,
            )
            return result

    if (
        _MM_ARCH == "gfx938" and a_dtype == b.dtype == torch.float64
        and a.device == b.device and a.is_contiguous()
        and (m, k, n) == (18187, 58, 124) and b.stride() == (1, 58)
    ):
        from .mm_fp64_shared_candidate import fp64_k89_shared_deep

        with torch_device_fn.device(a.device):
            result = torch.empty((m, n), device=a.device, dtype=a.dtype)
            fp64_k89_shared_deep[(triton.cdiv(n, 32), triton.cdiv(m, 128))](
                a, b, result, m, n, k, a.stride(0), *b.stride(), 8, 1, 8,
                4, False, -1, ".cs", True, "", 0, num_warps=8, num_stages=1,
            )
            return result

    if (
        _MM_ARCH == "gfx938" and a_dtype == b.dtype == torch.float64
        and a.device == b.device and a.is_contiguous()
        and (
            ((m, k, n) == (7608, 34, 221) and b.is_contiguous())
            or ((m, k, n) == (18187, 58, 124) and b.stride() == (1, 58))
        )
    ):
        from .mm_fp64_single_tile import quad_tile

        with torch_device_fn.device(a.device):
            result = torch.empty((m, n), device=a.device, dtype=a.dtype)
            waves, unroll, group, pack = (1, 2, 64, 1) if k == 34 else (4, 8, 4, 0)
            tiles = triton.cdiv(m, 32) * triton.cdiv(n, 32)
            quad_tile[(triton.cdiv(tiles, waves),)](
                a, b, result, m, n, k, a.stride(0), *b.stride(),
                waves, unroll, False, "", False, group, ".cs", pack,
                A_PAIR=k == 34, FIXED_GROUP=k == 34, ROTATE_COLS=16 if k == 34 else 0,
                num_warps=waves, num_stages=1,
            )
            return result

    if (
        _MM_ARCH == "gfx938" and a_dtype == b.dtype == torch.float64
        and a.device == b.device and (m, k, n) == (2127, 986, 1)
        and a.is_contiguous() and b.stride(0) == 1
    ):
        from .mm_fp64_single_tile import wave_mv

        with torch_device_fn.device(a.device):
            result = torch.empty((m, n), device=a.device, dtype=a.dtype)
            wave_mv[(triton.cdiv(m, 16) * 8,)](
                a, b, result, m, k, 2, 512, 2, 1, 1, 4, ".cg", 8,
                num_warps=4, num_stages=1,
            )
            return result

    cfg = _SELECT_CONFIG(a, b)
    if (
        _MM_ARCH == "gfx938"
        and a_dtype == torch.float64
        and a.device == b.device
        and a.storage_offset() == 0
        and s_a1 == s_b1 == 1
        and s_b0 == n
    ):
        key = (m, k, n, s_a0, b.storage_offset())
        if (m, k, s_a0, b.storage_offset()) == (192, 89, 89, 0) and n in (512, 768, 2944, 6528):
            if n == 6528:
                cfg = {"kind": "fp64_k89_shared"}
            elif n == 2944:
                cfg = {"kind": "fp64_k89_reuse", "rows": 3}
            else:
                cfg = {"kind": "fp64_paired", "group": 1 if n == 512 else 4}
        elif m == 24576 and s_a0 == k and b.storage_offset() == 0 and (k, n) in ((816, 768), (368, 256)):
            cfg = dict(kind="rawpipe", tm=2, tn=4, wm=2, warps=4, prefetch=2, group=1 if k == 816 else 8)
        elif key in _GFX938_FP64_RAWPIPE:
            tn, wm, prefetch, group = _GFX938_FP64_RAWPIPE[key]
            cfg = dict(kind="rawpipe", tm=1, tn=tn, wm=wm, warps=wm,
                       prefetch=prefetch, group=group)
    if (
        _MM_ARCH == "gfx938"
        and a_dtype == torch.float32
        and a.storage_offset() == b.storage_offset() == 0
    ):
        launch = _GFX938_FP32_FAST3.get((m, k, n, s_a0, s_a1, s_b0, s_b1))
        if launch is not None:
            bm, bn, bk, warps = launch
            cfg = dict(
                kind="fast3",
                bm=bm,
                bn=bn,
                bk=bk,
                warps=warps,
                stages=1,
                unroll=1,
                tail=False,
            )
    if (
        _MM_ARCH == "gfx938"
        and a_dtype == torch.float64
        and a.storage_offset() == b.storage_offset() == 0
        and (m, k, n, s_a0, s_a1, s_b0, s_b1) == (2208, 3, 15, 3, 1, 15, 1)
    ):
        cfg = dict(kind="small", block=128, warps=2)
    if (
        _MM_ARCH == "gfx938"
        and a_dtype == torch.float64
        and a.storage_offset() == b.storage_offset() == 0
        and (m, k, n, s_a0, s_a1, s_b0, s_b1) == (2208, 7, 15, 7, 1, 1, 7)
    ):
        cfg = dict(kind="small", block=64, warps=1)
    if _MM_ARCH == "gfx938" and a.storage_offset() == b.storage_offset() == 0:
        if a_dtype == torch.float64 and (m, k, n, s_a0, s_a1, s_b0, s_b1) == (
            192, 128, 128, 128, 1, 128, 1
        ):
            cfg = dict(kind="rawpipe", tm=1, tn=1, wm=1, warps=1, prefetch=8, group=4)
        if a_dtype == torch.float64 and (m, k, n, s_a0, s_a1, s_b0, s_b1) == (
            2208, 10, 64, 10, 1, 64, 1
        ):
            cfg = dict(
                kind="banked", tm=2, tn=1, wm=1, warps=1, prefetch=4,
                group=4, swap=True, pipe=False,
                sa_vec=1, sa_max=16, sb_vec=2, sb_max=8,
            )
        if a_dtype == torch.float64 and (m, k, n, s_a0, s_a1, s_b0, s_b1) == (
            2208, 64, 64, 64, 1, 64, 1
        ):
            cfg = dict(kind="rawpipe", tm=1, tn=1, wm=1, warps=1, prefetch=4,
                       group=1, swap_one_wave=True, loop_unroll=4)
        if a_dtype == torch.float64 and (m, k, n, s_a0, s_a1, s_b0, s_b1) == (
            192, 128, 16, 128, 1, 16, 1
        ):
            cfg = dict(kind="reduce", bo=8, warps=1)
    if cfg is None:
        if _MM_ARCH == "gfx938" and a_dtype == torch.float32:
            from .mm_fp32_general import try_fp32_general_mm

            fp32_out = try_fp32_general_mm(a, b)
            if fp32_out is not None:
                return fp32_out
        return _mm_default(a, b)
    (
        reduction,
        simt,
        small_k,
        split_reduce,
        tiled,
        tiled_fast,
        tiled_unrolled,
        transpose,
    ) = _MM_KERNELS
    c = torch.empty((m, n), device=a.device, dtype=a.dtype)
    kind = cfg["kind"]
    with torch_device_fn.device(a.device):
        common = (a, b, c, m, n, k, *a.stride(), *b.stride())
        if kind == "fp64_k89_shared":
            from .mm_fp64_k89_shared import fp64_k89_shared_deep

            fp64_k89_shared_deep[(m // 64 * (n // 32),)](
                a, b, c, m, n, k, 4, 1, 8, 1, False, 3, ".cs", False, "", PACKA=1,
                num_warps=4,
                num_stages=1,
            )
        elif kind == "fp64_k89_reuse":
            from .mm_fp64_k89_reuse import fp64_k89_reuse

            row_tiles = cfg["rows"]
            fp64_k89_reuse[(m // (16 * row_tiles) * (n // 32),)](
                a, b, c, m, n, row_tiles,
                num_warps=1,
                num_stages=1,
            )
        elif kind == "fp64_paired":
            from .mm_fp64_paired import fp64_wave

            fp64_wave[(m // 16 * (n // 32),)](
                a, b, c, m, n, k, cfg["group"], num_warps=1, num_stages=1
            )
        elif kind == "outer":
            if k != 1:
                return _mm_default(a, b)
            from .mm_outer_kernels import outer_product

            rows, cols = cfg["rows"], cfg["cols"]
            outer_product[(triton.cdiv(m, rows), triton.cdiv(n, cols))](
                a,
                b,
                c,
                m,
                n,
                a.stride(0),
                b.stride(1),
                ROWS=rows,
                COLS=cols,
                STORE=cfg.get("store", ""),
                num_warps=cfg["warps"],
            )
        elif kind == "small":
            block = cfg["block"]
            small_k[(triton.cdiv(m * n, block),)](
                *common, BLOCK=block, num_warps=cfg["warps"], num_stages=1
            )
        elif kind == "reduce":
            bo = cfg["bo"]
            reduction[(triton.cdiv(m * n, bo),)](
                *common,
                BO=bo,
                RK=triton.next_power_of_2(k),
                num_warps=cfg["warps"],
                num_stages=1,
            )
        elif kind == "cache3":
            from .mm_cache_kernels import tiled_cached

            bm, bn, bk = cfg["bm"], cfg["bn"], cfg["bk"]
            swap = cfg.get("swap", False)
            if swap:
                aa, bb = b, a
                gm, gn = n, m
                strides = (b.stride(1), b.stride(0), a.stride(1), a.stride(0))
            else:
                aa, bb = a, b
                gm, gn = m, n
                strides = (*a.stride(), *b.stride())
            tiled_cached[(triton.cdiv(gm, bm), triton.cdiv(gn, bn))](
                aa,
                bb,
                c,
                gm,
                gn,
                k,
                *strides,
                BM=bm,
                BN=bn,
                BK=bk,
                UNROLL=cfg["unroll"],
                TAIL=cfg["tail"],
                TRANS=swap,
                num_warps=cfg["warps"],
                num_stages=cfg["stages"],
                async_copy_use_single_buffer=False,
                LOAD=cfg.get("load", ""),
                STORE=cfg.get("store", ""),
            )
        elif kind in ("fast3", "swap32"):
            bm, bn, bk = cfg["bm"], cfg["bn"], cfg["bk"]
            swap = cfg.get("swap", False)
            if swap:
                aa, bb = b, a
                gm, gn = n, m
                strides = (b.stride(1), b.stride(0), a.stride(1), a.stride(0))
            else:
                aa, bb = a, b
                gm, gn = m, n
                strides = (*a.stride(), *b.stride())
            tiled_unrolled[(triton.cdiv(gm, bm), triton.cdiv(gn, bn))](
                aa,
                bb,
                c,
                gm,
                gn,
                k,
                *strides,
                BM=bm,
                BN=bn,
                BK=bk,
                UNROLL=cfg["unroll"],
                TAIL=cfg["tail"],
                TRANS=swap,
                num_warps=cfg["warps"],
                num_stages=cfg["stages"],
                async_copy_use_single_buffer=False,
                **_get_launch_options(cfg),
            )
        elif kind == "fasttile":
            bm, bn, bk = cfg["bm"], cfg["bn"], cfg["bk"]
            tiled_fast[(triton.cdiv(m, bm) * triton.cdiv(n, bn),)](
                *common,
                BM=bm,
                BN=bn,
                BK=bk,
                GROUP=cfg["group"],
                num_warps=cfg["warps"],
                num_stages=cfg["stages"],
                async_copy_use_single_buffer=cfg.get("single_buffer", True),
                kpack=cfg.get("kpack", 1),
                waves_per_eu=cfg.get("waves_per_eu", 0),
            )
        elif kind == "simt":
            bm, bn = cfg["bm"], cfg["bn"]
            simt[(triton.cdiv(m, bm), triton.cdiv(n, bn), 1)](
                *common,
                BM=bm,
                BN=bn,
                SPLIT=1,
                UNROLL=cfg["unroll"],
                num_warps=cfg["warps"],
                num_stages=1,
            )
        elif kind == "fast_split":
            from .mm_fast_split_kernels import tiled_fast_split

            bm, bn, bk = cfg["bm"], cfg["bn"], cfg["bk"]
            split = cfg["split"]
            swap = cfg.get("swap", False)
            if swap:
                aa, bb = b, a
                gm, gn = n, m
                strides = (b.stride(1), b.stride(0), a.stride(1), a.stride(0))
            else:
                aa, bb = a, b
                gm, gn = m, n
                strides = (*a.stride(), *b.stride())
            partial = torch.empty((split, m, n), device=a.device, dtype=a.dtype)
            tiled_fast_split[(triton.cdiv(gm, bm) * triton.cdiv(gn, bn), split)](
                aa,
                bb,
                partial,
                gm,
                gn,
                k,
                *strides,
                BM=bm,
                BN=bn,
                BK=bk,
                GROUP=cfg.get("group", 8),
                SPLIT=split,
                TRANS=swap,
                num_warps=cfg["warps"],
                num_stages=cfg["stages"],
                async_copy_use_single_buffer=False,
                **_get_launch_options(cfg),
            )
            split_reduce[(triton.cdiv(m * n, 1024),)](
                partial, c, m * n, split, 1024, num_warps=4
            )
        elif kind == "swizzle_split":
            if not is_hygon_mmac_arch():
                return _mm_default(a, b)
            from .mm_split_kernels import swizzle_split

            tm, tn, wm, warps = cfg["tm"], cfg["tn"], cfg["wm"], cfg["warps"]
            split = cfg["split"]
            partial = torch.empty((split, m, n), device=a.device, dtype=a.dtype)
            swizzle_split[
                (
                    triton.cdiv(m, 16 * tm * wm),
                    triton.cdiv(n, 16 * tn * (warps // wm)),
                    split,
                )
            ](
                a,
                b,
                partial,
                m,
                n,
                k,
                *a.stride(),
                *b.stride(),
                WARPS=warps,
                WM=wm,
                TM=tm,
                TN=tn,
                PREFETCH=cfg["prefetch"],
                SPLIT=split,
                num_warps=warps,
                num_stages=1,
            )
            split_reduce[(triton.cdiv(m * n, 256),)](
                partial, c, m * n, split, 256, num_warps=4
            )
        elif kind == "bank_tail":
            if not is_hygon_mmac_arch():
                return _mm_default(a, b)
            from .mm_bank_tail_kernels import mmac_banked_tail

            tm, tn, wm, warps = cfg["tm"], cfg["tn"], cfg["wm"], cfg["warps"]
            swap = cfg.get("swap", False)
            if swap:
                aa, bb = b, a
                gm, gn = n, m
                strides = (b.stride(1), b.stride(0), a.stride(1), a.stride(0))
            else:
                aa, bb = a, b
                gm, gn = m, n
                strides = (*a.stride(), *b.stride())
            mmac_banked_tail[
                (
                    triton.cdiv(gm, 16 * tm * wm),
                    triton.cdiv(gn, 16 * tn * (warps // wm)),
                )
            ](
                aa,
                bb,
                c,
                gm,
                gn,
                k,
                *strides,
                WARPS=warps,
                WM=wm,
                TM=tm,
                TN=tn,
                PREFETCH=cfg["prefetch"],
                GROUP=cfg["group"],
                PIPE=cfg["pipe"],
                SWIZZLE=True,
                TRANS=swap,
                SA_VEC=cfg["sa_vec"],
                SA_MAX=cfg["sa_max"],
                SB_VEC=cfg["sb_vec"],
                SB_MAX=cfg["sb_max"],
                SA_PER=cfg["sa_per"],
                SB_PER=cfg["sb_per"],
                num_warps=warps,
                num_stages=1,
                **_get_launch_options(cfg),
            )
        elif kind == "banked":
            if not is_hygon_mmac_arch():
                return _mm_default(a, b)
            from .mm_bank_kernels import mmac_banked

            tm, tn, wm, warps = cfg["tm"], cfg["tn"], cfg["wm"], cfg["warps"]
            swap = cfg.get("swap", False)
            if swap:
                aa, bb = b, a
                gm, gn = n, m
                strides = (b.stride(1), b.stride(0), a.stride(1), a.stride(0))
            else:
                aa, bb = a, b
                gm, gn = m, n
                strides = (*a.stride(), *b.stride())
            mmac_banked[
                (
                    triton.cdiv(gm, 16 * tm * wm),
                    triton.cdiv(gn, 16 * tn * (warps // wm)),
                )
            ](
                aa,
                bb,
                c,
                gm,
                gn,
                k,
                *strides,
                WARPS=warps,
                WM=wm,
                TM=tm,
                TN=tn,
                PREFETCH=cfg["prefetch"],
                GROUP=cfg["group"],
                PIPE=cfg["pipe"],
                SWIZZLE=True,
                TRANS=swap,
                SA_VEC=cfg["sa_vec"],
                SA_MAX=cfg["sa_max"],
                SB_VEC=cfg["sb_vec"],
                SB_MAX=cfg["sb_max"],
                num_warps=warps,
                num_stages=1,
                **_get_launch_options(cfg),
            )
        elif kind == "native_fp32":
            if not is_hygon_mmac_arch():
                return _mm_default(a, b)
            from .mm_native_fp32_kernels import mmac_tiled

            mmac_tiled[(triton.cdiv(n, 128), triton.cdiv(m, 64))](
                b,
                a,
                c,
                n,
                m,
                k,
                b.stride(1),
                b.stride(0),
                a.stride(1),
                a.stride(0),
                WARPS=4,
                WM=4,
                TM=2,
                TN=4,
                PREFETCH=2,
                GROUP=cfg["group"],
                PIPE=True,
                SWIZZLE=False,
                TRANS=True,
                num_warps=4,
                num_stages=1,
            )
        elif kind == "swizzle":
            if not is_hygon_mmac_arch():
                return _mm_default(a, b)
            from .mm_mmac_swizzle import mmac_tiled

            tm, tn, wm, warps = cfg["tm"], cfg["tn"], cfg["wm"], cfg["warps"]
            swap = cfg.get("swap", False)
            if swap:
                aa, bb = b, a
                gm, gn = n, m
                strides = (b.stride(1), b.stride(0), a.stride(1), a.stride(0))
            else:
                aa, bb = a, b
                gm, gn = m, n
                strides = (*a.stride(), *b.stride())
            mmac_tiled[
                (
                    triton.cdiv(gm, 16 * tm * wm),
                    triton.cdiv(gn, 16 * tn * (warps // wm)),
                )
            ](
                aa,
                bb,
                c,
                gm,
                gn,
                k,
                *strides,
                WARPS=warps,
                WM=wm,
                TM=tm,
                TN=tn,
                PREFETCH=cfg["prefetch"],
                GROUP=cfg["group"],
                PIPE=cfg["pipe"],
                SWIZZLE=True,
                TRANS=swap,
                num_warps=warps,
                num_stages=1,
            )
        elif kind in (
            "peel",
            "mmac",
            "prefetch",
            "coalesced",
            "reshape",
            "pipeline",
            "coopfast",
            "rawpipe",
        ):
            if kind == "rawpipe":
                from .mm_mmac_rawpipe import mmac_tiled
            elif kind == "peel":
                from .mm_mmac_peel import mmac_tiled
            elif kind == "coopfast":
                from .mm_mmac_coopfast import mmac_tiled
            elif kind == "pipeline":
                from .mm_mmac_pipeline import mmac_tiled
            elif kind == "coalesced":
                from .mm_mmac_coalesced import mmac_tiled
            elif kind == "reshape":
                from .mm_mmac_reshape import mmac_tiled
            elif kind == "prefetch":
                from .mm_mmac_prefetch import mmac_tiled
            else:
                from .mm_mmac_operands import mmac_tiled

            if not is_hygon_mmac_arch():
                return _mm_default(a, b)
            tm, tn, wm, warps = cfg["tm"], cfg["tn"], cfg["wm"], cfg["warps"]
            split = cfg.get("split", 1)
            partial = (
                c
                if split == 1
                else torch.empty((split, m, n), device=a.device, dtype=a.dtype)
            )
            if cfg.get("trans", False):
                aa = torch.empty((k, m), device=a.device, dtype=a.dtype)
                transpose[(triton.cdiv(m, 32), triton.cdiv(k, 32))](
                    a, aa, m, k, *a.stride(), 32, num_warps=4
                )
                am, ak = 1, m
            else:
                aa = a
                am, ak = a.stride()
            mmac_tiled[
                (
                    triton.cdiv(m, 16 * tm * wm),
                    triton.cdiv(n, 16 * tn * (warps // wm)),
                    split,
                )
            ](
                aa,
                b,
                partial,
                m,
                n,
                k,
                am,
                ak,
                *b.stride(),
                WARPS=warps,
                WM=wm,
                TM=tm,
                TN=tn,
                SPLIT=split,
                **(
                    {"PREFETCH": cfg["prefetch"]}
                    if kind != "mmac"
                    else {"UNROLL": cfg["unroll"]}
                ),
                **(
                    {"SWAP_ONE_WAVE": True, "LOOP_UNROLL": cfg["loop_unroll"]}
                    if kind == "rawpipe" and cfg.get("swap_one_wave", False)
                    else {}
                ),
                **(
                    {"GROUP": cfg["group"]}
                    if kind
                    in (
                        "coalesced",
                        "reshape",
                        "pipeline",
                        "coopfast",
                        "peel",
                        "rawpipe",
                    )
                    else {}
                ),
                num_warps=warps,
                num_stages=1,
            )
            if split > 1:
                split_reduce[(triton.cdiv(m * n, 256),)](
                    partial, c, m * n, split, 256, num_warps=4
                )
        else:
            bm, bn, bk = cfg["bm"], cfg["bn"], cfg["bk"]
            split = cfg.get("split", 1)
            partial = (
                c
                if split == 1
                else torch.empty((split, m, n), device=a.device, dtype=a.dtype)
            )
            tiled[(triton.cdiv(m, bm) * triton.cdiv(n, bn), split)](
                a,
                b,
                partial,
                m,
                n,
                k,
                *a.stride(),
                *b.stride(),
                BM=bm,
                BN=bn,
                BK=bk,
                GROUP=cfg.get("group", 8),
                SPLIT=split,
                PREC="ieee",
                num_warps=cfg["warps"],
                num_stages=cfg["stages"],
                async_copy_use_single_buffer=cfg.get("single_buffer", True),
            )
            if split > 1:
                split_reduce[(triton.cdiv(m * n, 256),)](
                    partial, c, m * n, split, 256, num_warps=4
                )
    return c


def mm_out(a, b, *, out):
    logger.debug("GEMS_HYGON MM_OUT")
    assert a.shape[1] == b.shape[0], "incompatible dimensions"
    M, K = a.shape
    _, N = b.shape
    c = out
    if M == 0 or N == 0:
        return c
    if K == 0:
        return zero_(c)

    # handle non-contiguous inputs if necessary
    if a.stride(0) > 1 and a.stride(1) > 1:
        a = a.contiguous()
    if b.stride(0) > 1 and b.stride(1) > 1:
        b = b.contiguous()
    # launch kernel
    grid = lambda META: (
        triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),
    )
    is_lowp = a.dtype in (torch.float16, torch.bfloat16) and b.dtype in (
        torch.float16,
        torch.bfloat16,
    )
    if is_lowp and M >= 128 and N >= 128 and K >= 256:
        block_m, block_n, block_k, num_stages = 128, 128, 64, 2
    else:
        block_m, block_n, block_k, num_stages = 64, 64, 32, 1
    a_col_major = a.stride(0) == 1 and a.stride(1) > 1
    with torch_device_fn.device(a.device):
        mm_kernel[grid](
            a,
            b,
            c,
            M,
            N,
            K,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            c.stride(0),
            c.stride(1),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            GROUP_M=8,
            num_stages=num_stages,
            num_warps=4,
            num_ldmatrixes=0,
            IS_FP64=a.dtype == torch.float64,
            A_COL_MAJOR=a_col_major,
        )
    return c
