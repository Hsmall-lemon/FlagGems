# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fast pure-Triton in-place zero_ for Hygon HCU (gfx938)."""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.zeros import zero_ as _generic_zero_
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _zero_flat_small_kernel(ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    z = tl.zeros((BLOCK,), dtype=ptr.dtype.element_ty)
    tl.store(ptr + offs, z, mask=offs < n)


@libentry()
@triton.jit
def _zero_flat_vec_kernel(ptr, n, BLOCK: tl.constexpr, CST: tl.constexpr):
    base = tl.program_id(0) * BLOCK
    offs = base + tl.arange(0, BLOCK)
    z = tl.zeros((BLOCK,), dtype=ptr.dtype.element_ty)
    if base + BLOCK <= n:
        if CST != "":
            tl.store(ptr + offs, z, cache_modifier=CST)
        else:
            tl.store(ptr + offs, z)
    else:
        tl.store(ptr + offs, z, mask=offs < n)


def zero_(x: torch.Tensor) -> torch.Tensor:
    logger.debug("GEMS_HYGON ZERO_")
    n = x.numel()
    if n == 0:
        return x
    if (
        not x.is_contiguous()
        or x.device.type not in ("cuda", "flagos")
        or x.is_neg()
        or x._is_zerotensor()
    ):
        return _generic_zero_(x)

    nbytes = n * x.element_size()
    # Reinterpret contiguous buffer as int64 (8B) or int32 (4B) when aligned to
    # maximize store width and handle complex64/complex128 in a single pass.
    if nbytes % 8 == 0 and x.data_ptr() % 8 == 0:
        n_words = nbytes // 8
        if n_words < 2**30:
            buf = x.view(torch.uint8).reshape(-1).view(torch.int64)
            with torch_device_fn.device(x.device):
                if n_words <= 16384:
                    blk = 256 if n_words > 512 else 64
                    _zero_flat_small_kernel[(triton.cdiv(n_words, blk),)](
                        buf, n_words, BLOCK=blk, num_warps=1, num_stages=1
                    )
                else:
                    blk, warps = (512, 2) if n_words <= 131072 else (512, 4)
                    cst = ".cs" if nbytes >= 4 * 1024 * 1024 else ""
                    _zero_flat_vec_kernel[(triton.cdiv(n_words, blk),)](
                        buf, n_words, BLOCK=blk, CST=cst, num_warps=warps, num_stages=1
                    )
            return x
    if nbytes % 4 == 0 and x.data_ptr() % 4 == 0:
        n_words = nbytes // 4
        if n_words < 2**30:
            buf = x.view(torch.uint8).reshape(-1).view(torch.int32)
            with torch_device_fn.device(x.device):
                if n_words <= 32768:
                    blk = 256 if n_words > 512 else 64
                    _zero_flat_small_kernel[(triton.cdiv(n_words, blk),)](
                        buf, n_words, BLOCK=blk, num_warps=1, num_stages=1
                    )
                else:
                    blk, warps = (512, 2) if n_words <= 262144 else (1024, 4)
                    cst = ".cs" if nbytes >= 4 * 1024 * 1024 else ""
                    _zero_flat_vec_kernel[(triton.cdiv(n_words, blk),)](
                        buf, n_words, BLOCK=blk, CST=cst, num_warps=warps, num_stages=1
                    )
            return x

    return _generic_zero_(x)
