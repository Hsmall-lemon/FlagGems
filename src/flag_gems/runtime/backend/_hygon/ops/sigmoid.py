# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import logging

import torch
import triton
import triton.language as tl
from torch._prims_common import is_non_overlapping_and_dense
from triton.language.extra.hip.libdevice import fast_dividef

from flag_gems.ops.sigmoid import sigmoid as generic_sigmoid
from flag_gems.runtime import torch_device_fn

from ..arch import get_hygon_arch

logger = logging.getLogger(__name__)
_DEVICE_TYPES = ("cuda", torch._C._get_privateuse1_backend_name())


@triton.jit
def _sigmoid_fp32_dense_kernel(
    inp, out, n_elements, BLOCK: tl.constexpr, HAS_TAIL: tl.constexpr
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements if HAS_TAIL else None
    x = tl.load(inp + offsets, mask=mask)
    denominator = 1.0 + tl.exp2(x * -1.4426950408889634)
    # Rescale very large denominators so the reciprocal instruction produces
    # a normal intermediate. The final multiply restores subnormal results.
    scale = tl.where(denominator >= 2.0**126, 2.0**-32, 1.0)
    reciprocal = fast_dividef(1.0, denominator * scale)
    tl.store(out + offsets, reciprocal * scale, mask)


def sigmoid(inp):
    logger.debug("GEMS_HYGON SIGMOID")
    if (
        type(inp) is torch.Tensor
        and inp.layout == torch.strided
        and inp.device.type in _DEVICE_TYPES
        and inp.dtype == torch.float32
        and not inp.requires_grad
        and not inp.is_neg()
        and 0 < inp.numel() <= 2**31 - 1
        and is_non_overlapping_and_dense(inp)
    ):
        with torch_device_fn.device(inp.device):
            if get_hygon_arch(inp.device) == "gfx938":
                n_elements = inp.numel()
                block, warps = (256, 1) if n_elements <= 32768 else (512, 2)
                # Each physical element has the same input and output offset
                # for a dense tensor with preserved strides.
                out = torch.empty_like(inp, memory_format=torch.preserve_format)
                _sigmoid_fp32_dense_kernel[(triton.cdiv(n_elements, block),)](
                    inp,
                    out,
                    n_elements,
                    block,
                    n_elements % block != 0,
                    num_warps=warps,
                )
                logger.debug("GEMS_HYGON SIGMOID_DENSE")
                return out

    logger.debug("GEMS_HYGON SIGMOID_GENERIC")
    return generic_sigmoid(inp)
