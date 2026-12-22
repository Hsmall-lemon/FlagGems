# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fast single-kernel last-dimension constant_pad_nd (including complex64/128) for Hygon HCU."""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.pad import constant_pad_nd as _generic_constant_pad_nd
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _pad_lastdim_2d_kernel(
    in_ptr,
    out_ptr,
    rows,
    in_cols,
    out_cols,
    pad_l,
    val,
    BLOCK_C: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
):
    r0 = tl.program_id(0) * ROWS_PER_CTA
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    cm = c < out_cols
    in_c = c - pad_l
    valid_in = (in_c >= 0) & (in_c < in_cols)
    v_fill = tl.full((BLOCK_C,), val, in_ptr.dtype.element_ty)
    for ri in tl.static_range(ROWS_PER_CTA):
        r = r0 + ri
        if r < rows:
            x = tl.load(in_ptr + r * in_cols + in_c, mask=valid_in, other=val)
            out = tl.where(valid_in, x, v_fill)
            tl.store(out_ptr + r * out_cols + c, out, mask=cm)


def _try_fast_lastdim_pad(self: torch.Tensor, pad_list, value):
    if (
        len(pad_list) != 2
        or self.ndim < 1
        or not self.is_contiguous()
        or self.device.type not in ("cuda", "flagos")
        or self.is_neg()
        or self.is_conj()
        or self._is_zerotensor()
    ):
        return None
    pad_l, pad_r = int(pad_list[0]), int(pad_list[1])
    in_cols = self.shape[-1]
    out_cols = in_cols + pad_l + pad_r
    if out_cols <= 0 or pad_l < 0 or pad_r < 0:
        return None
    out_shape = (*self.shape[:-1], out_cols)
    rows = self.numel() // in_cols if in_cols > 0 else 0
    if rows == 0 or rows * out_cols >= 2**30:
        return None

    # Complex64 zero-pad fast path: view as contiguous int64 (single 64-bit word per complex element!)
    if self.dtype == torch.complex64:
        cval = complex(value if value is not None else 0.0)
        if cval.real != 0.0 or cval.imag != 0.0:
            return None
        out = torch.empty(out_shape, device=self.device, dtype=self.dtype)
        in_i64 = self.view(torch.int64).reshape(rows, in_cols)
        out_i64 = out.view(torch.int64).reshape(rows, out_cols)
        bc = min(512, max(64, triton.next_power_of_2(out_cols)))
        warps = 1 if bc <= 128 else (2 if bc <= 256 else 4)
        with torch_device_fn.device(self.device):
            _pad_lastdim_2d_kernel[(rows, triton.cdiv(out_cols, bc))](
                in_i64,
                out_i64,
                rows,
                in_cols,
                out_cols,
                pad_l,
                0,
                BLOCK_C=bc,
                ROWS_PER_CTA=1,
                num_warps=warps,
                num_stages=1,
            )
        return out

    # Real float/int fast path
    if self.is_complex() or self.dtype == torch.bool:
        return None
    fill_val = 0 if value is None else value
    if self.dtype.is_floating_point:
        fill_val = float(fill_val)
    else:
        fill_val = int(fill_val)
    out = torch.empty(out_shape, device=self.device, dtype=self.dtype)
    in_2d = self.reshape(rows, in_cols)
    out_2d = out.reshape(rows, out_cols)
    bc = min(512, max(64, triton.next_power_of_2(out_cols)))
    warps = 1 if bc <= 128 else (2 if bc <= 256 else 4)
    with torch_device_fn.device(self.device):
        _pad_lastdim_2d_kernel[(rows, triton.cdiv(out_cols, bc))](
            in_2d,
            out_2d,
            rows,
            in_cols,
            out_cols,
            pad_l,
            fill_val,
            BLOCK_C=bc,
            ROWS_PER_CTA=1,
            num_warps=warps,
            num_stages=1,
        )
    return out


def constant_pad_nd(self, pad_list, value=0):
    logger.debug("GEMS_HYGON CONSTANT_PAD_ND")
    if not (torch.is_grad_enabled() and self.requires_grad):
        res = _try_fast_lastdim_pad(self, pad_list, value)
        if res is not None:
            return res
    return _generic_constant_pad_nd(self, pad_list, value=value)
