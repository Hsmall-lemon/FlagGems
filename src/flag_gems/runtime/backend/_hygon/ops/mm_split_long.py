import triton
import triton.language as tl
from .mm_mmac_rawpipe import mmac_tiled


@triton.jit
def long_partial(a, b, partial, PARTS: tl.constexpr, TM: tl.constexpr,
                 TN: tl.constexpr, WM: tl.constexpr, W: tl.constexpr, P: tl.constexpr):
    tl.static_assert(11392 % PARTS == 0)
    size: tl.constexpr = 11392 // PARTS
    part = tl.program_id(2)
    mmac_tiled(a + part * size, b + part * size * 128, partial + part * 192 * 128,
               192, 128, size, 11392, 1, 128, 1, TM, TN, W, WM, P, 1, 1)


@triton.jit
def long_sum(partial, result, PARTS: tl.constexpr):
    pos = tl.program_id(0) * 128 + tl.arange(0, 128)
    src = tl.arange(0, PARTS)[:, None] * 24576 + pos[None, :]
    tl.store(result + pos, tl.sum(tl.load(partial + src), axis=0))


def launch(a, b, partial, out, parts, tm, tn, wm, waves, depth):
    grid = (triton.cdiv(12, tm * wm), triton.cdiv(8, tn * (waves // wm)), parts)
    long_partial[grid](a, b, partial, parts, tm, tn, wm, waves, depth,
                       num_warps=waves, num_stages=1)
    long_sum[(192,)](partial, out, parts, num_warps=4)
    return out
