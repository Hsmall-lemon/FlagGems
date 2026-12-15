import triton
import triton.language as tl


@triton.jit
def vector_reduce(A, B, C, K: tl.constexpr, STRIDE: tl.constexpr,
                  BLOCK: tl.constexpr, CACHE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0, C.dtype.element_ty)
    for part in tl.static_range(K // BLOCK):
        depth = part * BLOCK + col
        a = tl.load(A + row * STRIDE + depth, cache_modifier=CACHE)
        b = tl.load(B + depth)
        acc = tl.fma(a, b, acc)
    if K % BLOCK:
        depth = (K // BLOCK) * BLOCK + col
        a = tl.load(A + row * STRIDE + depth, depth < K, 0, cache_modifier=CACHE)
        b = tl.load(B + depth, depth < K, 0)
        acc = tl.fma(a, b, acc)
    tl.store(C + row, tl.sum(acc, 0))
