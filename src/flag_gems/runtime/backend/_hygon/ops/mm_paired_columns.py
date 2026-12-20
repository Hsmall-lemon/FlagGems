import triton
import triton.language as tl
from .mm_mmac_peel import pack64, unpack64


@triton.constexpr_function
def _fused_inst_2x1(p):
    inst = []
    for ki in range(p):
        r0 = 16 + ki * 6
        r1 = 18 + ki * 6
        lf = 20 + ki * 6
        inst.append(f"v_mmac_16x16x4_f64 v[0:7], v[{r0}:{r0 + 1}], v[{lf}:{lf + 1}], v[0:7]")
        inst.append(f"v_mmac_16x16x4_f64 v[8:15], v[{r1}:{r1 + 1}], v[{lf}:{lf + 1}], v[8:15]")
    return "\n".join(inst)


@triton.constexpr_function
def _fused_cons_2x1(p):
    return ",".join(
        [f"={{v{i}}}" for i in range(16)]
        + [f"{{v{i}}}" for i in range(16, 16 + p * 6)]
        + [str(i) for i in range(16)]
    )


@triton.jit
def _compute_2x1(right, left, acc, P: tl.constexpr):
    data = ()
    accum = ()
    for ki in tl.static_range(P):
        data += unpack64(right[ki * 2]) + unpack64(right[ki * 2 + 1]) + unpack64(left[ki])
    for slot in tl.static_range(8):
        accum += unpack64(acc[slot])
    packed = tl.inline_asm_elementwise(
        _fused_inst_2x1(P),
        _fused_cons_2x1(P),
        data + accum,
        dtype=(tl.uint32,) * 16,
        is_pure=True,
        pack=1,
    )
    res = ()
    for slot in tl.static_range(8):
        res += (pack64(packed[slot * 2], packed[slot * 2 + 1]),)
    return res


@triton.jit
def paired_columns(a, b, out, K: tl.constexpr, N: tl.constexpr,
                   P: tl.constexpr, GROUP: tl.constexpr, UNROLL: tl.constexpr,
                   PACK_A: tl.constexpr):
    tl.static_assert(K % (4 * P) == 0 and P % 2 == 0 and N % 32 == 0)
    pid = tl.program_id(0)
    row_tile = pid // (GROUP * (N // 32)) * GROUP + pid % GROUP
    col_tile = pid // GROUP % (N // 32)
    lane = tl.arange(0, 64)
    pair = tl.arange(0, 128)
    col = col_tile * 32 + pair % 32
    acc = ()
    for i in tl.static_range(8):
        acc += (tl.full((64,), 0, tl.float64),)
    for block in tl.range(0, K // (4 * P), loop_unroll_factor=UNROLL):
        left = ()
        right = ()
        for i in tl.static_range(P // 2):
            start = block * (4 * P) + 8 * i
            if PACK_A:
                x = tl.load(a + (row_tile * 16 + pair // 8) * K + start + pair % 8)
                lo, hi = tl.split(tl.reshape(x, (64, 2)))
                source = lane % 16 * 4 + lane // 16
                left += (tl.gather(lo, source, 0), tl.gather(hi, source, 0))
            else:
                pos = (row_tile * 16 + lane % 16) * K + start + lane // 16
                left += (tl.load(a + pos), tl.load(a + pos + 4))
            for j in tl.static_range(2):
                if PACK_A:
                    depth = start + 2 * (pair // 32) + j
                else:
                    depth = start + pair // 32 + 4 * j
                y = tl.load(b + depth * N + col)
                even, odd = tl.split(tl.reshape(y, (64, 2)))
                right += (even, odd)
        acc = _compute_2x1(right, left, acc, P)
    for slot in tl.static_range(4):
        row = row_tile * 16 + pair // 32 + slot * 4
        tl.store(out + row * N + col, tl.interleave(acc[slot], acc[slot + 4]))


@triton.jit
def paired_columns_clamped(
    a,
    b,
    out,
    M: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    P: tl.constexpr,
    GROUP: tl.constexpr,
    UNROLL: tl.constexpr,
):
    tl.static_assert(K % (4 * P) == 0 and P % 2 == 0)
    pid = tl.program_id(0)
    nm = tl.cdiv(M, 16)
    nn = tl.cdiv(N, 32)
    ng = GROUP * nn
    gid = pid // ng
    fm = gid * GROUP
    gs = tl.minimum(nm - fm, GROUP)
    row_tile = fm + (pid % ng) % gs
    col_tile = (pid % ng) // gs
    lane = tl.arange(0, 64)
    pair = tl.arange(0, 128)
    col = col_tile * 32 + pair % 32
    col_c = tl.minimum(col, N - 1)
    acc = ()
    for _ in tl.static_range(8):
        acc += (tl.full((64,), 0, tl.float64),)
    for block in tl.range(0, K // (4 * P), loop_unroll_factor=UNROLL):
        left = ()
        right = ()
        for i in tl.static_range(P // 2):
            start = block * (4 * P) + 8 * i
            r_a = tl.minimum(row_tile * 16 + pair // 8, M - 1)
            x = tl.load(a + r_a * K + start + pair % 8)
            lo, hi = tl.split(tl.reshape(x, (64, 2)))
            source = lane % 16 * 4 + lane // 16
            left += (tl.gather(lo, source, 0), tl.gather(hi, source, 0))
            for j in tl.static_range(2):
                depth = start + 2 * (pair // 32) + j
                y = tl.load(b + depth * N + col_c)
                even, odd = tl.split(tl.reshape(y, (64, 2)))
                right += (even, odd)
        acc = _compute_2x1(right, left, acc, P)
    for slot in tl.static_range(4):
        row = row_tile * 16 + pair // 32 + slot * 4
        tl.store(
            out + row * N + col,
            tl.interleave(acc[slot], acc[slot + 4]),
            mask=(row < M) & (col < N),
        )
