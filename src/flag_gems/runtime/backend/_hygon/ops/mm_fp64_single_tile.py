import triton
from triton.experimental import gluon as g
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import BlockedLayout, SliceLayout
from triton.language import range as scheduled_range
from triton.experimental.gluon.language.amd import _layouts as amd_layouts

# Older FlagTree Gluon builds use the AMD names for these layouts.
if not hasattr(amd_layouts, "HCUMFMALayout"):
    amd_layouts.HCUMFMALayout = amd_layouts.AMDMFMALayout
if not hasattr(amd_layouts, "HCUWMMALayout"):
    amd_layouts.HCUWMMALayout = amd_layouts.AMDWMMALayout

@g.jit
def _unpack(values):
    bits = values.to(gl.uint64, bitcast=True)
    return (bits.to(gl.uint32), (bits >> 32).to(gl.uint32))


@g.jit
def _pack(lo, hi):
    return (lo.to(gl.uint64) | (hi.to(gl.uint64) << 32)).to(gl.float64, bitcast=True)


@g.jit
def _shuffle_pair(v0, v1, source):
    words = _unpack(v0) + _unpack(v1)
    p0, p1, p2, p3 = gl.inline_asm_elementwise(
        "ds_bpermute_b32 $0, $4, $5\n\t"
        "ds_bpermute_b32 $1, $4, $6\n\t"
        "ds_bpermute_b32 $2, $4, $7\n\t"
        "ds_bpermute_b32 $3, $4, $8\n\t"
        "s_waitcnt lgkmcnt(0)",
        "=&v,=&v,=&v,=&v,v,v,v,v,v", (source * 4,) + words,
        dtype=(gl.uint32, gl.uint32, gl.uint32, gl.uint32), is_pure=True, pack=1,
    )
    return _pack(p0, p1), _pack(p2, p3)


@triton.constexpr_function
def mmac_constraints():
    outputs = [f"={{v{i}}}" for i in range(16)]
    operands = [f"{{v{i}}}" for i in range(16, 28)]
    return ",".join(outputs + operands + [str(i) for i in range(16)])


@g.jit
def _accumulate(a0, a1, b0, b1, b2, b3, acc):
    operands = _unpack(b0) + _unpack(b1) + _unpack(b2) + _unpack(b3) + _unpack(a0) + _unpack(a1)
    values = ()
    for i in gl.static_range(8):
        values += _unpack(acc[i])
    out = gl.inline_asm_elementwise(
        "v_mmac_16x16x4_f64 v[0:7], v[16:17], v[24:25], v[0:7]\n\t"
        "v_mmac_16x16x4_f64 v[8:15], v[18:19], v[24:25], v[8:15]\n\t"
        "v_mmac_16x16x4_f64 v[0:7], v[20:21], v[26:27], v[0:7]\n\t"
        "v_mmac_16x16x4_f64 v[8:15], v[22:23], v[26:27], v[8:15]",
        mmac_constraints(), operands + values,
        dtype=(gl.uint32, gl.uint32, gl.uint32, gl.uint32,
               gl.uint32, gl.uint32, gl.uint32, gl.uint32,
               gl.uint32, gl.uint32, gl.uint32, gl.uint32,
               gl.uint32, gl.uint32, gl.uint32, gl.uint32),
        is_pure=True, pack=1,
    )
    packed = ()
    for i in gl.static_range(8):
        packed += (_pack(out[2 * i], out[2 * i + 1]),)
    return packed


@triton.constexpr_function
def wave_constraints():
    outputs = [f"={{v{i}}}" for i in range(8)]
    operands = [f"{{v{i}}}" for i in range(8, 16)]
    return ",".join(outputs + operands + [str(i) for i in range(8)])


@g.jit
def _wave_pair(a0, a1, b0, b1, acc):
    args = _unpack(b0) + _unpack(a0) + _unpack(b1) + _unpack(a1)
    for i in gl.static_range(4):
        args += _unpack(acc[i])
    out = gl.inline_asm_elementwise(
        "v_mmac_16x16x4_f64 v[0:7], v[8:9], v[10:11], v[0:7]\n\t"
        "v_mmac_16x16x4_f64 v[0:7], v[12:13], v[14:15], v[0:7]",
        wave_constraints(), args,
        dtype=(gl.uint32, gl.uint32, gl.uint32, gl.uint32,
               gl.uint32, gl.uint32, gl.uint32, gl.uint32),
        is_pure=True, pack=1,
    )
    return (_pack(out[0], out[1]), _pack(out[2], out[3]),
            _pack(out[4], out[5]), _pack(out[6], out[7]))


@g.jit
def single_tile(
    a, b, out, M: gl.constexpr, N: gl.constexpr, K: gl.constexpr,
    AM: gl.constexpr, BK: gl.constexpr, BN: gl.constexpr,
    WAVES: gl.constexpr, UNROLL: gl.constexpr, RASTER: gl.constexpr, STORE: gl.constexpr,
    CLAMP: gl.constexpr = False, CHUNK: gl.constexpr = 0,
    PEEL: gl.constexpr = False, PACK_STORE: gl.constexpr = 0,
    COALESCE_A: gl.constexpr = False, BURST: gl.constexpr = False,
    LOCAL_SPLIT: gl.constexpr = False, SCALAR_TAIL: gl.constexpr = False,
    ROW_GROUP: gl.constexpr = 0, STAGES: gl.constexpr = 1,
    INTERIOR: gl.constexpr = False, BACK_SHIFT: gl.constexpr = False,
    SCALAR_BASE: gl.constexpr = False, SEED_TAIL: gl.constexpr = False,
    tile_index=None,
):
    layout: gl.constexpr = BlockedLayout([1], [64], [WAVES], [0])
    physical = gl.arange(0, 64 * WAVES, layout=layout)
    lane = physical % 64
    pid = gl.program_id(0) if tile_index is None else tile_index
    tile = pid if LOCAL_SPLIT else pid * WAVES + physical // 64
    MB: gl.constexpr = (M + 15) // 16
    NB: gl.constexpr = (N + 15) // 16
    if ROW_GROUP:
        tile_m, tile_n = quad_order(tile, MB, NB, ROW_GROUP)
    elif RASTER:
        tile_m, tile_n = tile % MB, tile // MB
    else:
        tile_m, tile_n = tile // NB, tile % NB
    row_start = tile_m * 16
    col_start = tile_n * 16
    row_base = gl.minimum(row_start, M - 16) if BACK_SHIFT else row_start
    col_base = gl.minimum(col_start, N - 16) if BACK_SHIFT else col_start
    row = row_base + lane % 16
    col = col_base + lane % 16
    arow = gl.minimum(row, M - 1) if CLAMP else row
    bcol = gl.minimum(col, N - 1) if CLAMP else col
    depth = (lane // 16) * 2
    if COALESCE_A:
        pairs: gl.constexpr = BlockedLayout([1, 2], [64, 1], [WAVES, 1], [1, 0])
        load_row = gl.minimum(tile_m * 16 + lane // 4, M - 1)
        load_row = gl.convert_layout(load_row, SliceLayout(1, pairs))
        load_depth = gl.convert_layout((lane % 4) * 2, SliceLayout(1, pairs))
        pair_elem = gl.arange(0, 2, layout=SliceLayout(0, pairs))
        shuffle = (lane % 16) * 4 + lane // 16
    zero = gl.full((64 * WAVES,), 0, gl.float64, layout)
    acc = (zero, zero, zero, zero)
    if SEED_TAIL:
        gl.static_assert(K % 8 == 1 and not CHUNK and not LOCAL_SPLIT and not SCALAR_TAIL)
        b_tail = gl.load(b + (K - 1) * BK + gl.minimum(col, N - 1) * BN)
        seed = ()
        for slot in gl.static_range(4):
            dst_row = row_base + lane // 16 + 4 * slot
            a_tail = gl.load(a + gl.minimum(dst_row, M - 1) * AM + K - 1)
            seed += (a_tail * b_tail,)
        acc = seed
    gl.static_assert(not LOCAL_SPLIT or (not CHUNK and not PEEL and not PACK_STORE))
    tile_k: gl.constexpr = ((K + 8 * WAVES - 1) // (8 * WAVES) * 8) if LOCAL_SPLIT else (CHUNK if CHUNK else K - int(SEED_TAIL))
    start = physical // 64 * tile_k if LOCAL_SPLIT else (gl.program_id(1) * CHUNK if CHUNK else 0)
    stop = gl.minimum(K, start + tile_k) if LOCAL_SPLIT or CHUNK else tile_k
    out_offset = gl.program_id(1) * M * N if CHUNK else 0
    steps: gl.constexpr = tile_k // (8 * UNROLL) if PEEL else (tile_k + 8 * UNROLL - 1) // (8 * UNROLL)
    for step in scheduled_range(steps, num_stages=STAGES):
        operands = ()
        for sub in gl.static_range(UNROLL):
            k0 = start + (step * UNROLL + sub) * 8 + depth
            k1 = k0 + 1
            if COALESCE_A:
                idx = start + (step * UNROLL + sub) * 8 + load_depth[:, None] + pair_elem[None, :]
                loaded = gl.load(a + load_row[:, None] * AM + idx, idx < stop, 0)
                low, high = gl.split(loaded)
                a0, a1 = _shuffle_pair(gl.convert_layout(low, layout), gl.convert_layout(high, layout), shuffle)
                b0 = gl.load(b + k0 * BK + bcol * BN, k0 < stop, 0)
                b1 = gl.load(b + k1 * BK + bcol * BN, k1 < stop, 0)
            elif PEEL and SCALAR_BASE:
                a0, a1, b0, b1 = scalar_base_operands(
                    a, b, arow * AM + k0, k0 * BK + bcol * BN, k1 * BK + bcol * BN,
                )
            elif PEEL:
                a0 = gl.load(a + arow * AM + k0)
                a1 = gl.load(a + arow * AM + k1)
                b0 = gl.load(b + k0 * BK + bcol * BN)
                b1 = gl.load(b + k1 * BK + bcol * BN)
            else:
                a0 = gl.load(a + arow * AM + k0, ((row < M) | CLAMP | INTERIOR | BACK_SHIFT) & (k0 < stop), 0)
                a1 = gl.load(a + arow * AM + k1, ((row < M) | CLAMP | INTERIOR | BACK_SHIFT) & (k1 < stop), 0)
                b0 = gl.load(b + k0 * BK + bcol * BN, ((col < N) | CLAMP | INTERIOR | BACK_SHIFT) & (k0 < stop), 0)
                b1 = gl.load(b + k1 * BK + bcol * BN, ((col < N) | CLAMP | INTERIOR | BACK_SHIFT) & (k1 < stop), 0)
            operands += ((a0, a1, b0, b1),)
        if BURST:
            acc = burst_accumulate(operands, acc, UNROLL)
        else:
            for sub in gl.static_range(UNROLL):
                acc = _wave_pair(*operands[sub], acc)
    if PEEL:
        gl.static_assert(not SCALAR_TAIL or (tile_k % 8 == 1 and not CHUNK and not PACK_STORE))
        for sub in gl.static_range((tile_k % (8 * UNROLL) + 7) // 8 - (1 if SCALAR_TAIL else 0)):
            k0 = (steps * UNROLL + sub) * 8 + depth
            k1 = k0 + 1
            a0 = gl.load(a + arow * AM + k0, k0 < tile_k, 0)
            a1 = gl.load(a + arow * AM + k1, k1 < tile_k, 0)
            b0 = gl.load(b + k0 * BK + bcol * BN, k0 < tile_k, 0)
            b1 = gl.load(b + k1 * BK + bcol * BN, k1 < tile_k, 0)
            acc = _wave_pair(a0, a1, b0, b1, acc)
    if LOCAL_SPLIT:
        if LOCAL_SPLIT == 2:
            values = gl.join(gl.join(acc[0], acc[2]), gl.join(acc[1], acc[3]))
            summed = gl.sum(gl.reshape(values, (WAVES, 256)), 0)
            i = gl.arange(0, 256, layout=summed.type.layout)
            dst_col = tile_n * 16 + i // 4 % 16
            dst_row = tile_m * 16 + i // 64 + 4 * (i % 4)
            gl.store(out + dst_row * N + dst_col, summed,
                     (dst_row < M) & (dst_col < N), cache_modifier=STORE)
        else:
            matrix = gl.reshape(acc[0], (WAVES, 64))
            lanes = gl.arange(0, 64, layout=SliceLayout(0, matrix.type.layout))
            dst_col = tile_n * 16 + lanes % 16
            for slot in gl.static_range(4):
                dst_row = tile_m * 16 + lanes // 16 + 4 * slot
                accum = gl.sum(gl.reshape(acc[slot], (WAVES, 64)), 0)
                gl.store(out + dst_row * N + dst_col, accum,
                         (dst_row < M) & (dst_col < N), cache_modifier=STORE)
    elif PACK_STORE:
        store_layout: gl.constexpr = BlockedLayout([PACK_STORE], [64], [WAVES], [0])
        value = quad_row_major(acc[0], acc[1], acc[2], acc[3], WAVES)
        value = gl.reshape(value, (WAVES * 256,))
        value = gl.convert_layout(value, store_layout)
        idx = gl.arange(0, WAVES * 256, layout=store_layout)
        dst_tile = pid * WAVES + idx // 256
        if ROW_GROUP:
            dst_m, dst_n = quad_order(dst_tile, MB, NB, ROW_GROUP)
        elif RASTER:
            dst_m, dst_n = dst_tile % MB, dst_tile // MB
        else:
            dst_m, dst_n = dst_tile // NB, dst_tile % NB
        dst_row_base = gl.minimum(dst_m * 16, M - 16) if BACK_SHIFT else dst_m * 16
        dst_col_base = gl.minimum(dst_n * 16, N - 16) if BACK_SHIFT else dst_n * 16
        dst_row = dst_row_base + idx // 16 % 16
        dst_col = dst_col_base + idx % 16
        if INTERIOR:
            gl.store(out + out_offset + dst_row * N + dst_col, value, cache_modifier=STORE)
        elif BACK_SHIFT:
            gl.store(out + out_offset + dst_row * N + dst_col, value,
                     (dst_row >= dst_m * 16) & (dst_col >= dst_n * 16), cache_modifier=STORE)
        else:
            gl.store(out + out_offset + dst_row * N + dst_col, value,
                     (dst_row < M) & (dst_col < N), cache_modifier=STORE)
    else:
        if SCALAR_TAIL:
            b_tail = gl.load(b + (K - 1) * BK + bcol * BN)
        for slot in gl.static_range(4):
            dst_row = row_base + lane // 16 + 4 * slot
            value = acc[slot]
            if SCALAR_TAIL:
                a_tail = gl.load(a + gl.minimum(dst_row, M - 1) * AM + K - 1)
                value = gl.fma(a_tail, b_tail, value)
            if INTERIOR:
                gl.store(out + out_offset + dst_row * N + col, value, cache_modifier=STORE)
            elif BACK_SHIFT:
                gl.store(out + out_offset + dst_row * N + col, value,
                         (dst_row >= row_start) & (col >= col_start), cache_modifier=STORE)
            else:
                gl.store(out + out_offset + dst_row * N + col, value,
                         (dst_row < M) & (col < N), cache_modifier=STORE)


@g.jit
def interior_single(a, b, out, M: gl.constexpr, N: gl.constexpr, K: gl.constexpr,
                    AM: gl.constexpr, BK: gl.constexpr, BN: gl.constexpr,
                    UNROLL: gl.constexpr, PACK: gl.constexpr, STAGES: gl.constexpr,
                    PEEL: gl.constexpr, EDGE_UNROLL: gl.constexpr = 0,
                    STORE: gl.constexpr = ".cs", ORDER: gl.constexpr = 0,
                    ROTATE: gl.constexpr = 1, TAIL_FMA: gl.constexpr = False,
                    GRID_ORDER: gl.constexpr = 0, SCALAR_BASE: gl.constexpr = False,
                    SEED_TAIL: gl.constexpr = False):
    columns: gl.constexpr = (N + 15) // 16
    rows: gl.constexpr = (M + 15) // 16
    if GRID_ORDER == 1:
        pid = gl.program_id(0) * columns + gl.program_id(1)
    elif GRID_ORDER == 2:
        pid = gl.program_id(1) * columns + gl.program_id(0)
    else:
        pid = gl.program_id(0)
    if ORDER == 1:
        tile_row = pid % rows
        pid = tile_row * columns + pid // rows
    elif ORDER == 2:
        tile_row = pid // columns
        pid = tile_row * columns + (pid % columns + tile_row // ROTATE) % columns
    elif ORDER == 3:
        pid = rows * columns - 1 - pid
    if (pid // columns < M // 16) & (pid % columns < N // 16):
        single_tile(a, b, out, M, N, K, AM, BK, BN, 1, UNROLL, False, STORE,
                    PEEL=PEEL, PACK_STORE=PACK, STAGES=STAGES, INTERIOR=True,
                    SCALAR_TAIL=TAIL_FMA, SCALAR_BASE=SCALAR_BASE, SEED_TAIL=SEED_TAIL, tile_index=pid)
    else:
        tail: gl.constexpr = EDGE_UNROLL or UNROLL
        single_tile(a, b, out, M, N, K, AM, BK, BN, 1, tail, False, STORE,
                    CLAMP=True, PEEL=PEEL, PACK_STORE=PACK, STAGES=STAGES,
                    SCALAR_TAIL=TAIL_FMA, SCALAR_BASE=SCALAR_BASE, SEED_TAIL=SEED_TAIL, tile_index=pid)


@g.jit
def paired_tile(
    a, b, out, M: gl.constexpr, N: gl.constexpr, K: gl.constexpr,
    AM: gl.constexpr, BK: gl.constexpr, BN: gl.constexpr,
    WAVES: gl.constexpr, UNROLL: gl.constexpr, COALESCE: gl.constexpr,
    RASTER: gl.constexpr, STORE: gl.constexpr, PACKED: gl.constexpr = False,
    CLAMP: gl.constexpr = False, AK: gl.constexpr = 1, TRANS: gl.constexpr = False,
    A_CACHE: gl.constexpr = "", B_CACHE: gl.constexpr = "",
):
    flat: gl.constexpr = BlockedLayout([1], [64], [WAVES], [0])
    pairs: gl.constexpr = BlockedLayout([1, 2], [64, 1], [WAVES, 1], [1, 0])
    physical = gl.arange(0, 64 * WAVES, layout=flat)
    lane = physical % 64
    tile = gl.program_id(0) * WAVES + physical // 64
    MB: gl.constexpr = (M + 15) // 16
    NB: gl.constexpr = (N + 31) // 32
    KB: gl.constexpr = (K + 7) // 8
    if RASTER:
        tile_m, tile_n = tile % MB, tile // MB
    else:
        tile_m, tile_n = tile // NB, tile % NB
    row = tile_m * 16 + lane % 16
    col = tile_n * 32 + lane % 16
    row_addr = gl.minimum(row, M - 1) if CLAMP else row
    col_addr = gl.minimum(col, N - 1) if CLAMP else col
    col_addr_hi = gl.minimum(col + 16, N - 1) if CLAMP else col + 16
    depth = (lane // 16) * 2
    zero = gl.full((64 * WAVES,), 0, gl.float64, flat)
    acc = (zero, zero, zero, zero, zero, zero, zero, zero)
    if COALESCE:
        arow = gl.convert_layout(tile_m * 16 + lane // 4, SliceLayout(1, pairs))
        if CLAMP:
            arow = gl.minimum(arow, M - 1)
        adepth = gl.convert_layout((lane % 4) * 2, SliceLayout(1, pairs))
        element = gl.arange(0, 2, layout=SliceLayout(0, pairs))
        shuffle = (lane % 16) * 4 + lane // 16
    for step in range((K + 8 * UNROLL - 1) // (8 * UNROLL)):
        operands = ()
        for sub in gl.static_range(UNROLL):
            start = (step * UNROLL + sub) * 8
            k0 = start + depth
            k1 = k0 + 1
            if PACKED:
                block = step * UNROLL + sub
                idx_a = (tile_m * KB + block) * 128 + lane
                idx_b = (tile_n * KB + block) * 256 + lane
                a0 = gl.load(a + idx_a, (tile_m < MB) & (block < KB), 0)
                a1 = gl.load(a + idx_a + 64, (tile_m < MB) & (block < KB), 0)
            elif COALESCE:
                ak = start + adepth[:, None] + element[None, :]
                left = gl.load(a + arow[:, None] * AM + ak * AK, ((arow[:, None] < M) | CLAMP) & (ak < K), 0,
                               cache_modifier=A_CACHE)
                a0, a1 = gl.split(left)
                a0, a1 = _shuffle_pair(gl.convert_layout(a0, flat), gl.convert_layout(a1, flat), shuffle)
            else:
                a0 = gl.load(a + row_addr * AM + k0 * AK, ((row < M) | CLAMP) & (k0 < K), 0, cache_modifier=A_CACHE)
                a1 = gl.load(a + row_addr * AM + k1 * AK, ((row < M) | CLAMP) & (k1 < K), 0, cache_modifier=A_CACHE)
            if PACKED:
                valid = (tile_n < NB) & (block < KB)
                b0 = gl.load(b + idx_b, valid, 0)
                b1 = gl.load(b + idx_b + 64, valid, 0)
                b2 = gl.load(b + idx_b + 128, valid, 0)
                b3 = gl.load(b + idx_b + 192, valid, 0)
            else:
                b0 = gl.load(b + k0 * BK + col_addr * BN, ((col < N) | CLAMP) & (k0 < K), 0, cache_modifier=B_CACHE)
                b1 = gl.load(b + k0 * BK + col_addr_hi * BN, ((col + 16 < N) | CLAMP) & (k0 < K), 0, cache_modifier=B_CACHE)
                b2 = gl.load(b + k1 * BK + col_addr * BN, ((col < N) | CLAMP) & (k1 < K), 0, cache_modifier=B_CACHE)
                b3 = gl.load(b + k1 * BK + col_addr_hi * BN, ((col + 16 < N) | CLAMP) & (k1 < K), 0, cache_modifier=B_CACHE)
            operands += ((a0, a1, b0, b1, b2, b3),)
        for sub in gl.static_range(UNROLL):
            acc = _accumulate(*operands[sub], acc)
    for slot in gl.static_range(4):
        dst_row = tile_m * 16 + lane // 16 + 4 * slot
        offset = dst_row + col * M if TRANS else dst_row * N + col
        step = 16 * M if TRANS else 16
        gl.store(out + offset, acc[slot],
                 (dst_row < M) & (col < N), cache_modifier=STORE)
        gl.store(out + offset + step, acc[slot + 4],
                 (dst_row < M) & (col + 16 < N), cache_modifier=STORE)


@triton.constexpr_function
def quad_constraints():
    return ",".join(
        [f"={{v{i}}}" for i in range(32)]
        + [f"{{v{i}}}" for i in range(32, 48)]
        + [str(i) for i in range(32)]
    )


@g.jit
def quad_accumulate(left, right, acc, HALF: gl.constexpr = False):
    operands = ()
    for i in gl.static_range(4):
        operands += _unpack(right[i])
    for i in gl.static_range(4):
        operands += _unpack(left[i])
    for i in gl.static_range(16):
        operands += _unpack(acc[i])
    asm_low: gl.constexpr = (
        "v_mmac_16x16x4_f64 v[0:7], v[32:33], v[40:41], v[0:7]\n\t"
        "v_mmac_16x16x4_f64 v[8:15], v[34:35], v[40:41], v[8:15]\n\t"
        "v_mmac_16x16x4_f64 v[16:23], v[32:33], v[44:45], v[16:23]\n\t"
        "v_mmac_16x16x4_f64 v[24:31], v[34:35], v[44:45], v[24:31]"
    )
    asm_high: gl.constexpr = (
        "\n\t"
        "v_mmac_16x16x4_f64 v[0:7], v[36:37], v[42:43], v[0:7]\n\t"
        "v_mmac_16x16x4_f64 v[8:15], v[38:39], v[42:43], v[8:15]\n\t"
        "v_mmac_16x16x4_f64 v[16:23], v[36:37], v[46:47], v[16:23]\n\t"
        "v_mmac_16x16x4_f64 v[24:31], v[38:39], v[46:47], v[24:31]"
    )
    result = gl.inline_asm_elementwise(
        asm_low if HALF else asm_low + asm_high,
        quad_constraints(), operands, dtype=(gl.uint32,) * 32, is_pure=True, pack=1,
    )
    packed = ()
    for i in gl.static_range(16):
        packed += (_pack(result[2 * i], result[2 * i + 1]),)
    return packed


@triton.constexpr_function
def row_pair_constraints():
    return ",".join([f"={{v{i}}}" for i in range(16)] +
                    [f"{{v{i}}}" for i in range(16, 28)] +
                    [str(i) for i in range(16)])


@g.jit
def row_pair_accumulate(left, right, acc):
    operands = _unpack(right[0]) + _unpack(right[2])
    for i in gl.static_range(4):
        operands += _unpack(left[i])
    for i in gl.static_range(8):
        operands += _unpack(acc[i])
    result = gl.inline_asm_elementwise(
        "v_mmac_16x16x4_f64 v[0:7], v[16:17], v[20:21], v[0:7]\n\t"
        "v_mmac_16x16x4_f64 v[8:15], v[16:17], v[24:25], v[8:15]\n\t"
        "v_mmac_16x16x4_f64 v[0:7], v[18:19], v[22:23], v[0:7]\n\t"
        "v_mmac_16x16x4_f64 v[8:15], v[18:19], v[26:27], v[8:15]",
        row_pair_constraints(), operands, dtype=(gl.uint32,) * 16, is_pure=True, pack=1,
    )
    packed = ()
    for i in gl.static_range(8):
        packed += (_pack(result[2 * i], result[2 * i + 1]),)
    return packed


@g.jit
def quad_load_a_pair(a, row, k0, K, AM: gl.constexpr,
                     WAVES: gl.constexpr, CACHE: gl.constexpr, FULL: gl.constexpr):
    pairs: gl.constexpr = BlockedLayout([1, 2], [64, 1], [WAVES, 1], [1, 0])
    vectors: gl.constexpr = SliceLayout(1, pairs)
    depth = gl.convert_layout(k0, vectors)[:, None] + gl.arange(
        0, 2, layout=SliceLayout(0, pairs),
    )[None, :]
    ptr = a + gl.convert_layout(row, vectors)[:, None] * AM + depth
    value = gl.load(ptr, cache_modifier=CACHE) if FULL else gl.load(
        ptr, depth < K, 0, cache_modifier=CACHE,
    )
    lo, hi = gl.split(value)
    layout: gl.constexpr = BlockedLayout([1], [64], [WAVES], [0])
    return gl.convert_layout(lo, layout), gl.convert_layout(hi, layout)


@g.jit
def quad_load(a, b, row0, row1, col0, col1, k0, K,
              AM: gl.constexpr, BK: gl.constexpr, BN: gl.constexpr,
              A_CACHE: gl.constexpr, FULL: gl.constexpr,
              A_PAIR: gl.constexpr, WAVES: gl.constexpr, B_CACHE: gl.constexpr):
    k1 = k0 + 1
    if FULL:
        aa = (
            gl.load(a + row0 * AM + k0, cache_modifier=A_CACHE),
            gl.load(a + row0 * AM + k1, cache_modifier=A_CACHE),
            gl.load(a + row1 * AM + k0, cache_modifier=A_CACHE),
            gl.load(a + row1 * AM + k1, cache_modifier=A_CACHE),
        )
        bb = (
            gl.load(b + k0 * BK + col0 * BN, cache_modifier=B_CACHE),
            gl.load(b + k0 * BK + col1 * BN, cache_modifier=B_CACHE),
            gl.load(b + k1 * BK + col0 * BN, cache_modifier=B_CACHE),
            gl.load(b + k1 * BK + col1 * BN, cache_modifier=B_CACHE),
        )
    else:
        aa = (
            gl.load(a + row0 * AM + k0, k0 < K, 0, cache_modifier=A_CACHE),
            gl.load(a + row0 * AM + k1, k1 < K, 0, cache_modifier=A_CACHE),
            gl.load(a + row1 * AM + k0, k0 < K, 0, cache_modifier=A_CACHE),
            gl.load(a + row1 * AM + k1, k1 < K, 0, cache_modifier=A_CACHE),
        )
        bb = (
            gl.load(b + k0 * BK + col0 * BN, k0 < K, 0, cache_modifier=B_CACHE),
            gl.load(b + k0 * BK + col1 * BN, k0 < K, 0, cache_modifier=B_CACHE),
            gl.load(b + k1 * BK + col0 * BN, k1 < K, 0, cache_modifier=B_CACHE),
            gl.load(b + k1 * BK + col1 * BN, k1 < K, 0, cache_modifier=B_CACHE),
        )
    if A_PAIR:
        aa = quad_load_a_pair(a, row0, k0, K, AM, WAVES, A_CACHE, FULL) + quad_load_a_pair(
            a, row1, k0, K, AM, WAVES, A_CACHE, FULL,
        )
    return aa, bb


@g.jit
def quad_order(tile, MT: gl.constexpr, NT: gl.constexpr, GROUP: gl.constexpr):
    full: gl.constexpr = MT // GROUP * GROUP
    base = tile // (GROUP * NT) * GROUP
    inner = tile % (GROUP * NT)
    row = base + inner % GROUP
    col = inner // GROUP
    if MT % GROUP:
        tail: gl.constexpr = MT % GROUP
        partial = tile - full * NT
        row = gl.where(tile < full * NT, row, full + partial % tail)
        col = gl.where(tile < full * NT, col, partial // tail)
    return row, col


@g.jit
def quad_row_major(a0, a1, a2, a3, WAVES: gl.constexpr):
    values = gl.join(gl.join(a0, a2), gl.join(a1, a3))
    values = gl.reshape(values, (WAVES, 4, 16, 4))
    return gl.reshape(gl.permute(values, (0, 3, 1, 2)), (WAVES, 16, 16))


@g.jit
def quad_tile(a, b, out, M: gl.constexpr, N: gl.constexpr, K: gl.constexpr,
              AM: gl.constexpr, BK: gl.constexpr, BN: gl.constexpr,
              WAVES: gl.constexpr, UNROLL: gl.constexpr,
              RASTER: gl.constexpr, A_CACHE: gl.constexpr, PEEL: gl.constexpr = False,
              GROUP_ROWS: gl.constexpr = 0, STORE: gl.constexpr = ".cs",
              PACK_OUT: gl.constexpr = 0, COL_TILES: gl.constexpr = 2,
              A_PAIR: gl.constexpr = False, CHUNK: gl.constexpr = 0,
              FIXED_GROUP: gl.constexpr = False, JOIN_COLUMNS: gl.constexpr = False,
              ROTATE_COLS: gl.constexpr = 0, GRID_GROUP: gl.constexpr = False,
              B_CACHE: gl.constexpr = "", INTERIOR_STORE: gl.constexpr = False,
              INTERLEAVE: gl.constexpr = False, STATIC_LOOP: gl.constexpr = False,
              TRANSPOSE_OUT: gl.constexpr = False):
    layout: gl.constexpr = BlockedLayout([1], [64], [WAVES], [0])
    idx = gl.arange(0, WAVES * 64, layout=layout)
    lane = idx % 64
    tile = gl.program_id(0) * WAVES + idx // 64
    MT: gl.constexpr = (M + 31) // 32
    TN: gl.constexpr = COL_TILES * 16
    NT: gl.constexpr = (N + TN - 1) // TN
    if GRID_GROUP:
        gl.static_assert(GROUP_ROWS > 0 and CHUNK == 0)
        tile_m = gl.program_id(1) * GROUP_ROWS + tile % GROUP_ROWS
        tile_n = tile // GROUP_ROWS
    elif FIXED_GROUP:
        tile_m, tile_n = quad_order(tile, MT, NT, GROUP_ROWS)
    elif GROUP_ROWS:
        group = tile // (GROUP_ROWS * NT) * GROUP_ROWS
        count = gl.maximum(1, gl.minimum(GROUP_ROWS, MT - group))
        tile_m = group + tile % (GROUP_ROWS * NT) % count
        tile_n = tile % (GROUP_ROWS * NT) // count
    elif RASTER:
        tile_m, tile_n = tile % MT, tile // MT
    else:
        tile_m, tile_n = tile // NT, tile % NT
    if ROTATE_COLS:
        tile_n = (tile_n + tile_m // ROTATE_COLS) % NT
    row = tile_m * 32 + lane % 16
    col = tile_n * TN + (lane % 16) * (2 if INTERLEAVE else 1)
    row0 = gl.minimum(row, M - 1)
    row1 = gl.minimum(row + 16, M - 1)
    col0 = gl.minimum(col, N - 1)
    col1 = gl.minimum(col + (1 if INTERLEAVE else 16), N - 1)
    lane_k = (lane // 16) * 2
    acc = ()
    for _ in gl.static_range(8 * COL_TILES):
        acc += (gl.full((WAVES * 64,), 0, gl.float64, layout),)
    DEPTH: gl.constexpr = CHUNK if CHUNK else K
    gl.static_assert(not (CHUNK and PEEL))
    gl.static_assert(not TRANSPOSE_OUT or not (JOIN_COLUMNS or INTERLEAVE or INTERIOR_STORE))
    start_k = gl.program_id(1) * CHUNK if CHUNK else 0
    end_k = gl.minimum(K, start_k + CHUNK) if CHUNK else K
    out_base = out + gl.program_id(1) * M * N if CHUNK else out
    HEAD: gl.constexpr = DEPTH // (8 * UNROLL)
    STEPS: gl.constexpr = HEAD if PEEL else (DEPTH + 8 * UNROLL - 1) // (8 * UNROLL)
    for step in scheduled_range(STEPS, loop_unroll_factor=STEPS if STATIC_LOOP else 1):
        aa = ()
        bb = ()
        for frag in gl.static_range(UNROLL):
            k0 = start_k + (step * UNROLL + frag) * 8 + lane_k
            left, right = quad_load(a, b, row0, row1, col0, col1, k0, end_k,
                                    AM, BK, BN, A_CACHE, PEEL, A_PAIR, WAVES, B_CACHE)
            aa += (left,)
            bb += (right,)
        for frag in gl.static_range(UNROLL):
            if COL_TILES == 1:
                acc = row_pair_accumulate(aa[frag], bb[frag], acc)
            else:
                acc = quad_accumulate(aa[frag], bb[frag], acc)
    if PEEL:
        for frag in gl.static_range((DEPTH % (8 * UNROLL) + 7) // 8):
            if COL_TILES == 2 and DEPTH % (8 * UNROLL) - frag * 8 <= 4:
                k0 = (HEAD * UNROLL + frag) * 8 + lane // 16
            else:
                k0 = (HEAD * UNROLL + frag) * 8 + lane_k
            left, right = quad_load(a, b, row0, row1, col0, col1, k0, K,
                                    AM, BK, BN, A_CACHE, False, False, WAVES, B_CACHE)
            if COL_TILES == 1:
                acc = row_pair_accumulate(left, right, acc)
            else:
                acc = quad_accumulate(left, right, acc, DEPTH % (8 * UNROLL) - frag * 8 <= 4)
    if PACK_OUT:
        packed_layout: gl.constexpr = BlockedLayout([PACK_OUT], [64], [WAVES], [0])
        STORE_COLS: gl.constexpr = 32 if JOIN_COLUMNS or INTERLEAVE else 16
        gl.static_assert(not JOIN_COLUMNS or COL_TILES == 2)
        offsets = gl.arange(0, WAVES * 16 * STORE_COLS, layout=packed_layout)
        store_tile = gl.program_id(0) * WAVES + offsets // (16 * STORE_COLS)
        if GRID_GROUP:
            tm = gl.program_id(1) * GROUP_ROWS + store_tile % GROUP_ROWS
            tn = store_tile // GROUP_ROWS
        elif FIXED_GROUP:
            tm, tn = quad_order(store_tile, MT, NT, GROUP_ROWS)
        elif GROUP_ROWS:
            start = store_tile // (GROUP_ROWS * NT) * GROUP_ROWS
            count = gl.maximum(1, gl.minimum(GROUP_ROWS, MT - start))
            tm = start + store_tile % (GROUP_ROWS * NT) % count
            tn = store_tile % (GROUP_ROWS * NT) // count
        elif RASTER:
            tm, tn = store_tile % MT, store_tile // MT
        else:
            tm, tn = store_tile // NT, store_tile % NT
        if ROTATE_COLS:
            tn = (tn + tm // ROTATE_COLS) % NT
    if INTERIOR_STORE:
        gl.static_assert(WAVES == 1 and PACK_OUT and FIXED_GROUP and not GRID_GROUP and not JOIN_COLUMNS)
        block_m, block_n = quad_order(gl.program_id(0), MT, NT, GROUP_ROWS)
        if ROTATE_COLS:
            block_n = (block_n + block_m // ROTATE_COLS) % NT
        full = (block_m + 1) * 32 <= M and (block_n + 1) * TN <= N
    for row_tile in gl.static_range(2):
        if JOIN_COLUMNS or INTERLEAVE:
            lo = quad_row_major(acc[row_tile * 8], acc[row_tile * 8 + 1],
                                acc[row_tile * 8 + 2], acc[row_tile * 8 + 3], WAVES)
            hi = quad_row_major(acc[row_tile * 8 + 4], acc[row_tile * 8 + 5],
                                acc[row_tile * 8 + 6], acc[row_tile * 8 + 7], WAVES)
            values = gl.join(lo, hi)
            if not INTERLEAVE:
                values = gl.permute(values, (0, 1, 3, 2))
            values = gl.convert_layout(gl.reshape(values, (WAVES * 512,)), packed_layout)
            rr = tm * 32 + 16 * row_tile + offsets // 32 % 16
            cc = tn * 32 + offsets % 32
            gl.store(out_base + rr * N + cc, values, (rr < M) & (cc < N), cache_modifier=STORE)
        for col_tile in gl.static_range(0 if JOIN_COLUMNS or INTERLEAVE else COL_TILES):
            if PACK_OUT:
                a0 = acc[(row_tile * COL_TILES + col_tile) * 4]
                a1 = acc[(row_tile * COL_TILES + col_tile) * 4 + 1]
                a2 = acc[(row_tile * COL_TILES + col_tile) * 4 + 2]
                a3 = acc[(row_tile * COL_TILES + col_tile) * 4 + 3]
                values = gl.join(gl.join(a0, a2), gl.join(a1, a3))
                values = gl.reshape(values, (WAVES, 4, 16, 4))
                if TRANSPOSE_OUT:
                    values = gl.permute(values, (0, 2, 3, 1))
                else:
                    values = gl.permute(values, (0, 3, 1, 2))
                values = gl.reshape(values, (WAVES * 256,))
                values = gl.convert_layout(values, packed_layout)
                if TRANSPOSE_OUT:
                    rr = tm * 32 + 16 * row_tile + offsets % 16
                    cc = tn * TN + 16 * col_tile + offsets // 16 % 16
                    gl.store(out_base + rr + cc * M, values, (rr < M) & (cc < N), cache_modifier=STORE)
                else:
                    rr = tm * 32 + 16 * row_tile + offsets // 16 % 16
                    cc = tn * TN + 16 * col_tile + offsets % 16
                if INTERIOR_STORE:
                    if full:
                        gl.store(out_base + rr * N + cc, values, cache_modifier=STORE)
                    else:
                        gl.store(out_base + rr * N + cc, values, (rr < M) & (cc < N), cache_modifier=STORE)
                elif not TRANSPOSE_OUT:
                    gl.store(out_base + rr * N + cc, values, (rr < M) & (cc < N), cache_modifier=STORE)
            else:
                dst_col = col + 16 * col_tile
                for slot in gl.static_range(4):
                    dst_row = tile_m * 32 + lane // 16 + 16 * row_tile + 4 * slot
                    index = dst_row + dst_col * M if TRANSPOSE_OUT else dst_row * N + dst_col
                    gl.store(out_base + index, acc[(row_tile * COL_TILES + col_tile) * 4 + slot],
                             (dst_row < M) & (dst_col < N), cache_modifier=STORE)


@g.jit
def wave_mv_serial(a, b, c, M: gl.constexpr, K: gl.constexpr, BLOCK: gl.constexpr,
                   ROWS: gl.constexpr, layout: gl.constexpr, rows, row, lane,
                   CACHE: gl.constexpr, PEEL_TAIL: gl.constexpr):
    acc = gl.full((ROWS, BLOCK), 0, gl.float64, layout)
    acc_two = gl.full((ROWS, BLOCK), 0, gl.float64, layout)
    for step in gl.static_range(K // (2 * BLOCK)):
        left = step * 2 * BLOCK + lane
        right = left + BLOCK
        aa = gl.load(a + row[:, None] * K + left[None, :], cache_modifier=CACHE)
        ab = gl.load(a + row[:, None] * K + right[None, :], cache_modifier=CACHE)
        ba = gl.load(b + left)
        bb = gl.load(b + right)
        acc = gl.fma(aa, ba[None, :], acc)
        acc_two = gl.fma(ab, bb[None, :], acc_two)
    acc += acc_two
    for step in gl.static_range((K + BLOCK - 1) // BLOCK - (K // (2 * BLOCK)) * 2):
        depth = ((K // (2 * BLOCK)) * 2 + step) * BLOCK + lane
        if PEEL_TAIL and K % BLOCK and step == 0 and K > BLOCK:
            av = gl.load(a + row[:, None] * K + depth[None, :], cache_modifier=CACHE)
            bv = gl.load(b + depth)
        else:
            av = gl.load(a + row[:, None] * K + depth[None, :], depth[None, :] < K, 0,
                         cache_modifier=CACHE)
            bv = gl.load(b + depth, depth < K, 0)
        acc = gl.fma(av, bv[None, :], acc)
    gl.store(c + rows, gl.sum(acc, 1), rows < M)


@g.jit
def wave_mv(a, b, c, M: gl.constexpr, K: gl.constexpr, ROWS: gl.constexpr,
            BLOCK: gl.constexpr, PACK: gl.constexpr, ROW_LANES: gl.constexpr,
            ROW_WAVES: gl.constexpr, WAVES: gl.constexpr, CACHE: gl.constexpr,
            SWIZZLE: gl.constexpr = 1, PEEL_TAIL: gl.constexpr = False,
            PREFETCH: gl.constexpr = False, ALIGN_INPUT: gl.constexpr = 0):
    layout: gl.constexpr = BlockedLayout(
        [1, PACK], [ROW_LANES, 64 // ROW_LANES], [ROW_WAVES, WAVES // ROW_WAVES], [1, 0],
    )
    tile = gl.program_id(0)
    if SWIZZLE > 1:
        tile = tile % SWIZZLE * ((M + ROWS * SWIZZLE - 1) // (ROWS * SWIZZLE)) + tile // SWIZZLE
    rows = tile * ROWS + gl.arange(0, ROWS, layout=SliceLayout(1, layout))
    lane = gl.arange(0, BLOCK, layout=SliceLayout(0, layout))
    row = gl.minimum(rows, M - 1)
    if ALIGN_INPUT:
        gl.static_assert(K >= BLOCK and K + ALIGN_INPUT - 1 <= 2 * BLOCK)
        base = gl.multiple_of(row * K // ALIGN_INPUT * ALIGN_INPUT, ALIGN_INPUT)
        shift = row * K - base
        local_k = lane[None, :] - shift[:, None]
        tail_k = local_k + BLOCK
        first = gl.load(a + base[:, None] + lane[None, :], cache_modifier=CACHE)
        first = gl.where(local_k >= 0, first, 0)
        second = gl.load(a + base[:, None] + BLOCK + lane[None, :], tail_k < K, 0,
                         cache_modifier=CACHE)
        weights0 = gl.load(b + local_k, local_k >= 0, 0)
        weights1 = gl.load(b + tail_k, tail_k < K, 0)
        acc = gl.fma(first, weights0, second * weights1)
        gl.store(c + rows, gl.sum(acc, 1), rows < M)
    elif PREFETCH:
        gl.static_assert(BLOCK <= K and K < 2 * BLOCK)
        tail = lane + BLOCK
        aa = gl.load(a + row[:, None] * K + lane[None, :], cache_modifier=CACHE)
        ab = gl.load(a + row[:, None] * K + tail[None, :], tail[None, :] < K, 0,
                     cache_modifier=CACHE)
        ba = gl.load(b + lane)
        bb = gl.load(b + tail, tail < K, 0)
        acc = gl.fma(aa, ba[None, :], ab * bb[None, :])
        gl.store(c + rows, gl.sum(acc, 1), rows < M)
    else:
        wave_mv_serial(a, b, c, M, K, BLOCK, ROWS, layout, rows, row, lane, CACHE, PEEL_TAIL)
