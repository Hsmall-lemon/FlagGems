# Copyright 2026, The FlagOS Contributors.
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


"""Pure-Triton FlashAttention specialization for STATE interleaved BF16 QKV.

Key Hygon gfx938 (BW1100) microarchitecture design points:
1. Non-transposed (BM, D) output accumulation avoids FlagTree transposed-dot
   codegen errors and eliminates per-output transpose overhead.
2. Pre-transposing V into contiguous V_T [B*H, D, N_PAD] (stride 1 along the
   reduction axis N) eliminates 64x scalar ds_read_u16 + v_perm_b32 shuffles
   in the inner P @ V MMAC loop, turning them into 128-bit ds_read_b128 loads.
3. For M=2049, splitting out the single odd row (row 2048) via fused score
   projection + streaming V_T contraction avoids launching 128 wasted 128x128
   CTAs (2 full waves across 64 CUs), keeping the main Cauchy-bounded kernel on
   an exact 32-wave grid (M_MAIN=2048).
4. Value-magnitude guards (exact BF16 uint16 bitcheck |v| < 8.0) and Cauchy
   score bounds route any extreme-magnitude tiles to a persistent 16-CTA stable
   high/low/tail fallback kernel (~2-5 us early-exit when all tiles are safe).
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _norms_pack_vt_scores(
    Q,
    K,
    V,
    T,
    VT,
    SCORES_LAST,
    ANY_BAD,
    H: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    N_PAD: tl.constexpr,
    N_BLK: tl.constexpr,
    D: tl.constexpr,
    QB: tl.constexpr,
    QH: tl.constexpr,
    QS: tl.constexpr,
    KB: tl.constexpr,
    KH: tl.constexpr,
    KS: tl.constexpr,
    VB: tl.constexpr,
    VH: tl.constexpr,
    VS: tl.constexpr,
    SCALE_LOG2: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    ph = tl.program_id(1)
    pb = tl.program_id(2)
    if pid == 0 and ph == 0 and pb == 0:
        tl.store(ANY_BAD, 0)
    bh = pb * H + ph
    r = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    d = tl.arange(0, D)
    rm = r < N
    m = rm[:, None]
    k = tl.load(
        K + pb * KB + ph * KH + r[:, None] * KS + d[None, :], mask=m, other=0.0
    )
    v = tl.load(
        V + pb * VB + ph * VH + r[:, None] * VS + d[None, :], mask=m, other=0.0
    )
    tl.store(VT + (bh * D + d[:, None]) * N_PAD + r[None, :], tl.trans(v))
    # Exact BF16 |v| <= 8.0 check in uint16 (0x4100 = 8.0; Inf/NaN > 0x4100).
    v_abs_bits = v.to(tl.uint16, bitcast=True) & 0x7FFF
    v_ok = tl.max(v_abs_bits) <= 0x4100
    kf = k.to(tl.float32)
    knorm = tl.max(tl.sum(kf * kf, 1), 0)
    knorm = tl.where(v_ok, knorm, float("inf"))
    tl.store(T + bh * N_BLK + pid, knorm)
    # Reuse K already in registers to compute scores for the single odd row M-1.
    q_last = tl.load(Q + pb * QB + ph * QH + (M - 1) * QS + d).to(tl.float32)
    sc = tl.sum(kf * q_last[None, :], 1) * SCALE_LOG2
    tl.store(SCORES_LAST + bh * N_PAD + r, tl.where(rm, sc, -float("inf")))


@triton.jit
def _lastrow_softmax_2049(
    SCORES_P,
    T,
    KMAX,
    L,
    H: tl.constexpr,
    M: tl.constexpr,
    N_PAD: tl.constexpr,
    N_NORM_BLK: tl.constexpr,
):
    bh = tl.program_id(0)
    # Pre-reduce per-block K^2 max norms to 1 scalar per (b, h) so _state_cauchy_vt_exact
    # loads a single scalar instead of 256 floats across 2048 CTAs.
    kn = tl.arange(0, triton.next_power_of_2(N_NORM_BLK))
    kmax = tl.max(
        tl.load(T + bh * N_NORM_BLK + kn, mask=kn < N_NORM_BLK, other=0.0), 0
    )
    tl.store(KMAX + bh, kmax)
    base = SCORES_P + bh * N_PAD
    idx = tl.arange(0, 2048)
    sc0 = tl.load(base + idx)
    sc1 = tl.load(base + 2048)
    m_max = tl.maximum(tl.max(sc0, 0), sc1)
    e0 = tl.exp2(sc0 - m_max)
    e1 = tl.exp2(sc1 - m_max)
    l_tot = tl.sum(e0, 0) + e1
    inv_l = 1.0 / l_tot
    tl.store(base + idx, e0 * inv_l)
    tl.store(base + 2048, e1 * inv_l)
    tl.store(L + bh * M + (M - 1), (m_max + tl.log2(l_tot)) * 0.6931471805599453)


@triton.jit
def _lastrow_pv_pure(
    P_LAST,
    VT,
    O,
    OB: tl.constexpr,
    OH: tl.constexpr,
    OS: tl.constexpr,
    H: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    N_PAD: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    BN: tl.constexpr,
):
    pd = tl.program_id(0)
    bh = tl.program_id(1)
    pb = bh // H
    ph = bh % H
    p_base = P_LAST + bh * N_PAD
    d = pd * BD + tl.arange(0, BD)
    vt_base = VT + (bh * D + d[:, None]) * N_PAD
    n_off = tl.arange(0, BN)
    o_acc = tl.zeros((BD,), tl.float32)
    full_end: tl.constexpr = (N // BN) * BN
    for s in range(0, full_end, BN):
        p = tl.load(p_base + s + n_off)
        v_chunk = tl.load(vt_base + s + n_off[None, :]).to(tl.float32)
        o_acc += tl.sum(v_chunk * p[None, :], 1)
    if N % BN != 0:
        s = full_end
        rm = (s + n_off) < N
        p = tl.load(p_base + s + n_off, mask=rm, other=0.0)
        v_chunk = tl.load(
            vt_base + s + n_off[None, :], mask=rm[None, :], other=0.0
        ).to(tl.float32)
        o_acc += tl.sum(v_chunk * p[None, :], 1)
    tl.store(
        O + pb * OB + ph * OH + (M - 1) * OS + d, o_acc.to(O.dtype.element_ty)
    )


@triton.jit
def _state_cauchy_vt_exact(
    Q,
    K,
    VT,
    T,
    F,
    ANY_BAD,
    O,
    L,
    QB: tl.constexpr,
    QH: tl.constexpr,
    QS: tl.constexpr,
    KB: tl.constexpr,
    KH: tl.constexpr,
    KS: tl.constexpr,
    OB: tl.constexpr,
    OH: tl.constexpr,
    OS: tl.constexpr,
    H: tl.constexpr,
    M_MAIN: tl.constexpr,
    M_TOT: tl.constexpr,
    N: tl.constexpr,
    N_PAD: tl.constexpr,
    D: tl.constexpr,
    SCALE_LOG2: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    STAGES: tl.constexpr,
):
    pm = tl.program_id(0)
    ph = tl.program_id(1)
    pb = tl.program_id(2)
    bh = pb * H + ph

    q_ptr = tl.make_block_ptr(
        Q + pb * QB + ph * QH, (M_MAIN, D), (QS, 1), (pm * BM, 0), (BM, D), (1, 0)
    )
    q = tl.load(q_ptr)

    kmax = tl.load(T + bh)
    qf = q.to(tl.float32)
    shift = tl.sqrt(tl.sum(qf * qf, 1) * kmax) * tl.abs(SCALE_LOG2) * 1.00001
    finite = (shift.to(tl.uint32, bitcast=True) & 0x7F800000) != 0x7F800000
    shift = tl.where(finite, shift, float("inf"))
    # Bound both signs: no online rescaling or per-step row reduction.
    good = tl.max(shift, 0) <= 55.0
    tl.store(F + bh * (M_MAIN // BM) + pm, good)
    if not good:
        tl.atomic_or(ANY_BAD, 1)
        return

    neg_shift = -shift
    acc = tl.zeros((BM, D), tl.float32)
    denom = tl.zeros((BM, BN), tl.float32)
    full_end: tl.constexpr = (N // BN) * BN

    k_ptr = tl.make_block_ptr(
        K + pb * KB + ph * KH, (D, N), (1, KS), (0, 0), (D, BN), (0, 1)
    )
    v_ptr = tl.make_block_ptr(
        VT + bh * D * N_PAD, (N_PAD, D), (1, N_PAD), (0, 0), (BN, D), (0, 1)
    )
    for _ in tl.range(0, full_end, BN, num_stages=STAGES):
        k = tl.load(k_ptr)
        qk = tl.fma(tl.dot(q, k), SCALE_LOG2, neg_shift[:, None])
        p = tl.exp2(qk)
        denom += p
        v = tl.load(v_ptr)
        acc = tl.dot(p.to(q.dtype), v, acc)
        k_ptr = tl.advance(k_ptr, (0, BN))
        v_ptr = tl.advance(v_ptr, (BN, 0))
    if N % BN != 0:
        d = tl.arange(0, D)
        n_offs = full_end + tl.arange(0, BN)
        n_mask = n_offs < N
        k_t = tl.load(
            K + pb * KB + ph * KH + n_offs[:, None] * KS + d[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
        qk = tl.fma(tl.dot(q, tl.trans(k_t)), SCALE_LOG2, neg_shift[:, None])
        p = tl.where(n_mask[None, :], tl.exp2(qk), 0.0)
        denom += p
        v = tl.load(v_ptr)
        acc = tl.dot(p.to(q.dtype), v, acc)

    denom_row = tl.sum(denom, 1)
    o_ptr = tl.make_block_ptr(
        O + pb * OB + ph * OH, (M_MAIN, D), (OS, 1), (pm * BM, 0), (BM, D), (1, 0)
    )
    tl.store(o_ptr, (acc / denom_row[:, None]).to(q.dtype))
    r = pm * BM + tl.arange(0, BM)
    tl.store(
        L + bh * M_TOT + r, (shift + tl.log2(denom_row)) * 0.6931471805599453
    )


@triton.jit
def _pack_vt_vmax_short(
    V,
    VT,
    ANY_BAD,
    H: tl.constexpr,
    N: tl.constexpr,
    N_PAD: tl.constexpr,
    D: tl.constexpr,
    VB: tl.constexpr,
    VH: tl.constexpr,
    VS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    ph = tl.program_id(1)
    pb = tl.program_id(2)
    if pid == 0 and ph == 0 and pb == 0:
        tl.store(ANY_BAD, 0)
    bh = pb * H + ph
    r = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    d = tl.arange(0, D)
    m = r[:, None] < N
    v = tl.load(
        V + pb * VB + ph * VH + r[:, None] * VS + d[None, :], mask=m, other=0.0
    )
    tl.store(VT + (bh * D + d[:, None]) * N_PAD + r[None, :], tl.trans(v))
    # Strict |v| < 8.0 guard in uint16 (0x4100 = 8.0) so signed +/-8.0 or large V
    # falls back to 3-component high/low/tail probability decomposition.
    v_abs_bits = v.to(tl.uint16, bitcast=True) & 0x7FFF
    if tl.max(v_abs_bits) >= 0x4100:
        tl.atomic_or(ANY_BAD, 1)


@triton.jit
def _state_online_vt_short(
    Q,
    K,
    VT,
    ANY_BAD,
    O,
    L,
    QB: tl.constexpr,
    QH: tl.constexpr,
    QS: tl.constexpr,
    KB: tl.constexpr,
    KH: tl.constexpr,
    KS: tl.constexpr,
    OB: tl.constexpr,
    OH: tl.constexpr,
    OS: tl.constexpr,
    H: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    N_PAD: tl.constexpr,
    D: tl.constexpr,
    SCALE_LOG2: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    pm = tl.program_id(0)
    ph = tl.program_id(1)
    pb = tl.program_id(2)
    bh = pb * H + ph
    q_ptr = tl.make_block_ptr(
        Q + pb * QB + ph * QH, (M, D), (QS, 1), (pm * BM, 0), (BM, D), (1, 0)
    )
    q = tl.load(q_ptr, boundary_check=(0,), padding_option="zero")
    k_ptr = tl.make_block_ptr(
        K + pb * KB + ph * KH, (D, N), (1, KS), (0, 0), (D, BN), (0, 1)
    )
    v_ptr = tl.make_block_ptr(
        VT + bh * D * N_PAD, (N_PAD, D), (1, N_PAD), (0, 0), (BN, D), (0, 1)
    )
    acc = tl.zeros((BM, D), tl.float32)
    denom = tl.zeros((BM,), tl.float32)
    m = tl.full((BM,), -float("inf"), tl.float32)
    full_end: tl.constexpr = (N // BN) * BN
    for _ in tl.range(0, full_end, BN, num_stages=1):
        k = tl.load(k_ptr)
        qk = tl.dot(q, k) * SCALE_LOG2
        m2 = tl.maximum(m, tl.max(qk, 1))
        p = tl.exp2(qk - m2[:, None])
        alpha = tl.exp2(m - m2)
        denom = denom * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(v_ptr)
        acc = tl.dot(p.to(q.dtype), v, acc)
        m = m2
        k_ptr = tl.advance(k_ptr, (0, BN))
        v_ptr = tl.advance(v_ptr, (BN, 0))
    if N % BN != 0:
        d = tl.arange(0, D)
        n_offs = full_end + tl.arange(0, BN)
        n_mask = n_offs < N
        # Coalesced (BN, D) load along contiguous D axis avoids FlagTree boundary_check
        # bug on strided K while preserving 128-bit memory transactions.
        k_t = tl.load(
            K + pb * KB + ph * KH + n_offs[:, None] * KS + d[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
        qk = tl.where(
            n_mask[None, :], tl.dot(q, tl.trans(k_t)) * SCALE_LOG2, -float("inf")
        )
        m2 = tl.maximum(m, tl.max(qk, 1))
        p = tl.exp2(qk - m2[:, None])
        alpha = tl.exp2(m - m2)
        denom = denom * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(v_ptr)
        acc = tl.dot(p.to(q.dtype), v, acc)
        m = m2
    o_ptr = tl.make_block_ptr(
        O + pb * OB + ph * OH, (M, D), (OS, 1), (pm * BM, 0), (BM, D), (1, 0)
    )
    tl.store(o_ptr, (acc / denom[:, None]).to(q.dtype), boundary_check=(0,))
    r = pm * BM + tl.arange(0, BM)
    tl.store(
        L + bh * M + r, (m + tl.log2(denom)) * 0.6931471805599453, mask=r < M
    )
    if tl.max(m, 0) > 25.0:
        tl.atomic_or(ANY_BAD, 1)


@triton.jit
def _state_stable_persistent(
    Q,
    K,
    V,
    F,
    ANY_BAD,
    O,
    L,
    QB: tl.constexpr,
    QH: tl.constexpr,
    QS: tl.constexpr,
    KB: tl.constexpr,
    KH: tl.constexpr,
    KS: tl.constexpr,
    VB: tl.constexpr,
    VH: tl.constexpr,
    VS: tl.constexpr,
    OB: tl.constexpr,
    OH: tl.constexpr,
    OS: tl.constexpr,
    B: tl.constexpr,
    H: tl.constexpr,
    M_RUN: tl.constexpr,
    M_TOT: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    SCALE_LOG2: tl.constexpr,
    GUARD: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    CHECK_F: tl.constexpr,
    THREE_COMP: tl.constexpr,
    NUM_SMS: tl.constexpr,
):
    if tl.load(ANY_BAD) == 0:
        return
    num_m: tl.constexpr = triton.cdiv(M_RUN, BM)
    total_tiles: tl.constexpr = B * H * num_m
    d = tl.arange(0, D)
    n = tl.arange(0, BN)
    for tid in range(tl.program_id(0), total_tiles, NUM_SMS):
        pm = tid % num_m
        bh = tid // num_m
        pb = bh // H
        ph = bh % H
        do_tile = True
        if CHECK_F:
            good = tl.load(
                F + bh * triton.cdiv(M_RUN, GUARD) + (pm * BM) // GUARD
            )
            do_tile = good == 0
        if do_tile:
            r = pm * BM + tl.arange(0, BM)
            q_mask = r[:, None] < M_RUN
            q = tl.load(
                Q + pb * QB + ph * QH + r[:, None] * QS + d[None, :],
                mask=q_mask,
                other=0.0,
            )
            kp = K + pb * KB + ph * KH + d[:, None] + n[None, :] * KS
            vp = V + pb * VB + ph * VH + n[:, None] * VS + d[None, :]
            acc = tl.zeros((BM, D), tl.float32)
            denom = tl.zeros((BM,), tl.float32)
            m = tl.full((BM,), -float("inf"), tl.float32)
            for s in range(0, N, BN):
                n_mask = (s + n) < N
                k = tl.load(kp + s * KS, mask=n_mask[None, :], other=0.0)
                v = tl.load(vp + s * VS, mask=n_mask[:, None], other=0.0)
                qk = tl.dot(q, k) * SCALE_LOG2
                qk = tl.where(n_mask[None, :], qk, -float("inf"))
                m2 = tl.maximum(m, tl.max(qk, 1))
                p = tl.exp2(qk - m2[:, None])
                alpha = tl.exp2(m - m2)
                denom = denom * alpha + tl.sum(p, 1)
                acc = acc * alpha[:, None]
                hi = p.to(q.dtype)
                res = p - hi.to(tl.float32)
                lo = res.to(q.dtype)
                acc = tl.dot(hi, v, acc)
                acc = tl.dot(lo, v, acc)
                if THREE_COMP:
                    tail = (res - lo.to(tl.float32)).to(q.dtype)
                    acc = tl.dot(tail, v, acc)
                m = m2
            tl.store(
                O + pb * OB + ph * OH + r[:, None] * OS + d[None, :],
                (acc / denom[:, None]).to(q.dtype),
                mask=q_mask,
            )
            tl.store(
                L + bh * M_TOT + r,
                (m + tl.log2(denom)) * 0.6931471805599453,
                mask=r < M_RUN,
            )


@triton.jit
def _state_stable_small(
    Q,
    K,
    V,
    O,
    L,
    QB: tl.constexpr,
    QH: tl.constexpr,
    QS: tl.constexpr,
    KB: tl.constexpr,
    KH: tl.constexpr,
    KS: tl.constexpr,
    VB: tl.constexpr,
    VH: tl.constexpr,
    VS: tl.constexpr,
    OB: tl.constexpr,
    OH: tl.constexpr,
    OS: tl.constexpr,
    H: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    SCALE_LOG2: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    pm = tl.program_id(0)
    ph = tl.program_id(1)
    pb = tl.program_id(2)
    r = pm * BM + tl.arange(0, BM)
    d = tl.arange(0, D)
    n = tl.arange(0, BN)
    q_mask = r[:, None] < M
    q = tl.load(
        Q + pb * QB + ph * QH + r[:, None] * QS + d[None, :],
        mask=q_mask,
        other=0.0,
    )
    kp = K + pb * KB + ph * KH + d[:, None] + n[None, :] * KS
    vp = V + pb * VB + ph * VH + n[:, None] * VS + d[None, :]
    acc = tl.zeros((BM, D), tl.float32)
    denom = tl.zeros((BM,), tl.float32)
    m = tl.full((BM,), -float("inf"), tl.float32)
    for s in range(0, N, BN):
        n_mask = (s + n) < N
        k = tl.load(kp + s * KS, mask=n_mask[None, :], other=0.0)
        v = tl.load(vp + s * VS, mask=n_mask[:, None], other=0.0)
        qk = tl.dot(q, k) * SCALE_LOG2
        qk = tl.where(n_mask[None, :], qk, -float("inf"))
        m2 = tl.maximum(m, tl.max(qk, 1))
        p = tl.exp2(qk - m2[:, None])
        alpha = tl.exp2(m - m2)
        denom = denom * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        hi = p.to(q.dtype)
        res = p - hi.to(tl.float32)
        lo = res.to(q.dtype)
        acc = tl.dot(hi, v, acc)
        acc = tl.dot(lo, v, acc)
        m = m2
    tl.store(
        O + pb * OB + ph * OH + r[:, None] * OS + d[None, :],
        (acc / denom[:, None]).to(q.dtype),
        mask=q_mask,
    )
    tl.store(
        L + (pb * H + ph) * M + r,
        (m + tl.log2(denom)) * 0.6931471805599453,
        mask=r < M,
    )


def state_attention(q, k, v, scale):
    """Pure-Triton STATE (8, 16, 2049, 128) FlashAttention with stable fallback."""
    b, h, m, d = q.shape
    n = k.shape[2]
    m_main = (m // 128) * 128
    # Single-wave BLOCK_N=16 avoids LDS allocation (lds=0) and gfx938 multi-warp transpose bugs,
    # while n_blk = ceil(n/32)*2 ensures zero-padding covers the full BN=32 tail of VT.
    blk_n = 16
    n_blk = triton.cdiv(n, 32) * 2
    n_pad = triton.cdiv(n, 64) * 64
    out = torch.empty((b, h, m, d), device=q.device, dtype=q.dtype)
    lse = torch.empty((b, h, m), device=q.device, dtype=torch.float32)
    tmp = torch.empty((b, h, n_blk), device=q.device, dtype=torch.float32)
    kmax = torch.empty((b * h,), device=q.device, dtype=torch.float32)
    vt = torch.empty((b * h, d, n_pad), device=q.device, dtype=q.dtype)
    sc_last = torch.empty((b * h, n_pad), device=q.device, dtype=torch.float32)
    flag = torch.empty((b, h, m_main // 128), device=q.device, dtype=torch.uint8)
    any_bad = torch.empty((1,), device=q.device, dtype=torch.int32)
    scale_log2 = scale * 1.4426950408889634

    _norms_pack_vt_scores[(n_blk, h, b)](
        q,
        k,
        v,
        tmp,
        vt,
        sc_last,
        any_bad,
        h,
        m,
        n,
        n_pad,
        n_blk,
        d,
        *q.stride()[:3],
        *k.stride()[:3],
        *v.stride()[:3],
        scale_log2,
        blk_n,
        num_warps=1,
    )
    _lastrow_softmax_2049[(b * h,)](
        sc_last, tmp, kmax, lse, h, m, n_pad, n_blk, num_warps=4
    )
    _state_cauchy_vt_exact[(m_main // 128, h, b)](
        q,
        k,
        vt,
        kmax,
        flag,
        any_bad,
        out,
        lse,
        *q.stride()[:3],
        *k.stride()[:3],
        *out.stride()[:3],
        h,
        m_main,
        m,
        n,
        n_pad,
        d,
        scale_log2,
        128,
        32,
        STAGES=2,
        num_warps=4,
        matrix_instr_nonkdim=16,
        kpack=2,
    )
    _lastrow_pv_pure[(d // 32, b * h)](
        sc_last,
        vt,
        out,
        *out.stride()[:3],
        h,
        m,
        n,
        n_pad,
        d,
        BD=32,
        BN=128,
        num_warps=4,
    )
    _state_stable_persistent[(16,)](
        q,
        k,
        v,
        flag,
        any_bad,
        out,
        lse,
        *q.stride()[:3],
        *k.stride()[:3],
        *v.stride()[:3],
        *out.stride()[:3],
        b,
        h,
        m_main,
        m,
        n,
        d,
        scale_log2,
        128,
        64,
        32,
        True,
        False,
        16,
        num_warps=4,
    )
    return out, lse


def small_state_attention(q, k, v, scale):
    """Pure-Triton short STATE cases (n=3, 23, 362) with exact stable fallback."""
    b, h, m, d = q.shape
    n = k.shape[2]
    out = torch.empty((b, h, m, d), device=q.device, dtype=q.dtype)
    lse = torch.empty((b, h, m), device=q.device, dtype=torch.float32)
    scale_log2 = scale * 1.4426950408889634
    if n == 362:
        blk_n = 32
        n_pad = triton.cdiv(n, 64) * 64
        n_blk = n_pad // blk_n
        vt = torch.empty((b * h, d, n_pad), device=q.device, dtype=q.dtype)
        any_bad = torch.empty((1,), device=q.device, dtype=torch.int32)
        _pack_vt_vmax_short[(n_blk, h, b)](
            v, vt, any_bad, h, n, n_pad, d, *v.stride()[:3], blk_n, num_warps=1
        )
        _state_online_vt_short[(triton.cdiv(m, 64), h, b)](
            q,
            k,
            vt,
            any_bad,
            out,
            lse,
            *q.stride()[:3],
            *k.stride()[:3],
            *out.stride()[:3],
            h,
            m,
            n,
            n_pad,
            d,
            scale_log2,
            64,
            64,
            num_warps=4,
            matrix_instr_nonkdim=16,
            kpack=2,
        )
        _state_stable_persistent[(16,)](
            q,
            k,
            v,
            any_bad,
            any_bad,
            out,
            lse,
            *q.stride()[:3],
            *k.stride()[:3],
            *v.stride()[:3],
            *out.stride()[:3],
            b,
            h,
            m,
            m,
            n,
            d,
            scale_log2,
            32,
            32,
            64,
            False,
            True,
            16,
            num_warps=4,
        )
        return out, lse

    bm, bn = (16, 16) if n == 3 else (16, 32)
    _state_stable_small[(triton.cdiv(m, bm), h, b)](
        q,
        k,
        v,
        out,
        lse,
        *q.stride()[:3],
        *k.stride()[:3],
        *v.stride()[:3],
        *out.stride()[:3],
        h,
        m,
        n,
        d,
        scale_log2,
        bm,
        bn,
        num_warps=4,
    )
    return out, lse
