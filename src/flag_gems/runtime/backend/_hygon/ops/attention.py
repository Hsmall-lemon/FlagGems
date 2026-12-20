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
import math
import os
from functools import partial

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.config import use_c_extension
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner

from .flash_api import mha_fwd, mha_varlan_fwd
from .flash_kernel import keep

logger = logging.getLogger(__name__)


# Modified from Triton tutorial: https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html
@triton.jit
def _attn_fwd_inner(
    acc,
    l_i,
    m_i,
    query,  #
    K_block_ptr,
    V_block_ptr,  #
    mask_block_ptr,  #
    stride_k_seqlen,
    stride_v_seqlen,
    stride_attn_mask_kv_seqlen,  #
    start_m,
    qk_scale,  #
    q_load_mask,
    BLOCK_M: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,  #
    STAGE: tl.constexpr,
    offs_m: tl.constexpr,
    offs_n: tl.constexpr,  #
    KV_CTX: tl.constexpr,
    fp8_v: tl.constexpr,
    HAS_ATTN_MASK: tl.constexpr,
    PRE_LOAD_V: tl.constexpr,
):
    # range of values handled by this stage
    if STAGE == 1:
        lo, hi = 0, start_m * BLOCK_M
    elif STAGE == 2:
        lo, hi = start_m * BLOCK_M, (start_m + 1) * BLOCK_M
    # causal = False
    else:
        lo, hi = 0, KV_CTX

    K_block_ptr += lo * stride_k_seqlen
    V_block_ptr += lo * stride_v_seqlen
    if HAS_ATTN_MASK:
        mask_block_ptr += lo * stride_attn_mask_kv_seqlen

    LOG2E = 1.44269504  # log2(e) constant

    # loop over key, value and update accumulator
    for start_n in range(lo, hi, BLOCK_N):
        kv_load_mask = (start_n + offs_n) < KV_CTX
        # -- compute qk ----
        key = tl.load(K_block_ptr, mask=kv_load_mask[None, :], other=0.0)
        if PRE_LOAD_V:
            value = tl.load(V_block_ptr, mask=kv_load_mask[:, None], other=0.0)

        qk = tl.dot(query, key, allow_tf32=False)
        # incase not divisible.
        qk = tl.where(kv_load_mask[None, :], qk, -float("inf"))
        # qk = qk.to(tl.float32)

        if HAS_ATTN_MASK:
            attn_mask = tl.load(
                mask_block_ptr,
                mask=q_load_mask[:, None] & kv_load_mask[None, :],
                other=0.0,
            )

        if STAGE == 2:
            mask = offs_m[:, None] >= (start_n + offs_n[None, :])

            if HAS_ATTN_MASK:
                qk = qk * qk_scale + attn_mask
                qk *= LOG2E
                qk = qk + tl.where(mask, 0, -1.0e6)
            else:
                qk = qk * qk_scale * LOG2E + tl.where(mask, 0, -1.0e6)

            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            qk -= m_ij[:, None]
        else:
            qk = qk * (qk_scale * LOG2E)
            if HAS_ATTN_MASK:
                qk = qk + attn_mask * LOG2E
                m_ij = tl.maximum(m_i, tl.max(qk, 1))
                qk = tl.where(
                    m_ij[:, None] == -float("inf"), -float("inf"), qk - m_ij[:, None]
                )
            else:
                m_ij = tl.maximum(m_i, tl.max(qk, 1))
                qk = qk - m_ij[:, None]

        p = tl.math.exp2(qk)
        l_ij = tl.sum(p, 1)
        # -- update m_i and l_i
        if HAS_ATTN_MASK:
            alpha = tl.where(m_ij == -float("inf"), 0.0, tl.math.exp2(m_i - m_ij))
        else:
            alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + l_ij
        # -- update output accumulator --
        acc = acc * alpha[:, None]
        # update acc
        if not PRE_LOAD_V:
            value = tl.load(V_block_ptr, mask=kv_load_mask[:, None], other=0.0)
        if fp8_v:
            p = p.to(tl.float8e5)
        else:
            p = p.to(query.dtype)
        p = p.to(value.dtype)
        acc = tl.dot(p, value, acc, allow_tf32=False)
        # update m_i and l_i
        m_i = m_ij

        K_block_ptr += BLOCK_N * stride_k_seqlen
        V_block_ptr += BLOCK_N * stride_v_seqlen

        if HAS_ATTN_MASK:
            mask_block_ptr += BLOCK_N * stride_attn_mask_kv_seqlen

    return acc, l_i, m_i


# NOTE: we assert BLOCK_N <= HEAD_DIM in _attn_fwd, so for small head_dim,
# we need to generate more configs.
configs = runtime.get_tuned_config("attention")
SMALL_HEAD_DIM_CONFIGS = [
    triton.Config(
        {"BLOCK_M": BM, "BLOCK_N": BN, "PRE_LOAD_V": 0}, num_stages=s, num_warps=w
    )
    for BM in [64, 128]
    for BN in [16, 32]
    for s in [2, 3, 4]
    for w in [4, 8]
]
configs += SMALL_HEAD_DIM_CONFIGS


@libentry()
@libtuner(
    configs=list(filter(partial(keep, must_keep=SMALL_HEAD_DIM_CONFIGS), configs)),
    key=["KV_CTX", "HEAD_DIM"],
)
@triton.jit
def _attn_fwd(
    Q,
    K,
    V,
    attn_mask,
    sm_scale,
    M,
    Out,  #
    stride_q_batch,
    stride_q_head,
    stride_q_seqlen,
    stride_q_headsize,
    stride_k_batch,
    stride_k_head,
    stride_k_seqlen,
    stride_k_headsize,
    stride_v_batch,
    stride_v_head,
    stride_v_seqlen,
    stride_v_headsize,
    stride_attn_mask_batch,
    stride_attn_mask_head,
    stride_attn_mask_q_seqlen,
    stride_attn_mask_kv_seqlen,
    stride_o_batch,
    stride_o_head,
    stride_o_seqlen,
    stride_o_headsize,
    Z,
    q_head_num,
    kv_head_num,
    GROUP_HEAD: tl.constexpr,
    Q_CTX,
    KV_CTX,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    STAGE: tl.constexpr,
    HAS_ATTN_MASK: tl.constexpr,
    PRE_LOAD_V: tl.constexpr,
    STORE_LSE: tl.constexpr = True,
):
    tl.static_assert(BLOCK_N <= HEAD_DIM)
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    batch_id = off_hz // q_head_num
    head_id = off_hz % q_head_num
    kv_head_id = head_id // GROUP_HEAD

    q_offset = (
        batch_id.to(tl.int64) * stride_q_batch + head_id.to(tl.int64) * stride_q_head
    )
    o_offset = (
        batch_id.to(tl.int64) * stride_o_batch + head_id.to(tl.int64) * stride_o_head
    )
    k_offset = (
        batch_id.to(tl.int64) * stride_k_batch + kv_head_id.to(tl.int64) * stride_k_head
    )
    v_offset = (
        batch_id.to(tl.int64) * stride_v_batch + kv_head_id.to(tl.int64) * stride_v_head
    )

    offs_headsize = tl.arange(0, HEAD_DIM)

    # initialize offsets
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    q_load_mask = offs_m < Q_CTX
    offs_n = tl.arange(0, BLOCK_N)

    Q_block_ptr = (
        Q
        + q_offset
        + offs_m[:, None] * stride_q_seqlen
        + offs_headsize[None, :] * stride_q_headsize
    )
    K_block_ptr = (
        K
        + k_offset
        + offs_n[None, :] * stride_k_seqlen
        + offs_headsize[:, None] * stride_k_headsize
    )
    V_block_ptr = (
        V
        + v_offset
        + offs_n[:, None] * stride_v_seqlen
        + offs_headsize[None, :] * stride_v_headsize
    )

    if HAS_ATTN_MASK:
        attn_mask_offset = (
            batch_id.to(tl.int64) * stride_attn_mask_batch
            + head_id.to(tl.int64) * stride_attn_mask_head
        )
        mask_block_ptr = (
            attn_mask
            + attn_mask_offset
            + offs_m[:, None] * stride_attn_mask_q_seqlen
            + offs_n[None, :] * stride_attn_mask_kv_seqlen
        )
    else:
        mask_block_ptr = None

    O_block_ptr = (
        Out
        + o_offset
        + offs_m[:, None] * stride_o_seqlen
        + offs_headsize[None, :] * stride_o_headsize
    )

    # initialize pointer to m and l
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32) + 1.0
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    # load scales
    qk_scale = sm_scale
    # qk_scale *= 1.44269504  # 1/log(2)
    # load query: it will stay in SRAM throughout
    query = tl.load(Q_block_ptr, mask=q_load_mask[:, None], other=0.0)
    # stage 1: off-band
    # For causal = True, STAGE = 3 and _attn_fwd_inner gets 1 as its STAGE
    # For causal = False, STAGE = 1, and _attn_fwd_inner gets 3 as its STAGE
    if STAGE & 1:
        acc, l_i, m_i = _attn_fwd_inner(
            acc,
            l_i,
            m_i,
            query,
            K_block_ptr,
            V_block_ptr,
            mask_block_ptr,
            stride_k_seqlen,
            stride_v_seqlen,
            stride_attn_mask_kv_seqlen,
            start_m,
            qk_scale,
            q_load_mask,
            BLOCK_M,
            HEAD_DIM,
            BLOCK_N,
            4 - STAGE,
            offs_m,
            offs_n,
            KV_CTX,
            V.dtype.element_ty == tl.float8e5,
            HAS_ATTN_MASK,
            PRE_LOAD_V,
        )
    # stage 2: on-band
    if STAGE & 2:
        # barrier makes it easier for compielr to schedule the
        # two loops independently
        acc, l_i, m_i = _attn_fwd_inner(
            acc,
            l_i,
            m_i,
            query,
            K_block_ptr,
            V_block_ptr,
            mask_block_ptr,
            stride_k_seqlen,
            stride_v_seqlen,
            stride_attn_mask_kv_seqlen,
            start_m,
            qk_scale,
            q_load_mask,
            BLOCK_M,
            HEAD_DIM,
            BLOCK_N,
            2,
            offs_m,
            offs_n,
            KV_CTX,
            V.dtype.element_ty == tl.float8e5,
            HAS_ATTN_MASK,
            PRE_LOAD_V,
        )
    # epilogue
    if HAS_ATTN_MASK:
        l_safe = tl.where(l_i == 0.0, 1.0, l_i)
        acc = tl.where(l_i[:, None] == 0.0, 0.0, acc / l_safe[:, None])
    else:
        l_safe = l_i
        acc = acc / l_i[:, None]
    if STORE_LSE:
        m_i += tl.math.log2(l_safe)
        m_ptrs = M + off_hz * Q_CTX + offs_m
        tl.store(m_ptrs, m_i, mask=q_load_mask)
    tl.store(O_block_ptr, acc.to(Out.type.element_ty), mask=q_load_mask[:, None])


@triton.jit
def _attn_fwd_tiny_seq_3x7(
    Q,
    K,
    V,
    Out,
    sm_scale,
    sq_b,
    sq_h,
    sq_l,
    sk_b,
    sk_h,
    sk_l,
    sv_b,
    sv_h,
    sv_l,
    so_b,
    so_h,
    so_l,
    B,
    H,
    GROUP_HEAD: tl.constexpr,
    BH_TILE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """Register-resident fused SDPA for L_q == 3, L_k == 7 (zero tile padding)."""
    pid = tl.program_id(0)
    bh = pid * BH_TILE + tl.arange(0, BH_TILE)
    bh_mask = bh < (B * H)
    b = bh // H
    h = bh % H
    kvh = h // GROUP_HEAD
    d = tl.arange(0, HEAD_DIM)
    tl.multiple_of(d, 4)

    q_bh = b.to(tl.int64) * sq_b + h.to(tl.int64) * sq_h
    k_bh = b.to(tl.int64) * sk_b + kvh.to(tl.int64) * sk_h
    v_bh = b.to(tl.int64) * sv_b + kvh.to(tl.int64) * sv_h
    o_bh = b.to(tl.int64) * so_b + h.to(tl.int64) * so_h

    q0 = tl.load(Q + q_bh[:, None] + d[None, :], mask=bh_mask[:, None], other=0.0).to(
        tl.float32
    )
    q1 = tl.load(
        Q + q_bh[:, None] + sq_l + d[None, :], mask=bh_mask[:, None], other=0.0
    ).to(tl.float32)
    q2 = tl.load(
        Q + q_bh[:, None] + 2 * sq_l + d[None, :], mask=bh_mask[:, None], other=0.0
    ).to(tl.float32)

    m0 = tl.full([BH_TILE], -float("inf"), dtype=tl.float32)
    m1 = tl.full([BH_TILE], -float("inf"), dtype=tl.float32)
    m2 = tl.full([BH_TILE], -float("inf"), dtype=tl.float32)
    l0 = tl.zeros([BH_TILE], dtype=tl.float32)
    l1 = tl.zeros([BH_TILE], dtype=tl.float32)
    l2 = tl.zeros([BH_TILE], dtype=tl.float32)
    a0 = tl.zeros([BH_TILE, HEAD_DIM], dtype=tl.float32)
    a1 = tl.zeros([BH_TILE, HEAD_DIM], dtype=tl.float32)
    a2 = tl.zeros([BH_TILE, HEAD_DIM], dtype=tl.float32)

    scale_log2 = sm_scale * 1.4426950408889634
    for kj in tl.static_range(7):
        k = tl.load(
            K + k_bh[:, None] + kj * sk_l + d[None, :], mask=bh_mask[:, None], other=0.0
        ).to(tl.float32)
        v = tl.load(
            V + v_bh[:, None] + kj * sv_l + d[None, :], mask=bh_mask[:, None], other=0.0
        ).to(tl.float32)

        s0 = tl.sum(q0 * k, axis=1) * scale_log2
        m0n = tl.maximum(m0, s0)
        al0 = tl.math.exp2(m0 - m0n)
        p0 = tl.math.exp2(s0 - m0n)
        l0 = l0 * al0 + p0
        a0 = a0 * al0[:, None] + p0[:, None] * v
        m0 = m0n

        s1 = tl.sum(q1 * k, axis=1) * scale_log2
        m1n = tl.maximum(m1, s1)
        al1 = tl.math.exp2(m1 - m1n)
        p1 = tl.math.exp2(s1 - m1n)
        l1 = l1 * al1 + p1
        a1 = a1 * al1[:, None] + p1[:, None] * v
        m1 = m1n

        s2 = tl.sum(q2 * k, axis=1) * scale_log2
        m2n = tl.maximum(m2, s2)
        al2 = tl.math.exp2(m2 - m2n)
        p2 = tl.math.exp2(s2 - m2n)
        l2 = l2 * al2 + p2
        a2 = a2 * al2[:, None] + p2[:, None] * v
        m2 = m2n

    tl.store(
        Out + o_bh[:, None] + d[None, :],
        (a0 / l0[:, None]).to(Out.dtype.element_ty),
        mask=bh_mask[:, None],
    )
    tl.store(
        Out + o_bh[:, None] + so_l + d[None, :],
        (a1 / l1[:, None]).to(Out.dtype.element_ty),
        mask=bh_mask[:, None],
    )
    tl.store(
        Out + o_bh[:, None] + 2 * so_l + d[None, :],
        (a2 / l2[:, None]).to(Out.dtype.element_ty),
        mask=bh_mask[:, None],
    )


@triton.jit
def _attn_fwd_tiny_seq_kx3(
    Q,
    K,
    V,
    Out,
    sm_scale,
    sq_b,
    sq_h,
    sq_l,
    sk_b,
    sk_h,
    sk_l,
    sv_b,
    sv_h,
    sv_l,
    so_b,
    so_h,
    so_l,
    B,
    H,
    Q_CTX,
    GROUP_HEAD: tl.constexpr,
    BH_TILE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """Register-resident fused SDPA for L_k == 3, L_q <= 16 (loads K/V once, exact 3-way softmax)."""
    pid = tl.program_id(0)
    bh = pid * BH_TILE + tl.arange(0, BH_TILE)
    bh_mask = bh < (B * H)
    b = bh // H
    h = bh % H
    kvh = h // GROUP_HEAD
    d = tl.arange(0, HEAD_DIM)
    tl.multiple_of(d, 4)

    q_bh = b.to(tl.int64) * sq_b + h.to(tl.int64) * sq_h
    k_bh = b.to(tl.int64) * sk_b + kvh.to(tl.int64) * sk_h
    v_bh = b.to(tl.int64) * sv_b + kvh.to(tl.int64) * sv_h
    o_bh = b.to(tl.int64) * so_b + h.to(tl.int64) * so_h

    k0 = tl.load(K + k_bh[:, None] + d[None, :], mask=bh_mask[:, None], other=0.0).to(
        tl.float32
    )
    k1 = tl.load(
        K + k_bh[:, None] + sk_l + d[None, :], mask=bh_mask[:, None], other=0.0
    ).to(tl.float32)
    k2 = tl.load(
        K + k_bh[:, None] + 2 * sk_l + d[None, :], mask=bh_mask[:, None], other=0.0
    ).to(tl.float32)
    v0 = tl.load(V + v_bh[:, None] + d[None, :], mask=bh_mask[:, None], other=0.0).to(
        tl.float32
    )
    v1 = tl.load(
        V + v_bh[:, None] + sv_l + d[None, :], mask=bh_mask[:, None], other=0.0
    ).to(tl.float32)
    v2 = tl.load(
        V + v_bh[:, None] + 2 * sv_l + d[None, :], mask=bh_mask[:, None], other=0.0
    ).to(tl.float32)

    scale_log2 = sm_scale * 1.4426950408889634
    for qi in range(Q_CTX):
        q = tl.load(
            Q + q_bh[:, None] + qi * sq_l + d[None, :], mask=bh_mask[:, None], other=0.0
        ).to(tl.float32)
        s0 = tl.sum(q * k0, axis=1) * scale_log2
        s1 = tl.sum(q * k1, axis=1) * scale_log2
        s2 = tl.sum(q * k2, axis=1) * scale_log2
        mx = tl.maximum(tl.maximum(s0, s1), s2)
        p0 = tl.math.exp2(s0 - mx)
        p1 = tl.math.exp2(s1 - mx)
        p2 = tl.math.exp2(s2 - mx)
        inv_l = 1.0 / (p0 + p1 + p2)
        out = (p0[:, None] * v0 + p1[:, None] * v1 + p2[:, None] * v2) * inv_l[:, None]
        tl.store(
            Out + o_bh[:, None] + qi * so_l + d[None, :],
            out.to(Out.dtype.element_ty),
            mask=bh_mask[:, None],
        )


@triton.jit
def _attn_fwd_tiny_seq_general(
    Q,
    K,
    V,
    Out,
    sm_scale,
    sq_b,
    sq_h,
    sq_l,
    sk_b,
    sk_h,
    sk_l,
    sv_b,
    sv_h,
    sv_l,
    so_b,
    so_h,
    so_l,
    B,
    H,
    Q_CTX,
    KV_CTX,
    GROUP_HEAD: tl.constexpr,
    BH_TILE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """General fused tiny-seq SDPA for L_q <= 16, L_k <= 16 (zero tile padding)."""
    pid = tl.program_id(0)
    bh = pid * BH_TILE + tl.arange(0, BH_TILE)
    bh_mask = bh < (B * H)
    b = bh // H
    h = bh % H
    kvh = h // GROUP_HEAD
    d = tl.arange(0, HEAD_DIM)
    tl.multiple_of(d, 4)

    q_bh = b.to(tl.int64) * sq_b + h.to(tl.int64) * sq_h
    k_bh = b.to(tl.int64) * sk_b + kvh.to(tl.int64) * sk_h
    v_bh = b.to(tl.int64) * sv_b + kvh.to(tl.int64) * sv_h
    o_bh = b.to(tl.int64) * so_b + h.to(tl.int64) * so_h

    scale_log2 = sm_scale * 1.4426950408889634
    for qi in range(Q_CTX):
        q = tl.load(
            Q + q_bh[:, None] + qi * sq_l + d[None, :], mask=bh_mask[:, None], other=0.0
        ).to(tl.float32)
        m_i = tl.full([BH_TILE], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BH_TILE], dtype=tl.float32)
        acc = tl.zeros([BH_TILE, HEAD_DIM], dtype=tl.float32)
        for kj in range(KV_CTX):
            k = tl.load(
                K + k_bh[:, None] + kj * sk_l + d[None, :],
                mask=bh_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            v = tl.load(
                V + v_bh[:, None] + kj * sv_l + d[None, :],
                mask=bh_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            s = tl.sum(q * k, axis=1) * scale_log2
            m_new = tl.maximum(m_i, s)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(s - m_new)
            l_i = l_i * alpha + p
            acc = acc * alpha[:, None] + p[:, None] * v
            m_i = m_new
        tl.store(
            Out + o_bh[:, None] + qi * so_l + d[None, :],
            (acc / l_i[:, None]).to(Out.dtype.element_ty),
            mask=bh_mask[:, None],
        )


@triton.jit
def _attn_bwd_preprocess(
    O, DO, Delta, Z, H, Q_CTX, BLOCK_M: tl.constexpr, D_HEAD: tl.constexpr
):
    off_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = off_m < Q_CTX

    off_hz = tl.program_id(1)
    off_n = tl.arange(0, D_HEAD)
    # load
    o = tl.load(
        O + off_hz * D_HEAD * Q_CTX + off_m[:, None] * D_HEAD + off_n[None, :],
        mask=mask[:, None],
        other=0.0,
    )
    do = tl.load(
        DO + off_hz * D_HEAD * Q_CTX + off_m[:, None] * D_HEAD + off_n[None, :],
        mask=mask[:, None],
        other=0.0,
    ).to(tl.float32)
    delta = tl.sum(o * do, axis=1)
    # write-back
    tl.store(Delta + off_hz * Q_CTX + off_m, delta, mask=mask)


# The main inner-loop logic for computing dK and dV.
@triton.jit
def _attn_bwd_dkdv(
    dk,
    dv,  #
    Q,
    key,
    value,
    sm_scale,  #
    DO,  #
    M,
    D,  #
    # shared by Q/K/V/DO.
    stride_tok,
    stride_d,  #
    H,
    Q_CTX,
    KV_CTX,
    BLOCK_M1: tl.constexpr,  #
    BLOCK_N1: tl.constexpr,  #
    BLOCK_DMODEL: tl.constexpr,  #
    # Filled in by the wrapper.
    start_n,
    start_m,
    num_steps,  #
    MASK: tl.constexpr,
):
    # BLOCK_M1: 32
    # BLOCK_N1: 128
    offs_n = start_n + tl.arange(0, BLOCK_N1)
    offs_n_mask = offs_n < KV_CTX  # (BLOCK_N1, )

    offs_k = tl.arange(0, BLOCK_DMODEL)  # (BLOCK_DMODEL, )

    # BLOCK_N1 must be a multiple of BLOCK_M1, otherwise the code wouldn't work.
    tl.static_assert(BLOCK_N1 % BLOCK_M1 == 0)
    curr_m = start_m
    step_m = BLOCK_M1
    for blk_idx in range(num_steps):
        offs_m = curr_m + tl.arange(0, BLOCK_M1)  # (BLOCK_M1, )
        offs_m_mask = offs_m < Q_CTX  # (BLOCK_M1, )

        qT_ptrs = (
            Q + offs_m[None, :] * stride_tok + offs_k[:, None] * stride_d
        )  # (BLOCK_DMODEL, BLOCK_M1)
        do_ptrs = (
            DO + offs_m[:, None] * stride_tok + offs_k[None, :] * stride_d
        )  # (BLOCK_M1, BLOCK_DMODEL)

        qT = tl.load(
            qT_ptrs, mask=offs_m_mask[None, :], other=0.0
        )  # (BLOCK_DMODEL, BLOCK_M1)

        # Load m before computing qk to reduce pipeline stall.
        m = tl.load(M + offs_m, mask=offs_m_mask, other=float("inf"))  # (BLOCK_M1, )

        # key: (BLOCK_N1, BLOCK_DMODEL)
        qkT = tl.dot(key, qT)  # (BLOCK_N1, BLOCK_M1)
        m = tl.broadcast_to(m[None, :], (BLOCK_N1, BLOCK_M1))  # (BLOCK_N1, BLOCK_M1)
        m = tl.where(offs_n_mask[:, None], m, float("inf"))  # (BLOCK_N1, BLOCK_M1)
        pT = tl.math.exp2(qkT - m)
        # pT = tl.math.exp2(qkT - m[None, :])

        mask = (offs_m < Q_CTX)[None, :] & (offs_n < KV_CTX)[
            :, None
        ]  # (BLOCK_N1, BLOCK_M1)
        # Autoregressive masking.
        if MASK:
            mask &= offs_m[None, :] >= offs_n[:, None]
        pT = tl.where(mask, pT, 0.0)  # (BLOCK_N1, BLOCK_M1)

        do = tl.load(
            do_ptrs, mask=offs_m_mask[:, None], other=0.0
        )  # (BLOCK_M1, BLOCK_DMODEL)

        # Compute dV.
        dv += tl.dot(pT, do.to(tl.float32))  # (BLOCK_N1, BLOCK_DMODEL)
        # D (= delta) is pre-divided by ds_scale.
        Di = tl.load(D + offs_m, mask=offs_m_mask, other=0.0)  # (BLOCK_M1, )

        # Compute dP and dS.
        dpT = tl.dot(value, tl.trans(do)).to(
            tl.float32
        )  # (BLOCK_N1, BLOCK_DMODEL) @ (BLOCK_M1, BLOCK_DMODEL).T -> (BLOCK_N1, BLOCK_M1)
        dsT = pT * (dpT - Di[None, :])  # (BLOCK_N1, BLOCK_M1)
        dsT = dsT.to(qT.dtype)
        qT = tl.where(offs_m_mask[None, :], qT, 0.0)  # (BLOCK_DMODEL, BLOCK_M1)
        dsT = tl.where(
            offs_m_mask[None, :] & offs_n_mask[:, None], dsT, 0.0
        )  # (BLOCK_N1, BLOCK_M1)
        dk += tl.dot(
            dsT, tl.trans(qT)
        )  # (BLOCK_N1, BLOCK_M1) @ (BLOCK_DMODEL, BLOCK_M1).T -> (BLOCK_N1, BLOCK_DMODEL)
        # Increment pointers.
        curr_m += step_m
    return dk, dv


# the main inner-loop logic for computing dQ
@triton.jit
def _attn_bwd_dq(
    dq,
    query,
    K,
    V,
    do,
    m,
    D,
    # shared by Q/K/V/DO.
    stride_tok,
    stride_d,
    H,
    Q_CTX,
    KV_CTX,
    BLOCK_M2: tl.constexpr,
    BLOCK_N2: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    # Filled in by the wrapper.
    start_m,
    start_n,
    num_steps,
    MASK: tl.constexpr,
):
    offs_m = start_m + tl.arange(0, BLOCK_M2)
    offs_m_mask = offs_m < Q_CTX

    offs_k = tl.arange(0, BLOCK_DMODEL)
    # D (= delta) is pre-divided by ds_scale.
    Di = tl.load(D + offs_m, mask=offs_m_mask, other=0.0)
    # BLOCK_M2 must be a multiple of BLOCK_N2, otherwise the code wouldn't work.
    tl.static_assert(BLOCK_M2 % BLOCK_N2 == 0)
    curr_n = start_n
    step_n = BLOCK_N2
    for blk_idx in range(num_steps):
        offs_n = curr_n + tl.arange(0, BLOCK_N2)
        offs_n_mask = offs_n < KV_CTX

        kT_ptrs = K + offs_n[None, :] * stride_tok + offs_k[:, None] * stride_d
        vT_ptrs = V + offs_n[None, :] * stride_tok + offs_k[:, None] * stride_d

        kT = tl.load(kT_ptrs, mask=offs_n_mask[None, :], other=0.0)
        vT = tl.load(vT_ptrs, mask=offs_n_mask[None, :], other=0.0)
        qk = tl.dot(query, kT)
        p = tl.math.exp2(qk - m)
        mask = (offs_m < Q_CTX)[:, None] & (offs_n < KV_CTX)[None, :]
        # Autoregressive masking.
        if MASK:
            # mask = (offs_m[:, None] >= offs_n[None, :])
            # mask = (offs_m[:, None] >= offs_n[None, :]) & (offs_m < N_CTX)[:, None] & (offs_n < N_CTX)[None, :]
            mask &= offs_m[:, None] >= offs_n[None, :]
        p = tl.where(mask, p, 0.0)
        # Compute dP and dS.
        dp = tl.dot(do, vT).to(tl.float32)
        ds = p * (dp - Di[:, None])
        ds = tl.where(mask, ds, 0.0).to(kT.dtype)
        # Compute dQ.
        # NOTE: We need to de-scale dq in the end, because kT was pre-scaled.
        dq += tl.dot(ds, tl.trans(kT))
        # Increment pointers.
        curr_n += step_n
    return dq


config_backward = runtime.get_tuned_config("attention_bwd")

# Small head-dim configs for the backward kernel.
# When BLOCK_DMODEL <= 32, the standard configs (BLOCK_N1=128, warps=4) can
# exceed shared memory capacity on some hardware/Triton versions due to the
# large shared memory footprint of tl.dot operands staged for pipelining.
# These configs use BLOCK_N1=64 which halves the shared memory requirement
# for the key/value tiles in the dK/dV section.
SMALL_HEAD_DIM_BWD_CONFIGS = [
    triton.Config(
        {"BLOCK_M1": BM1, "BLOCK_N1": BN1, "BLOCK_M2": BM2, "BLOCK_N2": BN2},
        num_stages=s,
        num_warps=w,
    )
    for (BM1, BN1, BM2, BN2) in [
        (32, 64, 64, 32),
    ]
    for s in [2, 3, 4]
    for w in [4, 8]
]
config_backward = config_backward + SMALL_HEAD_DIM_BWD_CONFIGS


def _prune_bwd_configs(configs, named_args, **kwargs):
    """Filter backward configs based on BLOCK_DMODEL to avoid shared memory overflow.

    Hygon GPUs have a 64KB shared memory limit. For head_dim=128 (BLOCK_DMODEL=128),
    configs with BLOCK_N1=128 require 98KB, exceeding the hardware limit.

    This function filters configs to ensure they fit within Hygon's shared memory budget:
    - For BLOCK_DMODEL=128: only allow BLOCK_N1 <= 64
    - For BLOCK_DMODEL <= 32: also restrict BLOCK_M1 <= 32 (from upstream)
    """
    BLOCK_DMODEL = kwargs.get("BLOCK_DMODEL", named_args.get("BLOCK_DMODEL", 128))

    pruned = []
    for c in configs:
        # For head_dim=128, limit BLOCK_N1 to avoid exceeding 64KB shared memory
        if BLOCK_DMODEL == 128 and c.kwargs.get("BLOCK_N1", 128) > 64:
            continue
        # For small head dims, apply upstream constraints
        if BLOCK_DMODEL <= 32:
            if c.kwargs.get("BLOCK_N1", 128) > 64 or c.kwargs.get("BLOCK_M1", 32) > 32:
                continue
        pruned.append(c)

    return pruned if pruned else configs


@libentry()
@libtuner(
    configs=config_backward,
    key=["KV_CTX", "BLOCK_DMODEL"],
    prune_configs_by={"early_config_prune": _prune_bwd_configs},
)
@triton.jit
def _attn_bwd(
    Q,
    K,
    V,
    sm_scale,  #
    DO,  #
    DQ,
    DK,
    DV,  #
    M,
    D,
    # shared by Q/K/V/DO.
    stride_z,
    stride_h,
    stride_tok,
    stride_d,  #
    kv_stride_z,
    kv_stride_h,  #
    dk_stride_z,
    dk_stride_h,
    dk_stride_tok,  #
    H,  # query head num
    Q_CTX,  #
    KV_CTX,  #
    kv_head_num,  #
    GROUP_HEAD: tl.constexpr,  #
    BLOCK_M1: tl.constexpr,  #
    BLOCK_N1: tl.constexpr,  #
    BLOCK_M2: tl.constexpr,  #
    BLOCK_N2: tl.constexpr,  #
    BLK_SLICE_FACTOR: tl.constexpr,  #
    BLOCK_DMODEL: tl.constexpr,
    IS_CAUSAL: tl.constexpr = True,
):
    LN2: tl.constexpr = 0.6931471824645996  # = ln(2)

    bhid = tl.program_id(2)
    off_chz = (bhid * Q_CTX).to(tl.int64)
    batch_id = bhid // H
    q_head_id = bhid % H
    kv_head_id = q_head_id // GROUP_HEAD
    adj = (stride_h * q_head_id + stride_z * batch_id).to(tl.int64)
    kv_adj = (kv_stride_h * kv_head_id + kv_stride_z * batch_id).to(tl.int64)
    dk_adj = (dk_stride_h * q_head_id + dk_stride_z * batch_id).to(tl.int64)

    pid = tl.program_id(0)

    # offset pointers for batch/head
    Q += adj
    K += kv_adj
    V += kv_adj
    DO += adj
    DQ += adj
    DK += dk_adj
    DV += dk_adj
    M += off_chz
    D += off_chz

    # load scales
    offs_k = tl.arange(0, BLOCK_DMODEL)

    # Grid dim 0 = NUM_KV_BLOCKS + NUM_Q_BLOCKS.
    # pid in [0, NUM_KV_BLOCKS) handles dK/dV.
    # pid in [NUM_KV_BLOCKS, grid_dim_0) handles dQ.
    NUM_KV_BLOCKS = tl.cdiv(KV_CTX, BLOCK_N1)
    if pid < NUM_KV_BLOCKS:
        # ============ dK/dV section ============
        start_n = pid * BLOCK_N1
        dv = tl.zeros([BLOCK_N1, BLOCK_DMODEL], dtype=tl.float32)
        dk = tl.zeros([BLOCK_N1, BLOCK_DMODEL], dtype=tl.float32)

        MASK_BLOCK_M1: tl.constexpr = BLOCK_M1 // BLK_SLICE_FACTOR
        offs_n = start_n + tl.arange(0, BLOCK_N1)
        offs_n_mask = offs_n < KV_CTX

        # load K and V: they stay in SRAM throughout the inner loop.
        key = tl.load(
            K + offs_n[:, None] * stride_tok + offs_k[None, :] * stride_d,
            mask=offs_n_mask[:, None],
            other=0.0,
        )
        value = tl.load(
            V + offs_n[:, None] * stride_tok + offs_k[None, :] * stride_d,
            mask=offs_n_mask[:, None],
            other=0.0,
        )

        # Causal: masked diagonal phase, then unmasked above-diagonal phase.
        # Non-causal: skip masked phase, single unmasked pass over all Q rows.
        if IS_CAUSAL:
            start_m = start_n
            if start_m < Q_CTX:
                end_m = min(start_m + BLOCK_N1, Q_CTX)
                num_steps = (end_m - start_m + MASK_BLOCK_M1 - 1) // MASK_BLOCK_M1
                dk, dv = _attn_bwd_dkdv(
                    dk,
                    dv,  #
                    Q,
                    key,
                    value,
                    sm_scale,  #
                    DO,  #
                    M,
                    D,  #
                    stride_tok,
                    stride_d,  #
                    H,
                    Q_CTX,  #
                    KV_CTX,  #
                    MASK_BLOCK_M1,
                    BLOCK_N1,
                    BLOCK_DMODEL,  #
                    start_n,
                    start_m,
                    num_steps,  #
                    MASK=True,  #
                )
                start_m += num_steps * MASK_BLOCK_M1
        else:
            start_m = 0

        # Unmasked phase: traverse remaining Q rows.
        remaining_m = Q_CTX - start_m
        num_steps = (remaining_m + BLOCK_M1 - 1) // BLOCK_M1
        if num_steps > 0:
            dk, dv = _attn_bwd_dkdv(
                dk,
                dv,  #
                Q,
                key,
                value,
                sm_scale,  #
                DO,  #
                M,
                D,  #
                stride_tok,
                stride_d,  #
                H,
                Q_CTX,  #
                KV_CTX,  #
                BLOCK_M1,
                BLOCK_N1,
                BLOCK_DMODEL,  #
                start_n,
                start_m,
                num_steps,  #
                MASK=False,  #
            )

        dv_ptrs = DV + offs_n[:, None] * dk_stride_tok + offs_k[None, :] * stride_d
        tl.store(dv_ptrs, dv, mask=offs_n_mask[:, None])

        # Write back dK.
        dk *= sm_scale
        dk_ptrs = DK + offs_n[:, None] * dk_stride_tok + offs_k[None, :] * stride_d
        tl.store(dk_ptrs, dk, mask=offs_n_mask[:, None])

    else:
        # ============ dQ section ============
        start_m = (pid - NUM_KV_BLOCKS) * BLOCK_M2
        offs_m = start_m + tl.arange(0, BLOCK_M2)
        offs_m_mask = offs_m < Q_CTX

        query = tl.load(
            Q + offs_m[:, None] * stride_tok + offs_k[None, :] * stride_d,
            mask=offs_m_mask[:, None],
            other=0.0,
        )
        dq = tl.zeros([BLOCK_M2, BLOCK_DMODEL], dtype=tl.float32)
        do = tl.load(
            DO + offs_m[:, None] * stride_tok + offs_k[None, :] * stride_d,
            mask=offs_m_mask[:, None],
            other=0.0,
        )

        m = tl.load(M + offs_m, mask=offs_m_mask, other=float("inf"))
        m = m[:, None]

        MASK_BLOCK_N2: tl.constexpr = BLOCK_N2 // BLK_SLICE_FACTOR

        if IS_CAUSAL:
            # Masked diagonal phase: KV columns [diag_n, end_n)
            # diag_n is the KV position where the causal boundary starts for
            # this Q block. Only needed when diag_n < KV_CTX.
            diag_n = min(start_m, KV_CTX)
            end_n = min(start_m + BLOCK_M2, KV_CTX)
            num_steps = (end_n - diag_n + MASK_BLOCK_N2 - 1) // MASK_BLOCK_N2

            if num_steps > 0:
                dq = _attn_bwd_dq(
                    dq,
                    query,
                    K,
                    V,  #
                    do,
                    m,
                    D,  #
                    stride_tok,
                    stride_d,  #
                    H,
                    Q_CTX,  #
                    KV_CTX,  #
                    BLOCK_M2,
                    MASK_BLOCK_N2,
                    BLOCK_DMODEL,  #
                    start_m,
                    diag_n,
                    num_steps,  #
                    MASK=True,  #
                )

            stage2_num_steps = (diag_n + BLOCK_N2 - 1) // BLOCK_N2
        else:
            stage2_num_steps = (KV_CTX + BLOCK_N2 - 1) // BLOCK_N2

        if stage2_num_steps > 0:
            dq = _attn_bwd_dq(
                dq,
                query,
                K,
                V,  #
                do,
                m,
                D,  #
                stride_tok,
                stride_d,  #
                H,
                Q_CTX,  #
                KV_CTX,  #
                BLOCK_M2,
                BLOCK_N2,
                BLOCK_DMODEL,  #
                start_m,
                0,
                stage2_num_steps,  #
                MASK=False,  #
            )

        # Write back dQ.
        dq_ptrs = DQ + offs_m[:, None] * stride_tok + offs_k[None, :] * stride_d
        dq *= LN2
        tl.store(dq_ptrs, dq, mask=offs_m_mask[:, None])


def scaled_dot_product_attention_forward(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    scale=None,
    enable_gqa=False,
    return_lse=True,
):
    logger.debug("GEMS_HYGON SCALED_DOT_PRODUCT_ATTENTION_FORWARD")
    if (
        query.dtype == torch.bfloat16
        and attn_mask is not None
        and attn_mask.dtype == torch.bfloat16
        and not is_causal
        and dropout_p == 0.0
        and os.environ.get("FLAGGEMS_HYGON_BF16_ATTN_SM90", "1") == "1"
    ):
        from flag_gems.ops.attention import (
            scaled_dot_product_attention_forward as generic_forward,
        )

        out, lse = generic_forward(
            query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa
        )
        return out, lse if return_lse else None
    # shape constraints
    HEAD_DIM_Q, HEAD_DIM_K = query.shape[-1], key.shape[-1]
    # when v is in float8_e5m2 it is transposed.
    HEAD_DIM_V = value.shape[-1]
    assert HEAD_DIM_Q == HEAD_DIM_K and HEAD_DIM_K == HEAD_DIM_V
    assert HEAD_DIM_K in {16, 32, 64, 128, 256}
    assert dropout_p == 0.0, "Currenty only support dropout_p=0.0"

    B, q_head_num, Q_CTX, _ = query.shape
    kv_head_num, KV_CTX = key.shape[1], key.shape[2]
    assert enable_gqa or q_head_num == kv_head_num, (
        f"q_head_num {q_head_num} != kv_head_num {kv_head_num}, "
        "enable_gqa must be True to support different head numbers."
    )
    group_head = q_head_num // kv_head_num

    # Always allocate contiguous output matching native PyTorch SDPA semantics.
    o = torch.empty(
        (B, q_head_num, Q_CTX, HEAD_DIM_V), dtype=value.dtype, device=query.device
    )

    if scale is None:
        sm_scale = 1.0 / (HEAD_DIM_K**0.5)
    else:
        sm_scale = scale

    # Fast path for tiny-sequence Perceiver / cross-attention (L_q <= 16, L_k <= 16).
    if (
        not return_lse
        and attn_mask is None
        and not is_causal
        and Q_CTX <= 16
        and KV_CTX <= 16
        and HEAD_DIM_K in {16, 32, 64, 128}
        and query.stride(3) == 1
        and key.stride(3) == 1
        and value.stride(3) == 1
    ):
        total_bh = B * q_head_num
        if total_bh <= 64:
            bh_tile, warps = 2, 1
        elif total_bh <= 512:
            bh_tile, warps = 8, 2
        elif HEAD_DIM_K <= 32:
            bh_tile, warps = 32, 4
        else:
            bh_tile, warps = 16, 4
        grid_tiny = (triton.cdiv(total_bh, bh_tile),)
        with torch_device_fn.device(query.device):
            if Q_CTX == 3 and KV_CTX == 7:
                _attn_fwd_tiny_seq_3x7[grid_tiny](
                    query,
                    key,
                    value,
                    o,
                    sm_scale,
                    query.stride(0),
                    query.stride(1),
                    query.stride(2),
                    key.stride(0),
                    key.stride(1),
                    key.stride(2),
                    value.stride(0),
                    value.stride(1),
                    value.stride(2),
                    o.stride(0),
                    o.stride(1),
                    o.stride(2),
                    B,
                    q_head_num,
                    GROUP_HEAD=group_head,
                    BH_TILE=bh_tile,
                    HEAD_DIM=HEAD_DIM_K,
                    num_warps=warps,
                    num_stages=1,
                )
            elif KV_CTX == 3:
                _attn_fwd_tiny_seq_kx3[grid_tiny](
                    query,
                    key,
                    value,
                    o,
                    sm_scale,
                    query.stride(0),
                    query.stride(1),
                    query.stride(2),
                    key.stride(0),
                    key.stride(1),
                    key.stride(2),
                    value.stride(0),
                    value.stride(1),
                    value.stride(2),
                    o.stride(0),
                    o.stride(1),
                    o.stride(2),
                    B,
                    q_head_num,
                    Q_CTX,
                    GROUP_HEAD=group_head,
                    BH_TILE=bh_tile,
                    HEAD_DIM=HEAD_DIM_K,
                    num_warps=warps,
                    num_stages=1,
                )
            else:
                _attn_fwd_tiny_seq_general[grid_tiny](
                    query,
                    key,
                    value,
                    o,
                    sm_scale,
                    query.stride(0),
                    query.stride(1),
                    query.stride(2),
                    key.stride(0),
                    key.stride(1),
                    key.stride(2),
                    value.stride(0),
                    value.stride(1),
                    value.stride(2),
                    o.stride(0),
                    o.stride(1),
                    o.stride(2),
                    B,
                    q_head_num,
                    Q_CTX,
                    KV_CTX,
                    GROUP_HEAD=group_head,
                    BH_TILE=bh_tile,
                    HEAD_DIM=HEAD_DIM_K,
                    num_warps=warps,
                    num_stages=1,
                )
        return o, None

    stage = 3 if is_causal else 1

    grid = lambda args: (
        triton.cdiv(Q_CTX, args["BLOCK_M"]),
        B * q_head_num,
        1,
    )

    if attn_mask is not None:
        HAS_ATTN_MASK = True
        if attn_mask.dtype == torch.bool:
            # PyTorch SDPA semantics: True = attend (0.0), False = mask out (-inf).
            attn_mask = torch.where(
                attn_mask,
                torch.tensor(0.0, dtype=torch.float32, device=attn_mask.device),
                torch.tensor(
                    float("-inf"), dtype=torch.float32, device=attn_mask.device
                ),
            )
        while attn_mask.ndim < 4:
            attn_mask = attn_mask.unsqueeze(0)
        stride_attn_mask_batch = attn_mask.stride(0) if attn_mask.shape[0] > 1 else 0
        stride_attn_mask_head = attn_mask.stride(1) if attn_mask.shape[1] > 1 else 0
        stride_attn_mask_q_seqlen = attn_mask.stride(2) if attn_mask.shape[2] > 1 else 0
        stride_attn_mask_kv_seqlen = (
            attn_mask.stride(3) if attn_mask.shape[3] > 1 else 0
        )
    else:
        HAS_ATTN_MASK = False
        stride_attn_mask_batch = 0
        stride_attn_mask_head = 0
        stride_attn_mask_q_seqlen = 0
        stride_attn_mask_kv_seqlen = 0

    if return_lse:
        M = torch.empty(
            (B, q_head_num, Q_CTX), device=query.device, dtype=torch.float32
        )
    else:
        M = o

    with torch_device_fn.device(query.device):
        _attn_fwd[grid](
            query,
            key,
            value,
            attn_mask,
            sm_scale,
            M,
            o,  #
            query.stride(0),
            query.stride(1),
            query.stride(2),
            query.stride(3),  #
            key.stride(0),
            key.stride(1),
            key.stride(2),
            key.stride(3),  #
            value.stride(0),
            value.stride(1),
            value.stride(2),
            value.stride(3),  #
            stride_attn_mask_batch,
            stride_attn_mask_head,
            stride_attn_mask_q_seqlen,
            stride_attn_mask_kv_seqlen,  #
            o.stride(0),
            o.stride(1),
            o.stride(2),
            o.stride(3),  #
            B,
            q_head_num,
            kv_head_num,  #
            group_head,  # group_head
            Q_CTX,  #
            KV_CTX,  #
            HEAD_DIM_K,  #
            STAGE=stage,  #
            HAS_ATTN_MASK=HAS_ATTN_MASK,  #
            STORE_LSE=return_lse,
        )
    return o, (M if return_lse else None)


def scaled_dot_product_attention_backward(
    do,
    query,
    key,
    value,
    o,
    M,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    scale=None,
    enable_gqa=False,
):
    logger.debug("GEMS_HYGON SCALED_DOT_PRODUCT_ATTENTION_BACKWARD")
    # shape constraints
    HEAD_DIM_Q, HEAD_DIM_K = query.shape[-1], key.shape[-1]
    # when v is in float8_e5m2 it is transposed.
    HEAD_DIM_V = value.shape[-1]
    assert HEAD_DIM_Q == HEAD_DIM_K and HEAD_DIM_K == HEAD_DIM_V
    assert HEAD_DIM_K in {16, 32, 64, 128, 256}
    assert dropout_p == 0.0, "Currenty only support dropout_p=0.0"

    if scale is None:
        sm_scale = 1.0 / (HEAD_DIM_K**0.5)
    else:
        sm_scale = scale

    assert do.is_contiguous()
    assert (
        query.is_contiguous()
        and key.is_contiguous()
        and value.is_contiguous()
        and o.is_contiguous()
    )
    assert query.stride() == o.stride() == do.stride()
    assert key.stride() == value.stride()

    BLOCK_DMODEL = HEAD_DIM_K
    BATCH, Q_HEAD, Q_CTX = query.shape[:3]
    _, KV_HEAD, KV_CTX = key.shape[:3]
    group_head = Q_HEAD // KV_HEAD

    # NUM_WARPS, NUM_STAGES = 4, 1
    # BLOCK_M1, BLOCK_N1, BLOCK_M2, BLOCK_N2 = 32, 128, 128, 32
    BLK_SLICE_FACTOR = 2
    # RCP_LN2 = 1.4426950408889634  # = 1.0 / ln(2)

    RCP_LN2 = 1.0 / math.log(2)

    arg_k = key * (sm_scale * RCP_LN2)
    # PRE_BLOCK = 128
    PRE_BLOCK = 256

    # PRE_BLOCK = 32
    # assert N_CTX % PRE_BLOCK == 0
    # pre_grid = (N_CTX // PRE_BLOCK, BATCH * Q_HEAD)
    pre_grid = (triton.cdiv(Q_CTX, PRE_BLOCK), BATCH * Q_HEAD)

    delta = torch.empty_like(M)

    # NOTE that dk & dv always have the same number of heads as q
    dq = torch.empty_like(query).contiguous()
    dk = torch.empty(
        (BATCH, Q_HEAD, KV_CTX, HEAD_DIM_K),
        device=key.device,
        dtype=key.dtype,
        memory_format=torch.contiguous_format,
    )
    dv = torch.empty(
        (BATCH, Q_HEAD, KV_CTX, HEAD_DIM_V),
        device=value.device,
        dtype=value.dtype,
        memory_format=torch.contiguous_format,
    )

    _attn_bwd_preprocess[pre_grid](
        o,
        do,  #
        delta,  #
        BATCH,
        Q_HEAD,
        Q_CTX,  #
        BLOCK_M=PRE_BLOCK,
        D_HEAD=BLOCK_DMODEL,  #
    )

    grid = lambda meta: (
        triton.cdiv(KV_CTX, meta["BLOCK_N1"]) + triton.cdiv(Q_CTX, meta["BLOCK_M2"]),
        1,
        BATCH * Q_HEAD,
    )

    _attn_bwd[grid](
        query,
        arg_k,
        value,
        sm_scale,
        do,
        dq,
        dk,
        dv,  #
        M,
        delta,  #
        query.stride(0),
        query.stride(1),
        query.stride(2),
        query.stride(3),  #
        key.stride(0),
        key.stride(1),  #
        dk.stride(0),
        dk.stride(1),
        dk.stride(2),  #
        Q_HEAD,
        Q_CTX,  #
        KV_CTX,  #
        KV_HEAD,  #
        GROUP_HEAD=group_head,  #
        BLK_SLICE_FACTOR=BLK_SLICE_FACTOR,  #
        BLOCK_DMODEL=BLOCK_DMODEL,  #
        IS_CAUSAL=is_causal,  #
    )

    if group_head > 1:
        dk = dk.reshape(BATCH, Q_HEAD // group_head, group_head, KV_CTX, HEAD_DIM_K)
        dv = dv.reshape(BATCH, Q_HEAD // group_head, group_head, KV_CTX, HEAD_DIM_V)
        dk = dk.sum(dim=2)
        dv = dv.sum(dim=2)

    return dq, dk, dv


class ScaleDotProductAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        scale=None,
        enable_gqa=False,
    ):
        sm_scale = scale if scale is not None else 1.0 / (key.shape[-1] ** 0.5)
        o, M = scaled_dot_product_attention_forward(
            query,
            key,
            value,
            attn_mask,
            dropout_p,
            is_causal,
            sm_scale,
            enable_gqa,
        )

        ctx.save_for_backward(query, key, value, o, M)
        ctx.sm_scale = sm_scale
        ctx.causal = is_causal
        ctx.enable_gqa = enable_gqa
        return o

    @staticmethod
    def backward(ctx, do):
        query, key, value, o, M = ctx.saved_tensors
        is_causal = ctx.causal
        enable_gqa = ctx.enable_gqa
        sm_scale = ctx.sm_scale
        dq, dk, dv = scaled_dot_product_attention_backward(
            do,
            query,
            key,
            value,
            o,
            M,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=is_causal,
            scale=sm_scale,
            enable_gqa=enable_gqa,
        )
        return dq, dk, dv, None, None, None, None, None


def scaled_dot_product_attention(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    scale=None,
    enable_gqa=False,
):
    # Keep upstream #11487 head-dim fallback at entry so unsupported head dims
    # route cleanly through the generic Triton implementation (both forward and backward).
    if query.shape[-1] not in (16, 32, 64, 128, 256):
        from flag_gems.ops.attention import (
            scaled_dot_product_attention as _generic_sdpa,
        )

        return _generic_sdpa(
            query,
            key,
            value,
            attn_mask,
            dropout_p,
            is_causal,
            scale,
            enable_gqa,
        )
    if not torch.is_grad_enabled() or not (
        query.requires_grad or key.requires_grad or value.requires_grad
    ):
        o, _ = scaled_dot_product_attention_forward(
            query,
            key,
            value,
            attn_mask,
            dropout_p,
            is_causal,
            scale,
            enable_gqa,
            return_lse=False,
        )
        return o
    return ScaleDotProductAttention.apply(
        query,
        key,
        value,
        attn_mask,
        dropout_p,
        is_causal,
        scale,
        enable_gqa,
    )


def flash_attention_forward(
    query,
    key,
    value,
    cumulative_sequence_length_q,
    cumulative_sequence_length_k,
    max_q,
    max_k,
    dropout_p,
    is_causal,
    return_debug_mask,
    *,
    scale=None,
    softcap=0.0,
    window_size_left=None,
    window_size_right=None,
    seqused_k=None,
    alibi_slopes=None,
    disable_splitkv=False,
):
    logger.debug("GEMS_HYGON FLASH_ATTENTION_FORWARD")
    assert (
        cumulative_sequence_length_q is None and cumulative_sequence_length_k is None
    ), "varlen is not supported yet."

    HEAD_DIM_Q, HEAD_DIM_K = query.shape[-1], key.shape[-1]
    HEAD_DIM_V = value.shape[-1]
    assert HEAD_DIM_Q == HEAD_DIM_K and HEAD_DIM_K == HEAD_DIM_V
    original_head_dim = HEAD_DIM_K
    supported_head_dims = (16, 32, 64, 96, 128, 192, 256)
    if HEAD_DIM_K not in supported_head_dims:
        padded_head_dim = None
        for d in supported_head_dims:
            if d >= HEAD_DIM_K:
                padded_head_dim = d
                break
        assert (
            padded_head_dim is not None
        ), f"Unsupported head dim {HEAD_DIM_K}, max supported is {supported_head_dims[-1]}"
        pad = padded_head_dim - HEAD_DIM_K
        query = F.pad(query, (0, pad))
        key = F.pad(key, (0, pad))
        value = F.pad(value, (0, pad))
        HEAD_DIM_K = padded_head_dim

    softmax_scale = scale or 1.0 / (original_head_dim**0.5)
    if window_size_left is not None:
        non_null_window_left = window_size_left
    else:
        non_null_window_left = -1
    if window_size_right is not None:
        non_null_window_right = window_size_right
    else:
        non_null_window_right = -1

    out = torch.empty_like(query)
    if cumulative_sequence_length_q is not None:
        out, q, k, v, lse, philox_seed, philox_offset, p = mha_varlan_fwd(
            query,
            key,
            value,
            out,
            cumulative_sequence_length_q,
            cumulative_sequence_length_k,
            seqused_k,
            None,
            None,  # block_table
            alibi_slopes,
            max_q,
            max_k,
            dropout_p,
            scale,
            False,
            is_causal,
            non_null_window_left,
            non_null_window_right,
            softcap,
            return_debug_mask and dropout_p > 0,
            None,
        )
    else:
        out, q, k, v, lse, philox_seed, philox_offset, p = mha_fwd(
            query,
            key,
            value,
            out,
            alibi_slopes,
            dropout_p,
            softmax_scale,
            is_causal,
            non_null_window_left,
            non_null_window_right,
            softcap,
            return_debug_mask,
            disable_splitkv=disable_splitkv,
        )

    if HEAD_DIM_K != original_head_dim:
        out = out[..., :original_head_dim]
    return (out, lse, philox_seed, philox_offset, p)


# Adapted from https://github.com/vllm-project/flash-attention/blob/main/vllm_flash_attn/flash_attn_interface.py
def maybe_contiguous(x):
    return x.contiguous() if x is not None and x.stride(-1) != 1 else x


def flash_attn_varlen_func(
    q,
    k,
    v,
    max_seqlen_q,
    cu_seqlens_q,
    max_seqlen_k,
    cu_seqlens_k=None,  # only used for non-paged prefill
    seqused_k=None,
    q_v=None,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=None,
    softcap=0.0,  # 0.0 means deactivated
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    block_table=None,
    return_softmax_lse=False,
    out=None,
    # Dummy FA3 arguments
    scheduler_metadata=None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    s_aux=None,
    num_splits: int = 0,
    cp_world_size: int = 1,
    cp_rank: int = 0,
    cp_tot_seqused_k=None,
    fa_version: int = 2,
):
    """dropout_p should be set to 0.0 during evaluation
    Supports multi-query and grouped-query attention (MQA/GQA) by passing in K, V with fewer heads
    than Q. Note that the number of heads in Q must be divisible by the number of heads in KV.
    For example, if Q has 6 heads and K, V have 2 heads, head 0, 1, 2 of Q will attention to head
    0 of K, V, and head 3, 4, 5 of Q will attention to head 1 of K, V.

    If causal=True, the causal mask is aligned to the bottom right corner of the attention matrix.
    For example, if seqlen_q = 2 and seqlen_k = 5, the causal mask (1 = keep, 0 = masked out) is:
        1 1 1 1 0
        1 1 1 1 1
    If seqlen_q = 5 and seqlen_k = 2, the causal mask is:
        0 0
        0 0
        0 0
        1 0
        1 1
    If the row of the mask is all zero, the output will be zero.

    If window_size != (-1, -1), implements sliding window local attention. Query at position i
    will only attend to keys between
    [i + seqlen_k - seqlen_q - window_size[0], i + seqlen_k - seqlen_q + window_size[1]] inclusive.

    Arguments:
        q: (total_q, nheads, headdim), where total_q = total number of query tokens in the batch.
        k: (total_k, nheads_k, headdim), where total_k = total number of key tokens in the batch.
        v: (total_k, nheads_k, headdim), where total_k = total number of key tokens in the batch.
        cu_seqlens_q: (batch_size + 1,), dtype torch.int32. The cumulative sequence lengths
           of the sequences in the batch, used to index into q.
        cu_seqlens_k: (batch_size + 1,), dtype torch.int32. The cumulative sequence lengths
           of the sequences in the batch, used to index into kv.
        max_seqlen_q: int. Maximum query sequence length in the batch.
        max_seqlen_k: int. Maximum key sequence length in the batch.
        dropout_p: float. Dropout probability.
        softmax_scale: float. The scaling of QK^T before applying softmax.
            Default to 1 / sqrt(headdim).
        causal: bool. Whether to apply causal attention mask (e.g., for auto-regressive modeling).
        window_size: (left, right). If not (-1, -1), implements sliding window local attention.
        softcap: float. Anything > 0 activates softcapping attention.
        alibi_slopes: (nheads,) or (batch_size, nheads), fp32. A bias of
            (-alibi_slope * |i + seqlen_k - seqlen_q - j|)
            is added to the attention score of query i and key j.
        deterministic: bool. Whether to use the deterministic implementation of the backward pass,
            which is slightly slower and uses more memory. The forward pass is always deterministic.
        return_attn_probs: bool. Whether to return the attention probabilities. This option is for
           testing only. The returned probabilities are not guaranteed to be correct
           (they might not have the right scaling).
    Return:
        out: (total, nheads, headdim).
        softmax_lse [optional, if return_softmax_lse=True]: (nheads, total_q_seqlen). The
            logsumexp of each row of the matrix QK^T * scaling (e.g., log of the softmax
            normalization factor).
    """
    if fa_version != 2:
        raise RuntimeError("Only FA2 is implemented.")
    if num_splits > 0:
        raise RuntimeError("num_splits > 0 is not implemented in GEMS.")
    if use_c_extension:
        logger.debug("GEMS_HYGON FLASH_ATTN_VARLEN_FUNC")
        with torch_device_fn.device(q.device):
            out_cpp, softmax_lse = torch.ops.flag_gems.flash_attn_varlen_func(
                q,
                k,
                v,
                max_seqlen_q,
                cu_seqlens_q,
                max_seqlen_k,
                cu_seqlens_k,
                seqused_k,
                q_v,
                dropout_p,
                softmax_scale,
                causal,
                window_size,
                softcap,
                alibi_slopes,
                deterministic,
                return_attn_probs,
                block_table,
                return_softmax_lse,
                out,
                scheduler_metadata,
                q_descale,
                k_descale,
                v_descale,
                s_aux,
                num_splits,
                cp_world_size,
                cp_rank,
                cp_tot_seqused_k,
                fa_version,
            )
        return (out_cpp, softmax_lse) if return_softmax_lse else out_cpp
    else:
        logger.debug("GEMS_HYGON FLASH_ATTN_VARLEN_FUNC")
        assert (
            cu_seqlens_k is not None or seqused_k is not None
        ), "cu_seqlens_k or seqused_k must be provided"
        assert (
            cu_seqlens_k is None or seqused_k is None
        ), "cu_seqlens_k and seqused_k cannot be provided at the same time"
        assert (
            block_table is None or seqused_k is not None
        ), "seqused_k must be provided if block_table is provided"
        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** (-0.5)
        # custom op does not support non-tuple input
        if window_size is None:
            real_window_size = (-1, -1)
        else:
            assert len(window_size) == 2
            real_window_size = (window_size[0], window_size[1])
        q, k, v = [maybe_contiguous(x) for x in (q, k, v)]
        dummy_cu_seqlens_k = torch.empty_like(cu_seqlens_q)
        max_seqlen_q = (
            max_seqlen_q.item() if hasattr(max_seqlen_q, "item") else max_seqlen_q
        )
        max_seqlen_k = (
            max_seqlen_k.item() if hasattr(max_seqlen_k, "item") else max_seqlen_k
        )
        out, q, k, v, softmax_lse, *_ = mha_varlan_fwd(
            q,
            k,
            v,
            out,
            cu_seqlens_q,
            # cu_seqlens_k not used since we use seqused_k, but flash_api.cpp
            # still wants it so we pass all zeros
            dummy_cu_seqlens_k if cu_seqlens_k is None else cu_seqlens_k,
            seqused_k,
            None,
            block_table,
            alibi_slopes,
            max_seqlen_q,
            max_seqlen_k,
            dropout_p,
            softmax_scale,
            False,
            causal,
            real_window_size[0],
            real_window_size[1],
            softcap,
            return_softmax_lse and dropout_p > 0,
            None,
        )

    return (out, softmax_lse) if return_softmax_lse else out
