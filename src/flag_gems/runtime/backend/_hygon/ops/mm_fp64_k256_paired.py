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

"""Triton FP64 MMAC with coalesced A depth pairs on gfx938."""

import torch
import triton
import triton.language as tl

from .mm_mmac_peel import consume_acc


@triton.jit
def fp64_paired(
    a, b, out, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    AM: tl.constexpr, PREFETCH: tl.constexpr, GROUP: tl.constexpr,
    UNROLL: tl.constexpr, ACACHE: tl.constexpr, STORE: tl.constexpr,
):
    tl.static_assert(M % 16 == 0 and N % 16 == 0 and K % (4 * PREFETCH) == 0)
    N_TILES: tl.constexpr = N // 16
    program = tl.program_id(0)
    base = program // (GROUP * N_TILES) * GROUP
    group_rows = GROUP if M % (16 * GROUP) == 0 else tl.minimum(M // 16 - base, GROUP)
    tile_m = base + (program % (GROUP * N_TILES)) % group_rows
    tile_n = (program % (GROUP * N_TILES)) // group_rows

    lane = tl.arange(0, 64)
    pair_lane = tl.arange(0, 128)
    input_row = tile_m * 16 + pair_lane // 8
    a_depth = (pair_lane // 2 % 4) * 2 + pair_lane % 2
    source_lane = (lane % 16) * 4 + lane // 16
    col = tile_n * 16 + lane % 16
    zero = tl.full((64,), 0, tl.float64)
    acc = (zero, zero, zero, zero)

    for step in tl.range(0, K // (4 * PREFETCH), loop_unroll_factor=UNROLL):
        lhs = ()
        rhs = ()
        for pair in tl.static_range(PREFETCH // 2):
            a_k = (step * PREFETCH + 2 * pair) * 4 + a_depth
            vector = tl.load(a + input_row * AM + a_k, cache_modifier=ACACHE)
            a0, a1 = tl.split(tl.reshape(vector, (64, 2)))
            lhs += (tl.gather(a0, source_lane, 0), tl.gather(a1, source_lane, 0))
        for item in tl.static_range(PREFETCH):
            b_k = (step * PREFETCH + (item // 2) * 2) * 4 + 2 * (lane // 16) + item % 2
            rhs += (tl.load(b + b_k * N + col),)
        for item in tl.static_range(PREFETCH):
            acc = consume_acc(rhs, lhs, acc, item, 0, 0, 1, 1)

    for slot in tl.static_range(4):
        row = tile_m * 16 + lane // 16 + slot * 4
        tl.store(out + row * N + col, acc[slot], cache_modifier=STORE)



def fp64_paired_mm(a, b):
    out = torch.empty((192, 128), dtype=a.dtype, device=a.device)
    fp64_paired[(96,)](
        a, b, out, 192, 128, 256, 5120, 16, 2, 2, "", ".cs",
        num_warps=1, num_stages=1,
    )
    return out
