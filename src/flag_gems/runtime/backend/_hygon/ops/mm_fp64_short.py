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

"""FP64 short-depth matrix multiplication kernels for gfx938."""

import torch
import triton
from triton.experimental import gluon as g
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import BlockedLayout


@g.jit
def mm_outer48(
    a, b, out, M: gl.constexpr, B: gl.constexpr, W: gl.constexpr,
    V: gl.constexpr, STORE: gl.constexpr,
):
    layout: gl.constexpr = BlockedLayout([V], [64], [W], [0])
    i = gl.arange(0, B, layout=layout)
    row = (gl.program_id(0) * B + i) // 16
    col = i % 16
    lhs = gl.load(a + row, row < M, 0)
    for sector in gl.static_range(3):
        n = col + sector * 16
        value = lhs * gl.load(b + n)
        gl.store(out + 48 * row + n, value, row < M, cache_modifier=STORE)


def outer_48(a, b):
    m = a.shape[0]
    out = torch.empty((m, 48), device=a.device, dtype=a.dtype)
    block = 512
    mm_outer48[(triton.cdiv(m * 16, block),)](
        a, b, out, m, block, 4, 2, ".cs", num_warps=4,
    )
    return out
