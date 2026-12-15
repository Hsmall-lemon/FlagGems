"""Group four FP64 MMAC outputs into one Triton inline-assembly region."""

import triton
from triton.experimental import gluon as g
from triton.experimental.gluon import language as gl

from flag_gems.runtime.backend._hygon.ops.mm_mmac_swizzle import pack64, unpack64


@triton.constexpr_function
def panel_asm(rows, fragments):
    outputs = 2 * rows * 8
    instructions = []
    for fragment in range(fragments):
        inputs = outputs + fragment * 2 * (rows + 2)
        for column in range(2):
            for row in range(rows):
                accumulator = 8 * (column * rows + row)
                b_reg = inputs + 2 * column
                a_reg = inputs + 2 * (2 + row)
                registers = f"v[{accumulator}:{accumulator + 7}]"
                instructions.append(
                    f"v_mmac_16x16x4_f64 {registers}, v[{b_reg}:{b_reg + 1}], "
                    f"v[{a_reg}:{a_reg + 1}], {registers}"
                )
    return "\n\t".join(instructions)


@triton.constexpr_function
def panel_constraints(rows, fragments):
    outputs = 2 * rows * 8
    inputs = 2 * (rows + 2) * fragments
    return ",".join(
        [f"={{v{index}}}" for index in range(outputs)]
        + [f"{{v{index}}}" for index in range(outputs, outputs + inputs)]
        + [str(index) for index in range(outputs)]
    )


@triton.constexpr_function
def panel_result_types(outputs):
    return (gl.uint32,) * outputs


@g.jit
def accumulate_panel(lhs, rhs, acc, ROWS: gl.constexpr, PREFETCH: gl.constexpr):
    args = ()
    for fragment in gl.static_range(PREFETCH):
        for column in gl.static_range(2):
            args += unpack64(rhs[2 * fragment + column])
        for row in gl.static_range(ROWS):
            args += unpack64(lhs[ROWS * fragment + row])
    for index in gl.static_range(8 * ROWS):
        args += unpack64(acc[index])
    result = gl.inline_asm_elementwise(
        asm=panel_asm(ROWS, PREFETCH),
        constraints=panel_constraints(ROWS, PREFETCH),
        args=args,
        dtype=panel_result_types(ROWS * 16),
        is_pure=True,
        pack=1,
    )
    acc = ()
    for index in gl.static_range(8 * ROWS):
        acc += (pack64(result[2 * index], result[2 * index + 1]),)
    return acc
