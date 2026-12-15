"""Group four FP64 MMAC outputs into one Triton inline-assembly region."""

import triton
import triton.language as tl

from flag_gems.runtime.backend._hygon.ops.mm_mmac_peel import pack64, unpack64


@triton.constexpr_function
def panel_asm(rows, columns, fragments):
    outputs = columns * rows * 8
    instructions = []
    for fragment in range(fragments):
        inputs = outputs + fragment * 2 * (rows + columns)
        for column in range(columns):
            for row in range(rows):
                accumulator = 8 * (column * rows + row)
                b_reg = inputs + 2 * column
                a_reg = inputs + 2 * (columns + row)
                registers = f"v[{accumulator}:{accumulator + 7}]"
                instructions.append(
                    f"v_mmac_16x16x4_f64 {registers}, v[{b_reg}:{b_reg + 1}], "
                    f"v[{a_reg}:{a_reg + 1}], {registers}"
                )
    return "\n\t".join(instructions)


@triton.constexpr_function
def panel_constraints(rows, columns, fragments):
    outputs = columns * rows * 8
    inputs = 2 * (rows + columns) * fragments
    return ",".join(
        [f"={{v{index}}}" for index in range(outputs)]
        + [f"{{v{index}}}" for index in range(outputs, outputs + inputs)]
        + [str(index) for index in range(outputs)]
    )


@triton.constexpr_function
def panel_result_types(outputs):
    return (tl.uint32,) * outputs


@triton.jit
def accumulate_panel(lhs, rhs, acc, ROWS: tl.constexpr, COLS: tl.constexpr, PREFETCH: tl.constexpr):
    args = ()
    for fragment in tl.static_range(PREFETCH):
        for column in tl.static_range(COLS):
            args += unpack64(rhs[COLS * fragment + column])
        for row in tl.static_range(ROWS):
            args += unpack64(lhs[ROWS * fragment + row])
    for index in tl.static_range(COLS * ROWS * 4):
        args += unpack64(acc[index])
    result = tl.inline_asm_elementwise(
        asm=panel_asm(ROWS, COLS, PREFETCH),
        constraints=panel_constraints(ROWS, COLS, PREFETCH),
        args=args,
        dtype=panel_result_types(ROWS * COLS * 8),
        is_pure=True,
        pack=1,
    )
    acc = ()
    for index in tl.static_range(COLS * ROWS * 4):
        acc += (pack64(result[2 * index], result[2 * index + 1]),)
    return acc
