"""ESTIMATED hardware cost: MACs, bytes, energy and systolic-array cycles.

Nothing here is measured. Constants are per-operation energies in pJ for a 45 nm process.
docs/METHOD.md lists the assumptions behind the access counts.
"""

from dataclasses import dataclass
from math import ceil
from typing import Any

from quantlab.models import Op, shapes

SOURCE = "Horowitz, Computing's Energy Problem, ISSCC 2014, 45 nm"
DERIVED = "extrapolated from the INT8 row: multiply scales with bits squared, add with bits"

ENERGY_PJ: dict[str, dict[str, Any]] = {
    "add_int8": {"pj": 0.03, "source": SOURCE, "extrapolated": False},
    "add_int32": {"pj": 0.1, "source": SOURCE, "extrapolated": False},
    "add_fp32": {"pj": 0.9, "source": SOURCE, "extrapolated": False},
    "mul_int8": {"pj": 0.2, "source": SOURCE, "extrapolated": False},
    "mul_int32": {"pj": 3.1, "source": SOURCE, "extrapolated": False},
    "mul_fp32": {"pj": 3.7, "source": SOURCE, "extrapolated": False},
    "sram_32b_read": {"pj": 5.0, "source": f"{SOURCE} (8 KB SRAM)", "extrapolated": False},
    "dram_32b_read": {"pj": 640.0, "source": SOURCE, "extrapolated": False},
    "mul_int4": {"pj": 0.2 * (4 * 4) / 64, "source": DERIVED, "extrapolated": True},
    "mul_int4x8": {"pj": 0.2 * (4 * 8) / 64, "source": DERIVED, "extrapolated": True},
    "add_int4": {"pj": 0.03 * 4 / 8, "source": DERIVED, "extrapolated": True},
}
PJ = {k: v["pj"] for k, v in ENERGY_PJ.items()}
MULTIPLY = {(32, 32): "mul_fp32", (8, 8): "mul_int8", (4, 8): "mul_int4x8",
            (8, 4): "mul_int4x8", (4, 4): "mul_int4"}  # fmt: skip


@dataclass(frozen=True)
class Precision:
    """Bits per layer weight and per activation. 32 means FP32."""

    w_bits: dict[str, int]
    a_bits: dict[str, int]
    per_channel: bool

    @staticmethod
    def fp32(ops: list[Op]) -> "Precision":
        weights = {op.name: 32 for op in ops if op.has_weights}
        return Precision(weights, {"input": 32} | {op.name: 32 for op in ops}, True)


def packed_bytes(count: int, bits: int) -> int:
    return ceil(count * bits / 8)


def layer_bytes(op: Op, p: Precision) -> int:
    """Stored size of one op: packed weights, biases, multipliers, shifts, zero-point."""
    fp32 = p.a_bits[op.name] == 32
    if not op.has_weights:
        if fp32:
            return 0
        # add: two multipliers and one shift. gap: one of each. Plus the output zero-point.
        return (4 * len(op.inputs)) + 1 + 1
    weights = packed_bytes(op.fan_in * op.cout, p.w_bits[op.name])
    biases = 4 * op.cout
    if fp32:
        return weights + biases
    grids = op.cout if p.per_channel else 1
    return weights + biases + grids * (4 + 1) + 1


def peak_activation_bytes(
    ops: list[Op], shape: dict[str, tuple[int, int, int]], p: Precision
) -> int:
    """Most activation memory alive at once, holding each value until its last use."""
    size = {n: packed_bytes(c * h * w, p.a_bits[n]) for n, (c, h, w) in shape.items()}
    last = {name: i for i, op in enumerate(ops) for name in op.inputs}
    last[ops[-1].name] = len(ops)
    born = {"input": -1} | {op.name: i for i, op in enumerate(ops)}
    return max(sum(size[n] for n in size if born[n] <= i <= last[n]) for i in range(len(ops)))


def _layer_cost(
    op: Op, shape: dict[str, tuple[int, int, int]], p: Precision, n: int
) -> dict[str, float]:
    c_in, h_in, w_in = shape[op.inputs[0]]
    c, h, w = shape[op.name]
    a_in, a_out = p.a_bits[op.inputs[0]], p.a_bits[op.name]
    fp32 = a_out == 32
    outputs = c * h * w
    macs = cycles = 0
    sram_bits = outputs * a_out  # write the result
    if op.has_weights:
        fan_in, positions = op.fan_in, h * w
        w_bits = p.w_bits[op.name]
        macs = fan_in * op.cout * positions
        # Groups cannot share input rows, so each needs its own column tiles.
        rows, cols = ceil(fan_in / n), op.groups * ceil(op.cout / op.groups / n)
        # Weight-stationary tile: n cycles to load, then the skewed input stream.
        cycles = rows * cols * (n + positions + 2 * n - 2)
        compute = macs * (PJ[MULTIPLY[w_bits, a_in]] + PJ["add_fp32" if fp32 else "add_int32"])
        sram_bits += 2 * layer_bytes(op, p) * 8  # weights written from DRAM, then read once
        sram_bits += positions * fan_in * cols * a_in  # every window re-read per column tile
        sram_bits += (2 * rows - 1) * outputs * 32  # partial sums, one write and read per row tile
        compute += 0 if fp32 else outputs * (PJ["mul_int32"] + PJ["add_int32"])  # requantize
    elif op.kind == "add":
        sram_bits += sum(outputs * p.a_bits[i] for i in op.inputs)
        compute = outputs * (PJ["add_fp32"] if fp32 else 2 * PJ["mul_int32"] + 2 * PJ["add_int32"])
    else:
        elements = c_in * h_in * w_in
        sram_bits += elements * a_in
        compute = elements * PJ["add_fp32" if fp32 else "add_int32"]
        compute += outputs * (PJ["mul_fp32"] if fp32 else PJ["mul_int32"] + PJ["add_int32"])
    stored = layer_bytes(op, p)
    return {
        "macs": macs,
        "bytes": stored,
        "cycles": cycles,
        "compute_pj": compute,
        "sram_pj": sram_bits / 32 * PJ["sram_32b_read"],
        "dram_pj": stored / 4 * PJ["dram_32b_read"],
    }


def estimate(
    ops: list[Op], input_shape: tuple[int, int, int], p: Precision, array: int = 16
) -> dict[str, Any]:
    """Estimated cost of one inference. Energies are in pJ."""
    shape = shapes(ops, input_shape)
    p = Precision(p.w_bits, {"input": 8} | p.a_bits, p.per_channel)
    layers = {op.name: _layer_cost(op, shape, p, array) for op in ops}
    totals: dict[str, Any] = {
        key: sum(layer[key] for layer in layers.values()) for key in layers[ops[0].name]
    }
    c, h, w = input_shape
    # The image arrives from DRAM as 8-bit pixels at every precision.
    totals["dram_pj"] += c * h * w / 4 * PJ["dram_32b_read"]
    return {
        "label": "estimated",
        "extrapolated": any(b == 4 for b in p.w_bits.values()),
        "array": array,
        **totals,
        "total_pj": totals["compute_pj"] + totals["sram_pj"] + totals["dram_pj"],
        "peak_activation_bytes": peak_activation_bytes(ops, shape, p),
        "layers": layers,
    }
