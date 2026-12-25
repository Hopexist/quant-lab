"""Integer-only inference in NumPy.

`lower` turns a fake-quant model into integers once. After that `run` uses integer add,
multiply, shift and clamp only: no float is created between the pixels and the logits.
"""

from dataclasses import dataclass

import numpy as np

from quantlab.fakequant import FakeQuantNet
from quantlab.models import Op, shapes
from quantlab.quant import QParams, quantize_weight, round_half_up, to_multiplier


@dataclass
class IntOp:
    op: Op
    zp_in: tuple[int, ...]  # one per input
    zp_out: int
    qmax: int  # output clamp; ReLU is the clamp at zp_out == 0
    mult: np.ndarray  # int64: per channel, [1], or one per input for "add"
    shift: np.ndarray  # int64, same shape ("add" shares one shift)
    w_bits: int = 0
    weight: np.ndarray | None = None  # int8
    bias: np.ndarray | None = None  # int32


@dataclass
class IntModel:
    ops: list[IntOp]
    act_q: dict[str, QParams]


def _multipliers(real: list[float]) -> tuple[np.ndarray, np.ndarray]:
    pairs = [to_multiplier(r) for r in real]
    return np.array([p[0] for p in pairs], np.int64), np.array([p[1] for p in pairs], np.int64)


def _shared_shift(real: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """Multipliers on one common shift, so an add rounds once, after summing."""
    _, shift = to_multiplier(max(real))
    return np.array([round(r * 2**shift) for r in real], np.int64), np.array([shift], np.int64)


def accumulator_bound(layer: IntOp, q_in: QParams) -> np.ndarray:
    """Largest possible |accumulator| for each output channel, over every possible input."""
    assert layer.weight is not None and layer.bias is not None
    reach = max(q_in.zero_point, q_in.qmax - q_in.zero_point)
    total = np.abs(layer.weight.astype(np.int64)).reshape(len(layer.weight), -1).sum(1)
    return total * reach + np.abs(layer.bias.astype(np.int64))


def _lower_layer(fq: FakeQuantNet, op: Op) -> IntOp:
    q_in, q_out = fq.act_q[op.inputs[0]], fq.act_q[op.name]
    w, b = (p.detach() for p in fq.params(op))
    s, bits = fq.scale(op), fq.cfg.w_bits[op.name]
    weight = quantize_weight(w, s, bits).cpu().numpy().astype(np.int8)
    bias = round_half_up(b / (s * q_in.scale)).cpu().numpy().astype(np.int32)
    mult, shift = _multipliers([v * q_in.scale / q_out.scale for v in s.tolist()])
    zp_in = (q_in.zero_point,)
    layer = IntOp(op, zp_in, q_out.zero_point, q_out.qmax, mult, shift, bits, weight, bias)
    bound = accumulator_bound(layer, q_in)
    if bound.max() >= 2**31 or (bound * mult + (1 << (shift - 1))).max() >= 2**53:
        raise OverflowError(f"{op.name}: accumulator does not fit")
    return layer


def lower(fq: FakeQuantNet, input_shape: tuple[int, int, int]) -> IntModel:
    out, shape = [], shapes(fq.ops, input_shape)
    for op in fq.ops:
        if op.has_weights:
            out.append(_lower_layer(fq, op))
            continue
        q_out, q_in = fq.act_q[op.name], [fq.act_q[i] for i in op.inputs]
        if op.kind == "add":
            mult, shift = _shared_shift([q.scale / q_out.scale for q in q_in])
        else:
            _, h, w = shape[op.inputs[0]]
            mult, shift = _multipliers([q_in[0].scale / (h * w * q_out.scale)])
        zps = tuple(q.zero_point for q in q_in)
        out.append(IntOp(op, zps, q_out.zero_point, q_out.qmax, mult, shift))
    return IntModel(out, fq.act_q)


def rounding_shift(x: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """floor(x / 2^shift + 1/2) on int64."""
    return (x + (np.int64(1) << (shift - np.int64(1)))) >> shift


def _finish(scaled: np.ndarray, layer: IntOp) -> np.ndarray:
    return np.clip(scaled + np.int64(layer.zp_out), 0, layer.qmax).astype(np.uint8)


def requantize(acc: np.ndarray, layer: IntOp) -> np.ndarray:
    """INT32 accumulators (channel axis 1) to the unsigned output grid."""
    shape = (1, -1, *[1] * (acc.ndim - 2))
    product = acc.astype(np.int64) * layer.mult.reshape(shape)
    return _finish(rounding_shift(product, layer.shift.reshape(shape)), layer)


def conv_acc(x: np.ndarray, layer: IntOp) -> np.ndarray:
    """x: int32 N,C,H,W with the zero-point removed. Returns int32 N,Cout,H',W'."""
    assert layer.weight is not None and layer.bias is not None
    k, stride, pad = layer.op.k, layer.op.stride, layer.op.k // 2
    n, c, h, w = x.shape
    padded = np.zeros_like(x, shape=(n, c, h + 2 * pad, w + 2 * pad))
    padded[:, :, pad : pad + h, pad : pad + w] = x
    windows = np.lib.stride_tricks.sliding_window_view(padded, (k, k), (2, 3), subok=True)
    windows = windows[:, :, ::stride, ::stride]  # N,C,H',W',k,k
    _, _, ho, wo, _, _ = windows.shape
    if layer.op.groups > 1:  # depthwise: each channel sees only its own k x k filter
        products = windows * layer.weight.astype(np.int32)[None, :, 0, None, None]
        return products.sum((4, 5), dtype=np.int32) + layer.bias.reshape(1, -1, 1, 1)
    rows = windows.transpose(0, 2, 3, 1, 4, 5).reshape(n * ho * wo, c * k * k)
    acc = rows @ layer.weight.astype(np.int32).reshape(-1, c * k * k).T + layer.bias
    return acc.reshape(n, ho, wo, -1).transpose(0, 3, 1, 2)


def run_op(layer: IntOp, inputs: list[np.ndarray]) -> np.ndarray:
    """One op on uint8 grids in, uint8 grid out."""
    centred = [q.astype(np.int32) - np.int32(z) for q, z in zip(inputs, layer.zp_in, strict=True)]
    x = centred[0]
    if layer.op.kind == "conv":
        return requantize(conv_acc(x, layer), layer)
    if layer.op.kind == "linear":
        assert layer.weight is not None and layer.bias is not None
        acc = x.reshape(len(x), -1) @ layer.weight.astype(np.int32).T + layer.bias
        return requantize(acc, layer)
    if layer.op.kind == "gap":
        return requantize(x.sum((2, 3), dtype=np.int32), layer)
    total = x.astype(np.int64) * layer.mult[0] + centred[1].astype(np.int64) * layer.mult[1]
    return _finish(rounding_shift(total, layer.shift[0]), layer)


def run(model: IntModel, images: np.ndarray) -> dict[str, np.ndarray]:
    """Every activation as integers, for uint8 images N,C,H,W. The last op holds the logits."""
    values = {"input": images}
    for layer in model.ops:
        values[layer.op.name] = run_op(layer, [values[i] for i in layer.op.inputs])
    return values


def logits(model: IntModel, images: np.ndarray) -> np.ndarray:
    return run(model, images)[model.ops[-1].op.name]
