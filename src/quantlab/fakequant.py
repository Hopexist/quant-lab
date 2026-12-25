"""Simulated quantization in float, used for calibration, fast evaluation and QAT."""

import copy
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from quantlab.data import to_float
from quantlab.models import GraphNet, Op, apply_weights, run_graph
from quantlab.observers import OBSERVERS
from quantlab.quant import (
    QParams,
    act_qparams,
    lift_for_bias,
    round_half_up,
    weight_qmax,
    weight_scale,
)

INPUT_Q = QParams(1 / 255, 0, 8)  # pixels are already 8-bit integers


@dataclass(frozen=True)
class QuantConfig:
    w_bits: dict[str, int]  # layer name -> weight bits
    a_bits: dict[str, int]  # op name -> output activation bits
    per_channel: bool
    observer: str


def make_config(
    ops: list[Op], w: int, a: int, per_channel: bool, observer: str, edges8: bool = False
) -> QuantConfig:
    """One precision everywhere, except that pixels and logits are always 8-bit.

    `edges8` holds the first and last layers at 8 bits: their weights and their inputs.
    """
    w_bits = {op.name: w for op in ops if op.has_weights}
    a_bits = {op.name: a for op in ops}
    a_bits[ops[-1].name] = 8
    if edges8:
        w_bits[ops[0].name] = w_bits[ops[-1].name] = 8
        a_bits[ops[-1].inputs[0]] = 8
    return QuantConfig(w_bits, a_bits, per_channel, observer)


def ste(quantized: Tensor, x: Tensor) -> Tensor:
    """Straight-through estimator: forward `quantized`, backward as identity on `x`."""
    return x + (quantized - x).detach()


def fake_quant_act(x: Tensor, q: QParams) -> Tensor:
    # Clamping first gives values outside the range zero gradient.
    lo, hi = -q.zero_point * q.scale, (q.qmax - q.zero_point) * q.scale
    clipped = torch.clamp(x, lo, hi)
    return ste(round_half_up(clipped / q.scale) * q.scale, clipped)


@torch.no_grad()
def calibrate(net: GraphNet, images: Tensor, cfg: QuantConfig) -> dict[str, QParams]:
    """Pick an activation grid per op from the float model's activations."""
    seen: dict[str, list[Tensor]] = {}

    def record(name: str, x: Tensor) -> Tensor:
        seen.setdefault(name, []).append(x)
        return x

    for batch in images.split(256):
        net(to_float(batch), record)
    out = {"input": INPUT_Q}
    for op in net.ops:
        bits, values = cfg.a_bits[op.name], torch.cat(seen.pop(op.name))
        # Clipping logits would create ties between the top classes, so they use min-max.
        observer = "minmax" if op is net.ops[-1] else cfg.observer
        out[op.name] = act_qparams(*OBSERVERS[observer](values, bits), bits)
    return out


class FakeQuantNet(nn.Module):
    def __init__(self, folded: GraphNet, cfg: QuantConfig, act_q: dict[str, QParams]):
        super().__init__()
        self.net = copy.deepcopy(folded)
        self.cfg = cfg
        self.act_q = act_q

    @property
    def ops(self) -> list[Op]:
        return self.net.ops

    def params(self, op: Op) -> tuple[Tensor, Tensor]:
        """Float weight and bias of a layer."""
        layer = self.net.layers[op.name]
        assert isinstance(layer, nn.Conv2d | nn.Linear) and layer.bias is not None
        return layer.weight, layer.bias

    def scale(self, op: Op) -> Tensor:
        """Weight scale, shape [C] or [1]."""
        w, b = self.params(op)
        s = weight_scale(w.detach(), self.cfg.w_bits[op.name], self.cfg.per_channel)
        return lift_for_bias(s, b.detach(), self.act_q[op.inputs[0]].scale)

    def layer(self, op: Op, x: Tensor) -> Tensor:
        w, b = self.params(op)
        s = self.scale(op)
        s_w = s.reshape(-1, *[1] * (w.dim() - 1))
        s_b = s * self.act_q[op.inputs[0]].scale
        limit = weight_qmax(self.cfg.w_bits[op.name])
        w_q = ste(torch.clamp(round_half_up(w / s_w), -limit, limit) * s_w, w)
        b_q = ste(round_half_up(b / s_b) * s_b, b)
        return apply_weights(op, x, w_q, b_q)

    def act(self, name: str, x: Tensor) -> Tensor:
        return fake_quant_act(x, self.act_q[name])

    def forward(self, x: Tensor) -> Tensor:
        return run_graph(self.ops, x, self.layer, self.act)


def quantize_ptq(folded: GraphNet, calib: Tensor, cfg: QuantConfig) -> FakeQuantNet:
    return FakeQuantNet(folded, cfg, calibrate(folded, calib, cfg)).eval()
