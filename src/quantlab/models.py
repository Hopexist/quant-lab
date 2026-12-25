"""Models described as a flat list of ops.

The same list drives float training, BatchNorm folding, fake-quant, the integer engine,
the cost model and the web export, so they cannot disagree about the architecture.
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

# PyTorch lets CUDA convs run in TF32, which keeps about 10 mantissa bits. That moved up to
# 0.6% of fake-quant activations by one LSB and made whole-network predictions drift.
torch.backends.cudnn.allow_tf32 = False


@dataclass(frozen=True)
class Op:
    kind: str  # "conv" | "linear" | "add" | "gap" (global average pool)
    name: str
    inputs: tuple[str, ...]
    cin: int = 0
    cout: int = 0
    k: int = 1
    stride: int = 1
    relu: bool = False
    groups: int = 1  # equal to cin and cout for a depthwise conv

    @property
    def has_weights(self) -> bool:
        return self.kind in ("conv", "linear")

    @property
    def fan_in(self) -> int:
        """Weights, and so inputs, per output value."""
        return self.cin // self.groups * self.k**2


def fmnist_cnn() -> list[Op]:
    return [
        Op("conv", "conv1", ("input",), 1, 16, 3, 2, True),  # 14 x 14
        Op("conv", "conv2", ("conv1",), 16, 32, 3, 1, True),  # 14 x 14
        Op("conv", "conv3", ("conv2",), 32, 64, 3, 2, True),  # 7 x 7
        Op("linear", "fc", ("conv3",), 64 * 7 * 7, 10),
    ]


def cifar_resnet20() -> list[Op]:
    ops = [Op("conv", "conv1", ("input",), 3, 16, 3, 1, True)]
    prev, cin = "conv1", 16
    for stage, cout in enumerate((16, 32, 64), 1):
        for block in range(3):
            p = f"s{stage}b{block}"
            stride = 2 if stage > 1 and block == 0 else 1
            ops.append(Op("conv", f"{p}_a", (prev,), cin, cout, 3, stride, True))
            ops.append(Op("conv", f"{p}_b", (f"{p}_a",), cout, cout, 3, 1))
            skip = prev
            if cin != cout:
                skip = f"{p}_skip"
                ops.append(Op("conv", skip, (prev,), cin, cout, 1, stride))
            ops.append(Op("add", f"{p}_add", (f"{p}_b", skip), cout, cout, relu=True))
            prev, cin = f"{p}_add", cout
    ops.append(Op("gap", "gap", (prev,), 64, 64))
    ops.append(Op("linear", "fc", ("gap",), 64, 10))
    return ops


def cifar_dscnn() -> list[Op]:
    """Depthwise 3x3 then pointwise 1x1, five times."""
    ops = [Op("conv", "conv1", ("input",), 3, 32, 3, 1, True)]
    prev, cin = "conv1", 32
    for i, (cout, stride) in enumerate(((64, 1), (128, 2), (128, 1), (256, 2), (256, 1)), 1):
        ops.append(Op("conv", f"dw{i}", (prev,), cin, cin, 3, stride, True, groups=cin))
        ops.append(Op("conv", f"pw{i}", (f"dw{i}",), cin, cout, 1, 1, True))
        prev, cin = f"pw{i}", cout
    ops.append(Op("gap", "gap", (prev,), cin, cin))
    ops.append(Op("linear", "fc", ("gap",), cin, 10))
    return ops


SPECS: dict[str, Callable[[], list[Op]]] = {
    "fmnist-cnn": fmnist_cnn,
    "cifar-resnet20": cifar_resnet20,
    "cifar-dscnn": cifar_dscnn,
}
INPUT_SHAPE = {
    "fmnist-cnn": (1, 28, 28),
    "cifar-resnet20": (3, 32, 32),
    "cifar-dscnn": (3, 32, 32),
}

LayerFn = Callable[[Op, Tensor], Tensor]
ActFn = Callable[[str, Tensor], Tensor]


def run_graph(ops: list[Op], x: Tensor, layer: LayerFn, act: ActFn) -> Tensor:
    """Run the op list. `layer` applies weights, `act` sees every activation (after ReLU)."""
    values = {"input": act("input", x)}
    for op in ops:
        a = values[op.inputs[0]]
        if op.kind == "add":
            y = a + values[op.inputs[1]]
        elif op.kind == "gap":
            y = a.mean((2, 3))
        else:
            y = layer(op, a.flatten(1) if op.kind == "linear" else a)
        values[op.name] = act(op.name, F.relu(y) if op.relu else y)
    return values[ops[-1].name]


def apply_weights(op: Op, x: Tensor, weight: Tensor, bias: Tensor | None) -> Tensor:
    if op.kind == "linear":
        return F.linear(x, weight, bias)
    return F.conv2d(x, weight, bias, op.stride, op.k // 2, groups=op.groups)


class GraphNet(nn.Module):
    """Float model. With `folded=True` there is no BatchNorm and each conv has a bias."""

    def __init__(self, ops: list[Op], folded: bool = False):
        super().__init__()
        self.ops = ops
        self.layers = nn.ModuleDict()
        self.bns = nn.ModuleDict()
        for op in ops:
            if op.kind == "conv":
                conv = nn.Conv2d(
                    op.cin, op.cout, op.k, op.stride, op.k // 2, groups=op.groups, bias=folded
                )
                nn.init.kaiming_normal_(conv.weight, mode="fan_out", nonlinearity="relu")
                self.layers[op.name] = conv
                if not folded:
                    self.bns[op.name] = nn.BatchNorm2d(op.cout)
            elif op.kind == "linear":
                self.layers[op.name] = nn.Linear(op.cin, op.cout)

    def _layer(self, op: Op, x: Tensor) -> Tensor:
        y = self.layers[op.name](x)
        return self.bns[op.name](y) if op.name in self.bns else y

    def forward(self, x: Tensor, act: ActFn = lambda _, v: v) -> Tensor:
        return run_graph(self.ops, x, self._layer, act)


def build(model: str, folded: bool = False) -> GraphNet:
    return GraphNet(SPECS[model](), folded)


@torch.no_grad()
def predict(fn: Callable[[Tensor], Tensor], x: Tensor, batch: int = 500) -> Tensor:
    """Logits for uint8 images `x`, in batches."""
    return torch.cat([fn(b.float() / 255) for b in x.split(batch)])


def shapes(ops: list[Op], input_shape: tuple[int, int, int]) -> dict[str, tuple[int, int, int]]:
    """Output C,H,W of every op."""
    out = {"input": input_shape}
    for op in ops:
        c, h, w = out[op.inputs[0]]
        if op.kind == "conv":
            out[op.name] = (op.cout, (h - 1) // op.stride + 1, (w - 1) // op.stride + 1)
        else:
            out[op.name] = (c, h, w) if op.kind == "add" else (op.cout, 1, 1)
    return out
