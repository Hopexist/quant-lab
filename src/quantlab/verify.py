"""Check the integer engine against fake-quant."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch import Tensor

from quantlab.fakequant import FakeQuantNet
from quantlab.intengine import IntModel, logits, run
from quantlab.models import Op
from quantlab.quant import dequantize, quantize


@torch.no_grad()
def fake_op(fq: FakeQuantNet, op: Op, inputs: list[np.ndarray]) -> np.ndarray:
    """One fake-quant op on integer inputs, returned on its integer output grid."""
    device = next(fq.parameters()).device
    x = [
        dequantize(torch.tensor(np.asarray(q), device=device, dtype=torch.float32), fq.act_q[n])
        for q, n in zip(inputs, op.inputs, strict=True)
    ]
    if op.kind == "add":
        y = x[0] + x[1]
    elif op.kind == "gap":
        y = x[0].mean((2, 3))
    else:
        y = fq.layer(op, x[0].flatten(1) if op.kind == "linear" else x[0])
    return quantize(torch.relu(y) if op.relu else y, fq.act_q[op.name]).cpu().numpy()


def layer_errors(fq: FakeQuantNet, model: IntModel, images: np.ndarray) -> dict[str, int]:
    """Largest difference in LSB per op, both paths fed the same integer inputs."""
    values = run(model, images)
    out = {}
    for layer in model.ops:
        op = layer.op
        want = fake_op(fq, op, [values[i] for i in op.inputs])
        out[op.name] = int(np.abs(want - values[op.name].astype(np.int64)).max())
    return out


def int_predictions(model: IntModel, images: Tensor, batch: int = 25) -> np.ndarray:
    """Predicted classes from the integer engine, batches in parallel threads."""
    chunks = [c.numpy() for c in images.cpu().split(batch)]
    with ThreadPoolExecutor(8) as pool:
        return np.concatenate([p.argmax(1) for p in pool.map(lambda c: logits(model, c), chunks)])
