"""Quantization-aware training: fine-tune a folded model through fake-quant."""

import copy

import torch
import torch.nn.functional as F

from quantlab import data
from quantlab.fakequant import FakeQuantNet
from quantlab.models import predict
from quantlab.train import lr_at, seed_everything

BATCH = 128


def accuracy(fq: FakeQuantNet, split: data.Split) -> float:
    return (predict(fq, split.x).argmax(1) == split.y).float().mean().item()


def qat(
    fq: FakeQuantNet,
    train: data.Split,
    val: data.Split,
    epochs: int,
    lr: float,
    pad: int,
    seed: int,
) -> tuple[FakeQuantNet, list[float]]:
    """Return the epoch with the best validation accuracy, and the accuracy after each epoch.

    Epoch 0 is the PTQ starting point, so QAT can never be reported as worse on validation.
    Activation grids stay at their calibrated values. Weight scales follow the weights.
    """
    seed_everything(seed)
    fq = copy.deepcopy(fq)
    opt = torch.optim.SGD(fq.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4, nesterov=True)
    history = [accuracy(fq, val)]
    best = copy.deepcopy(fq)
    steps = len(train) // BATCH
    for epoch in range(epochs):
        order = torch.randperm(len(train), device=train.x.device)[: steps * BATCH]
        for i, idx in enumerate(order.split(BATCH)):
            opt.param_groups[0]["lr"] = lr_at(epoch * steps + i, epochs * steps, lr)
            loss = F.cross_entropy(fq(data.to_float(data.augment(train.x[idx], pad))), train.y[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fq.parameters(), 1.0)
            opt.step()
        history.append(accuracy(fq, val))
        print(f"  qat epoch {epoch + 1}/{epochs} val {history[-1]:.4f}", flush=True)
        if history[-1] > max(history[:-1]):
            best = copy.deepcopy(fq)
    return best, history
