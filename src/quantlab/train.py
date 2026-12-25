"""Train a float model: python -m quantlab.train --model fmnist-cnn --max-minutes 5"""

import argparse
import math
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from quantlab import data, results
from quantlab.models import SPECS, GraphNet, build, predict

CHECKPOINTS = results.ROOT / "checkpoints"
CONFIG = {
    "fmnist-cnn": {"epochs": 30, "lr": 0.1, "pad": 0},
    "cifar-resnet20": {"epochs": 80, "lr": 0.2, "pad": 4},
    "cifar-dscnn": {"epochs": 20, "lr": 0.1, "pad": 4},
}
BATCH = 128


def seed_everything(seed: int) -> None:
    """Seed, and force GPU kernels that give the same result every time."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed by CUDA for this
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def accuracy(net: GraphNet, split: data.Split) -> float:
    net.eval()
    return (predict(net, split.x).argmax(1) == split.y).float().mean().item()


def lr_at(step: int, total: int, peak: float) -> float:
    """Linear warm-up over the first 5% of steps, then cosine decay to zero."""
    warm = max(1, total // 20)
    if step < warm:
        return peak * (step + 1) / warm
    return peak * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))


def train_epoch(
    net: GraphNet, opt: torch.optim.Optimizer, split: data.Split, pad: int, lrs: list[float]
) -> float:
    net.train()
    total = torch.zeros((), device=split.x.device)
    order = torch.randperm(len(split), device=split.x.device)[: len(lrs) * BATCH]
    for idx, lr in zip(order.split(BATCH), lrs, strict=True):
        opt.param_groups[0]["lr"] = lr
        x: Tensor = data.to_float(data.augment(split.x[idx], pad))
        loss = F.cross_entropy(net(x), split.y[idx], label_smoothing=0.05)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.detach()
    return total.item() / len(lrs)


def train(model: str, max_minutes: float, seed: int, resume: bool) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed_everything(seed)
    cfg = CONFIG[model]
    train_split, val = data.load(model, "train", device), data.load(model, "val", device)
    net = build(model).to(device)
    opt = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4, nesterov=True)
    CHECKPOINTS.mkdir(exist_ok=True)
    last, best_path = CHECKPOINTS / f"{model}.last.pt", CHECKPOINTS / f"{model}.pt"
    start, best, best_epoch = 0, 0.0, 0
    if resume and last.exists():
        state = torch.load(last, map_location=device)
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        start, best, best_epoch = state["epoch"], state["best"], state["best_epoch"]
    steps, epochs = len(train_split) // BATCH, int(cfg["epochs"])
    epoch, began = start, time.time()
    for epoch in range(start + 1, epochs + 1):
        first = (epoch - 1) * steps
        lrs = [lr_at(first + i, epochs * steps, cfg["lr"]) for i in range(steps)]
        loss = train_epoch(net, opt, train_split, int(cfg["pad"]), lrs)
        acc = accuracy(net, val)
        if acc > best:
            best, best_epoch = acc, epoch
            torch.save(net.state_dict(), best_path)
        torch.save(
            {"net": net.state_dict(), "opt": opt.state_dict(), "epoch": epoch,
             "best": best, "best_epoch": best_epoch}, last,
        )  # fmt: skip
        minutes = (time.time() - began) / 60
        print(f"epoch {epoch}/{epochs} loss {loss:.4f} val {acc:.4f} {minutes:.1f} min", flush=True)
        if minutes >= max_minutes:
            break
    results.save(
        f"train_{model}",
        {
            "kind": "train", "model": model, "seed": seed, "epochs_planned": epochs,
            "epochs_reached": epoch, "best_epoch": best_epoch, "val_accuracy": best,
            "n_train": len(train_split), "n_val": len(val),
            "params": sum(p.numel() for p in net.parameters()),
        },
    )  # fmt: skip


def load_trained(model: str, device: str) -> GraphNet:
    net = build(model)
    path: Path = CHECKPOINTS / f"{model}.pt"
    net.load_state_dict(torch.load(path, map_location="cpu"))
    return net.to(device).eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(SPECS), required=True)
    parser.add_argument("--max-minutes", type=float, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    train(args.model, args.max_minutes, args.seed, args.resume)
