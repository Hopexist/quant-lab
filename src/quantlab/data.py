"""Datasets held as tensors, with fixed train / validation / test splits.

Images are raw uint8 pixels. The models take pixel / 255 with no mean or std, so the
integer engine can read pixels directly with scale 1/255 and zero-point 0.
"""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor
from torchvision import datasets

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
SPLIT_SEED = 1234
VAL_SIZE = 5000
CALIBRATION_SIZE = 512

FMNIST_CLASSES = [
    "T-shirt", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]  # fmt: skip


@dataclass
class Split:
    x: Tensor  # uint8, N x C x H x W
    y: Tensor  # int64, N

    def __len__(self) -> int:
        return len(self.y)

    def take(self, n: int) -> "Split":
        return Split(self.x[:n], self.y[:n])


def split_indices(n: int) -> tuple[Tensor, Tensor]:
    """Fixed (train, validation) indices into an n-image training set."""
    order = torch.randperm(n, generator=torch.Generator().manual_seed(SPLIT_SEED))
    return order[VAL_SIZE:], order[:VAL_SIZE]


def _raw(model: str, train: bool) -> Split:
    if model.startswith("fmnist"):
        ds = datasets.FashionMNIST(str(DATA_DIR), train=train)
        return Split(ds.data.unsqueeze(1), ds.targets.long())
    ds = datasets.CIFAR10(str(DATA_DIR), train=train)
    return Split(torch.from_numpy(ds.data).permute(0, 3, 1, 2), torch.tensor(ds.targets))


def load(model: str, split: str, device: str = "cpu") -> Split:
    """Load the "train", "val" or "test" split that `model` uses."""
    raw = _raw(model, train=split != "test")
    if split != "test":
        train_idx, val_idx = split_indices(len(raw))
        idx = train_idx if split == "train" else val_idx
        raw = Split(raw.x[idx], raw.y[idx])
    return Split(raw.x.contiguous().to(device), raw.y.to(device))


def to_float(x: Tensor) -> Tensor:
    return x.float() / 255


def augment(x: Tensor, pad: int) -> Tensor:
    """Random horizontal flip and random shift by up to `pad` pixels, per image."""
    n, c, h, w = x.shape
    flip = torch.rand(n, device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    if pad == 0:
        return x
    padded = torch.nn.functional.pad(x, (pad, pad, pad, pad))
    dy = torch.randint(0, 2 * pad + 1, (n, 1), device=x.device) + torch.arange(h, device=x.device)
    dx = torch.randint(0, 2 * pad + 1, (n, 1), device=x.device) + torch.arange(w, device=x.device)
    batch = torch.arange(n, device=x.device)[:, None, None]
    return padded.permute(0, 2, 3, 1)[batch, dy[:, :, None], dx[:, None, :]].permute(0, 3, 1, 2)
