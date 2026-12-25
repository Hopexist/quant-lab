"""Tiny random models that exercise every op kind. No datasets, no checkpoints."""

import pytest
import torch

from quantlab.fakequant import make_config, quantize_ptq
from quantlab.fold import fold
from quantlab.models import GraphNet, Op

TINY_SHAPE = (3, 8, 8)
TINY_OPS = [
    Op("conv", "c1", ("input",), 3, 8, 3, 1, True),
    Op("conv", "c2", ("c1",), 8, 12, 3, 2),
    Op("conv", "skip", ("c1",), 8, 12, 1, 2),
    Op("add", "add", ("c2", "skip"), 12, 12, relu=True),
    Op("conv", "dw", ("add",), 12, 12, 3, 1, True, groups=12),
    Op("gap", "gap", ("dw",), 12, 12),
    Op("linear", "fc", ("gap",), 12, 10),
]


@pytest.fixture(scope="session")
def images() -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    return torch.randint(0, 256, (64, *TINY_SHAPE), dtype=torch.uint8, generator=g)


@pytest.fixture(scope="session")
def tiny(images) -> GraphNet:
    torch.manual_seed(0)
    net = GraphNet(TINY_OPS)
    net.train()
    for _ in range(20):  # give BatchNorm real running statistics
        net(images.float() / 255)
    return net.eval()


@pytest.fixture(scope="session")
def make_fq(tiny, images):
    def make(w: int, a: int, per_channel: bool = True, observer: str = "minmax"):
        return quantize_ptq(fold(tiny), images, make_config(TINY_OPS, w, a, per_channel, observer))

    return make
