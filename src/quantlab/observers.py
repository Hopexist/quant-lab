"""Choose an activation range [lo, hi] from calibration values."""

from collections.abc import Callable

import torch
from torch import Tensor

from quantlab.quant import act_qparams, dequantize, quantize

Observer = Callable[[Tensor, int], tuple[float, float]]


def minmax(x: Tensor, bits: int) -> tuple[float, float]:
    return x.min().item(), x.max().item()


def percentile(x: Tensor, bits: int, pct: float = 99.9) -> tuple[float, float]:
    """Drop the most extreme (100 - pct)% of values at each end."""
    flat = x.flatten()
    k = max(1, round(flat.numel() * (1 - pct / 100)))
    lo = torch.topk(flat, k, largest=False).values[-1].item()
    return lo, torch.topk(flat, k).values[-1].item()


def mse(x: Tensor, bits: int, steps: int = 80) -> tuple[float, float]:
    """Shrink the min-max range and keep the size with the least squared error."""
    lo, hi = minmax(x, bits)
    best, best_err = (lo, hi), float("inf")
    for i in range(steps):
        f = 1 - i / steps
        q = act_qparams(lo * f, hi * f, bits)
        err = torch.mean((dequantize(quantize(x, q), q) - x) ** 2).item()
        if err < best_err:
            best, best_err = (lo * f, hi * f), err
    return best


OBSERVERS: dict[str, Observer] = {"minmax": minmax, "percentile": percentile, "mse": mse}
