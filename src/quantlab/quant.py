"""Scale, zero-point, fixed-point multiplier and INT4 packing maths."""

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

# |accumulator| < 2^31 times a multiplier < 2^22 stays below 2^53, so the browser port can
# use plain JavaScript numbers and still be exact.
MULTIPLIER_BITS = 22
MAX_SHIFT = 50


@dataclass(frozen=True)
class QParams:
    """Asymmetric unsigned activation grid: real = scale * (q - zero_point)."""

    scale: float
    zero_point: int
    bits: int

    @property
    def qmax(self) -> int:
        return 2**self.bits - 1


def act_qparams(lo: float, hi: float, bits: int) -> QParams:
    """Grid covering [lo, hi], widened to contain 0 so that 0 is represented exactly."""
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    if hi == lo:
        return QParams(1.0, 0, bits)
    qmax = 2**bits - 1
    scale = (hi - lo) / qmax
    return QParams(scale, min(qmax, max(0, round(-lo / scale))), bits)


def round_half_up(x: Tensor) -> Tensor:
    """floor(x + 0.5), the rule the integer engine's rounding shift uses."""
    return torch.floor(x + 0.5)


def quantize(x: Tensor, q: QParams) -> Tensor:
    return torch.clamp(round_half_up(x / q.scale) + q.zero_point, 0, q.qmax)


def dequantize(x: Tensor, q: QParams) -> Tensor:
    return (x - q.zero_point) * q.scale


def weight_qmax(bits: int) -> int:
    return 2 ** (bits - 1) - 1


def weight_scale(w: Tensor, bits: int, per_channel: bool) -> Tensor:
    """Symmetric scale, one value per output channel, or a single value (shape [1])."""
    peak = w.abs().flatten(1).amax(1) if per_channel else w.abs().max().reshape(1)
    # A dead channel gets a tiny non-zero scale; an all-zero tensor gets scale 1.
    top = peak.max()
    peak = torch.where(top > 0, torch.maximum(peak, top * 1e-6), torch.ones_like(peak))
    return peak / weight_qmax(bits)


def lift_for_bias(scale: Tensor, bias: Tensor, s_in: float) -> Tensor:
    """Raise a weight scale where the bias would not otherwise fit well inside INT32."""
    need = bias.abs() / (s_in * 2**30)
    return torch.maximum(scale, need if len(scale) > 1 else need.max().reshape(1))


def quantize_weight(w: Tensor, scale: Tensor, bits: int) -> Tensor:
    s = scale.reshape(-1, *[1] * (w.dim() - 1))
    qmax = weight_qmax(bits)
    return torch.clamp(round_half_up(w / s), -qmax, qmax)


def to_multiplier(real: float) -> tuple[int, int]:
    """(m, n) with real ~= m / 2^n and m < 2^22. Used as (acc * m + 2^(n-1)) >> n."""
    if not (real > 0 and math.isfinite(real)):
        raise ValueError(f"multiplier must be positive and finite, got {real}")
    mantissa, exponent = math.frexp(real)  # real = mantissa * 2^exponent, 0.5 <= mantissa < 1
    m, shift = round(mantissa * 2**MULTIPLIER_BITS), MULTIPLIER_BITS - exponent
    if m == 2**MULTIPLIER_BITS:
        m, shift = m // 2, shift - 1
    if shift > MAX_SHIFT:
        m, shift = m >> (shift - MAX_SHIFT), MAX_SHIFT
    if shift < 1:
        raise ValueError(f"multiplier {real} is too large")
    return m, shift


def pack_int4(q: np.ndarray) -> np.ndarray:
    """Pack signed 4-bit values two per byte, low nibble first."""
    flat = q.reshape(-1)
    if flat.size and (flat.min() < -8 or flat.max() > 7):
        raise ValueError("values do not fit in 4 bits")
    nibbles = flat.astype(np.int8).view(np.uint8) & 0xF
    if nibbles.size % 2:
        nibbles = np.append(nibbles, np.uint8(0))
    return nibbles[0::2] | (nibbles[1::2] << 4)


def unpack_int4(packed: np.ndarray, count: int) -> np.ndarray:
    nibbles = np.stack([packed & 0xF, packed >> 4], 1).reshape(-1)[:count].astype(np.int8)
    return np.where(nibbles > 7, nibbles - 16, nibbles).astype(np.int8)
