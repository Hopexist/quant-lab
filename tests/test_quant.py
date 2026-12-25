import numpy as np
import pytest
import torch

from quantlab import quant
from quantlab.observers import OBSERVERS


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("lo,hi", [(0.0, 6.0), (-1.3, 2.7), (-4.0, 0.0), (0.5, 2.0)])
def test_activation_round_trip_within_half_a_step(bits, lo, hi):
    q = quant.act_qparams(lo, hi, bits)
    # The zero-point is rounded, so the exact range is the one the grid covers.
    x = torch.linspace(-q.zero_point * q.scale, (q.qmax - q.zero_point) * q.scale, 5001)
    x = x.double()
    back = quant.dequantize(quant.quantize(x, q), q)
    assert (back - x).abs().max() <= q.scale / 2 + 1e-6
    assert quant.dequantize(quant.quantize(torch.zeros(1), q), q).item() == 0


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("per_channel", [True, False])
def test_weight_round_trip_and_range(bits, per_channel):
    w = torch.randn(6, 4, 3, 3, generator=torch.Generator().manual_seed(1))
    s = quant.weight_scale(w, bits, per_channel)
    q = quant.quantize_weight(w, s, bits)
    assert len(s) == (6 if per_channel else 1)
    assert q.abs().max() == (127 if bits == 8 else 7)
    step = s.reshape(-1, 1, 1, 1)
    assert ((q * step - w).abs() <= step / 2 + 1e-6).all()


def test_saturation():
    q = quant.act_qparams(0, 1, 8)
    assert quant.quantize(torch.tensor([-5.0, 9.0]), q).tolist() == [0, 255]
    assert quant.quantize_weight(torch.tensor([[-9.0, 9.0]]), torch.ones(1), 4).tolist() == [
        [-7, 7]
    ]


def test_all_zero_tensors():
    assert quant.act_qparams(0, 0, 8) == quant.QParams(1.0, 0, 8)
    w = torch.zeros(3, 2, 1, 1)
    for per_channel in (True, False):
        s = quant.weight_scale(w, 8, per_channel)
        assert (s > 0).all() and torch.equal(quant.quantize_weight(w, s, 8), w)
    w[0] = 1.0  # one live channel, two dead ones
    assert (quant.weight_scale(w, 8, True) > 0).all()


def test_bias_always_fits_int32():
    s = quant.lift_for_bias(torch.tensor([1e-9, 0.1]), torch.tensor([5.0, 0.2]), 0.01)
    assert (torch.tensor([5.0, 0.2]) / (s * 0.01)).abs().max() <= 2**30 * 1.001
    assert s[1] == pytest.approx(0.1)


@pytest.mark.parametrize("real", [0.9999999999, 0.5, 0.0123, 3.7, 1e-7, 1e-12])
def test_multiplier_is_accurate_and_fits(real):
    m, n = quant.to_multiplier(real)
    assert 0 < m < 2**quant.MULTIPLIER_BITS and 1 <= n <= quant.MAX_SHIFT
    assert m / 2**n == pytest.approx(real, rel=1e-6 if real > 1e-8 else 1e-2)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("inf"), float("nan"), 2.0**30])
def test_multiplier_rejects_bad_values(bad):
    with pytest.raises(ValueError):
        quant.to_multiplier(bad)


@pytest.mark.parametrize("count", [0, 1, 7, 16])
def test_int4_packing_round_trip(count):
    q = np.random.default_rng(0).integers(-7, 8, count).astype(np.int8)
    packed = quant.pack_int4(q)
    assert packed.nbytes == (count + 1) // 2
    assert np.array_equal(quant.unpack_int4(packed, count), q)


def test_int4_packing_layout_and_range():
    assert quant.pack_int4(np.array([1, -1], np.int8)).tolist() == [0xF1]
    with pytest.raises(ValueError):
        quant.pack_int4(np.array([8], np.int8))


def test_observers_ignore_or_keep_outliers():
    x = torch.cat([torch.rand(100_000), torch.tensor([50.0])])
    assert OBSERVERS["minmax"](x, 4)[1] == 50
    assert OBSERVERS["percentile"](x, 4)[1] < 1.01

    def err(name: str) -> float:
        q = quant.act_qparams(*OBSERVERS[name](x, 4), 4)
        return ((quant.dequantize(quant.quantize(x, q), q) - x) ** 2).mean().item()

    assert err("mse") <= err("minmax")
