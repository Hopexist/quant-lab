import pytest

from quantlab import cost
from quantlab.fakequant import make_config
from quantlab.models import Op, cifar_resnet20, fmnist_cnn, shapes

OPS, SHAPE = fmnist_cnn(), (1, 28, 28)


def precision(ops, w, a, per_channel=True):
    cfg = make_config(ops, w, a, per_channel, "minmax")
    return cost.Precision(cfg.w_bits, cfg.a_bits, per_channel)


def test_hand_computed_conv2():
    """conv2: 16 -> 32 channels, 3x3, 14x14 output."""
    layer = cost.estimate(OPS, SHAPE, precision(OPS, 4, 8))["layers"]["conv2"]
    assert layer["macs"] == 16 * 32 * 9 * 14 * 14 == 903_168
    # 4608 weights at 4 bits, 32 INT32 biases, 32 x (multiplier + shift), one zero-point.
    assert layer["bytes"] == 2304 + 128 + 160 + 1
    # fan-in 144 needs 9 row tiles, 32 outputs need 2 column tiles.
    assert layer["cycles"] == 9 * 2 * (16 + 196 + 30)
    # 4x8-bit multiply 0.1 pJ, INT32 add 0.1 pJ, then a requantize per output.
    assert layer["compute_pj"] == pytest.approx(903_168 * 0.2 + 6272 * 3.2)
    assert layer["dram_pj"] == pytest.approx(2593 / 4 * 640)
    bits = 2 * 2593 * 8 + 196 * 144 * 2 * 8 + (2 * 9 - 1) * 6272 * 32 + 6272 * 8
    assert layer["sram_pj"] == pytest.approx(bits / 32 * 5)


def test_fp32_size_is_four_bytes_per_parameter():
    est = cost.estimate(OPS, SHAPE, cost.Precision.fp32(OPS))
    weights = sum(op.cin * op.cout * op.k**2 + op.cout for op in OPS)
    assert est["bytes"] == 4 * weights
    assert est["label"] == "estimated" and not est["extrapolated"]


def test_fewer_bits_cost_less():
    fp32 = cost.estimate(OPS, SHAPE, cost.Precision.fp32(OPS))
    runs = [fp32] + [cost.estimate(OPS, SHAPE, precision(OPS, w, a)) for w, a in ((8, 8), (4, 4))]
    for key in ("bytes", "compute_pj", "sram_pj", "dram_pj", "peak_activation_bytes"):
        values = [r[key] for r in runs]
        assert values == sorted(values, reverse=True), key
    assert runs[2]["extrapolated"]


def test_peak_activation_holds_the_residual_branch():
    ops = [
        Op("conv", "a", ("input",), 1, 1, 3, 1),
        Op("conv", "b", ("a",), 1, 1, 3, 1),
        Op("add", "c", ("b", "a"), 1, 1),
    ]
    shape = shapes(ops, (1, 4, 4))
    p = cost.Precision({}, {"input": 8, "a": 8, "b": 8, "c": 8}, True)
    assert cost.peak_activation_bytes(ops, shape, p) == 3 * 16


def test_hand_computed_add_and_gap():
    ops = cifar_resnet20()
    layers = cost.estimate(ops, (3, 32, 32), precision(ops, 8, 8))["layers"]
    # 16 x 32 x 32 outputs, each with two INT32 multiplies and two INT32 adds.
    assert layers["s1b0_add"]["compute_pj"] == pytest.approx(16384 * (2 * 3.1 + 2 * 0.1))
    assert layers["s1b0_add"]["sram_pj"] == pytest.approx(3 * 16384 * 8 / 32 * 5)
    # 64 x 8 x 8 inputs summed, then 64 outputs requantized.
    assert layers["gap"]["compute_pj"] == pytest.approx(4096 * 0.1 + 64 * 3.2)


def test_hand_computed_depthwise():
    ops = [Op("conv", "dw", ("input",), 32, 32, 3, 1, groups=32)]
    p = cost.Precision({"dw": 8}, {"input": 8, "dw": 8}, True)
    layer = cost.estimate(ops, (32, 8, 8), p)["layers"]["dw"]
    assert layer["macs"] == 9 * 32 * 64
    assert layer["bytes"] == 9 * 32 + 4 * 32 + 5 * 32 + 1
    assert layer["cycles"] == 32 * (16 + 64 + 30)  # one column tile per channel
    bits = 2 * layer["bytes"] * 8 + 64 * 9 * 32 * 8 + 2048 * 32 + 2048 * 8
    assert layer["sram_pj"] == pytest.approx(bits / 32 * 5)


def test_resnet20_mac_count():
    ops = cifar_resnet20()
    macs = cost.estimate(ops, (3, 32, 32), cost.Precision.fp32(ops))["macs"]
    assert macs == pytest.approx(41e6, rel=0.02)


def test_int4_energy_is_tagged_extrapolated():
    for name, row in cost.ENERGY_PJ.items():
        assert row["extrapolated"] == ("int4" in name) and row["source"]
