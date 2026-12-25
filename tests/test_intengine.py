import numpy as np
import pytest
import torch
from conftest import TINY_SHAPE

from quantlab import intengine as ie
from quantlab.models import INPUT_SHAPE, SPECS, Op, build, shapes
from quantlab.quant import QParams
from quantlab.verify import int_predictions, layer_errors


class IntOnly(np.ndarray):
    """Array that raises as soon as NumPy derives a float array from it."""

    def __array_finalize__(self, obj):
        if self.dtype.kind not in "iub":
            raise AssertionError(f"float leaked into the integer engine: {self.dtype}")


@pytest.mark.parametrize("w,a", [(8, 8), (4, 8), (4, 4)])
@pytest.mark.parametrize("per_channel", [True, False])
def test_every_layer_matches_fake_quant_within_one_lsb(make_fq, images, w, a, per_channel):
    fq = make_fq(w, a, per_channel)
    errors = layer_errors(fq, ie.lower(fq, TINY_SHAPE), images.numpy())
    assert len(errors) == 7
    assert max(errors.values()) <= 1, errors


def test_no_float_between_pixels_and_logits(make_fq, images):
    model = ie.lower(make_fq(4, 8), TINY_SHAPE)
    for value in ie.run(model, images.numpy().view(IntOnly)).values():
        assert isinstance(value, IntOnly)  # tracking was never lost
        assert value.dtype == np.uint8
    with pytest.raises(AssertionError):
        _ = images.numpy().view(IntOnly) / 2  # the guard itself works


def test_accumulators_fit_int32_in_the_worst_case(make_fq, images):
    model = ie.lower(make_fq(8, 8), TINY_SHAPE)
    for layer in model.ops:
        if layer.weight is None:
            continue
        q_in = model.act_q[layer.op.inputs[0]]
        bound = ie.accumulator_bound(layer, q_in)
        assert bound.max() < 2**31
        assert (bound * layer.mult + (1 << (layer.shift - 1))).max() < 2**53


def test_accumulator_bound_is_reached_exactly():
    op = Op("conv", "c", ("input",), 2, 1, 3)
    w = np.random.default_rng(0).integers(0, 128, (1, 2, 3, 3)).astype(np.int8)
    one = np.ones(1, np.int64)
    layer = ie.IntOp(op, (0,), 0, 255, one, one, 8, w, np.array([500], np.int32))
    x = np.full((1, 2, 3, 3), 255, np.int32)  # the largest input against all-positive weights
    assert ie.conv_acc(x, layer)[0, 0, 1, 1] == ie.accumulator_bound(layer, QParams(1, 0, 8))[0]


@pytest.mark.parametrize("model", list(SPECS))
def test_worst_case_bound_for_the_real_layer_shapes(model):
    """Every weight at 127 and every input at 255 still fits, whatever training produces."""
    for op in SPECS[model]():
        if op.has_weights:
            assert op.fan_in * 127 * 255 + 2**30 < 2**31


def test_residual_add_rescales_both_inputs():
    op = Op("add", "add", ("a", "b"), 1, 1)
    sa, za, sb, zb, so, zo = 0.0213, 10, 0.1507, 200, 0.0991, 128
    mult, shift = ie._shared_shift([sa / so, sb / so])
    layer = ie.IntOp(op, (za, zb), zo, 255, mult, shift)
    a, b = np.meshgrid(np.arange(256), np.arange(256))
    got = ie.run_op(layer, [a.astype(np.uint8), b.astype(np.uint8)])
    want = np.clip(np.floor(((a - za) * sa + (b - zb) * sb) / so + 0.5) + zo, 0, 255)
    assert np.abs(got - want).max() <= 1
    assert (got == want).mean() > 0.99


def test_rounding_shift_rounds_half_up_for_both_signs():
    x = np.array([-6, -5, -2, 2, 5, 6], np.int64)
    assert ie.rounding_shift(x, np.array([2])).tolist() == [-1, -1, 0, 1, 1, 2]


def test_conv_accumulator_matches_torch():
    op = Op("conv", "c", ("input",), 2, 3, 3, 2)
    rng = np.random.default_rng(0)
    w, b = rng.integers(-127, 128, (3, 2, 3, 3)), rng.integers(-999, 999, 3)
    layer = ie.IntOp(op, (0,), 0, 255, np.ones(3, np.int64), np.ones(3, np.int64), 8, w, b)
    x = rng.integers(-255, 256, (2, 2, 9, 9))
    want = torch.nn.functional.conv2d(
        torch.tensor(x), torch.tensor(w), torch.tensor(b), stride=2, padding=1
    )
    assert np.array_equal(ie.conv_acc(x.astype(np.int32), layer), want.numpy())


def test_depthwise_accumulator_matches_torch():
    op = Op("conv", "c", ("input",), 4, 4, 3, 2, groups=4)
    rng = np.random.default_rng(0)
    w, b = rng.integers(-127, 128, (4, 1, 3, 3)), rng.integers(-999, 999, 4)
    layer = ie.IntOp(op, (0,), 0, 255, np.ones(4, np.int64), np.ones(4, np.int64), 8, w, b)
    x = rng.integers(-255, 256, (2, 4, 9, 9))
    want = torch.nn.functional.conv2d(
        torch.tensor(x), torch.tensor(w), torch.tensor(b), stride=2, padding=1, groups=4
    )
    assert np.array_equal(ie.conv_acc(x.astype(np.int32), layer), want.numpy())


def test_shapes_match_the_float_model():
    for model in SPECS:
        ops, seen = SPECS[model](), {}

        def record(name, x, seen=seen):
            seen[name] = tuple(x.shape[1:]) + (1,) * (4 - x.dim())
            return x

        build(model).eval()(torch.rand(1, *INPUT_SHAPE[model]), record)
        assert shapes(ops, INPUT_SHAPE[model]) == seen


def test_threaded_predictions_keep_order(make_fq, images):
    model = ie.lower(make_fq(8, 8), TINY_SHAPE)
    want = ie.logits(model, images.numpy()).argmax(1)
    assert np.array_equal(int_predictions(model, images, batch=7), want)
