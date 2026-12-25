import torch

from quantlab import data
from quantlab.models import INPUT_SHAPE, SPECS, build
from quantlab.train import lr_at


def test_splits_are_fixed_and_disjoint():
    train, val = data.split_indices(60000)
    again, _ = data.split_indices(60000)
    assert torch.equal(train, again)
    assert len(val) == data.VAL_SIZE
    assert len(set(train.tolist()) | set(val.tolist())) == 60000


def test_augment_only_flips_when_pad_is_zero():
    x = torch.randint(0, 256, (16, 3, 8, 8), dtype=torch.uint8)
    y = data.augment(x, 0)
    assert y.shape == x.shape
    for a, b in zip(x, y, strict=True):
        assert torch.equal(a, b) or torch.equal(a.flip(2), b)


def test_augment_shift_is_a_crop_of_the_padded_image():
    x = torch.randint(1, 256, (1, 1, 6, 6), dtype=torch.uint8)
    y = data.augment(x, 2)[0, 0]
    padded = [torch.nn.functional.pad(v, (2, 2, 2, 2))[0, 0] for v in (x, x.flip(3))]
    crops = [p[i : i + 6, j : j + 6] for p in padded for i in range(5) for j in range(5)]
    assert any(torch.equal(y, c) for c in crops)


def test_param_counts_and_output_shapes():
    expected = {
        "fmnist-cnn": (50_000, 60_000),
        "cifar-resnet20": (265_000, 280_000),
        "cifar-dscnn": (120_000, 140_000),
    }
    for model in SPECS:
        net = build(model).eval()
        low, high = expected[model]
        assert low < sum(p.numel() for p in net.parameters()) < high
        assert net(torch.rand(2, *INPUT_SHAPE[model])).shape == (2, 10)


def test_learning_rate_warms_up_and_decays():
    rates = [lr_at(i, 100, 1.0) for i in range(100)]
    assert rates[0] < rates[4] == max(rates)
    assert rates[-1] < 0.01
