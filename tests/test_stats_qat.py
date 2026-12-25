import numpy as np
import torch

from quantlab.data import Split
from quantlab.qat import qat
from quantlab.stats import paired_change


def test_identical_predictions_show_no_change():
    ok = np.random.default_rng(0).random(1000) < 0.9
    r = paired_change(ok, ok)
    assert r["ci95"] == [0, 0] and r["verdict"] == "no measurable change"


def test_clear_drop_is_reported_lower_and_matches_plain_bootstrap():
    rng = np.random.default_rng(0)
    base = rng.random(2000) < 0.9
    new = base & (rng.random(2000) < 0.95)
    r = paired_change(base, new)
    assert r["verdict"] == "lower" and np.isclose(r["change"], new.mean() - base.mean())
    diff = new.astype(float) - base
    plain = [diff[rng.integers(0, 2000, 2000)].mean() for _ in range(4000)]
    assert np.allclose(r["ci95"], np.percentile(plain, [2.5, 97.5]), atol=0.0015)


def test_qat_never_returns_worse_validation_than_ptq(make_fq, images):
    fq = make_fq(4, 4)
    y = torch.randint(0, 10, (64,), generator=torch.Generator().manual_seed(0))
    split = Split(images.repeat(4, 1, 1, 1), y.repeat(4))
    before = [p.clone() for p in fq.parameters()]
    tuned, history = qat(fq, split, split, epochs=3, lr=0.05, pad=0, seed=0)
    assert len(history) == 4 and max(history) > history[0]
    acc = (tuned(images.float() / 255).argmax(1) == y).float().mean().item()
    assert abs(acc - max(history)) < 1e-6
    assert all(torch.equal(a, b) for a, b in zip(before, fq.parameters(), strict=True))
