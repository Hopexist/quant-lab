from conftest import TINY_SHAPE

from quantlab import extras, results
from quantlab.data import Split
from quantlab.sweep import Bench


def test_greedy_mix_lowers_every_layer_once_and_respects_the_loss_limit(tiny, images, monkeypatch):
    from quantlab.fold import fold

    y = tiny(images.float() / 255).argmax(1)
    split, net, saved = Split(images, y), fold(tiny), {}
    b = Bench("tiny", 0, net, split, split, split, split)
    monkeypatch.setitem(extras.INPUT_SHAPE, "tiny", TINY_SHAPE)
    monkeypatch.setattr(results, "read", lambda _: {"chosen": {"w8a8": "minmax"}})
    monkeypatch.setattr(results, "save", lambda name, record: saved.update(record))
    monkeypatch.setattr(extras, "integer_check", lambda *_: {})
    extras.greedy_mix(b)
    layers = [step["layer"] for step in saved["path"]]
    assert sorted(layers) == sorted(net.layers.keys())
    energies = [step["total_pj"] for step in saved["path"]]
    assert energies == sorted(energies, reverse=True)
    allowed = saved["w8a8_val_accuracy"] - extras.MAX_VAL_LOSS
    count = sum(bits == 4 for bits in saved["w_bits"].values())
    assert set(layers[:count]) == {k for k, bits in saved["w_bits"].items() if bits == 4}
    if count:
        assert saved["path"][count - 1]["val_accuracy"] >= allowed
    assert all(s["val_accuracy"] < allowed for s in saved["path"][count:])
