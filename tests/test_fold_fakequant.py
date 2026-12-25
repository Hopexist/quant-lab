import torch
from conftest import TINY_OPS

from quantlab.fakequant import fake_quant_act, make_config
from quantlab.fold import fold
from quantlab.models import INPUT_SHAPE, SPECS, build
from quantlab.quant import QParams


def test_folding_keeps_logits(tiny, images):
    x = images.float() / 255
    assert torch.allclose(tiny(x), fold(tiny)(x), atol=1e-4)


def test_folding_keeps_logits_on_the_real_architectures():
    for model in SPECS:
        torch.manual_seed(0)
        net, x = build(model), torch.rand(8, *INPUT_SHAPE[model])
        net.train()
        for _ in range(30):
            net(x)
        net.eval()
        assert torch.allclose(net(x), fold(net)(x), atol=1e-4)


def test_w8a8_is_close_to_float(tiny, make_fq, images):
    x = images.float() / 255
    want, got = tiny(x), make_fq(8, 8)(x)
    assert (want - got).abs().max() < 0.05 * (want.max() - want.min())


def test_edges8_holds_first_and_last_layer():
    cfg = make_config(TINY_OPS, 4, 4, True, "minmax", edges8=True)
    assert cfg.w_bits == {"c1": 8, "c2": 4, "skip": 4, "dw": 4, "fc": 8}
    assert cfg.a_bits == {"c1": 4, "c2": 4, "skip": 4, "add": 4, "dw": 4, "gap": 8, "fc": 8}


def test_straight_through_gradient():
    q = QParams(0.1, 0, 4)  # covers [0, 1.5]
    x = torch.tensor([-1.0, 0.52, 9.0], requires_grad=True)
    y = fake_quant_act(x, q)
    y.sum().backward()
    assert torch.allclose(y, torch.tensor([0.0, 0.5, 1.5]))
    assert x.grad is not None and x.grad.tolist() == [0, 1, 0]


def test_cuda_convs_keep_full_float32_precision():
    """TF32 convs once cut agreement with the integer engine to 94.6% of images."""
    assert not torch.backends.cudnn.allow_tf32
