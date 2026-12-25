"""Fold BatchNorm into the preceding conv."""

import torch
from torch import nn

from quantlab.models import GraphNet


@torch.no_grad()
def fold(net: GraphNet) -> GraphNet:
    """Return an equivalent eval-mode model with no BatchNorm and a bias on every conv."""
    out = GraphNet(net.ops, folded=True)
    for name, layer in net.layers.items():
        target = out.layers[name]
        assert isinstance(layer, nn.Conv2d | nn.Linear) and isinstance(target, type(layer))
        assert target.bias is not None
        if name not in net.bns:
            target.load_state_dict(layer.state_dict())
            continue
        bn = net.bns[name]
        assert isinstance(bn, nn.BatchNorm2d)
        assert bn.running_var is not None and bn.running_mean is not None
        gain = bn.weight / torch.sqrt(bn.running_var + bn.eps)  # C
        target.weight.copy_(layer.weight * gain[:, None, None, None])
        target.bias.copy_(bn.bias - bn.running_mean * gain)
    return out.to(next(net.parameters()).device).eval()
