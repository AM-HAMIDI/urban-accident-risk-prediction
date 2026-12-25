"""STGCN (Yu et al., 2018) through hazdzz/STGCN in ``upstream/``, used unmodified.

The network takes ``[batch, channels, time, nodes]``; the channels are our F features instead of one
speed value. Graph operator (scaled Chebyshev Laplacian), block sizes and window are the upstream
defaults. Its last layer gives one logit per district."""
from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn

from ...harness.adapters import register
from ..sequence import SequenceAdapter
from ..upstream import import_upstream

models, utility = import_upstream("stgcn", "model.models", "script.utility")


def build_stgcn(adjacency, n_channels: int, window: int, droprate: float, Kt: int = 3, Ks: int = 3) -> nn.Module:
    """``STGCNChebGraphConv`` configured as in upstream ``main.py``."""
    gso = utility.calc_chebynet_gso(utility.calc_gso(adjacency, "sym_norm_lap")).toarray().astype("float32")
    args = SimpleNamespace(Kt=Kt, Ks=Ks, n_his=window, act_func="glu", graph_conv_type="cheb_graph_conv",
                           gso=torch.from_numpy(gso), enable_bias=True, droprate=droprate)
    ko = window - 2 * 2 * (Kt - 1)
    if ko < 2:
        raise ValueError(f"window must be at least {4 * (Kt - 1) + 2} hours for Kt={Kt}")
    blocks = [[n_channels], [64, 16, 64], [64, 16, 64], [128, 128], [1]]
    return models.STGCNChebGraphConv(args, blocks, gso.shape[0])


class STGCNNet(nn.Module):
    def __init__(self, *args, **kw):
        super().__init__()
        self.net = build_stgcn(*args, **kw)

    def forward(self, x):                                   # [B, k, N, F] -> [B, F, k, N]
        return self.net(x.permute(0, 3, 1, 2)).reshape(x.shape[0], x.shape[2])


@register
class STGCN(SequenceAdapter):
    name = "stgcn"
    description = "STGCN (hazdzz/STGCN): Chebyshev graph + gated temporal convolutions"
    needs_graph = True
    defaults = {"window": 12, "dropout": 0.3}

    def build_network(self, n_features):
        return STGCNNet(self.adjacency_, n_features, self.lookback + 1, float(self.params["dropout"]))
