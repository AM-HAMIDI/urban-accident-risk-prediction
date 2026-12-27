"""T-GCN (Zhao et al., 2020) through the authors' PyTorch code in ``upstream/``.

The upstream graph convolution reads **one** value per node (traffic speed): its input is ``[x, h]``
with width ``hidden + 1``. We have F features per district. :class:`FeatureGraphConvolution` is the same
layer with width ``hidden + F``; for F = 1 it computes exactly the upstream result (tested). The GRU
cell and the graph Laplacian are the upstream code. A linear layer turns the last hidden state into one
logit per district (upstream: ``nn.Linear(hidden, pre_len)``).

The upstream cell splits the output of its first graph convolution, ``[batch, nodes * 2 hidden]``, into two halves
along the flattened axis. The halves are the first and the second half of the *districts*, not the reset and the
update gate of each district, so nearly every district is gated by values computed for another one.
``gates="upstream"`` (default) keeps this, because it is the published code; ``gates="district"`` splits per
district, as in the equations of the paper (:class:`DistrictGateCell`)."""
from __future__ import annotations

import torch
from torch import nn

from ...harness.adapters import register
from ..sequence import SequenceAdapter
from ..upstream import import_upstream

upstream, = import_upstream("tgcn", "models.tgcn")


class FeatureGraphConvolution(upstream.TGCNGraphConvolution):
    """Upstream graph convolution for ``[batch, nodes, n_features]`` inputs."""

    def __init__(self, adj, num_gru_units: int, output_dim: int, n_features: int, bias: float = 0.0):
        super().__init__(adj, num_gru_units, output_dim, bias)
        self.weights = nn.Parameter(torch.empty(num_gru_units + n_features, output_dim))
        self.reset_parameters()

    def forward(self, inputs, hidden_state):
        b, n = inputs.shape[:2]
        xh = torch.cat((inputs.reshape(b, n, -1), hidden_state.reshape(b, n, self._num_gru_units)), dim=2)
        return ((self.laplacian @ xh) @ self.weights + self.biases).reshape(b, n * self._output_dim)


class DistrictGateCell(upstream.TGCNCell):
    """Upstream cell, except that every district gets its own reset gate r and update gate u."""

    def forward(self, inputs, hidden_state):
        b = len(hidden_state)
        gates = torch.sigmoid(self.graph_conv1(inputs, hidden_state)).reshape(b, -1, 2 * self._hidden_dim)
        r, u = (g.reshape(b, -1) for g in gates.chunk(2, dim=2))
        c = torch.tanh(self.graph_conv2(inputs, r * hidden_state))
        h = u * hidden_state + (1.0 - u) * c
        return h, h


CELLS = {"upstream": upstream.TGCNCell, "district": DistrictGateCell}


class TGCNNet(nn.Module):
    def __init__(self, adj, n_features: int, hidden: int, dropout: float, gates: str = "upstream"):
        super().__init__()
        self.hidden = hidden
        self.cell = CELLS[gates](adj, adj.shape[0], hidden)
        self.cell.graph_conv1 = FeatureGraphConvolution(adj, hidden, hidden * 2, n_features, bias=1.0)
        self.cell.graph_conv2 = FeatureGraphConvolution(adj, hidden, hidden, n_features)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x):                                   # [B, k, N, F]
        b, k, n, _ = x.shape
        h = x.new_zeros(b, n * self.hidden)
        for i in range(k):
            _, h = self.cell(x[:, i], h)
        return self.head(h.reshape(b, n, self.hidden)).squeeze(-1)


@register
class TGCN(SequenceAdapter):
    name = "tgcn"
    description = "T-GCN (authors' code): graph convolution inside a GRU"
    needs_graph = True
    defaults = {"window": 12, "hidden": 64, "dropout": 0.2, "gates": "upstream"}

    def build_network(self, n_features):
        p = self.params
        return TGCNNet(self.adjacency_, n_features, int(p["hidden"]), float(p["dropout"]), p["gates"])
