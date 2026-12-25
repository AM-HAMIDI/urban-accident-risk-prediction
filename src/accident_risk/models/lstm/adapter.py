"""LSTM (Hochreiter & Schmidhuber, 1997) through PyTorch's ``nn.LSTM``.

Each district is an independent sequence of the last ``window`` hours with shared weights, so the model
learns time but not the influence of neighbouring districts."""
from __future__ import annotations

from torch import nn

from ...harness.adapters import register
from ..sequence import SequenceAdapter


class LSTMNet(nn.Module):
    def __init__(self, n_features: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x):                                   # [B, k, N, F]
        b, k, n, f = x.shape
        out, _ = self.lstm(x.transpose(1, 2).reshape(b * n, k, f))
        return self.head(out[:, -1]).reshape(b, n)


@register
class LSTM(SequenceAdapter):
    name = "lstm"
    description = "PyTorch nn.LSTM on the last hours of each district"
    defaults = {"window": 24, "hidden": 64, "layers": 1, "dropout": 0.2}

    def build_network(self, n_features):
        p = self.params
        return LSTMNet(n_features, int(p["hidden"]), int(p["layers"]), float(p["dropout"]))
