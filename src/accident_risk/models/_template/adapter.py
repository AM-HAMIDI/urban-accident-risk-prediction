"""Template for a new model. Copy this directory to ``models/<name>/`` and then:

1. fill in ``SOURCE.json`` and run ``accident-risk models fetch -m <name>``;
2. complete one of the two adapters below, delete the other, and uncomment ``@register``;
3. add ``<name>`` to ``ADAPTERS`` in ``models/__init__.py``: the contract tests in
   ``test/test_models.py`` then cover it automatically;
4. add tests for what is special about the model, and run ``accident-risk harness run -m <name>``.

Rules: do not edit ``upstream/``; fit scalers and encoders on the training rows only; use ``X_val`` only
for early stopping; return calibrated P(y = 1) in row order.
"""
from __future__ import annotations

import numpy as np

from ...harness.adapters import ModelAdapter, TrainOnlyPreprocessor  # , register


# @register
class TabularTemplate(ModelAdapter):
    """One row per district-hour (like logistic regression and XGBoost)."""

    name = "my_model"
    description = "one line for `accident-risk harness models`"

    def __init__(self, features=None, my_param: float = 1.0, **params):
        super().__init__(features, my_param=my_param, **params)

    def fit(self, X, y, X_val=None, y_val=None):
        self.pre_ = TrainOnlyPreprocessor().fit(X, self.features)
        self.rate_ = float(np.mean(y))            # replace: train the upstream model on self.pre_.transform(X)
        return self

    def predict_proba(self, X):
        return np.full(len(X), self.rate_)        # replace


# A sequence or graph model (like LSTM, T-GCN and STGCN) only builds its network; windows, training and
# early stopping are shared:
#
#   from ..sequence import SequenceAdapter
#   from ..upstream import import_upstream
#   net, = import_upstream("my_model", "package.module")
#
#   @register
#   class MyModel(SequenceAdapter):
#       name = "my_model"
#       needs_graph = True                       # sets self.adjacency_, [N, N]
#       defaults = {"window": 12, "hidden": 64}
#
#       def build_network(self, n_features):     # module: [batch, window, N, n_features] -> logits [batch, N]
#           return net.Network(self.adjacency_, n_features, self.params["hidden"])
