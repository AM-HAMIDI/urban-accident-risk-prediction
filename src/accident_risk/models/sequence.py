"""Look-back windows and the training loop shared by the deep models.

The harness gives rows ordered by (hour, district). :class:`SequenceAdapter` turns them into a tensor
``[T, N, F]`` and feeds a network windows ``[batch, k, N, F]``: the features of the hours t-k+1 .. t of
all N districts, to predict the N targets of hour t. The features of hour t contain nothing later than
t, so neither does the window. At the start of a period the window reaches into the hours before it,
which the runner supplies through ``set_history``; hours that do not exist are filled by repeating the
first one.

A subclass only implements ``build_network(n_features) -> nn.Module`` returning logits ``[batch, N]``.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from ..common import LOG
from ..harness.adapters import ModelAdapter, TrainOnlyPreprocessor, time_holdout

HOUR = pd.Timedelta(hours=1)


class SequenceAdapter(ModelAdapter):
    defaults: dict = {}

    def __init__(self, features=None, **params):
        base = {"window": 12, "epochs": 15, "patience": 3, "hours_per_epoch": 12800, "batch_size": 64, "lr": 1e-3,
                "weight_decay": 1e-4, "seed": 0}
        unknown = set(params) - set(base) - set(self.defaults)
        if unknown:
            raise TypeError(f"{self.name}: unknown parameters {sorted(unknown)}")
        super().__init__(features, **{**base, **self.defaults, **params})
        self.lookback = int(self.params["window"]) - 1
        self.history_ = None

    def build_network(self, n_features: int) -> nn.Module:
        raise NotImplementedError

    # ------------------------------------------------------------------ data
    def _tensor(self, X: pd.DataFrame, history: pd.DataFrame | None) -> torch.Tensor:
        """``[k-1 + T, N, F]``: the standardised features with the look-back hours in front."""
        d = X["district"].to_numpy()
        n = len(self.order_)
        hours = X["hour_utc"].iloc[::n]
        if len(X) % n or not (d.reshape(-1, n) == self.order_).all():
            raise ValueError("rows must be a complete (hour, district) grid in the training district order")
        if len(hours) > 1 and not (hours.diff().iloc[1:] == HOUR).all():
            raise ValueError("hours must be consecutive")
        a = self.pre_.transform(X).reshape(len(hours), n, -1)
        k1 = self.lookback
        if k1:
            head = np.empty((0, *a.shape[1:]), dtype="float32")
            if history is not None and len(history):
                if history["hour_utc"].iloc[-1] + HOUR != hours.iloc[0]:
                    raise ValueError("history must end one hour before the first row")
                head = self.pre_.transform(history).reshape(-1, n, a.shape[2])[-k1:]
            src = head if len(head) else a
            a = np.concatenate([np.repeat(src[:1], k1 - len(head), axis=0), head, a])
        return torch.from_numpy(a)

    def _batch(self, data: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Windows ending at the hours ``t`` (0 = first hour of the frame)."""
        return data[t[:, None] + torch.arange(self.lookback + 1)]

    # ------------------------------------------------------------------ fit / predict
    def fit(self, X, y, X_val=None, y_val=None):
        history = self.history_
        if X_val is None:
            X, y, X_val, y_val = time_holdout(X, np.asarray(y))
            history = None
        p = self.params
        torch.manual_seed(p["seed"])
        rng = torch.Generator().manual_seed(p["seed"])
        self.order_ = X["district"].to_numpy()[: X["district"].nunique()].copy()
        if self.needs_graph:
            idx = [self.districts_.index(d) for d in self.order_]
            self.adjacency_ = self.adjacency_[np.ix_(idx, idx)]
            self.districts_ = [int(d) for d in self.order_]
        self.pre_ = TrainOnlyPreprocessor().fit(X, self.features)
        data, n = self._tensor(X, None), len(self.order_)
        target = torch.from_numpy(np.asarray(y, dtype="float32").reshape(-1, n))
        val = self._tensor(X_val, history)
        self.net_ = self.build_network(len(self.features))
        # start at the base rate, so the first steps are not spent learning the intercept
        self.bias_ = float(np.log(np.mean(y) / (1 - np.mean(y)))) if 0 < np.mean(y) < 1 else 0.0
        opt = torch.optim.AdamW(self.net_.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
        loss_fn = nn.BCEWithLogitsLoss()
        best, best_state, bad, self.log_ = -np.inf, None, 0, []
        for epoch in range(1, int(p["epochs"]) + 1):
            self.net_.train()
            order = torch.randperm(len(target), generator=rng)[: int(p["hours_per_epoch"])]
            total = 0.0
            for t in order.split(int(p["batch_size"])):
                opt.zero_grad()
                loss = loss_fn(self.net_(self._batch(data, t)) + self.bias_, target[t])
                loss.backward()
                nn.utils.clip_grad_norm_(self.net_.parameters(), 5.0)
                opt.step()
                total += loss.item() * len(t)
            score = float(average_precision_score(y_val, self._predict(val)))
            self.log_.append({"epoch": epoch, "train_loss": total / len(order), "stop_pr_auc": score})
            LOG.info("%s epoch %d: loss %.4f  early-stopping PR-AUC %.4f", self.name, epoch, total / len(order), score)
            if score > best:
                best, best_state, bad = score, copy.deepcopy(self.net_.state_dict()), 0
            else:
                bad += 1
                if bad >= int(p["patience"]):
                    break
        self.net_.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def _predict(self, data: torch.Tensor) -> np.ndarray:
        self.net_.eval()
        steps = torch.arange(len(data) - self.lookback)
        out = [torch.sigmoid(self.net_(self._batch(data, t)) + self.bias_) for t in steps.split(256)]
        return torch.cat(out).reshape(-1).numpy().astype("float64")

    def predict_proba(self, X):
        return self._predict(self._tensor(X, self.history_))

    def tables(self, X):
        return {"training_log": pd.DataFrame(self.log_)}

    def get_params(self):
        return {**super().get_params(), "n_weights": sum(w.numel() for w in self.net_.parameters()),
                "best_epoch": int(np.argmax([r["stop_pr_auc"] for r in self.log_])) + 1}
