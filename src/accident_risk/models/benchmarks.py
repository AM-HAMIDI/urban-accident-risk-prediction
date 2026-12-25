"""Reproduction checks: train each paper's model on the paper's own data, with the upstream model code.

    accident-risk models fetch                          data into dataset/reference/
    accident-risk models benchmark -m tgcn --steps 1    T-GCN, SZ-taxi, 15 minutes ahead
    accident-risk models benchmark -m stgcn --steps 3   STGCN, PeMSD7-M, 15 minutes ahead
    accident-risk models benchmark -m gsnet             GSNet, its Chicago grid data, 1 hour ahead

Split, scaling, loss, optimiser and hyperparameters are those of each repository. Only the training loop is
ours, because the upstream scripts need PyTorch Lightning, a GPU flag or NumPy 1. ``EPOCHS`` holds the upstream
maximum; ``--epochs`` lowers it, and the result file records both. Results go to ``reports/benchmarks/``.
"""
from __future__ import annotations

import copy
import importlib.util
import io
import json
import math
import pickle
import random
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

from ..common import LOG, Config, iso, utcnow, write_json
from .upstream import MODELS_DIR, import_upstream

EPOCHS = {"tgcn": 3000, "stgcn": 1000, "gsnet": 200}   # README / main.py / Chicago config
STEPS = {"tgcn": 1, "stgcn": 3, "gsnet": 1}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def data_dir(cfg: Config, model: str) -> Path:
    d = Path(cfg["_base"]) / "dataset" / "reference" / model
    if not d.exists():
        raise FileNotFoundError(f"{d} is missing: run `accident-risk models fetch -m {model}`")
    return d


def errors(y: np.ndarray, p: np.ndarray) -> dict:
    d = np.asarray(p, dtype="float64") - np.asarray(y, dtype="float64")
    return {"rmse": float(np.sqrt((d ** 2).mean())), "mae": float(np.abs(d).mean())}


def run_benchmark(cfg: Config, model: str, epochs: int | None = None, steps: int | None = None) -> str:
    epochs, steps = int(epochs or EPOCHS[model]), int(steps or STEPS[model])
    out = Path(cfg["_base"]) / "reports" / "benchmarks"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{model}_steps{steps}.json"
    t0 = time.time()
    r = {"tgcn": tgcn_sz_taxi, "stgcn": stgcn_pemsd7m, "gsnet": gsnet_chicago}[model](data_dir(cfg, model), epochs, steps)
    r = {"model": model, "steps_ahead": steps, "max_epochs": epochs, "upstream_max_epochs": EPOCHS[model],
         "minutes": round((time.time() - t0) / 60, 1), "finished": iso(utcnow()), **r}
    write_json(f, r)
    return f"{json.dumps({k: v for k, v in r.items() if k != 'log'}, indent=2)}\n{f}"


# --------------------------------------------------------------------------- T-GCN


def tgcn_sz_taxi(root: Path, epochs: int, pre_len: int) -> dict:
    """README command for T-GCN: batch 32, hidden 64, Adam 1e-3, ``mse_with_regularizer``, 12 steps of history,
    data divided by the maximum, first 80 % train and the rest test, batches in time order.

    The repository has no validation split. Its PyTorch code reports the last epoch; its TensorFlow code (the
    paper's) reports the epoch with the lowest *test* error. Both are returned; the second one is optimistic."""
    tgcn, losses, metrics = import_upstream("tgcn", "models.tgcn", "utils.losses", "utils.metrics")
    # utils/data/__init__.py needs PyTorch Lightning, functions.py does not
    spec = importlib.util.spec_from_file_location("tgcn_data", MODELS_DIR / "tgcn/upstream/utils/data/functions.py")
    functions = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(functions)
    set_seed(0)
    speed = functions.load_features(root / "data/sz_speed.csv")
    adj = functions.load_adjacency_matrix(root / "data/sz_adj.csv")
    top = float(speed.max())
    train, test = functions.generate_torch_datasets(speed, 12, pre_len)
    n = adj.shape[0]
    net = nn.ModuleDict({"model": tgcn.TGCN(adj, 64), "regressor": nn.Linear(64, pre_len)})

    def forward(x):                                               # as SupervisedForecastTask.shared_step
        return net["regressor"](net["model"](x)).transpose(1, 2).reshape(-1, n)

    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=0)
    x_test, y_test = test.tensors
    y_test = y_test.reshape(-1, n) * top

    @torch.no_grad()
    def score() -> dict:
        p = torch.cat([forward(x) for x in x_test.split(256)]) * top
        return {**errors(y_test.numpy(), p.numpy()), "accuracy": float(metrics.accuracy(p, y_test)),
                "r2": float(metrics.r2(p, y_test))}

    log = []
    for epoch in range(1, epochs + 1):
        total = 0.0
        for x, y in DataLoader(train, batch_size=32):
            loss = losses.mse_with_regularizer_loss(forward(x), y.reshape(-1, n), net)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        if epoch % 10 == 0 or epoch in (1, epochs):
            log.append({"epoch": epoch, "train_loss": total, **score()})
            LOG.info("tgcn epoch %d: %s", epoch, log[-1])
    last_value = x_test[:, -1:].expand(-1, pre_len, -1).reshape(-1, n) * top
    return {"data": "SZ-taxi", "rows_train": len(train), "rows_test": len(test), "test_last_epoch": log[-1],
            "test_best_epoch": min(log, key=lambda r: r["rmse"]),
            "repeat_last_value": errors(y_test.numpy(), last_value.numpy()), "log": log}


# --------------------------------------------------------------------------- STGCN


def stgcn_pemsd7m(root: Path, epochs: int, n_pred: int) -> dict:
    """Defaults of upstream ``main.py``: 12 steps of history, Chebyshev graph convolution, dropout 0.5, AdamW
    (1e-3, decay 1e-3), learning rate x 0.95 every 10 epochs, batch 32 in time order, 70/15/15 split in time,
    z-scores per station from the training part, early stopping on validation loss with patience 10."""
    from scipy import sparse
    from sklearn.preprocessing import StandardScaler
    models, utility, dataloader = import_upstream("stgcn", "model.models", "script.utility", "script.dataloader")
    set_seed(42)
    adj = sparse.load_npz(root / "data/pemsd7-m/adj.npz").tocsc()
    vel = pd.read_csv(root / "data/pemsd7-m/vel.csv").to_numpy()
    m = int(math.floor(len(vel) * 0.15))
    scaler = StandardScaler().fit(vel[: len(vel) - 2 * m])
    parts = [scaler.transform(v) for v in np.split(vel, [len(vel) - 2 * m, len(vel) - m])]
    train, val, test = (TensorDataset(*dataloader.data_transform(v, 12, n_pred, "cpu")) for v in parts)
    gso = utility.calc_chebynet_gso(utility.calc_gso(adj, "sym_norm_lap")).toarray().astype("float32")
    args = SimpleNamespace(Kt=3, Ks=3, n_his=12, act_func="glu", graph_conv_type="cheb_graph_conv",
                           gso=torch.from_numpy(gso), enable_bias=True, droprate=0.5)
    net = models.STGCNChebGraphConv(args, [[1], [64, 16, 64], [64, 16, 64], [128, 128], [1]], vel.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.95)
    loss_fn = nn.MSELoss()

    @torch.no_grad()
    def predict(d) -> torch.Tensor:
        net.eval()
        return torch.cat([net(x).view(len(x), -1) for x in d.tensors[0].split(128)])

    def step(x, y):
        loss = loss_fn(net(x).view(len(x), -1), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        return loss.item()

    def validate():
        schedule.step()
        return loss_fn(predict(val), val.tensors[1]).item()

    log, best = _train("stgcn", net, DataLoader(train, batch_size=32), step, validate, epochs, patience=10)
    y = scaler.inverse_transform(test.tensors[1].numpy())
    p = scaler.inverse_transform(predict(test).numpy())
    last = scaler.inverse_transform(test.tensors[0][:, 0, -1].numpy())
    return {"data": "PeMSD7-M", "rows_train": len(train), "rows_test": len(test), "best_epoch": best,
            "epochs_run": len(log), "test": {**errors(y, p), "mape": float((np.abs(p - y) / y).mean() * 100)},
            "repeat_last_value": errors(y, last), "log": log}


def _train(name, net, loader, step, validate, epochs: int, patience: int, delta: float = 0.0) -> tuple[list, int]:
    """Early stopping as in the upstream scripts: stop after ``patience`` epochs without a validation loss
    more than ``delta`` below the best one, and return to the best weights."""
    best, state, best_epoch, bad, log = math.inf, None, 0, 0, []
    for epoch in range(1, epochs + 1):
        net.train()
        t0 = time.time()
        train_loss = float(np.mean([step(*batch) for batch in loader]))
        val_loss = validate()
        log.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "seconds": round(time.time() - t0)})
        LOG.info("%s epoch %d: %s", name, epoch, log[-1])
        if val_loss < best - delta or state is None:
            best, state, best_epoch, bad = val_loss, copy.deepcopy(net.state_dict()), epoch, 0
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(state)
    return log, best_epoch


# --------------------------------------------------------------------------- GSNet


class NumpyUnpickler(pickle.Unpickler):
    """Loads numpy arrays and nothing else: a pickle from the internet could otherwise run any code."""

    ALLOWED = {("multiarray", "_reconstruct"), ("multiarray", "scalar"), ("numeric", "_frombuffer")}

    def find_class(self, module, name):
        if module == "numpy" and name in ("ndarray", "dtype"):
            return getattr(np, name)
        package, _, leaf = module.rpartition(".")
        if package in ("numpy.core", "numpy._core") and (leaf, name) in self.ALLOWED:
            return getattr(getattr(np._core, leaf), name)
        raise pickle.UnpicklingError(f"not allowed in a data file: {module}.{name}")


def load_array(z: zipfile.ZipFile, name: str) -> np.ndarray:
    with z.open(name) as f:
        a = NumpyUnpickler(io.BufferedReader(f)).load()
    return np.asarray(a).astype("float32")


class GSNetWindows(Dataset):
    """The samples of upstream ``split_and_norm_data_time``, cut out when needed instead of all in memory:
    the same hour 4, 3, 2 and 1 weeks ago, then the last 3 hours, to predict the risk map of hour t."""

    WEEK = 7 * 24
    HIGH_HOURS = [6, 7, 8, 15, 16, 17, 18]

    def __init__(self, data: np.ndarray, grid_node_map: np.ndarray, high_only: bool = False):
        self.data, self.map = data, grid_node_map
        self.hours = np.arange(4 * self.WEEK, len(data))
        if high_only:
            self.hours = self.hours[np.isin(data[self.hours, 1:25, 0, 0].argmax(1), self.HIGH_HOURS)]
        self.graph = data[:, [0, 39, 40]].reshape(len(data), 3, -1) @ grid_node_map

    def __len__(self):
        return len(self.hours)

    def __getitem__(self, i):
        t = self.hours[i]
        idx = [t - w * self.WEEK for w in (4, 3, 2, 1)] + [t - 3, t - 2, t - 1]
        return self.data[idx], self.data[t, 1:33, 0, 0], self.graph[idx], self.data[t: t + 1, 0]


def gsnet_chicago(root: Path, epochs: int, steps: int = 1) -> dict:
    """``config/chicago/GSNet_Chicago_Config.json``: 60/20/20 split in time, min-max scaling from the training
    part, weighted masked MSE, Adam 1e-3, batch 32, early stopping on validation loss (patience 10)."""
    if steps != 1:
        raise ValueError("GSNet predicts one hour ahead")
    gsnet, utils = import_upstream("gsnet", "model.GSNet", "lib.utils")
    c = json.loads((MODELS_DIR / "gsnet/upstream/config/chicago/GSNet_Chicago_Config.json").read_text())
    set_seed(c["seed"])
    with zipfile.ZipFile(root / "data.zip") as z:
        data, mask, road, risk, grid = (load_array(z, f"chicago/{f}.pkl") for f in
                                        ("all_data", "risk_mask", "road_adj", "risk_adj", "grid_node_map"))
    n = len(data)
    a, b = int(n * c["train_rate"]), int(n * (c["train_rate"] + c["valid_rate"]))
    scaler = utils.Scaler_Chi(data[:a])
    parts = [scaler.transform(d) for d in (data[:a], data[a:b], data[b:])]
    del data
    train, val, test = (GSNetWindows(d, grid) for d in parts)
    high = GSNetWindows(parts[2], grid, high_only=True)
    size = c["batch_size"]
    rows, cols = c["north_south_map"], c["west_east_map"]
    net = gsnet.GSNet(train.data.shape[1], c["num_of_gru_layers"], 7, 1, c["gru_hidden_size"], 32, 3,
                      [c["gcn_num_filter"]] * 2, rows, cols)
    opt = torch.optim.Adam(net.parameters(), lr=c["learning_rate"])
    graph = (mask, road, risk, None, grid)

    def step(x, t, g, y):
        loss = utils.mask_loss(net(x, t, g, road, risk, None, grid), y, mask, data_type="chicago")
        opt.zero_grad()
        loss.backward()
        opt.step()
        return loss.item()

    def validate():
        return utils.compute_loss(net, DataLoader(val, size), *graph, 0, torch.device("cpu"), "chicago")

    log, best = _train("gsnet", net, DataLoader(train, size, shuffle=True), step, validate, epochs, c["patience"],
                       c["delta"])
    out = {}
    for name, d in (("test", test), ("test_high_frequency_hours", high)):
        r = utils.predict_and_evaluate(net, DataLoader(d, size), *graph, 0, scaler, torch.device("cpu"))
        out[name] = dict(zip(("rmse", "recall", "map"), map(float, r[:3])))
    return {"data": "GSNet Chicago", "rows_train": len(train), "rows_test": len(test), "best_epoch": best,
            "epochs_run": len(log), **out, "log": log}
