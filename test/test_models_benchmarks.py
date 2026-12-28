"""Reproduction checks: safe loading, lazy windows and the training loop. The benchmarks themselves take hours
and are run with ``accident-risk models benchmark``."""
import pickle
import zipfile

import numpy as np
import pytest

pytest.importorskip("torch")
import torch  # noqa: E402

from accident_risk.models import benchmarks as b  # noqa: E402
from accident_risk.models.fetch import MODELS_DIR  # noqa: E402

needs_gsnet = pytest.mark.skipif(not (MODELS_DIR / "gsnet/upstream").exists(), reason="GSNet code not fetched")


class Evil:
    def __reduce__(self):
        import os
        return os.system, ("echo should not run",)


def archive(tmp_path, obj, protocol=3):
    f = tmp_path / "a.zip"
    with zipfile.ZipFile(f, "w") as z:
        z.writestr("x.pkl", pickle.dumps(obj, protocol))
    return zipfile.ZipFile(f)


@pytest.mark.parametrize("protocol", [3, 4])
def test_arrays_load(tmp_path, protocol):
    a = np.arange(24, dtype="float64").reshape(2, 3, 4)
    got = b.load_array(archive(tmp_path, a, protocol), "x.pkl")
    np.testing.assert_array_equal(got, a)
    assert got.dtype == np.float32


@pytest.mark.parametrize("bad", [Evil(), np.array([Evil()], dtype=object), {"a": np.testing.assert_equal}])
def test_anything_but_numpy_is_refused(tmp_path, bad):
    with pytest.raises(pickle.UnpicklingError, match="not allowed"):
        b.load_array(archive(tmp_path, bad), "x.pkl")


def gsnet_data(hours=760):
    """Random grid data in the GSNet Chicago layout: risk, 24 hour + 7 weekday + 1 holiday flags, 9 others."""
    rng = np.random.default_rng(0)
    d = rng.random((hours, 41, 4, 4)).astype("float32")
    d[:, 1:33] = 0
    d[np.arange(hours), 1 + np.arange(hours) % 24] = 1
    d[np.arange(hours), 25 + np.arange(hours) // 24 % 7] = 1
    return d, rng.random((16, 5)).astype("float32")


@needs_gsnet
def test_gsnet_windows_equal_the_upstream_loader():
    from accident_risk.models.upstream import import_upstream
    loader, = import_upstream("gsnet", "lib.dataloader")
    data, grid = gsnet_data()
    X, Y, T, high_X, _, _, scaler = next(loader.split_and_norm_data_time(data.copy(), train_rate=1.0, valid_rate=0.0))
    ours = b.GSNetWindows(scaler.transform(data.copy()), grid)
    high = b.GSNetWindows(ours.data, grid, high_only=True)
    assert len(ours) == len(X) and len(high) == len(high_X) > 0
    graph = np.dot(X[:, :, [0, 39, 40]].reshape(len(X), 7, 3, -1), grid)
    for i in range(len(X)):
        for got, want in zip(ours[i], (X[i], T[i], graph[i], Y[i])):
            np.testing.assert_allclose(got, want, rtol=1e-6)
    np.testing.assert_array_equal(np.stack([high[i][0] for i in range(len(high))]), high_X)


def test_training_loop_stops_early_and_keeps_the_best_weights():
    net = torch.nn.Linear(1, 1)
    losses = iter([5.0, 3.0, 4.0, 2.9999, 3.5, 9.0, 1.0])
    seen = []

    def step(_):
        with torch.no_grad():
            net.weight += 1
        return 0.0

    def validate():
        seen.append(net.weight.item())
        return next(losses)

    log, best = b._train("x", net, [(0,)], step, validate, epochs=7, patience=3, delta=0.01)
    assert best == 2 and len(log) == 5                                   # 2.9999 is not 0.01 better than 3
    assert net.weight.item() == seen[1]


def test_missing_data_names_the_command(tmp_path):
    from accident_risk.common import load_config
    with pytest.raises(FileNotFoundError, match="models fetch -m tgcn"):
        b.run_benchmark(load_config(base=tmp_path), "tgcn", 1)
