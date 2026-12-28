"""Phase 11: what the images rely on. Building and starting them is the ``docker`` job of the CI."""
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from accident_risk.common import load_config
from accident_risk.features import LIVE_STATIC, load_district_roads, load_profiles, store_live_static

ROOT = Path(__file__).resolve().parents[1]
REAL = load_config()


def names(path):
    lines = (re.split(r"[#\[<>=! ]", x)[0].strip() for x in (ROOT / path).read_text().splitlines())
    return {x.lower().replace("_", "-") for x in lines if x}


@pytest.mark.parametrize("f", ["requirements.txt", "deploy/requirements-app.txt", "deploy/requirements-dashboard.txt"])
def test_every_requirement_has_a_tested_version(f):
    assert names(f) <= names("requirements.lock")


def run_without(packages, code):
    """Run code in a new process in which the packages cannot be imported."""
    block = f"""import sys
class Absent:
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in {packages!r}:
            raise ModuleNotFoundError(name)
sys.meta_path.insert(0, Absent())
"""
    r = subprocess.run([sys.executable, "-c", block + code], capture_output=True, text=True, cwd=ROOT, timeout=120)
    assert r.returncode == 0, r.stderr


HEAVY = ["torch", "mlflow", "optuna", "osmnx", "matplotlib", "contextily"]


def test_api_and_job_do_not_need_the_training_libraries():
    pytest.importorskip("fastapi")
    run_without(HEAVY + ["streamlit"], """
import accident_risk.api.app, accident_risk.cli, accident_risk.schedule
from accident_risk.common import load_config
from accident_risk.harness.store import load_model
load_model(load_config().paths.trained_models / 'xgboost_any_h1_live')""")


def test_dashboard_needs_no_data_or_model_library():
    pytest.importorskip("streamlit")
    run_without(HEAVY + ["geopandas", "xgboost", "sklearn", "fastapi"],
                "import accident_risk.cli, accident_risk.dashboard.client, accident_risk.dashboard.charts")


def test_dashboard_command_creates_no_directories(tmp_path, monkeypatch):
    from accident_risk import cli
    monkeypatch.setattr(cli, "load_config", lambda path: load_config(base=tmp_path))
    monkeypatch.setattr("subprocess.call", lambda args: args)
    args = cli.main(["dashboard", "--host", "0.0.0.0", "--port", "9"])
    assert args[args.index("--server.address") + 1] == "0.0.0.0" and args[args.index("--server.port") + 1] == "9"
    assert not list(tmp_path.iterdir())


def test_compose_opens_ports_only_on_this_computer():
    services = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]
    ports = [p for s in services.values() for p in s.get("ports", [])]
    assert len(ports) == 2 and all(p.startswith("127.0.0.1:") for p in ports)         # there is no login
    assert services["api"]["volumes"][0].endswith(":ro")


# --------------------------------------------------------------------------- fixed inputs of the live models
@pytest.fixture
def clone(tmp_path):
    """A fresh clone: stored models, no dataset."""
    c = load_config(base=tmp_path)
    c["paths"] = {**c["paths"], "trained_models": str(REAL.paths.trained_models)}
    return c


def test_static_inputs_are_complete(clone):
    p, r = load_profiles(clone), load_district_roads(clone)
    assert len(r) == REAL["city"]["expected_districts"] and not r.isna().any().any()
    assert len(p) == len(r) * 24 * 7
    assert p.isna().sum().sum() == 6                 # six hours of the week without a speed estimate, as in training
    assert not p.duplicated(["district", "hour", "dow"]).any() and set(p["district"]) == set(r["district"])


def test_static_inputs_cannot_be_stored_without_the_feature_table(clone):
    with pytest.raises(FileNotFoundError):
        store_live_static(clone)


@pytest.mark.data
@pytest.mark.skipif(not (REAL.paths.features / "district_hour.parquet").exists(), reason="no feature table")
def test_static_inputs_equal_the_feature_table():
    d = REAL.paths.trained_models / LIVE_STATIC
    pd.testing.assert_frame_equal(pd.read_parquet(d / "profiles.parquet"), load_profiles(REAL).reset_index(drop=True))
    pd.testing.assert_frame_equal(pd.read_parquet(d / "district_roads.parquet"), load_district_roads(REAL))


def test_tehran_configuration_uses_the_names_of_the_chicago_one():
    chicago, tehran = (yaml.safe_load((ROOT / "config" / f).read_text()) for f in ("config.yaml", "tehran.yaml"))
    assert set(tehran) <= set(chicago) and set(tehran["city"]) == set(chicago["city"])
    assert set(tehran["sources"]) == set(chicago["sources"])
    for s, v in tehran["sources"].items():
        assert set(v) <= set(chicago["sources"][s]), s
