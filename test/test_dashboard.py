"""Phase 10: the page against the real API code on the synthetic city of ``test_api.py``."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from accident_risk.api.app import create_app  # noqa: E402
from accident_risk.dashboard import charts, client  # noqa: E402
from test_api import cfg, clock, forecast, service, write_crashes  # noqa: E402, F401

PAGE = Path(client.__file__).with_name("app.py")


@pytest.fixture
def api(service, monkeypatch):                                            # noqa: F811
    import streamlit as st
    st.cache_data.clear()
    with TestClient(create_app(service)) as c:
        class Session:
            def request(self, method, url, timeout=None, **kw):
                return c.request(method, url.removeprefix("http://127.0.0.1:8000"), **kw)
        real = client.Api.__init__
        monkeypatch.setattr(client.Api, "__init__", lambda self, url: real(self, "http://127.0.0.1:8000", session=Session()))
        yield client.Api("")


def page():
    t = AppTest.from_file(str(PAGE), default_timeout=60).run()
    assert not t.exception
    return t


def metric(t, label):
    return next(m.value for m in t.metric if m.label == label)


def test_page_shows_the_answer_of_the_api(api):
    t = page()
    top = api.risk_map("2026-03-20T13:00", 1, "any")["features"]
    top = min((f["properties"] for f in top), key=lambda r: r["rank"])
    assert t.selectbox(key="district").value == top["district"]             # starts with the riskiest district
    assert metric(t, "Risk") == f"{top['risk_score']:.0%}" and metric(t, "Level") == top["level"]
    assert "Friday 20 March 2026, 13:00 to 14:00" in t.main.markdown[0].value or \
        any("Friday 20 March 2026, 13:00 to 14:00" in m.value for m in t.markdown)
    assert not t.warning and not t.error


def test_choices_change_the_question(api):
    t = page()
    t.selectbox(key="district").set_value(2).run()
    t.radio(key="horizon").set_value(3).run()
    t.radio(key="target").set_value("injury").run()
    t.selectbox(key="hour").set_value(8).run()
    assert not t.exception
    want = api.predict(2, "2026-03-20T08:00", 3, "injury")
    assert metric(t, "Risk") == f"{want['risk_score']:.0%}" and t.selectbox(key="district").value == 2
    t.sidebar.button[0].click().run()
    assert t.selectbox(key="hour").value == 13


def test_old_data_and_missing_api_are_explained(api, cfg, forecast, monkeypatch):    # noqa: F811
    write_crashes(cfg, "2026-03-01")
    assert "days old" in page().warning[0].value
    import streamlit as st
    st.cache_data.clear()
    write_crashes(cfg, "2025-12-01")
    assert "update -s crashes" in page().error[0].value
    st.cache_data.clear()
    monkeypatch.undo()
    monkeypatch.setenv("ACCIDENT_RISK_API", "http://127.0.0.1:9")
    assert "accident-risk serve" in page().error[0].value


def test_api_is_never_reached_through_a_proxy(monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    assert client.Api("http://127.0.0.1:8000").session.trust_env is False


def test_charts(api):
    m = api.risk_map("2026-03-20T13:00", 1, "any")
    fig = charts.risk_map(m, 2)
    drawn = [d for t in fig.data if t.type == "choropleth" for d in t.locations]
    assert sorted(drawn) == [1, 2, 3]                                       # each district once, in the trace of its level
    assert {t.name: list(t.locations) for t in fig.data if t.type == "choropleth"} == {
        lv: [f["id"] for f in m["features"] if f["properties"]["level"] == lv] for lv in charts.LEVELS}
    assert charts.ranking(m)["Rank"].tolist() == [1, 2, 3]
    past = api.trend(1, "2026-03-16T12:00", 1, "any", 48, 24)
    assert len(charts.trend(past, "2026-03-20T13:30-05:00").data) == 2      # risk and observed crashes
    future = api.trend(1, "2026-03-21T12:00", 1, "any", 10, 24)
    assert len(charts.trend(future, "2026-03-20T13:30-05:00").data) == 1    # nothing observed yet
