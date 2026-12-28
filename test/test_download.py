"""Downloads against a local web server: retries, broken connections and the address of the crash export."""
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
import requests

from accident_risk import common
from accident_risk.common import Http, load_config
from accident_risk.sources import Socrata


@pytest.fixture
def server(monkeypatch):
    """Answers with the next item of ``plan``: a status code, or "cut" for a connection that ends in the middle."""
    monkeypatch.setattr(common.time, "sleep", lambda s: None)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            step = srv.plan.pop(0)
            srv.paths.append(self.path)
            self.send_response(200 if step == "cut" else step)
            self.send_header("Content-Length", "10")
            self.end_headers()
            self.wfile.write(b"01234" if step == "cut" else b"0123456789")

        def log_message(self, *a):
            pass
    srv = HTTPServer(("127.0.0.1", 0), Handler)
    srv.plan, srv.paths, srv.url = [], [], f"http://127.0.0.1:{srv.server_port}/f"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()


def test_broken_download_starts_again(server, tmp_path):
    server.plan = ["cut", 503, 200]
    f = Http(retries=3, timeout=5).download(server.url, tmp_path / "a.csv")
    assert f.read_bytes() == b"0123456789" and server.plan == []


def test_download_gives_up_and_leaves_no_file(server, tmp_path):
    server.plan = ["cut"] * 3
    with pytest.raises(requests.RequestException):
        Http(retries=3, timeout=5).download(server.url, tmp_path / "a.csv")
    assert not (tmp_path / "a.csv").exists() and server.plan == []


def test_address_that_is_gone_is_not_repeated(server, tmp_path):
    server.plan = [410, 200]
    with pytest.raises(requests.HTTPError):
        Http(retries=3, timeout=5).download(server.url, tmp_path / "a.csv")
    assert server.plan == [200]


def test_crash_export_uses_the_current_address(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(Http, "download", lambda self, url, dest, params=None: seen.update(url=url, params=params))
    Socrata(load_config()).export_csv("85ca-t3if", tmp_path / "c.csv")
    assert seen == {"url": "https://data.cityofchicago.org/api/v3/views/85ca-t3if/export.csv",
                    "params": {"accessType": "DOWNLOAD"}}


def test_rate_limit_waits_for_the_next_minute(server, monkeypatch):
    waits = []
    monkeypatch.setattr(common.time, "sleep", waits.append)
    server.plan = [429, 503, 200]
    assert Http(retries=3, timeout=5).get(server.url).status_code == 200
    assert waits == [61, 10]
