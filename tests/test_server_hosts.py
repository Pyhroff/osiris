"""The web API only answers requests addressed to its loopback names (DNS-rebinding protection)."""
import importlib
import sys

import pytest
from fastapi.testclient import TestClient

from osiris import config


class _Router:
    active = "stub"

    def __init__(self, *a, **kw):
        pass

    def describe(self):
        return []

    def chat(self, *a, **kw):
        raise AssertionError("not called")

    def embed(self, text):
        return [0.0] * 8


@pytest.fixture
def server(tmp_path, monkeypatch):
    import osiris.router
    monkeypatch.setattr(osiris.router, "ModelRouter", _Router)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "s.db")
    sys.modules.pop("server", None)
    mod = importlib.import_module("server")
    yield mod
    sys.modules.pop("server", None)


@pytest.mark.parametrize("host", ["127.0.0.1:8765", "localhost:8765"])
def test_loopback_hosts_are_served(server, host):
    assert TestClient(server.app).get("/api/state", headers={"Host": host}).status_code == 200


@pytest.mark.parametrize("host", ["evil.example", "evil.example:8765", "192.168.1.5:8765"])
def test_other_hosts_are_rejected(server, host):
    assert TestClient(server.app).get("/api/state", headers={"Host": host}).status_code == 400
