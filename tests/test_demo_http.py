"""Contrats HTTP sans données MVTec, serveur externe ni construction de banque."""
import io
import json
from urllib.error import URLError
from urllib.parse import parse_qs, urlsplit

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from demo import app as api  # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "VIEWS", tmp_path)
    with TestClient(api.app) as http:
        yield http


def test_health_and_views(client, tmp_path):
    assert client.get("/health").status_code == 503
    assert client.get("/api/views/0").status_code == 404
    assert client.get("/api/views/4").status_code == 422
    for i in range(4):
        view = {"level": i, "photos": []}
        (tmp_path / f"ombre{i}.json").write_text(json.dumps(view), encoding="utf-8")
        assert client.get(f"/api/views/{i}").json() == view
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/api/metrics").json() == api.rows()
    assert client.get("/").status_code == 200
    assert client.get("/static/app.js").status_code == 200


def test_mlflow_unavailable_keeps_metrics(client, monkeypatch):
    def offline(*args, **kwargs):
        raise URLError("indisponible")

    monkeypatch.setattr(api, "urlopen", offline)
    assert client.get("/api/mlflow").json() == {"url": None, "comparisons": {}}
    assert len(client.get("/api/metrics").json()) == 60


def test_mlflow_pairs_without_network(client, monkeypatch):
    def response(request, timeout):
        if isinstance(request, str):
            return io.BytesIO(b'{"experiment":{"experiment_id":"12"}}')
        query = json.loads(request.data)
        assert query == {"experiment_ids": ["12"], "filter": "params.category = 'bottle'"}
        runs = [
            {"info": {"status": "FINISHED", "run_id": f"{c}-{m}"},
             "data": {"tags": [{"key": api.RUN_TAG}],
                      "params": [{"key": "condition", "value": c}, {"key": "method", "value": m}]}}
            for c in api.CONDITIONS for m in ("b2b", "vanilla")
        ]
        return io.BytesIO(json.dumps({"runs": runs}).encode())

    monkeypatch.setattr(api, "urlopen", response)
    links = client.get("/api/mlflow").json()
    assert set(links["comparisons"]) == set(api.CONDITIONS)
    for condition, link in links["comparisons"].items():
        params = parse_qs(urlsplit(link).fragment.split("?")[1])
        assert json.loads(params["experiments"][0]) == ["12"]
        assert json.loads(params["runs"][0]) == [f"{condition}-vanilla", f"{condition}-b2b"]
