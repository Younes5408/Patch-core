"""Données SP5 et contrôles de bout en bout de la démo locale."""
import base64
import json
import os
from urllib.error import HTTPError
from urllib.parse import parse_qs
from urllib.request import Request, urlopen

import numpy as np
import pytest

from demo.metrics import SOURCE, rows


def test_demo_metrics():
    selected = rows()
    assert len(selected) == 60
    assert {(item["seed"], item["backbone"]) for item in selected} == {(0, "wrn50")}
    assert len({item["category"] for item in selected}) == 15
    strong = next(r for r in selected if (r["category"], r["condition"]) == ("bottle", "shading_0.7"))
    assert strong["auroc_vanilla"] == pytest.approx(75.873016)
    assert strong["auroc_b2b"] == pytest.approx(90.15873)
    assert strong["fpr_b2b"] == pytest.approx(0.077)


@pytest.mark.parametrize("duplicate", [True, False])
def test_invalid_selection(tmp_path, duplicate):
    path = tmp_path / "partial.csv"
    lines = SOURCE.read_text(encoding="utf-8").splitlines()
    sample = next(line for line in lines if line.startswith("bottle,reference,wrn50,0,"))
    body = lines + [sample] if duplicate else [line for line in lines if line != sample]
    path.write_text("\n".join(body), encoding="utf-8")
    with pytest.raises(ValueError):
        rows(path)


def test_legacy_sp5_headers_and_ambiguous_rates(tmp_path):
    path = tmp_path / "metrics.csv"
    original = SOURCE.read_text(encoding="utf-8")
    path.write_text(original.replace("_b3_n20", ""), encoding="utf-8")
    assert rows(path) == rows()
    path.write_text(original.replace("fpr_b2b_b3_n20", "fpr_b2b,fpr_b2b_b3_n20"), encoding="utf-8")
    with pytest.raises(ValueError, match="ambiguës"):
        rows(path)


@pytest.mark.parametrize("field", ["fpr_b2b_b3_n20", "delta_auroc"])
def test_inconsistent_sp5_value(tmp_path, field):
    path = tmp_path / "metrics.csv"
    lines = SOURCE.read_text(encoding="utf-8").splitlines()
    index = next(i for i, line in enumerate(lines) if line.startswith("bottle,reference,wrn50,0,"))
    row = lines[index].split(",")
    row[lines[0].split(",").index(field)] = "25"
    lines[index] = ",".join(row)
    path.write_text("\n".join(lines), encoding="utf-8")
    with pytest.raises(ValueError, match="Unité|incohérent"):
        rows(path)


@pytest.fixture
def demo():
    if not os.getenv("LIGHTSHIFT_DEMO_URL"):
        pytest.skip("Définir LIGHTSHIFT_DEMO_URL pour tester les services Docker")
    return os.environ["LIGHTSHIFT_DEMO_URL"].rstrip("/")


def _get(url):
    with urlopen(url, timeout=10) as response:
        return json.load(response)


def test_gallery_api(demo):
    assert _get(demo + "/api/metrics") == rows()
    with pytest.raises(HTTPError) as error:
        _get(demo + "/api/views/4")
    assert error.value.code == 422
    for level in range(4):
        view = _get(f"{demo}/api/views/{level}")
        assert view["level"] == level
        assert [p["id"] for p in view["photos"]] == [
            "broken_large/011", "broken_small/010", "contamination/000", "good/012",
        ]
        for photo in view["photos"]:
            assert len(base64.b64decode(photo["im"])) == 224 * 224 * 3
            mask = base64.b64decode(photo["mask"])
            assert len(mask) == 224 * 224
            for method in ("pc", "ls"):
                prediction = photo[method]
                values = np.frombuffer(base64.b64decode(prediction["map"]), dtype="<u2")
                assert values.size == 224 * 224
                if photo["id"] == "broken_large/011" and level in (0, 3):
                    detected = level == 0 or method == "ls"
                    assert (prediction["score"] > prediction["threshold"]) == detected
                    assert bool(mask[values.argmax()]) == detected


def test_tracking_api(demo):
    links = _get(demo + "/api/mlflow")
    url = links["url"]
    assert url, "Le suivi MLflow n'est pas prêt"
    server, route = url.split("/#/experiments/")
    experiment, page = route.split("/", 1)
    assert page == "runs?startTime=ALL&workflowType=machine_learning"
    req = Request(server + "/api/2.0/mlflow/runs/search",
                  data=json.dumps({"experiment_ids": [experiment], "max_results": 200}).encode(),
                  headers={"Content-Type": "application/json"})
    runs = _get(req)["runs"]
    assert len(runs) == 120
    expected = {(r["category"], r["condition"], method): r
                for r in rows() for method in ("vanilla", "b2b")}
    bottles = {}
    for run in runs:
        assert run["info"]["status"] == "FINISHED"
        params = {p["key"]: p["value"] for p in run["data"]["params"]}
        metrics = {m["key"]: m["value"] for m in run["data"]["metrics"]}
        method = params["method"]
        r = expected.pop((params["category"], params["condition"], method))
        if params["category"] == "bottle":
            bottles[params["condition"], method] = run["info"]["run_id"]
        assert (params["seed"], params["backbone"]) == ("0", "wrn50")
        for metric in ("auroc", "fpr", "tpr"):
            assert metrics[metric] == pytest.approx(r[f"{metric}_{method}"])
    assert not expected
    assert len(links["comparisons"]) == 4
    for condition, link in links["comparisons"].items():
        target, query = link.split("?")
        assert target == server + "/#/compare-runs"
        args = parse_qs(query)
        assert json.loads(args["experiments"][0]) == [experiment]
        assert json.loads(args["runs"][0]) == [bottles[condition, m] for m in ("vanilla", "b2b")]
