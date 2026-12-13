import csv
from types import SimpleNamespace

import pytest

from demo.metrics import SOURCE, rows
from demo.tracking import import_runs


class FakeClient:
    """Simule le stockage MLflow et signale toute réécriture à la reprise."""

    def __init__(self):
        self.experiment = None
        self.runs = {}

    def get_experiment_by_name(self, name):
        if self.experiment and self.experiment.name == name:
            return self.experiment

    def create_experiment(self, name):
        assert self.experiment is None
        self.experiment = SimpleNamespace(name=name, experiment_id="1")
        return self.experiment.experiment_id

    def search_runs(self, experiment_ids):
        assert experiment_ids == [self.experiment.experiment_id]
        return list(self.runs.values())

    def create_run(self, experiment_id, *, run_name, tags):
        assert experiment_id == self.experiment.experiment_id
        run_id = str(len(self.runs))
        self.runs[run_id] = SimpleNamespace(
            info=SimpleNamespace(run_id=run_id, status="RUNNING", run_name=run_name),
            data=SimpleNamespace(params={}, metrics={}, tags=tags),
        )
        return self.runs[run_id]

    def log_param(self, run_id, key, value):
        params = self.runs[run_id].data.params
        assert key not in params
        params[key] = str(value)

    def log_metric(self, run_id, key, value):
        metrics = self.runs[run_id].data.metrics
        assert key not in metrics
        metrics[key] = value

    def set_terminated(self, run_id, status):
        info = self.runs[run_id].info
        assert info.status == "RUNNING"
        info.status = status


def test_restart_imports_both_methods_once_in_csv_units():
    client = FakeClient()
    import_runs(client, rows())
    import_runs(client, rows())

    assert client.experiment.name == "LightShift-SP5"
    assert len(client.runs) == 120
    with SOURCE.open(encoding="utf-8", newline="") as stream:
        source = {
            (row["category"], row["condition"]): row
            for row in csv.DictReader(stream)
            if row["backbone"] == "wrn50" and row["seed"] == "0"
            and row["condition"] in ("reference", "shading_0.3", "shading_0.5", "shading_0.7")
        }
    assert len(source) == 60
    assert len({category for category, _ in source}) == 15
    pending = {(category, cond, method) for category, cond in source for method in ("vanilla", "b2b")}
    for run in client.runs.values():
        assert run.info.status == "FINISHED"
        p = run.data.params
        assert p["backbone"] == "wrn50" and p["seed"] == "0"
        method = p["method"]
        pending.remove((p["category"], p["condition"], method))
        row = source[p["category"], p["condition"]]
        suffix = "_b3_n20" if "fpr_b2b_b3_n20" in row else ""
        assert run.data.metrics == {
            "auroc": float(row["auroc_" + method]),
            "fpr": float(row["fpr_" + method + suffix]),
            "tpr": float(row["tpr_" + method + suffix]),
        }
    assert not pending


@pytest.mark.parametrize("status", ["RUNNING", "FINISHED"])
def test_existing_metric_conflict_preserves_history(status):
    client = FakeClient()
    records = rows()[:1]
    import_runs(client, records)
    run = client.runs["0"]
    run.info.status = status
    run.data.metrics["fpr"] = 0.99
    with pytest.raises(ValueError, match="Conflit SP5.*fpr"):
        import_runs(client, records)
    assert run.data.metrics["fpr"] == 0.99
    assert run.info.status == status
    assert len(client.runs) == 2


def test_duplicate_tracking_key_rejected():
    client = FakeClient()
    records = rows()[:1]
    import_runs(client, records)
    client.runs["1"].data.tags = client.runs["0"].data.tags.copy()
    with pytest.raises(ValueError, match="dupliquée"):
        import_runs(client, records)


def test_interrupted_import_completes_same_run(monkeypatch):
    client = FakeClient()
    records = rows()[:1]

    def interrupt(run_id, key, value):
        FakeClient.log_metric(client, run_id, key, value)
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(client, "log_metric", interrupt)
        with pytest.raises(InterruptedError):
            import_runs(client, records)

    import_runs(client, records)
    assert len(client.runs) == 2
    for run in client.runs.values():
        assert run.info.status == "FINISHED"
        assert set(run.data.metrics) == {"auroc", "fpr", "tpr"}
