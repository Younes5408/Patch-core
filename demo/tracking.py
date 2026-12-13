"""Importer les comparaisons SP5 avant le démarrage du serveur MLflow."""
from demo.metrics import rows

EXPERIMENT_NAME = "LightShift-SP5"
RUN_TAG = "lightshift.sp5"


def _complete_run(client, run, params, metrics):
    if run.info.status == "FINISHED":
        return
    run_id = run.info.run_id
    for key, value in params.items():
        if key not in run.data.params:
            client.log_param(run_id, key, value)
    for key, value in metrics.items():
        if key not in run.data.metrics:
            client.log_metric(run_id, key, value)
    client.set_terminated(run_id, "FINISHED")


def import_runs(client, records):
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(EXPERIMENT_NAME)
    runs = {r.data.tags[RUN_TAG]: r for r in client.search_runs([experiment_id])
            if RUN_TAG in r.data.tags}

    for row in records:
        common = {key: row[key] for key in ("category", "condition", "backbone", "seed")}
        for method in ("vanilla", "b2b"):
            params = dict(common, method=method)
            name = "{category} / {condition} / {method} / {backbone} / seed {seed}".format(**params)
            # La balise survit à une interruption avant le premier paramètre.
            if name not in runs:
                runs[name] = client.create_run(experiment_id, run_name=name, tags={RUN_TAG: name})
            metrics = {key: row[f"{key}_{method}"] for key in ("auroc", "fpr", "tpr")}
            _complete_run(client, runs[name], params, metrics)


if __name__ == "__main__":
    from mlflow import MlflowClient

    import_runs(MlflowClient(), rows())
