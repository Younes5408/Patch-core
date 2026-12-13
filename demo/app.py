"""Interface et API locales de la démonstration LightShift."""
import json
import os
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from fastapi import FastAPI, HTTPException, Path as ApiPath
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from demo.metrics import CONDITIONS, ROOT, rows
from demo.tracking import EXPERIMENT_NAME, RUN_TAG

STATIC = Path(__file__).parent / "static"
VIEWS = ROOT / "data" / "demo"
MLFLOW_PORT = int(os.environ.get("MLFLOW_PUBLIC_PORT", "5050"))
MLFLOW_API = "http://mlflow:5000/api/2.0/mlflow"
MLFLOW_UI = f"http://127.0.0.1:{MLFLOW_PORT}/#"

app = FastAPI(title="LightShift", description="Inspection visuelle et mesures SP5")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/views/{level}", summary="Images, masques, cartes et seuils par niveau d’ombrage")
def view(level: int = ApiPath(ge=0, lt=len(CONDITIONS))):
    path = VIEWS / f"ombre{level}.json"
    if not path.is_file():
        raise HTTPException(404, "Vue absente. Exécuter python -m demo.export à la racine du projet.")
    return FileResponse(path, media_type="application/json")


@app.get("/api/metrics", summary="Résultats SP5 de WideResNet-50, graine 0")
def metrics() -> list[dict]:
    try:
        return rows()
    except (OSError, ValueError, KeyError) as error:
        raise HTTPException(503, "Vérifier le fichier des comparaisons appariées SP5.") from error


def _comparisons(experiment: str) -> dict[str, str]:
    """Résoudre les identifiants locaux pour chaque paire de modèles sur bouteille."""
    body = {"experiment_ids": [experiment], "filter": "params.category = 'bottle'"}
    request = Request(f"{MLFLOW_API}/runs/search", data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=2) as response:
        runs = json.load(response).get("runs", [])
    ids = {}
    for run in runs:
        data, info = run["data"], run["info"]
        if info["status"] != "FINISHED" or not any(t["key"] == RUN_TAG for t in data.get("tags", [])):
            continue
        params = {p["key"]: p["value"] for p in data["params"]}
        ids[params["condition"], params["method"]] = info["run_id"]

    links = {}
    for condition in CONDITIONS:
        pair = [ids.get((condition, method)) for method in ("vanilla", "b2b")]
        if all(pair):
            query = urlencode({"runs": json.dumps(pair, separators=(",", ":")),
                               "experiments": json.dumps([experiment])})
            links[condition] = f"{MLFLOW_UI}/compare-runs?{query}"
    return links


@app.get("/api/mlflow", summary="Expérience MLflow et comparaisons sur les bouteilles")
def mlflow_link() -> dict:
    query = urlencode({"experiment_name": EXPERIMENT_NAME})
    endpoint = f"{MLFLOW_API}/experiments/get-by-name?{query}"
    try:
        with urlopen(endpoint, timeout=2) as response:
            experiment = json.load(response)["experiment"]["experiment_id"]
    except (OSError, ValueError, KeyError, TypeError):
        return {"url": None, "comparisons": {}}
    try:
        links = _comparisons(experiment)
    except (OSError, ValueError, KeyError, TypeError):
        links = {}
    # MLflow 3.18 ouvre par défaut la vue GenAI, vide pour les mesures SP5.
    url = f"{MLFLOW_UI}/experiments/{experiment}/runs?startTime=ALL&workflowType=machine_learning"
    return {"url": url, "comparisons": links}


@app.get("/health", include_in_schema=False)
def health():
    if not all((VIEWS / f"ombre{i}.json").is_file() for i in range(len(CONDITIONS))):
        raise HTTPException(503, "Exécuter python -m demo.export avant le démarrage.")
    metrics()
    return {"status": "ok"}
