"""Journal d'expériences : un dossier par run, écrit catégorie par catégorie."""
from __future__ import annotations

import json
import math
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from lightshift.eval.metrics import average_precision, image_auroc

SCORE_COLUMNS = ["category", "condition", "method", "seed", "image_id", "role", "label", "score"]
KEYS = ["category", "condition", "method", "seed"]
STATS_COLUMNS = ["category", "condition", "representation", "channel", "mean", "std"]
_REPO = Path(__file__).resolve().parent.parent


def new_run_dir(output_dir: Path | str, run_name: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = Path(output_dir) / f"{run_name}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _git(*args: str) -> str | None:
    try:
        done = subprocess.run(["git", *args], cwd=_REPO, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout.strip()


def _versions() -> dict[str, str]:
    import scipy
    import sklearn
    import torch
    import torchvision

    return {
        "python": platform.python_version(), "torch": torch.__version__,
        "torchvision": torchvision.__version__, "numpy": np.__version__, "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__, "pandas": pd.__version__,
    }


def open_run(run_dir: Path | str, config: dict, device: str) -> None:
    """Crée ou reprend un run : vérifie la config, ajoute une session à meta.json."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / "config.yaml"
    if config_path.exists():
        if yaml.safe_load(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError(f"Reprise refusée : la config diffère de celle de {config_path}")
    else:
        config_path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    meta_path = run_dir / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        meta = {"seed": config.get("seed"), "sessions": []}
    status = _git("status", "--porcelain")
    meta["sessions"].append({
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "device": device,
        "platform": platform.platform(),
        "versions": _versions(),
    })
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _part(run_dir: Path | str, category: str, suffix: str) -> Path:
    return Path(run_dir) / "parts" / f"{category}{suffix}"


def category_done(run_dir: Path | str, category: str) -> bool:
    return _part(run_dir, category, ".json").exists()


def _null_if_nan(record: dict) -> dict:
    return {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in record.items()}


def write_category(run_dir: Path | str, category: str, scores: pd.DataFrame,
                   pixel_metrics: list[dict], channel_stats: pd.DataFrame | None = None) -> None:
    """Écrit les sorties d'une catégorie. Le fichier JSON, écrit en dernier, la marque terminée."""
    if list(scores.columns) != SCORE_COLUMNS:
        raise ValueError(f"Colonnes attendues : {SCORE_COLUMNS}")
    if not np.isfinite(scores["score"].to_numpy(dtype=float)).all():
        raise ValueError(f"Scores non finis pour la catégorie {category}")
    if channel_stats is not None:
        if list(channel_stats.columns) != STATS_COLUMNS:
            raise ValueError(f"Colonnes de statistiques attendues : {STATS_COLUMNS}")
        if not np.isfinite(channel_stats[["mean", "std"]].to_numpy(dtype=float)).all():
            raise ValueError(f"Statistiques de canal non finies pour la catégorie {category}")
    (Path(run_dir) / "parts").mkdir(parents=True, exist_ok=True)
    tmp = _part(run_dir, category, ".parquet.tmp")
    scores.to_parquet(tmp, index=False)
    os.replace(tmp, _part(run_dir, category, ".parquet"))
    stats_path = _part(run_dir, category, ".stats.parquet")
    if channel_stats is None:
        stats_path.unlink(missing_ok=True)
    else:
        tmp = _part(run_dir, category, ".stats.parquet.tmp")
        channel_stats.to_parquet(tmp, index=False)
        os.replace(tmp, stats_path)
    tmp = _part(run_dir, category, ".json.tmp")
    tmp.write_text(json.dumps([_null_if_nan(m) for m in pixel_metrics], indent=2), encoding="utf-8")
    os.replace(tmp, _part(run_dir, category, ".json"))


def consolidate(run_dir: Path | str) -> None:
    """Assemble les catégories terminées en scores.parquet et pixel_metrics.json."""
    run_dir = Path(run_dir)
    parts = run_dir / "parts"
    done = sorted(p.stem for p in parts.glob("*.json"))
    if not done:
        raise ValueError(f"Aucune catégorie terminée dans {run_dir}")
    scores = pd.concat([pd.read_parquet(parts / f"{c}.parquet") for c in done], ignore_index=True)
    scores.to_parquet(run_dir / "scores.parquet", index=False)
    pixel = [m for c in done for m in json.loads((parts / f"{c}.json").read_text(encoding="utf-8"))]
    (run_dir / "pixel_metrics.json").write_text(json.dumps(pixel, indent=2), encoding="utf-8")
    stats = [parts / f"{c}.stats.parquet" for c in done if (parts / f"{c}.stats.parquet").exists()]
    if stats:
        pd.concat([pd.read_parquet(p) for p in stats], ignore_index=True).to_parquet(
            run_dir / "channel_stats.parquet", index=False)
    else:
        (run_dir / "channel_stats.parquet").unlink(missing_ok=True)


def summarize(run_dir: Path | str) -> pd.DataFrame:
    """Une ligne par catégorie, condition, méthode et graine : métriques image (test) et pixel, en %."""
    run_dir = Path(run_dir)
    scores = pd.read_parquet(run_dir / "scores.parquet")
    rows = []
    for key, group in scores[scores["role"] == "test"].groupby(KEYS, sort=True):
        values, labels = group["score"].to_numpy(), group["label"].to_numpy()
        rows.append({
            **dict(zip(KEYS, key)),
            "image_auroc": 100 * image_auroc(values, labels),
            "average_precision": 100 * average_precision(values, labels),
        })
    pixel = pd.DataFrame(json.loads((run_dir / "pixel_metrics.json").read_text(encoding="utf-8")))
    pixel[["pixel_auroc", "au_pro"]] = 100 * pixel[["pixel_auroc", "au_pro"]].astype(float)
    return pd.DataFrame(rows).merge(pixel, on=KEYS, how="left")
