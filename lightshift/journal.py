"""Journal d'expériences : un dossier par run, écrit catégorie par catégorie."""
from __future__ import annotations

import hashlib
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


def source_sha256(root=_REPO):
    """Empreinte portable du paquet, y compris dans une copie Kaggle sans .git."""
    digest = hashlib.sha256()
    for path in sorted((root / "lightshift").rglob("*.py"), key=lambda p: p.as_posix()):
        content = path.read_bytes().replace(b"\r\n", b"\n")
        digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(content).digest())
    return digest.hexdigest()


def new_run_dir(output_dir: Path | str, run_name: str) -> Path:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    rd = Path(output_dir) / f"{run_name}_{ts}"
    rd.mkdir(parents=True, exist_ok=False)
    return rd


def _git(*args: str) -> str | None:
    try:
        r = subprocess.run(["git", *args], cwd=_REPO, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return r.stdout.strip()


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
    rd = Path(run_dir)
    rd.mkdir(parents=True, exist_ok=True)
    cp = rd / "config.yaml"
    if cp.exists():
        if yaml.safe_load(cp.read_text(encoding="utf-8")) != config:
            raise ValueError(f"Reprise refusée : la config diffère de celle de {cp}")
    else:
        cp.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    mp = rd / "meta.json"
    mt = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {"seed": config.get("seed"), "sessions": []}
    st = _git("status", "--porcelain")
    mt["sessions"].append({
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "HEAD"),
        "source_sha256": source_sha256(),
        "git_dirty": None if st is None else bool(st),
        "device": device,
        "platform": platform.platform(),
        "versions": _versions(),
    })
    mp.write_text(json.dumps(mt, indent=2), encoding="utf-8")


def _part(run_dir: Path | str, category: str, suffix: str) -> Path:
    return Path(run_dir) / "parts" / f"{category}{suffix}"


def category_done(run_dir: Path | str, category: str) -> bool:
    return _part(run_dir, category, ".json").exists()


def _null_if_nan(record: dict) -> dict:
    return {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in record.items()}


def write_category(run_dir: Path | str, category: str, scores: pd.DataFrame,
                   pixel_metrics: list[dict], channel_stats: pd.DataFrame | None = None) -> None:
    """Écrit les sorties d'une catégorie. Le fichier JSON, écrit en dernier, la marque terminée."""
    if list(scores.columns) not in (SCORE_COLUMNS, SCORE_COLUMNS + ["n_target", "draw"]):
        raise ValueError(f"Colonnes attendues : {SCORE_COLUMNS}")
    if not np.isfinite(scores["score"].to_numpy(dtype=float)).all():
        raise ValueError(f"Scores non finis pour la catégorie {category}")
    if channel_stats is not None:
        if list(channel_stats.columns) != STATS_COLUMNS:
            raise ValueError(f"Colonnes de statistiques attendues : {STATS_COLUMNS}")
        if not np.isfinite(channel_stats[["mean", "std"]].to_numpy(dtype=float)).all():
            raise ValueError(f"Statistiques de canal non finies pour la catégorie {category}")
    (Path(run_dir) / "parts").mkdir(parents=True, exist_ok=True)
    tp = _part(run_dir, category, ".parquet.tmp")
    scores.to_parquet(tp, index=False)
    os.replace(tp, _part(run_dir, category, ".parquet"))
    sp = _part(run_dir, category, ".stats.parquet")
    if channel_stats is None:
        sp.unlink(missing_ok=True)
    else:
        tp = _part(run_dir, category, ".stats.parquet.tmp")
        channel_stats.to_parquet(tp, index=False)
        os.replace(tp, sp)
    tp = _part(run_dir, category, ".json.tmp")
    tp.write_text(json.dumps([_null_if_nan(m) for m in pixel_metrics], indent=2), encoding="utf-8")
    os.replace(tp, _part(run_dir, category, ".json"))


def consolidate(run_dir: Path | str) -> None:
    """Assemble les catégories terminées en scores.parquet et pixel_metrics.json."""
    rd = Path(run_dir)
    pd_ = rd / "parts"
    dn = sorted(p.stem for p in pd_.glob("*.json"))
    if not dn:
        raise ValueError(f"Aucune catégorie terminée dans {rd}")
    pd.concat([pd.read_parquet(pd_ / f"{c}.parquet") for c in dn], ignore_index=True).to_parquet(
        rd / "scores.parquet", index=False)
    px = [m for c in dn for m in json.loads((pd_ / f"{c}.json").read_text(encoding="utf-8"))]
    (rd / "pixel_metrics.json").write_text(json.dumps(px, indent=2), encoding="utf-8")
    sf = [pd_ / f"{c}.stats.parquet" for c in dn if (pd_ / f"{c}.stats.parquet").exists()]
    if sf:
        pd.concat([pd.read_parquet(p) for p in sf], ignore_index=True).to_parquet(
            rd / "channel_stats.parquet", index=False)
    else:
        (rd / "channel_stats.parquet").unlink(missing_ok=True)


def summarize(run_dir: Path | str) -> pd.DataFrame:
    """Une ligne par catégorie, condition, méthode et graine : métriques image (test) et pixel, en %."""
    rd = Path(run_dir)
    sc = pd.read_parquet(rd / "scores.parquet")
    rw = []
    keys = KEYS + [c for c in ("n_target", "draw") if c in sc]
    for k, g in sc[sc["role"] == "test"].groupby(keys, sort=True):
        v, y = g["score"].to_numpy(), g["label"].to_numpy()
        rw.append({
            **dict(zip(keys, k)),
            "image_auroc": 100 * image_auroc(v, y),
            "average_precision": 100 * average_precision(v, y),
        })
    px = pd.DataFrame(json.loads((rd / "pixel_metrics.json").read_text(encoding="utf-8")))
    px[["pixel_auroc", "au_pro"]] = 100 * px[["pixel_auroc", "au_pro"]].astype(float)
    return pd.DataFrame(rw).merge(px, on=keys, how="left")
