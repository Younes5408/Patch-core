"""Sélection SP5 commune à la vue Expériences et à MLflow."""
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results" / "analyse_sp5_confirmation" / "comparaisons_appariees.csv"
CONDITIONS = ("reference", "shading_0.3", "shading_0.5", "shading_0.7")


def rows(path: Path = SOURCE) -> list[dict]:
    """Garder les pourcentages d'AUROC et les proportions FPR/TPR du fichier original."""
    selected = []
    seen = set()
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if (row["backbone"], row["seed"]) != ("wrn50", "0") or row["condition"] not in CONDITIONS:
                continue
            key = row["category"], row["condition"]
            if key in seen:
                raise ValueError(f"Mesure SP5 dupliquée pour {key}")
            seen.add(key)
            # Les exports récents précisent le seuil B3 à 20 normales dans les noms de taux.
            row = {k.removesuffix("_b3_n20"): v for k, v in row.items()}
            values = {k: float(v) for k, v in row.items()
                      if k not in ("category", "condition", "backbone", "seed")}
            if not all(map(math.isfinite, values.values())):
                raise ValueError(f"Mesure SP5 non finie pour {key}")
            selected.append({**row, "seed": 0, **values})
    categories = {category for category, _ in seen}
    if len(categories) != 15 or "bottle" not in categories or len(seen) != 15 * len(CONDITIONS):
        raise ValueError("Sélection SP5 incomplète, 15 catégories × 4 éclairages attendus")
    return selected
