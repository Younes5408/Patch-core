"""Sélection SP5 commune à la vue Expériences et à MLflow."""
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results" / "analyse_sp5_confirmation" / "comparaisons_appariees.csv"
CONDITIONS = ("reference", "shading_0.3", "shading_0.5", "shading_0.7")
RATES = {f"{metric}_{method}" for metric in ("fpr", "tpr") for method in ("vanilla", "b2b")}
AUROCS = {"auroc_vanilla", "auroc_b2b"}


def rows(path: Path = SOURCE) -> list[dict]:
    """Garder les pourcentages d'AUROC et les proportions FPR/TPR du fichier original."""
    selected = []
    seen = set()
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        # Accepter les deux révisions de SP5 sans écraser un taux par un homonyme.
        fields = reader.fieldnames or []
        names = [key.removesuffix("_b3_n20") for key in fields]
        if len(set(names)) != len(names):
            raise ValueError("Colonnes SP5 ambiguës ou dupliquées")
        required = {"category", "condition", "backbone", "seed", "delta_auroc"} | RATES | AUROCS
        if missing := required.difference(names):
            raise ValueError(f"Colonnes SP5 absentes : {sorted(missing)}")
        reader.fieldnames = names
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Ligne SP5 mal formée à la ligne {reader.line_num}")
            if (row["backbone"], row["seed"]) != ("wrn50", "0") or row["condition"] not in CONDITIONS:
                continue
            key = row["category"], row["condition"]
            if key in seen:
                raise ValueError(f"Mesure SP5 dupliquée pour {key}")
            seen.add(key)
            values = {k: float(v) for k, v in row.items()
                      if k not in ("category", "condition", "backbone", "seed")}
            if not all(map(math.isfinite, values.values())):
                raise ValueError(f"Mesure SP5 non finie pour {key}")
            if any(not 0 <= values[k] <= 1 for k in RATES) or any(
                    not 0 <= values[k] <= 100 for k in AUROCS):
                raise ValueError(f"Unité SP5 incorrecte pour {key}")
            delta = values["auroc_b2b"] - values["auroc_vanilla"]
            if not math.isclose(delta, values["delta_auroc"], abs_tol=1e-8):
                raise ValueError(f"Écart d'AUROC incohérent pour {key}")
            selected.append({**row, "seed": 0, **values})
    categories = {category for category, _ in seen}
    if len(categories) != 15 or "bottle" not in categories or len(seen) != 15 * len(CONDITIONS):
        raise ValueError("Sélection SP5 incomplète, 15 catégories × 4 éclairages attendus")
    return selected
