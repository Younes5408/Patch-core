"""Vérifie les compléments publiés et régénère leurs tables sans images ni GPU."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from lightshift.data.splits import Split, assert_disjoint
from lightshift.eval.compare import GLOBAL_FAMILIES, hb0_verdict
from lightshift.eval.complements_ablations import compare
from lightshift.eval.complements_qr6 import compare_qr6, resume


METHODS = {
    "qr6_v1": {"vanilla", "b2b"},
    "wrn_ablations_v1": {
        "vanilla", "b1", "vanilla_1pct", "vanilla_25pct", "b1_1pct", "b1_25pct",
        "layer2", "layer3", *("b1_" + family for family in GLOBAL_FAMILIES),
    },
    "dino_b1_b2_v1": {"vanilla", "b1", "b2a", "b2c"},
    "dino_b0_v1": {"vanilla", "b0"},
    "target_bank_v1": {"vanilla", "b1", "b2a", "b2b", "target_add", "b1_b2b"},
}


def validate(path, cfg):
    frame = resume(path, cfg)
    groups = cfg["split"]
    assert_disjoint(Split(groups["bank"], groups["calib"], groups["test"]))
    used = set(cfg.get("adaptation_ids", []))
    if not used.issubset(groups["calib"]) or len(used) != (
            20 if cfg["protocol"] in ("dino_b1_b2_v1", "target_bank_v1") else 0):
        raise ValueError("Réserve d'adaptation incorrecte")
    keys = ["method", "condition", "image_id"]
    if (set(frame.method) != METHODS[cfg["protocol"]] or set(frame.category) != {path.name}
            or set(frame.seed) != {cfg["seed"]} or set(frame.condition) != set(cfg["conditions"])
            or set(frame.role) != {"calib", "test"} or frame.duplicated(keys).any()
            or not np.isfinite(frame.score).all()):
        raise ValueError(f"Grille ou scores incohérents dans {path}")
    required = len(cfg["conditions"]) * len(METHODS[cfg["protocol"]])
    for role in ("calib", "test"):
        subset = frame[frame.role == role]
        expected = set(groups[role]) - used
        if set(subset.image_id) != expected or len(subset) != required * len(expected):
            raise ValueError(f"Découpage incohérent dans {path}")
    return frame


def summarize(table, qr6=False):
    shifted = table[table.family != "reference"].copy()
    if qr6:
        metrics = ["auroc_vanilla", "auroc_b2b", "loss", "delta"]
        metrics += [k for k in table if k.startswith(("fpr_", "tpr_", "f1_"))]
        groups = shifted.groupby("family")
        counts = groups.recovery.agg(eligible="count", median_recovery="median")
        return groups[metrics].mean().join(counts).reset_index()
    metrics = ["auroc", "fpr", "tpr", "f1", "delta_auroc", "delta_fpr", "delta_tpr", "delta_f1"]
    return shifted.groupby(["method", "baseline"], as_index=False)[metrics].mean()


def regenerate(directory: Path, write=True):
    """Chaque catégorie doit avoir un manifeste de fin de calcul et les scores associés."""
    inputs = []
    protocol = None
    for file in sorted(directory.glob("*/config.json")):
        cfg = json.loads(file.read_text(encoding="utf-8"))
        cfg.pop("sha256_scores")
        key = cfg["protocol"], cfg["seed"], cfg["conditions"]
        if protocol is not None and protocol != key:
            raise ValueError("Ne pas mélanger plusieurs protocoles, conditions ou graines")
        protocol = key
        frame = validate(file.parent, cfg)
        result = compare_qr6(frame) if protocol[0] == "qr6_v1" else compare(frame)
        saved = pd.read_csv(file.parent / "comparison.csv")
        pd.testing.assert_frame_equal(result, saved, check_dtype=False, rtol=1e-9, atol=1e-10)
        inputs.append((frame, result))
    if not inputs:
        raise ValueError(f"Aucune catégorie terminée dans {directory}")
    table = pd.concat([result for _, result in inputs], ignore_index=True)
    summary = summarize(table, protocol[0] == "qr6_v1")
    if write:
        table.to_csv(directory / "comparison.csv", index=False)
        summary.to_csv(directory / "summary.csv", index=False)
    if protocol[0] == "dino_b0_v1":
        scores = pd.concat([frame for frame, _ in inputs], ignore_index=True)
        verdict = hb0_verdict(scores[scores.method == "vanilla"], scores[scores.method == "b0"])
        print(verdict)
        if write:
            pd.DataFrame([verdict]).to_csv(directory / "hb0.csv", index=False)
        else:
            pd.testing.assert_frame_equal(pd.DataFrame([verdict]), pd.read_csv(directory / "hb0.csv"),
                                          check_dtype=False, rtol=1e-9, atol=1e-10)
    return table, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="+")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    for directory in args.directory:
        table, summary = regenerate(directory, not args.check_only)
        print(directory, table.category.nunique(), "catégories,", len(table), "lignes")
        print(summary.to_string(index=False))
