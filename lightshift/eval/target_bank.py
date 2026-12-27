"""Pièces cibles ajoutées à la banque et combinaison B1 + B2-b. Règle datée dans docs/hypotheses.md."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lightshift.adapt.alignment import alignment, moments
from lightshift.adapt.bank import bank_views
from lightshift.data.shifts import conditions_for
from lightshift.eval.complements_ablations import _shift, compare, select_banks
from lightshift.eval.complements_qr6 import (
    describe, extract, make_groups, resume, rows_for, save, score,
)
from lightshift.eval.sp3 import bootstrap_auroc, calibration_table
from lightshift.patchcore.coreset import greedy_coreset
from lightshift.patchcore.memory import MemoryBank
from lightshift.pipeline import _load
from lightshift.sp3 import _descriptors, target_draws

PAIRS = (("target_add", "b2a"), ("target_add", "b2b"), ("b1_b2b", "b2b"))
MARGIN = .5


def _patches(cache, batch_size, transform=None, indices=None):
    if indices is None:
        indices = list(range(len(next(iter(cache.values())))))
    return torch.cat([d for d, _ in _descriptors(cache, indices, transform, batch_size)])


def add_target(base, target, size, seed):
    """Coreset commun à la source et aux pièces cibles, au budget de la banque source."""
    union = torch.cat([base.flatten(0, 1), target.flatten(0, 1)])
    # Les premiers centres ne dépendent pas de k. Un centre de plus évite l'arrondi de la fraction.
    indices = greedy_coreset(union, min(1, (size + 1) / len(union)), seed)[:size]
    share = float((indices >= base.shape[0] * base.shape[1]).double().mean())
    return MemoryBank(union[indices.to(union.device)]), share


@torch.inference_mode()
def target_bank(root, directory, extractor, category, seed=0, batch_size=8):
    groups = make_groups(root, category, seed)
    conditions = conditions_for("test")
    cfg = describe(groups, extractor, seed, batch_size, "target_bank_v1", conditions)
    train, calib, test = groups
    used = target_draws(category, calib, seed)[20, 0]
    if len(calib) - len(used) < 20:
        raise ValueError("Vingt normales restantes sont nécessaires pour B3")
    cfg.update(alpha=.1, coreset_percent=10, adaptation_ids=[calib[i].image_id for i in used])
    output = directory / category
    existing = resume(output, cfg)
    if existing is not None:
        return compare(existing)
    images = {s.image_id: _load(s, extractor) for s in train}
    cache = extract(train, images, extractor, batch_size, lambda x, _: x)
    source = {k: moments(v) for k, v in cache.items()}
    per_image = alignment(source, None, "b2b")
    base, base_b2b = _patches(cache, batch_size), _patches(cache, batch_size, per_image)
    views = bank_views(seed)
    cache = extract(train, images, extractor, batch_size, lambda x, i: views(x, i)[1])
    banks = {"vanilla": select_banks(base, seed, [10])[10],
             "b1": select_banks(base, seed, [10], _patches(cache, batch_size))[10],
             "b2b": select_banks(base_b2b, seed, [10])[10],
             "b1_b2b": select_banks(base_b2b, seed, [10], _patches(cache, batch_size, per_image))[10]}
    banks["b2a"] = banks["vanilla"]
    del cache, images, base_b2b
    ids = calib + test
    selected = [i for i in range(len(ids)) if i not in used]
    scored = [ids[i] for i in selected]
    images = {s.image_id: _load(s, extractor) for s in ids}
    rows, shares = [], []
    for c in conditions:
        cache = extract(ids, images, extractor, batch_size, _shift(c, seed))
        target = {k: moments(v[used]) for k, v in cache.items()}
        banks["target_add"], share = add_target(
            base, _patches(cache, batch_size, indices=used), len(banks["vanilla"]), seed)
        shares.append(dict(condition=c.name, target_share=share))
        print(category, c.name, f"part cible {share:.3f}", flush=True)
        transforms = {"b2a": alignment(source, target, "b2a"), "b2b": per_image, "b1_b2b": per_image}
        for method, bank in banks.items():
            values = score(cache, bank, batch_size, transforms.get(method), selected)
            rows.extend(rows_for(values, scored, category, seed, c, method, len(bank)))
        del cache
    frame = pd.DataFrame(rows)
    table = compare(frame)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(shares).to_csv(output / "target_share.csv", index=False)
    save(output, cfg, frame, table)
    return table


def verdict(delta):
    """Règle du 26 décembre 2026 sur les moyennes par catégorie, à poids égal."""
    mean, need = delta.mean(), 4
    if mean > MARGIN and (delta > 0).sum() >= need:
        return "première préférable"
    if mean < -MARGIN and (delta < 0).sum() >= need:
        return "seconde préférable"
    return "non tranché"


def analyze(scores):
    """Applique la règle aux 90 couples et ajoute l'intervalle apparié sur les images."""
    table = pd.concat([compare(g) for _, g in scores.groupby("category")], ignore_index=True)
    wide = table[table.family != "reference"].pivot(index=["category", "condition"],
                                                    columns="method", values="auroc")
    if wide.shape[0] != 90 or wide.isna().any().any():
        raise ValueError("90 couples attendus sur six catégories")
    test = scores[(scores.role == "test") & (scores.family != "reference")]
    draws = {}
    for (category, condition), group in test.groupby(["category", "condition"]):
        grid = group.pivot(index=["image_id", "label"], columns="method", values="score").sort_index()
        labels = grid.index.get_level_values("label").to_numpy()
        for method in {m for pair in PAIRS for m in pair}:
            draws[category, condition, method] = 100 * bootstrap_auroc(grid[method].to_numpy(), labels)
    rows = []
    for first, second in PAIRS:
        delta = (wide[first] - wide[second]).groupby("category").mean()
        sampled = np.mean([draws[(*key, first)] - draws[(*key, second)] for key in wide.index], axis=0)
        low, high = np.quantile(sampled, [.025, .975])
        rows.append(dict(first=first, second=second, delta_auroc=delta.mean(), low=low, high=high,
                         categories_up=int((delta > 0).sum()), categories_down=int((delta < 0).sum()),
                         verdict=verdict(delta), **delta.add_prefix("delta_")))
    b3 = calibration_table(scores, alpha=.1, repeats=100, seed=0)
    b3 = b3[(b3.n_b3 == 20) & (b3.condition != "reference")]
    return pd.DataFrame(rows), b3.groupby("method")[["fpr", "tpr"]].mean().reset_index()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    frames = [pd.read_parquet(p) for p in sorted(args.directory.glob("*/scores.parquet"))]
    decisions, b3 = analyze(pd.concat(frames, ignore_index=True))
    decisions.to_csv(args.directory / "verdicts.csv", index=False)
    b3.to_csv(args.directory / "b3.csv", index=False)
    print(decisions.to_string(index=False))
    print(b3.to_string(index=False))
